import base64

import structlog
from agentmail import AgentMail
from agentmail.attachments.types import SendAttachment

from src.settings.settings import get_settings

logger = structlog.get_logger(__name__)


def get_agentmail_client() -> AgentMail:
    settings = get_settings()
    return AgentMail(api_key=settings.agentmail.api_key)


async def send_email(
    mailbox_id: str,
    to: str,
    subject: str,
    body_html: str,
    attachments: list[dict] | None = None,
    in_reply_to: str | None = None,
):
    """Send an email via AgentMail API.

    Uses ``client.inboxes.messages.send()`` — the ``mailbox_id`` parameter
    maps to an AgentMail inbox ID (i.e. the email address).
    """
    client = get_agentmail_client()

    am_attachments = None
    if attachments:
        am_attachments = [
            SendAttachment(
                content=base64.b64encode(a["content"]).decode()
                if isinstance(a.get("content"), bytes)
                else a.get("content", ""),
                filename=a.get("filename", "attachment"),
                content_type=a.get("content_type", "application/octet-stream"),
            )
            for a in attachments
        ]

    result = client.inboxes.messages.send(
        mailbox_id,
        to=to,
        subject=subject,
        html=body_html,
        attachments=am_attachments,
        in_reply_to=in_reply_to,
    )
    logger.info(
        "agentmail_sent",
        mailbox_id=mailbox_id,
        to=to,
        message_id=result.message_id,
    )
    return result


def register_agentmail_webhook(webhook_url: str) -> None:
    """Idempotently register an AgentMail webhook for inbound emails.

    Creates (or reuses) a webhook subscription for ``message.received``
    events pointing at *webhook_url*.  The returned ``secret`` is stored
    in the webhook handler module so that inbound payloads can be verified.

    Called once at startup from ``register_unifiedchat()``.
    """
    settings = get_settings()
    if not settings.agentmail.api_key:
        logger.warning(
            "agentmail_webhook_skip",
            reason="no API key configured",
        )
        return

    client = get_agentmail_client()

    # Check existing webhooks to avoid duplicates
    try:
        existing = client.webhooks.list()
        for wh in existing.webhooks or []:
            if wh.url == webhook_url:
                logger.info(
                    "agentmail_webhook_exists",
                    webhook_id=wh.webhook_id,
                    url=wh.url,
                )
                # Store the secret from the existing webhook
                from src.unifiedchat.routers.webhooks.agentmail import (
                    set_webhook_secret,
                )

                set_webhook_secret(wh.secret)
                return
    except Exception:
        logger.warning("agentmail_webhook_list_failed", exc_info=True)

    # Register a new webhook
    try:
        # Get all inbox IDs to scope the webhook
        inbox_ids = []
        for _name, addr in settings.agentmail.inboxes.all_inboxes().items():
            inbox_ids.append(addr)

        wh = client.webhooks.create(
            url=webhook_url,
            event_types=["message.received"],
            inbox_ids=inbox_ids or None,
        )
        logger.info(
            "agentmail_webhook_registered",
            webhook_id=wh.webhook_id,
            url=wh.url,
            inbox_ids=inbox_ids,
        )
        from src.unifiedchat.routers.webhooks.agentmail import set_webhook_secret

        set_webhook_secret(wh.secret)
    except Exception:
        logger.error("agentmail_webhook_register_failed", exc_info=True)
