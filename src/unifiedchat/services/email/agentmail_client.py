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

    headers = {}
    if in_reply_to:
        headers["In-Reply-To"] = in_reply_to
        headers["References"] = in_reply_to

    result = client.inboxes.messages.send(
        mailbox_id,
        to=to,
        subject=subject,
        html=body_html,
        attachments=am_attachments,
        headers=headers or None,
    )
    logger.info(
        "agentmail_sent",
        mailbox_id=mailbox_id,
        to=to,
        message_id=result.message_id,
    )

    # Fetch the full message to get AgentMail-assigned attachment IDs.
    # Without this, outgoing attachments lack attachment_id and cannot be
    # downloaded through the proxy endpoint.
    sent_attachments = None
    if attachments:
        try:
            full_msg = client.inboxes.messages.get(mailbox_id, result.message_id)
            if full_msg.attachments:
                sent_attachments = [
                    {
                        "attachment_id": att.attachment_id,
                        "filename": att.filename,
                        "content_type": att.content_type,
                        "size": att.size,
                    }
                    for att in full_msg.attachments
                ]
        except Exception:
            logger.warning(
                "agentmail_fetch_sent_message_failed",
                mailbox_id=mailbox_id,
                message_id=result.message_id,
            )

    return result, sent_attachments
