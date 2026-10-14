"""AgentMail provider for UnifiedChat.

Scoped to UnifiedChat needs only: send a message via an AgentMail
mailbox addressed by ``mailbox_id`` (mailboxes are provisioned per
``UcInbox``, not via shared inbox config), and resolve presigned download
URLs for attachments. Uses ``settings.unifiedchat.agentmail.api_key``,
which is distinct from the shared transactional ``settings.agentmail.api_key``.
"""

from __future__ import annotations

import base64

import structlog
from agentmail import AgentMail
from agentmail.attachments.types import SendAttachment

from src.settings import get_settings

logger = structlog.get_logger()


class AgentMailEmailService:
    _client: AgentMail | None

    def __init__(self) -> None:
        # Read settings at instantiation time (not import time) so tests can
        # toggle DEBUG_MOCK_EMAIL_SERVICE via env vars + cache_clear() before
        # constructing the service.
        settings = get_settings()
        if settings.DEBUG_MOCK_EMAIL_SERVICE:
            self._client = None
            logger.warning("debug_skipped_unifiedchat_agentmail_client_init_by_mock")
        else:
            self._client = AgentMail(
                api_key=settings.unifiedchat.agentmail.api_key.get_secret_value()
            )

    async def send_unifiedchat_email(
        self,
        mailbox_id: str,
        to: str,
        subject: str,
        body_html: str,
        attachments: list[dict] | None = None,
        in_reply_to: str | None = None,
        body_text: str | None = None,
    ):
        """Send a UnifiedChat email via AgentMail.

        Addresses an AgentMail inbox by its ``mailbox_id`` directly, supports
        RFC-2822 threading via ``in_reply_to``, and re-fetches the sent message
        so outgoing attachments carry their AgentMail-assigned ``attachment_id``
        (required for the proxy download endpoint). ``body_text``, when given,
        is the plain-text part sent alongside the HTML.
        """
        client = self._client
        assert client is not None, (
            "AgentMail client is None — send_unifiedchat_email must not be called in mock mode"
        )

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
            text=body_text or None,
            attachments=am_attachments,
            headers=headers or None,
        )
        logger.info(
            "agentmail_sent",
            mailbox_id=mailbox_id,
            to=to,
            message_id=result.message_id,
        )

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

    def get_unifiedchat_attachment(
        self,
        inbox_id: str,
        message_id: str,
        attachment_id: str,
    ):
        """Fetch a presigned download URL for a UnifiedChat email attachment."""
        client = self._client
        assert client is not None, (
            "AgentMail client is None — get_unifiedchat_attachment must not be called in mock mode"
        )
        return client.inboxes.messages.get_attachment(
            inbox_id=inbox_id,
            message_id=message_id,
            attachment_id=attachment_id,
        )
