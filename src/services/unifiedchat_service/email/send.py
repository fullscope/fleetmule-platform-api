import base64
from typing import Any

import structlog
from fastapi import HTTPException, UploadFile, status
from fleetmule_core.models.uc_contact import UcContact
from fleetmule_core.models.uc_conversation import UcConversation
from fleetmule_core.models.uc_inbox import UcInbox, UcInboxType
from fleetmule_core.models.uc_message import (
    ChannelType,
    ContentType,
    MessageStatus,
    MessageType,
    UcMessage,
)
from sqlmodel.ext.asyncio.session import AsyncSession

from src.services.unifiedchat_service.builders.message_builder import MessageBuilder
from src.services.unifiedchat_service.providers import (
    get_agentmail_email_service,
    get_resend_email_service,
    get_smtp_email_service,
    has_smtp_config,
)
from src.services.unifiedchat_service.usage_tracking import track_email_outgoing
from src.settings import get_settings

logger = structlog.get_logger(__name__)


def _resolve_content_type(mime_type: str) -> str:
    """Return the ContentType for a MIME type."""
    if mime_type.startswith("image/"):
        return ContentType.image
    if mime_type.startswith("audio/"):
        return ContentType.audio
    if mime_type.startswith("video/"):
        return ContentType.video
    return ContentType.file


class SendEmailService:
    """Send outbound email messages and record them.

    Custom carrier inboxes with full SMTP config send through their own
    SMTP server; the platform's primary inbox (and custom inboxes without
    SMTP config) fall back to AgentMail.
    """

    def __init__(
        self,
        db: AsyncSession,
        inbox: UcInbox,
        conversation: UcConversation,
        transport_inbox: UcInbox | None = None,
    ):
        self.db = db
        self.inbox = inbox
        self.conversation = conversation
        # Transport (SMTP / AgentMail) is driven by ``transport_inbox`` when
        # supplied — used so a carrier inbox flagged ``use_system_default``
        # can send via the platform primary inbox while messages stay
        # recorded against the carrier's own ``inbox``.
        self.transport_inbox = transport_inbox or inbox

    async def send_text(
        self,
        content: str,
        sender_id: int,
        content_type: str = ContentType.text,
        message_type: str = MessageType.outgoing,
        content_attributes: dict | None = None,
        private: bool = False,
        sender_name: str | None = None,
        sender_email: str | None = None,
        attachments: list[dict] | None = None,
        signature_html: str | None = None,
    ) -> UcMessage:
        """Send an email and persist the outgoing message.

        ``attachments`` is an optional list of ``{"content": b64, "filename":
        str, "content_type": str}`` dicts matching the provider payload
        produced by :meth:`send_files`. When provided, the attachments ride
        along with the text body in a single outbound message.
        """
        to_email = await self._resolve_to_email()

        request_attrs = content_attributes or {}
        conv_attrs = self.conversation.additional_attributes or {}
        subject = (
            request_attrs.get("subject")
            or conv_attrs.get("last_subject")
            or "(no subject)"
        )
        # ``body_html`` is the body that gets persisted and displayed (rich HTML
        # when the composer sends it, otherwise the plain ``content``).
        # ``outbound_html`` appends the sender's signature (when "include me" is
        # on) and is sent to the email provider only — appending rather than
        # replacing keeps a rich HTML body intact.
        body_html = request_attrs.get("body_html") or content or ""
        outbound_html = f"{body_html}{signature_html}" if signature_html else body_html

        last_msg_attrs = conv_attrs.get("last_message_attributes") or {}
        in_reply_to = (
            request_attrs.get("in_reply_to")
            or last_msg_attrs.get("message_id_header")
            or last_msg_attrs.get("in_reply_to")
        )

        try:
            result, sent_attachments, transport_attrs = await self._dispatch_send(
                to=to_email,
                subject=subject,
                body_html=outbound_html,
                attachments=attachments,
                in_reply_to=in_reply_to,
            )
            source_id = getattr(result, "message_id", None) or getattr(
                result, "id", None
            )
        except HTTPException:
            raise
        except Exception:
            logger.exception(
                "email_send_failed",
                conversation_id=self.conversation.id,
                to=to_email,
            )
            raise HTTPException(
                status.HTTP_502_BAD_GATEWAY,
                "Failed to send email",
            ) from None

        attachments_meta: list[dict] | None = None
        if sent_attachments:
            attachments_meta = sent_attachments
        elif attachments:
            attachments_meta = [
                {
                    "filename": a.get("filename"),
                    "content_type": a.get("content_type"),
                }
                for a in attachments
            ]

        merged_attributes = {
            **request_attrs,
            "subject": subject,
            "body_html": body_html,
            **transport_attrs,
        }
        if attachments_meta:
            merged_attributes["attachments"] = attachments_meta

        builder = MessageBuilder(
            db=self.db,
            carrier_id=self.conversation.carrier_id,
            conversation_id=self.conversation.id,
            inbox_id=self.inbox.id,
        )
        message = await builder.create(
            content=content,
            content_type=content_type,
            message_type=message_type,
            private=private,
            content_attributes=merged_attributes,
            sender_id=sender_id,
            channel_type=ChannelType.email,
            source_id=str(source_id) if source_id else None,
            status=MessageStatus.sent,
            sender_name=sender_name,
            sender_email=sender_email,
        )

        await track_email_outgoing(
            self.db,
            carrier_id=self.conversation.carrier_id,
            transport_inbox=self.transport_inbox,
            inbox_id=self.inbox.id,
            user_id=sender_id,
            message_id=message.id,
        )

        logger.info(
            "email_message_created",
            message_id=message.id,
            conversation_id=self.conversation.id,
        )
        return message

    async def send_files(
        self,
        files: list[UploadFile],
        caption: str,
        sender_id: int,
        sender_name: str | None = None,
        sender_email: str | None = None,
    ) -> UcMessage:
        """Send one or more files as attachments in a single email."""
        to_email = await self._resolve_to_email()

        file_infos: list[dict] = []
        attachment_payload: list[dict] = []
        for f in files:
            file_bytes = await f.read()
            mime_type = f.content_type or "application/octet-stream"
            file_name = f.filename or "attachment"
            file_infos.append(
                {
                    "file_name": file_name,
                    "mime_type": mime_type,
                    "size": len(file_bytes),
                }
            )
            attachment_payload.append(
                {
                    "content": base64.b64encode(file_bytes).decode(),
                    "filename": file_name,
                    "content_type": mime_type,
                }
            )

        content_type = _resolve_content_type(file_infos[0]["mime_type"])
        if len(files) > 1:
            content_type = ContentType.file

        conv_attrs = self.conversation.additional_attributes or {}
        subject = (
            caption or conv_attrs.get("last_subject") or file_infos[0]["file_name"]
        )

        last_msg_attrs = conv_attrs.get("last_message_attributes") or {}
        in_reply_to = last_msg_attrs.get("message_id_header") or last_msg_attrs.get(
            "in_reply_to"
        )

        try:
            result, sent_attachments, transport_attrs = await self._dispatch_send(
                to=to_email,
                subject=subject,
                body_html=caption or "",
                attachments=attachment_payload,
                in_reply_to=in_reply_to,
            )
            source_id = getattr(result, "message_id", None) or getattr(
                result, "id", None
            )
        except HTTPException:
            raise
        except Exception:
            logger.exception(
                "email_file_send_failed",
                conversation_id=self.conversation.id,
                to=to_email,
            )
            raise HTTPException(
                status.HTTP_502_BAD_GATEWAY,
                "Failed to send email with attachment",
            ) from None

        if sent_attachments:
            attachments_meta = sent_attachments
        else:
            attachments_meta = [
                {
                    "filename": info["file_name"],
                    "content_type": info["mime_type"],
                    "size": info["size"],
                }
                for info in file_infos
            ]

        first_file = file_infos[0]
        content_attributes: dict = {
            "file_name": first_file["file_name"],
            "mime_type": first_file["mime_type"],
            "file_size": first_file["size"],
            "subject": subject,
            "body_html": caption or "",
            "attachments": attachments_meta,
            **transport_attrs,
        }

        builder = MessageBuilder(
            db=self.db,
            carrier_id=self.conversation.carrier_id,
            conversation_id=self.conversation.id,
            inbox_id=self.inbox.id,
        )
        file_names = ", ".join(info["file_name"] for info in file_infos)
        message = await builder.create(
            content=caption or file_names,
            content_type=content_type,
            message_type=MessageType.outgoing,
            sender_id=sender_id,
            source_id=str(source_id) if source_id else None,
            channel_type=ChannelType.email,
            content_attributes=content_attributes,
            status=MessageStatus.sent,
            sender_name=sender_name,
            sender_email=sender_email,
        )

        await track_email_outgoing(
            self.db,
            carrier_id=self.conversation.carrier_id,
            transport_inbox=self.transport_inbox,
            inbox_id=self.inbox.id,
            user_id=sender_id,
            message_id=message.id,
        )

        logger.info(
            "email_file_message_created",
            message_id=message.id,
            conversation_id=self.conversation.id,
            file_count=len(files),
        )
        return message

    def _use_smtp(self) -> bool:
        """Return True when this inbox should send via its own SMTP server."""
        return self.transport_inbox.type == UcInboxType.custom and has_smtp_config(
            self.transport_inbox
        )

    async def _dispatch_send(
        self,
        to: str,
        subject: str,
        body_html: str,
        attachments: list[dict] | None,
        in_reply_to: str | None,
    ) -> tuple[Any, list[dict] | None, dict[str, str]]:
        """Send via the inbox's SMTP server when configured, else AgentMail.

        Returns ``(provider_result, sent_attachments, transport_attrs)``.
        ``transport_attrs`` are merged into the persisted message's
        ``content_attributes`` so the attachment proxy and downstream
        consumers can identify which transport carried the message.
        """
        if self._use_smtp():
            result, sent = await get_smtp_email_service().send_unifiedchat_email(
                inbox=self.transport_inbox,
                to=to,
                subject=subject,
                body_html=body_html,
                attachments=attachments,
                in_reply_to=in_reply_to,
            )
            return (
                result,
                sent,
                {
                    "transport": "smtp",
                    "smtp_message_id": result.message_id or "",
                    "agentmail_inbox_id": "",
                    "agentmail_message_id": "",
                },
            )

        if get_settings().unifiedchat.email_provider == "resend":
            from_email = self._require_from_email()
            result, sent = await get_resend_email_service().send_unifiedchat_email(
                from_email=from_email,
                to=to,
                subject=subject,
                body_html=body_html,
                attachments=attachments,
                in_reply_to=in_reply_to,
            )
            source_id = getattr(result, "message_id", None) or getattr(
                result, "id", None
            )
            return (
                result,
                sent,
                {
                    "transport": "resend",
                    "resend_message_id": str(source_id) if source_id else "",
                    "agentmail_inbox_id": "",
                    "agentmail_message_id": "",
                },
            )

        mailbox_id = self._require_mailbox_id()
        result, sent = await get_agentmail_email_service().send_unifiedchat_email(
            mailbox_id=mailbox_id,
            to=to,
            subject=subject,
            body_html=body_html,
            attachments=attachments,
            in_reply_to=in_reply_to,
        )
        source_id = getattr(result, "message_id", None) or getattr(result, "id", None)
        return (
            result,
            sent,
            {
                "transport": "agentmail",
                "agentmail_inbox_id": mailbox_id,
                "agentmail_message_id": str(source_id) if source_id else "",
            },
        )

    def _require_mailbox_id(self) -> str:
        """Return the configured AgentMail mailbox ID or raise 503."""
        mailbox_id = self.transport_inbox.agentmail_mailbox_id
        if not mailbox_id:
            raise HTTPException(
                status.HTTP_503_SERVICE_UNAVAILABLE,
                "Email inbox is not configured",
            )
        return mailbox_id

    def _require_from_email(self) -> str:
        """Return the Resend sender address for this inbox or raise 503.

        Resend addresses outbound mail by ``from`` (vs AgentMail's mailbox
        id). The inbox's own ``email`` is the sender; the configured default
        ``settings.unifiedchat.resend.inboxes`` is the platform fallback.
        Either way it must be on a Resend-verified domain.
        """
        from_email = (
            self.transport_inbox.email
            or get_settings().unifiedchat.resend.inboxes
            or ""
        )
        if not from_email:
            raise HTTPException(
                status.HTTP_503_SERVICE_UNAVAILABLE,
                "Email inbox is not configured",
            )
        return from_email

    async def _resolve_to_email(self) -> str:
        """Resolve the recipient email for this conversation."""
        contact = await UcContact.find(self.db, self.conversation.contact_id)
        if not contact or not contact.email:
            raise HTTPException(
                status.HTTP_400_BAD_REQUEST,
                "Cannot resolve email address for this conversation",
            )
        return contact.email
