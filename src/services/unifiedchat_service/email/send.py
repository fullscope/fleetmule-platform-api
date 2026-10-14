import asyncio
import base64
import uuid
from typing import Any

import structlog
from fastapi import HTTPException, UploadFile, status
from fleetmule_core.integrations.s3.s3_service import get_s3_service
from fleetmule_core.models.carrier import Carrier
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
from fleetmule_core.services.email_templates import (
    BRANDED_FOOTER_MARKER,
    html_to_text,
    render_branded_email,
)
from fleetmule_core.settings import get_settings as get_core_settings
from sqlmodel import select
from sqlmodel.ext.asyncio.session import AsyncSession

from src.services.unifiedchat_service.builders.message_builder import MessageBuilder
from src.services.unifiedchat_service.email_oauth import EmailOAuthReconnectRequired
from src.services.unifiedchat_service.inbox_channels import (
    MAILBOX_TRANSPORT_GMAIL_API,
    MAILBOX_TRANSPORT_GRAPH_API,
    MAILBOX_TRANSPORT_IMAP_SMTP,
    get_mailbox_transport,
)
from src.services.unifiedchat_service.plain_text import to_plain_text
from src.services.unifiedchat_service.providers import (
    get_agentmail_email_service,
    get_mailbox_email_service,
    get_resend_email_service,
    sends_from_own_mailbox,
)
from src.services.unifiedchat_service.usage_tracking import track_email_outgoing
from src.settings import get_settings
from src.utils.filename import sanitize_filename
from src.utils.filenames import resolve_content_type, storage_headers

logger = structlog.get_logger(__name__)

# Recorded on the sent message's ``content_attributes`` so a message can be
# traced back to the transport that carried it. IMAP/SMTP keeps the historical
# "smtp" label rather than being renamed under already-persisted messages.
_TRANSPORT_LABELS = {
    MAILBOX_TRANSPORT_IMAP_SMTP: "smtp",
    MAILBOX_TRANSPORT_GMAIL_API: "gmail",
    MAILBOX_TRANSPORT_GRAPH_API: "graph",
}

# What an empty subject used to be sent (and stored) as. A thread's earlier
# messages can still carry it, so it is never reused as the thread's subject.
_LEGACY_EMPTY_SUBJECT = "(no subject)"

# How many of a thread's latest email messages are searched for its subject.
_THREAD_SUBJECT_LOOKBACK = 20


def _platform_brand() -> str:
    """Return the brand name core's branded layout puts in its header."""
    return get_core_settings().email_from_name or "Fleetmule"


def _resolve_content_type(mime_type: str) -> str:
    """Return the ContentType for a MIME type."""
    if mime_type.startswith("image/"):
        return ContentType.image
    if mime_type.startswith("audio/"):
        return ContentType.audio
    if mime_type.startswith("video/"):
        return ContentType.video
    return ContentType.file


def _persist_outbound_attachments(
    attachments: list[dict] | None,
    *,
    carrier_id: int | None,
    inbox_id: int | None,
) -> list[dict]:
    """Upload outbound attachments to S3 and return their stored metadata.

    Provider send payloads carry the raw bytes (base64 ``content``) only to
    transmit them — nothing is persisted, so a sent attachment can't be
    re-fetched afterwards. This mirrors the inbound IMAP path
    (``imap_provider._extract_attachments``): each attachment gets an
    ``attachment_id`` and is uploaded to S3, and the returned metadata carries
    ``attachment_id`` + ``s3_key`` so the ``/attachments/email/{id}`` proxy can
    serve it back (the proxy checks ``s3_key`` first).

    S3 failures are non-fatal — the email has already been sent, so the
    affected attachment is recorded without an ``s3_key`` (staying
    non-viewable) instead of failing the whole message.
    """
    out: list[dict] = []
    for a in attachments or []:
        raw = a.get("content")
        content = base64.b64decode(raw) if isinstance(raw, str) else (raw or b"")
        filename = a.get("filename") or "attachment"
        # The sender's declared type is a hint, not a fact: an .html file
        # posted as image/png would otherwise be stored renderable. Sniff the
        # bytes so the recorded MIME is the real one, and store markup inert
        # (see ``storage_headers``) so no URL minted for it can execute.
        content_type = resolve_content_type(
            content, a.get("content_type") or "application/octet-stream", filename
        )
        meta: dict = {
            "filename": filename,
            "content_type": content_type,
            "size": len(content),
        }
        attachment_id = uuid.uuid4().hex
        s3_key = (
            f"clients/{carrier_id}/unifiedchat/inbox/{inbox_id}"
            f"/sent/{attachment_id}/{sanitize_filename(filename)}"
        )
        storage_type, storage_disposition = storage_headers(content_type)
        if content and get_s3_service().upload_file(
            content, s3_key, storage_type, content_disposition=storage_disposition
        ):
            meta["attachment_id"] = attachment_id
            meta["s3_key"] = s3_key
        else:
            logger.warning(
                "outbound_attachment_not_persisted",
                filename=filename,
                inbox_id=inbox_id,
            )
        out.append(meta)
    return out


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
        # ``None`` for system-originated mail (e.g. an auto-sent PEV request),
        # which has no acting user.
        sender_id: int | None,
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
        subject = await self._resolve_subject(request_attrs.get("subject"))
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
            result, _sent, transport_attrs = await self._dispatch_send(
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
        except EmailOAuthReconnectRequired as exc:
            raise self._reconnect_required(exc) from None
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

        # Persist sent attachments to S3 so they stay viewable via the proxy.
        attachments_meta: list[dict] | None = None
        if attachments:
            attachments_meta = await asyncio.to_thread(
                _persist_outbound_attachments,
                attachments,
                carrier_id=self.conversation.carrier_id,
                inbox_id=self.inbox.id,
            )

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
        subject: str | None = None,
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
        # The caption is composer markup; only its first line of text makes a
        # subject, and only when the sender and the thread gave none.
        caption_lines = to_plain_text(caption).strip().splitlines()
        subject = await self._resolve_subject(
            subject,
            fallback=(caption_lines[0].strip() if caption_lines else "")
            or file_infos[0]["file_name"],
        )

        last_msg_attrs = conv_attrs.get("last_message_attributes") or {}
        in_reply_to = last_msg_attrs.get("message_id_header") or last_msg_attrs.get(
            "in_reply_to"
        )

        try:
            result, _sent, transport_attrs = await self._dispatch_send(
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
        except EmailOAuthReconnectRequired as exc:
            raise self._reconnect_required(exc) from None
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

        # Persist sent files to S3 so they stay viewable/downloadable via the
        # attachment proxy (provider send payloads aren't retained anywhere).
        attachments_meta = await asyncio.to_thread(
            _persist_outbound_attachments,
            attachment_payload,
            carrier_id=self.conversation.carrier_id,
            inbox_id=self.inbox.id,
        )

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

    def _reconnect_required(self, exc: EmailOAuthReconnectRequired) -> HTTPException:
        """Build the 502 for a mailbox whose OAuth grant is gone.

        Spelled out rather than folded into "Failed to send email" because a
        retry can never fix it — every send fails until someone reconnects the
        mailbox. Compliance sends store this detail on the failed notice, so it
        is what the recruiter sees next to the recipient that didn't get it.
        """
        logger.warning(
            "email_send_mailbox_reconnect_required",
            conversation_id=self.conversation.id,
            inbox_id=self.transport_inbox.id,
            error=str(exc),
        )
        mailbox = (
            f"The {self.transport_inbox.email} mailbox"
            if self.transport_inbox.email
            else "This mailbox"
        )
        return HTTPException(
            status.HTTP_502_BAD_GATEWAY,
            f"{mailbox} needs to be reconnected — its sign-in was revoked or "
            "has expired. Reconnect it under Settings → Inbox.",
        )

    def _use_own_mailbox(self) -> bool:
        """Return True when this inbox sends from the carrier's own mailbox.

        Covers every mailbox transport — a configured SMTP server, and Gmail or
        Outlook accounts connected by consent. Anything else falls through to
        the platform sender.
        """
        if self.transport_inbox.type != UcInboxType.custom:
            return False
        return sends_from_own_mailbox(self.transport_inbox)

    async def _dispatch_send(
        self,
        to: str,
        subject: str,
        body_html: str,
        attachments: list[dict] | None,
        in_reply_to: str | None,
    ) -> tuple[Any, list[dict] | None, dict[str, str]]:
        """Send from the carrier's own mailbox when configured, else AgentMail.

        Returns ``(provider_result, sent_attachments, transport_attrs)``.
        ``transport_attrs`` are merged into the persisted message's
        ``content_attributes`` so the attachment proxy and downstream
        consumers can identify which transport carried the message.

        ``mail_thread_id`` is the transport's own conversation identifier where
        it has one — a Gmail ``threadId``, a Graph ``conversationId``, an
        AgentMail thread — and empty otherwise. It is the same value inbound
        payloads carry as ``thread_id``, which is what lets a compliance reply
        be tied back to the notice it answers; see
        :mod:`src.services.unifiedchat_service.compliance_channel`.
        """
        if self._use_own_mailbox():
            service = get_mailbox_email_service(self.transport_inbox)
            result, sent = await service.send_unifiedchat_email(
                inbox=self.transport_inbox,
                to=to,
                subject=subject,
                body_html=body_html,
                attachments=attachments,
                in_reply_to=in_reply_to,
            )
            if getattr(result, "oauth_token_refreshed", False):
                # The send renewed the mailbox's OAuth access token on the
                # in-memory row; persist it so the next send/poll reuses it
                # instead of minting another.
                await self.transport_inbox.save(self.db)
            return (
                result,
                sent,
                {
                    # "smtp" keeps its historical meaning; the API transports
                    # name themselves so a message can be traced to how it left.
                    "transport": _TRANSPORT_LABELS.get(
                        get_mailbox_transport(self.transport_inbox), "smtp"
                    ),
                    # Keeps the historical key name across all three mailbox
                    # transports — it records the RFC 822 Message-ID as
                    # delivered, which is the id a recipient's reply will name.
                    "smtp_message_id": result.message_id or "",
                    "mail_thread_id": getattr(result, "thread_id", "") or "",
                    "agentmail_inbox_id": "",
                    "agentmail_message_id": "",
                },
            )

        # Everything below sends from the platform's own address on the
        # carrier's behalf, so it is branded and named for that carrier.
        body_html, body_text = await self._brand_platform_body(body_html)

        if get_settings().unifiedchat.email_provider == "resend":
            from_email = self._require_from_email()
            result, sent = await get_resend_email_service().send_unifiedchat_email(
                from_email=from_email,
                from_name=await self._platform_from_name(),
                to=to,
                subject=subject,
                body_html=body_html,
                body_text=body_text,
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
                    "mail_thread_id": "",
                    "agentmail_inbox_id": "",
                    "agentmail_message_id": "",
                },
            )

        mailbox_id = self._require_mailbox_id()
        # No display name here: AgentMail takes it from the mailbox, set when
        # the mailbox was created, not per message.
        result, sent = await get_agentmail_email_service().send_unifiedchat_email(
            mailbox_id=mailbox_id,
            to=to,
            subject=subject,
            body_html=body_html,
            body_text=body_text,
            attachments=attachments,
            in_reply_to=in_reply_to,
        )
        source_id = getattr(result, "message_id", None) or getattr(result, "id", None)
        return (
            result,
            sent,
            {
                "transport": "agentmail",
                "mail_thread_id": str(getattr(result, "thread_id", "") or ""),
                "agentmail_inbox_id": mailbox_id,
                "agentmail_message_id": str(source_id) if source_id else "",
            },
        )

    async def _resolve_subject(
        self, subject: str | None, fallback: str | None = None
    ) -> str:
        """Return the subject an outbound email goes out with, never empty.

        A new email started from the inbox composer often has no subject, and
        it used to go out as "(no subject)", one of the strongest spam signals
        (ENG-1050). The sender's own subject comes first, then the thread's:
        ``last_subject`` (set by compliance sends), then the latest subject on
        the thread's email messages as a reply, which also keeps the thread
        together in the recipient's mail client. After that comes the caller's
        ``fallback``, and last a subject naming who the message is from.
        """
        resolved = (subject or "").strip() or await self.existing_subject() or fallback
        return resolved or f"Message from {await self._sender_label()}"

    async def existing_subject(self) -> str | None:
        """Return the subject this thread already has, if any.

        The conversation's ``last_subject``, else "Re:" its latest email
        subject. A message sent without a subject of its own goes out under it.
        """
        conv_attrs = self.conversation.additional_attributes or {}
        return conv_attrs.get("last_subject") or await self._thread_reply_subject()

    async def _thread_reply_subject(self) -> str | None:
        """Return "Re: <subject>" for the thread's latest email with a subject."""
        result = await self.db.exec(
            select(UcMessage.content_attributes)
            .where(
                UcMessage.conversation_id == self.conversation.id,
                UcMessage.channel_type == ChannelType.email,
            )
            .order_by(UcMessage.id.desc())
            .limit(_THREAD_SUBJECT_LOOKBACK)
        )
        for attrs in result.all():
            subject = str((attrs or {}).get("subject") or "").strip()
            if subject and subject != _LEGACY_EMPTY_SUBJECT:
                return (
                    subject if subject.lower().startswith("re:") else f"Re: {subject}"
                )
        return None

    async def _carrier_name(self) -> str | None:
        """Return the conversation's carrier name, or None on a platform thread."""
        if self.conversation.carrier_id is None:
            return None
        carrier = await Carrier.find(self.db, self.conversation.carrier_id)
        # Whitespace collapsed: the name goes into a From header and a subject.
        name = " ".join((carrier.name or "").split()) if carrier else ""
        return name or None

    async def _sender_label(self) -> str:
        """Return who a message is from: the carrier, else the platform brand."""
        return await self._carrier_name() or _platform_brand()

    async def _platform_from_name(self) -> str:
        """Return the display name for mail the platform sends for a carrier.

        "{Carrier} via Fleetmule" names the carrier the body speaks for next
        to the platform address it comes from; a bare address under a body
        saying "this is X from <carrier>" reads as impersonation (ENG-1050).
        Platform threads, which have no carrier, are just "Fleetmule".
        """
        carrier_name = await self._carrier_name()
        brand = _platform_brand()
        return f"{carrier_name} via {brand}" if carrier_name else brand

    async def _brand_platform_body(self, body_html: str) -> tuple[str, str]:
        """Wrap a body the platform sends for a carrier; return ``(html, text)``.

        Used only off the carrier's own mailbox: mail from a connected Gmail,
        Outlook or SMTP account is the carrier writing as itself and goes out
        as written. Mail from the platform address used to be the admin's bare
        markup, HTML only, with no footer, address or context (ENG-1050). It
        now gets the branded layout the platform's system mail uses, titled
        with who it is from, with core's reply-inviting footer (replies still
        thread back into the inbox) and a plain-text part. The admin's own
        text sits in the body unchanged. A body that is already branded
        (compliance notices, dispute notifications) is sent as it is, with a
        text part derived from it.
        """
        if BRANDED_FOOTER_MARKER in body_html:
            return body_html, html_to_text(body_html)
        rendered = render_branded_email(
            title=f"Message from {await self._sender_label()}",
            body_html=body_html,
            reply_ok=True,
        )
        return rendered.html, rendered.text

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
