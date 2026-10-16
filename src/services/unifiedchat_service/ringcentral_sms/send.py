"""Outbound SMS via RingCentral; persists the message identically to the Twilio path."""

from __future__ import annotations

import asyncio

import structlog
from fastapi import HTTPException, UploadFile, status
from fleetmule_core.models.uc_contact import UcContact
from fleetmule_core.models.uc_conversation import UcConversation
from fleetmule_core.models.uc_inbox import UcInbox
from fleetmule_core.models.uc_message import (
    ChannelType,
    ContentType,
    MessageStatus,
    MessageType,
    UcMessage,
)
from sqlmodel.ext.asyncio.session import AsyncSession

from src.services.unifiedchat_service.builders.message_builder import MessageBuilder
from src.services.unifiedchat_service.contact_resolver import reply_phone_for_contact
from src.services.unifiedchat_service.mms_media import (
    mms_content_type,
    read_outbound_mms_files,
    store_mms_bytes,
)
from src.services.unifiedchat_service.providers import get_ringcentral_service_for_inbox
from src.services.unifiedchat_service.providers.ringcentral_provider import (
    RingCentralAuthenticationError,
    RingCentralDeliveryError,
    RingCentralInvalidNumberError,
    RingCentralNotConfiguredError,
)
from src.services.unifiedchat_service.usage_tracking import track_sms_outgoing
from src.utils.filenames import resolve_content_type, storable_mime_type

logger = structlog.get_logger(__name__)

# RingCentral caps a single MMS at 1.5 MB total across all attachments.
_RC_MMS_MAX_TOTAL_BYTES = 1_500_000


class RingCentralSendSmsService:
    """Outbound SMS over RingCentral; mirrors :class:`SendSmsService`."""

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
        self.transport_inbox = transport_inbox or inbox

    async def send_text(
        self,
        content: str,
        sender_id: int,
        content_attributes: dict | None = None,
        private: bool = False,
        sender_name: str | None = None,
        sender_email: str | None = None,
        transport_content: str | None = None,
        to_phone: str | None = None,
    ) -> UcMessage:
        """Send ``content``; ``to_phone`` overrides the conversation's number.

        A caller that was handed the recipient's number — a conversation
        started from a typed number — passes it, so the text goes where the
        user said even when the contact has texted in from others.
        """
        to_phone = to_phone or await self._resolve_to_phone()
        service = get_ringcentral_service_for_inbox(self.transport_inbox)

        try:
            rc_msg = await service.send_sms(
                to_phone=to_phone,
                # Transmit the name-appended text but persist plain ``content``.
                body=transport_content or content,
                from_phone=self.transport_inbox.phone_number or service.from_number,
            )
        except RingCentralNotConfiguredError as exc:
            raise HTTPException(
                status.HTTP_503_SERVICE_UNAVAILABLE,
                "RingCentral SMS is not configured",
            ) from exc
        except RingCentralAuthenticationError as exc:
            raise HTTPException(
                status.HTTP_502_BAD_GATEWAY,
                "RingCentral authentication failed",
            ) from exc
        except RingCentralInvalidNumberError as exc:
            raise HTTPException(
                status.HTTP_400_BAD_REQUEST,
                f"Invalid or unreachable phone number '{to_phone}'",
            ) from exc
        except RingCentralDeliveryError as exc:
            logger.warning("ringcentral_delivery_failed", exc_info=True)
            raise HTTPException(
                status.HTTP_502_BAD_GATEWAY,
                "The text message could not be delivered",
            ) from exc

        source_id = str(rc_msg.get("id") or "")
        logger.info(
            "uc_rc_sms_sent",
            message_id=source_id,
            conversation_id=self.conversation.id,
        )

        builder = MessageBuilder(
            db=self.db,
            carrier_id=self.conversation.carrier_id,
            conversation_id=self.conversation.id,
            inbox_id=self.inbox.id,
        )
        message = await builder.create(
            content=content,
            content_type=ContentType.text,
            message_type=MessageType.outgoing,
            sender_id=sender_id,
            source_id=source_id or None,
            channel_type=ChannelType.sms,
            content_attributes=content_attributes or {},
            private=private,
            status=MessageStatus.sent,
            sender_name=sender_name,
            sender_email=sender_email,
        )

        await track_sms_outgoing(
            self.db,
            carrier_id=self.conversation.carrier_id,
            transport_inbox=self.transport_inbox,
            inbox_id=self.inbox.id,
            user_id=sender_id,
            message_id=message.id,
        )

        return message

    async def send_media(
        self,
        files: list[UploadFile],
        caption: str,
        sender_id: int,
        sender_name: str | None = None,
        sender_email: str | None = None,
    ) -> UcMessage:
        """Send an outbound MMS via RingCentral; mirrors ``SendSmsService.send_media``.

        Files are uploaded to S3 for display (served via the /attachments/sms
        proxy) and their bytes are posted to RingCentral's multipart MMS
        endpoint.
        """
        to_phone = await self._resolve_to_phone()
        service = get_ringcentral_service_for_inbox(self.transport_inbox)

        contents = await read_outbound_mms_files(
            files, max_total_bytes=_RC_MMS_MAX_TOTAL_BYTES, limit_label="1.5 MB"
        )

        attachments: list[dict] = []
        rc_files: list[tuple[str, bytes, str]] = []
        for f, content in zip(files, contents, strict=True):
            # Typed from the bytes: stored with the object and served by the
            # attachment proxy under this type.
            mime = storable_mime_type(
                resolve_content_type(
                    content, f.content_type or "application/octet-stream", f.filename
                )
            )
            meta = await asyncio.to_thread(
                store_mms_bytes,
                carrier_id=self.conversation.carrier_id,
                inbox_id=self.inbox.id,
                direction="sent",
                content=content,
                mime=mime,
                filename=f.filename,
            )
            if meta is None:
                raise HTTPException(
                    status.HTTP_502_BAD_GATEWAY, "Failed to store MMS media"
                )
            attachments.append(meta)
            rc_files.append((meta["filename"], content, meta["mime_type"]))

        if not rc_files:
            raise HTTPException(status.HTTP_400_BAD_REQUEST, "No media to send")

        try:
            rc_msg = await service.send_mms(
                to_phone=to_phone,
                body=caption or "",
                attachments=rc_files,
                from_phone=self.transport_inbox.phone_number or service.from_number,
            )
        except RingCentralNotConfiguredError as exc:
            raise HTTPException(
                status.HTTP_503_SERVICE_UNAVAILABLE,
                "RingCentral SMS is not configured",
            ) from exc
        except RingCentralAuthenticationError as exc:
            raise HTTPException(
                status.HTTP_502_BAD_GATEWAY,
                "RingCentral authentication failed",
            ) from exc
        except RingCentralInvalidNumberError as exc:
            raise HTTPException(
                status.HTTP_400_BAD_REQUEST,
                f"Invalid or unreachable phone number '{to_phone}'",
            ) from exc
        except RingCentralDeliveryError as exc:
            logger.warning("ringcentral_delivery_failed", exc_info=True)
            raise HTTPException(
                status.HTTP_502_BAD_GATEWAY,
                "The text message could not be delivered",
            ) from exc

        source_id = str(rc_msg.get("id") or "")
        logger.info(
            "uc_rc_mms_sent",
            message_id=source_id,
            conversation_id=self.conversation.id,
            num_media=len(rc_files),
        )

        content_type = mms_content_type(attachments[0].get("mime_type") or "")
        builder = MessageBuilder(
            db=self.db,
            carrier_id=self.conversation.carrier_id,
            conversation_id=self.conversation.id,
            inbox_id=self.inbox.id,
        )
        message = await builder.create(
            content=caption or None,
            content_type=content_type,
            message_type=MessageType.outgoing,
            sender_id=sender_id,
            source_id=source_id or None,
            channel_type=ChannelType.sms,
            content_attributes={
                "attachments": attachments,
                "num_media": len(attachments),
            },
            status=MessageStatus.sent,
            sender_name=sender_name,
            sender_email=sender_email,
        )

        await track_sms_outgoing(
            self.db,
            carrier_id=self.conversation.carrier_id,
            transport_inbox=self.transport_inbox,
            inbox_id=self.inbox.id,
            user_id=sender_id,
            message_id=message.id,
        )

        return message

    async def _resolve_to_phone(self) -> str:
        contact = await UcContact.find(self.db, self.conversation.contact_id)
        phone = (
            await reply_phone_for_contact(
                self.db,
                contact,
                {self.transport_inbox.id, self.inbox.id},
            )
            if contact
            else None
        )
        if not phone:
            raise HTTPException(
                status.HTTP_400_BAD_REQUEST,
                "Cannot resolve phone number for this conversation",
            )
        return phone
