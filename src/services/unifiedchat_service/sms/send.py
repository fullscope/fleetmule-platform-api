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
from src.services.unifiedchat_service.inbox_channels import (
    PHONE_PROVIDER_RINGCENTRAL,
    get_phone_provider,
)
from src.services.unifiedchat_service.mms_media import (
    mms_content_type,
    read_outbound_mms_files,
)
from src.services.unifiedchat_service.providers import get_twilio_service_for_inbox
from src.services.unifiedchat_service.providers.twilio_provider import (
    TwilioAuthenticationError,
    TwilioDeliveryError,
    TwilioInvalidNumberError,
    TwilioNotConfiguredError,
)
from src.services.unifiedchat_service.ringcentral_sms.send import (
    RingCentralSendSmsService,
)
from src.services.unifiedchat_service.sms.media import (
    MAX_MMS_BYTES,
    upload_outbound_mms_file,
)
from src.services.unifiedchat_service.usage_tracking import track_sms_outgoing
from src.utils.filenames import resolve_content_type, storable_mime_type

logger = structlog.get_logger(__name__)


class SendSmsService:
    """Send outbound SMS via Twilio and persist the outgoing message."""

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
        # Twilio credentials and the from-number come from
        # ``transport_inbox`` when supplied — lets a carrier inbox flagged
        # ``use_system_default`` send through the platform primary inbox
        # while messages stay recorded against the carrier's own ``inbox``.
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

        try:
            twilio_msg = await get_twilio_service_for_inbox(
                self.transport_inbox
            ).send_sms(
                to_phone=to_phone,
                # Transmit the name-appended text but persist plain ``content``.
                body=transport_content or content,
                from_phone=self.transport_inbox.phone_number,
            )
        except TwilioNotConfiguredError as exc:
            raise HTTPException(
                status.HTTP_503_SERVICE_UNAVAILABLE,
                "Twilio SMS is not configured",
            ) from exc
        except TwilioAuthenticationError as exc:
            raise HTTPException(
                status.HTTP_502_BAD_GATEWAY,
                "Twilio authentication failed",
            ) from exc
        except TwilioInvalidNumberError as exc:
            raise HTTPException(
                status.HTTP_400_BAD_REQUEST,
                f"Invalid or unreachable phone number '{to_phone}'",
            ) from exc
        except TwilioDeliveryError as exc:
            logger.warning("twilio_delivery_failed", exc_info=True)
            raise HTTPException(
                status.HTTP_502_BAD_GATEWAY,
                "The text message could not be delivered",
            ) from exc

        logger.info(
            "uc_sms_sent",
            message_sid=twilio_msg.sid,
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
            source_id=twilio_msg.sid,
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
        """Send an outbound MMS: upload files to S3, hand Twilio presigned URLs.

        The stored ``s3_key`` metadata lets the sent bubble render via the
        ``/attachments/sms/{id}`` proxy just like inbound MMS.
        """
        to_phone = await self._resolve_to_phone()

        contents = await read_outbound_mms_files(
            files, max_total_bytes=MAX_MMS_BYTES, limit_label="5 MB"
        )

        attachments: list[dict] = []
        media_urls: list[str] = []
        for f, content in zip(files, contents, strict=True):
            result = await asyncio.to_thread(
                upload_outbound_mms_file,
                carrier_id=self.conversation.carrier_id,
                inbox_id=self.inbox.id,
                filename=f.filename or "attachment",
                content=content,
                # Typed from the bytes: stored with the object and served by
                # the attachment proxy under this type.
                content_type=storable_mime_type(
                    resolve_content_type(
                        content,
                        f.content_type or "application/octet-stream",
                        f.filename,
                    )
                ),
            )
            if result is None:
                raise HTTPException(
                    status.HTTP_502_BAD_GATEWAY,
                    "Failed to store MMS media",
                )
            meta, presigned = result
            attachments.append(meta)
            media_urls.append(presigned)

        if not media_urls:
            raise HTTPException(status.HTTP_400_BAD_REQUEST, "No media to send")

        first_mime = attachments[0].get("mime_type") or ""
        content_type = mms_content_type(first_mime)

        try:
            twilio_msg = await get_twilio_service_for_inbox(
                self.transport_inbox
            ).send_sms(
                to_phone=to_phone,
                body=caption or "",
                from_phone=self.transport_inbox.phone_number,
                media_urls=media_urls,
            )
        except TwilioNotConfiguredError as exc:
            raise HTTPException(
                status.HTTP_503_SERVICE_UNAVAILABLE, "Twilio SMS is not configured"
            ) from exc
        except TwilioAuthenticationError as exc:
            raise HTTPException(
                status.HTTP_502_BAD_GATEWAY, "Twilio authentication failed"
            ) from exc
        except TwilioInvalidNumberError as exc:
            raise HTTPException(
                status.HTTP_400_BAD_REQUEST,
                f"Invalid or unreachable phone number '{to_phone}'",
            ) from exc
        except TwilioDeliveryError as exc:
            logger.warning("twilio_delivery_failed", exc_info=True)
            raise HTTPException(
                status.HTTP_502_BAD_GATEWAY, "The text message could not be delivered"
            ) from exc

        logger.info(
            "uc_mms_sent",
            message_sid=twilio_msg.sid,
            conversation_id=self.conversation.id,
            num_media=len(media_urls),
        )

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
            source_id=twilio_msg.sid,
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


def sms_send_service(
    db: AsyncSession,
    inbox: UcInbox,
    conversation: UcConversation,
    transport_inbox: UcInbox,
) -> SendSmsService | RingCentralSendSmsService:
    """The SMS sender for ``transport_inbox``'s phone provider.

    The two services share ``send_text``/``send_media``; picking Twilio for an
    inbox on RingCentral fails as "Twilio SMS is not configured".
    """
    if get_phone_provider(transport_inbox) == PHONE_PROVIDER_RINGCENTRAL:
        return RingCentralSendSmsService(
            db=db,
            inbox=inbox,
            conversation=conversation,
            transport_inbox=transport_inbox,
        )
    return SendSmsService(
        db=db, inbox=inbox, conversation=conversation, transport_inbox=transport_inbox
    )
