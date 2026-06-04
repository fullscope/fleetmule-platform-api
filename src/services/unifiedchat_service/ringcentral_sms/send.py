"""Outbound SMS via RingCentral; persists the message identically to the Twilio path."""

from __future__ import annotations

import structlog
from fastapi import HTTPException, status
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
from src.services.unifiedchat_service.providers import get_ringcentral_service_for_inbox
from src.services.unifiedchat_service.providers.ringcentral_provider import (
    RingCentralAuthenticationError,
    RingCentralDeliveryError,
    RingCentralInvalidNumberError,
    RingCentralNotConfiguredError,
)
from src.services.unifiedchat_service.usage_tracking import track_sms_outgoing

logger = structlog.get_logger(__name__)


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
    ) -> UcMessage:
        to_phone = await self._resolve_to_phone()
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
            raise HTTPException(
                status.HTTP_502_BAD_GATEWAY,
                f"RingCentral delivery error: {exc}",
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

    async def _resolve_to_phone(self) -> str:
        contact = await UcContact.find(self.db, self.conversation.contact_id)
        phone = contact.phone_number if contact else None
        if not phone:
            raise HTTPException(
                status.HTTP_400_BAD_REQUEST,
                "Cannot resolve phone number for this conversation",
            )
        return phone
