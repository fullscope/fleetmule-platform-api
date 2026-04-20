import asyncio

import structlog
from fastapi import HTTPException, status
from fleetmule_core.integrations.sms import get_twilio_sms_service
from fleetmule_core.integrations.sms.base import BaseSmsService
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
from twilio.base.exceptions import TwilioRestException

from src.services.unifiedchat_service.builders.message_builder import MessageBuilder

logger = structlog.get_logger(__name__)


class SendSmsService:
    """Send outbound SMS via Twilio and persist the outgoing message."""

    def __init__(
        self,
        db: AsyncSession,
        inbox: UcInbox,
        conversation: UcConversation,
    ):
        self.db = db
        self.inbox = inbox
        self.conversation = conversation

    async def send_text(
        self,
        content: str,
        sender_id: int,
        content_attributes: dict | None = None,
        private: bool = False,
        sender_name: str | None = None,
        sender_email: str | None = None,
    ) -> UcMessage:
        to_phone = await self._resolve_to_phone()
        provider = get_twilio_sms_service()

        if not provider.is_configured():
            raise HTTPException(
                status.HTTP_503_SERVICE_UNAVAILABLE,
                "Twilio SMS is not configured",
            )

        formatted_to = BaseSmsService.format_phone_number(to_phone)
        from_number = self.inbox.phone_number or provider._from_number

        try:
            client = await asyncio.to_thread(provider._get_client)
            twilio_msg = await asyncio.to_thread(
                client.messages.create,
                body=content,
                to=formatted_to,
                from_=from_number,
            )
        except TwilioRestException as exc:
            logger.error(
                "uc_sms_send_failed",
                twilio_code=exc.code,
                twilio_status=exc.status,
                error=str(exc),
            )
            if exc.status in (401, 403):
                raise HTTPException(
                    status.HTTP_502_BAD_GATEWAY,
                    "Twilio authentication failed",
                ) from exc
            if exc.code in (21211, 21214, 21215, 21216, 21217, 21219, 21612, 21614):
                raise HTTPException(
                    status.HTTP_400_BAD_REQUEST,
                    f"Invalid or unreachable phone number '{formatted_to}'",
                ) from exc
            raise HTTPException(
                status.HTTP_502_BAD_GATEWAY,
                f"Twilio delivery error: {exc}",
            ) from exc

        logger.info(
            "uc_sms_sent",
            message_sid=twilio_msg.sid,
            to=formatted_to,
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
