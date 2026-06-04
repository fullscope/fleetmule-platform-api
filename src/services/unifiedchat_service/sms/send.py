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
from src.services.unifiedchat_service.providers import get_twilio_service_for_inbox
from src.services.unifiedchat_service.providers.twilio_provider import (
    TwilioAuthenticationError,
    TwilioDeliveryError,
    TwilioInvalidNumberError,
    TwilioNotConfiguredError,
)
from src.services.unifiedchat_service.usage_tracking import track_sms_outgoing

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
    ) -> UcMessage:
        to_phone = await self._resolve_to_phone()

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
            raise HTTPException(
                status.HTTP_502_BAD_GATEWAY,
                f"Twilio delivery error: {exc}",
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

    async def _resolve_to_phone(self) -> str:
        contact = await UcContact.find(self.db, self.conversation.contact_id)
        phone = contact.phone_number if contact else None
        if not phone:
            raise HTTPException(
                status.HTTP_400_BAD_REQUEST,
                "Cannot resolve phone number for this conversation",
            )
        return phone
