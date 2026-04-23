import structlog
from fastapi import HTTPException, status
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

from src.services.unifiedchat_service.providers import get_twilio_service
from src.services.unifiedchat_service.providers.twilio_provider import (
    TwilioAuthenticationError,
    TwilioDeliveryError,
    TwilioInvalidNumberError,
    TwilioNotConfiguredError,
)
from src.services.unifiedchat_service.builders.conversation_builder import (
    ConversationBuilder,
)
from src.services.unifiedchat_service.builders.message_builder import MessageBuilder

logger = structlog.get_logger(__name__)


class InitiateCallService:
    """Place an outbound voice call via Twilio and persist the outgoing message."""

    def __init__(
        self,
        db: AsyncSession,
        inbox: UcInbox,
        contact: UcContact,
    ):
        self.db = db
        self.inbox = inbox
        self.contact = contact

    async def initiate(
        self,
        sender_id: int,
        sender_name: str | None = None,
        sender_email: str | None = None,
    ) -> tuple[UcConversation, UcMessage, str]:
        if not self.contact.phone_number:
            raise HTTPException(
                status.HTTP_400_BAD_REQUEST,
                "Contact has no phone number",
            )

        provider = get_twilio_service()
        if not provider.is_configured():
            raise HTTPException(
                status.HTTP_503_SERVICE_UNAVAILABLE,
                "Twilio voice is not configured",
            )

        builder = ConversationBuilder(
            db=self.db,
            inbox_id=self.inbox.id,
            contact_id=self.contact.id,
            carrier_id=self.contact.carrier_id,
            lock_to_single=self.inbox.lock_to_single_conversation,
        )
        conversation, _ = await builder.find_or_create()

        to_phone = BaseSmsService.format_phone_number(self.contact.phone_number)
        from_phone = self.inbox.phone_number or ""

        application_sid = (self.inbox.twiml_app_sid or "").strip()
        if not application_sid:
            raise HTTPException(
                status.HTTP_503_SERVICE_UNAVAILABLE,
                f"Inbox {self.inbox.id} has no TwiML App SID — "
                "voice is not provisioned for this inbox yet",
            )

        try:
            call_sid = await provider.initiate_call(
                to_phone=to_phone,
                from_phone=from_phone,
                application_sid=application_sid,
            )
        except TwilioNotConfiguredError as exc:
            raise HTTPException(status.HTTP_503_SERVICE_UNAVAILABLE, str(exc)) from exc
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
            raise HTTPException(
                status.HTTP_502_BAD_GATEWAY, f"Twilio call error: {exc}"
            ) from exc

        msg_builder = MessageBuilder(
            db=self.db,
            carrier_id=conversation.carrier_id,
            conversation_id=conversation.id,
            inbox_id=self.inbox.id,
        )
        message = await msg_builder.create(
            content=f"Outgoing call to {to_phone}",
            content_type=ContentType.voice_call,
            message_type=MessageType.outgoing,
            sender_id=sender_id,
            contact_id=self.contact.id,
            source_id=call_sid,
            channel_type=ChannelType.phone_call,
            status=MessageStatus.pending,
            sender_name=sender_name,
            sender_email=sender_email,
            content_attributes={
                "data": {
                    "call_sid": call_sid,
                    "status": "initiated",
                    "call_direction": "outbound",
                    "from": from_phone,
                    "to": to_phone,
                }
            },
        )

        # Persist call_sid on the conversation identifier to group per-call
        # status updates — mirrors telegram group identifier usage.
        if not conversation.identifier:
            conversation.identifier = call_sid
            await conversation.save(self.db)

        return conversation, message, call_sid
