import structlog
from fleetmule_core.integrations.sms.base import BaseSmsService
from fleetmule_core.models.uc_channel_phone import ChannelPhone
from fleetmule_core.models.uc_conversation import ConversationStatus
from fleetmule_core.models.uc_inbox import UcInbox
from fleetmule_core.models.uc_message import (
    ChannelType,
    ContentType,
    MessageStatus,
    MessageType,
    UcMessage,
)
from sqlmodel import select
from sqlmodel.ext.asyncio.session import AsyncSession

from src.events.dispatcher import UcEventDispatcher
from src.events.types import UcEventType
from src.services.unifiedchat_service.builders.contact_inbox_builder import (
    ContactInboxBuilder,
)
from src.services.unifiedchat_service.builders.conversation_builder import (
    ConversationBuilder,
)
from src.services.unifiedchat_service.builders.message_builder import MessageBuilder

logger = structlog.get_logger(__name__)


def _format_e164(phone: str | None) -> str | None:
    if not phone:
        return None
    return BaseSmsService.format_phone_number(phone)


class CallIncomingService:
    """Process an inbound voice call from the Twilio voice webhook.

    Creates/locates the contact and conversation, then records an incoming
    voice_call message. Dispatches CALL_STATUS_UPDATED so the frontend can
    show an incoming-call modal in real time.
    """

    def __init__(
        self,
        db: AsyncSession,
        inbox: UcInbox,
        dispatcher: UcEventDispatcher,
    ):
        self.db = db
        self.inbox = inbox
        self.dispatcher = dispatcher

    async def process(self, payload: dict) -> tuple[int, int, str]:
        from_phone = _format_e164(payload.get("From"))
        to_phone = _format_e164(payload.get("To"))
        call_sid = payload.get("CallSid") or ""

        if not from_phone:
            logger.warning("call_incoming_missing_from", payload_keys=list(payload))
            return (0, 0, "")

        # Idempotency — if we've already recorded this call, skip re-processing.
        if call_sid:
            existing = await self.db.exec(
                select(UcMessage).where(UcMessage.source_id == call_sid)
            )
            if existing.first():
                logger.info("call_incoming_duplicate_ignored", call_sid=call_sid)
                return (0, 0, call_sid)

        name_parts = [payload.get("FromCity"), payload.get("FromState")]
        geo_label = ", ".join(p for p in name_parts if p) or None

        contact, _ = await self._set_contact(from_phone, geo_label)

        # Use call_sid as the conversation identifier when not locked to single —
        # keeps this specific call grouped with its status updates.
        builder = ConversationBuilder(
            db=self.db,
            inbox_id=self.inbox.id,
            contact_id=contact.id,
            carrier_id=self.inbox.carrier_id,
            lock_to_single=self.inbox.lock_to_single_conversation,
        )
        conversation, created = await builder.find_or_create()

        if not created and conversation.status == ConversationStatus.archived:
            logger.info(
                "call_incoming_ignored_archived",
                conversation_id=conversation.id,
                from_phone=from_phone,
            )
            return (conversation.id, 0, call_sid)

        await self._ensure_channel_phone(from_phone)

        msg_builder = MessageBuilder(
            db=self.db,
            carrier_id=self.inbox.carrier_id,
            conversation_id=conversation.id,
            inbox_id=self.inbox.id,
        )
        message = await msg_builder.create(
            content=f"Incoming call from {from_phone}",
            content_type=ContentType.voice_call,
            message_type=MessageType.incoming,
            source_id=call_sid or None,
            contact_id=contact.id,
            channel_type=ChannelType.phone_call,
            status=MessageStatus.pending,
            sender_name=contact.name,
            content_attributes={
                "data": {
                    "call_sid": call_sid,
                    "status": "ringing",
                    "call_direction": "inbound",
                    "from": from_phone,
                    "to": to_phone,
                }
            },
        )

        base_event = {
            "carrier_id": conversation.carrier_id,
            "inbox_id": self.inbox.id,
            "conversation_id": conversation.id,
            "message_id": message.id,
        }
        await self.dispatcher.dispatch(
            UcEventType.MESSAGE_CREATED,
            {**base_event, "event": UcEventType.MESSAGE_CREATED.value},
        )
        if created:
            await self.dispatcher.dispatch(
                UcEventType.CONVERSATION_CREATED,
                {**base_event, "event": UcEventType.CONVERSATION_CREATED.value},
            )
        await self.dispatcher.dispatch(
            UcEventType.CALL_STATUS_UPDATED,
            {
                **base_event,
                "event": UcEventType.CALL_STATUS_UPDATED.value,
                "call_sid": call_sid,
                "call_status": "ringing",
                "call_direction": "inbound",
                "from": from_phone,
                "to": to_phone,
                "contact_name": contact.name,
                "contact_phone": contact.phone_number,
                "call_duration": None,
            },
        )
        await self.dispatcher.dispatch(
            UcEventType.INBOX_UPDATED,
            {
                "carrier_id": conversation.carrier_id,
                "inbox_id": self.inbox.id,
                "event": UcEventType.INBOX_UPDATED.value,
            },
        )

        return (conversation.id, message.id, call_sid)

    async def _set_contact(self, phone_number: str, name: str | None):
        builder = ContactInboxBuilder(
            db=self.db,
            inbox_id=self.inbox.id,
            source_id=phone_number,
            carrier_id=self.inbox.carrier_id,
        )
        return await builder.find_or_create(
            name=name,
            phone_number=phone_number,
        )

    async def _ensure_channel_phone(self, phone_number: str):
        result = await self.db.exec(
            select(ChannelPhone).where(
                ChannelPhone.inbox_id == self.inbox.id,
                ChannelPhone.phone_number == phone_number,
            )
        )
        if result.first():
            return
        channel = ChannelPhone(phone_number=phone_number, inbox_id=self.inbox.id)
        await channel.save(self.db)
