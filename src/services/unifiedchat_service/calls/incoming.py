import structlog
from fleetmule_core.integrations.sms.base import BaseSmsService
from fleetmule_core.models.carrier import Carrier
from fleetmule_core.models.uc_channel_phone import ChannelPhone
from fleetmule_core.models.uc_conversation import ConversationStatus
from fleetmule_core.models.uc_inbox import UcInbox, UcInboxType
from fleetmule_core.models.uc_message import (
    ChannelType,
    ContentType,
    MessageStatus,
    MessageType,
    UcMessage,
)
from sqlalchemy.orm.attributes import flag_modified
from sqlmodel import select
from sqlmodel.ext.asyncio.session import AsyncSession

from src.events.dispatcher import UcEventDispatcher
from src.events.types import UcEventType
from src.services.unifiedchat_service.builders.contact_inbox_builder import (
    ContactInboxBuilder,
    mark_contact_inbox_used,
)
from src.services.unifiedchat_service.builders.conversation_builder import (
    ConversationBuilder,
)
from src.services.unifiedchat_service.builders.message_builder import MessageBuilder
from src.services.unifiedchat_service.inbox_resolver import (
    find_carrier_ids_with_contact_phone,
    resolve_record_inbox,
)
from src.services.unifiedchat_service.ingest_locks import (
    channel_lock_key,
    message_lock_key,
    uc_advisory_xact_lock,
)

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

        contact, contact_inbox = await self._set_contact(from_phone, None)
        contact_inbox_id = contact_inbox.id

        record_inbox = await resolve_record_inbox(self.db, self.inbox, contact, "phone")

        # Use call_sid as the conversation identifier when not locked to single —
        # keeps this specific call grouped with its status updates.
        builder = ConversationBuilder(
            db=self.db,
            inbox_id=record_inbox.id,
            contact_id=contact.id,
            carrier_id=record_inbox.carrier_id,
            lock_to_single=record_inbox.lock_to_single_conversation,
        )
        conversation, created = await builder.find_or_create()

        # A lock-to-single inbox finds its one conversation whatever its
        # status; a call into one the operator archived reopens it.
        reopened_from = (
            ConversationStatus.archived
            if not created and conversation.status == ConversationStatus.archived
            else None
        )

        # When the conversation lives on the platform primary inbox, route
        # the modal audience by which carriers have registered the caller
        # as a contact. Empty list = admin-only; non-empty = admin + listed
        # carriers. For carrier-owned inboxes the audience is implicit (the
        # inbox's own carrier), so we leave the field unset and let the
        # legacy carrier_id-based WS filter apply.
        audience_carrier_ids: list[int] | None = None
        if record_inbox.type == UcInboxType.primary:
            audience_carrier_ids = await find_carrier_ids_with_contact_phone(
                self.db, from_phone
            )
            attrs = dict(conversation.additional_attributes or {})
            if attrs.get("voice_audience_carrier_ids") != audience_carrier_ids:
                attrs["voice_audience_carrier_ids"] = audience_carrier_ids
                conversation.additional_attributes = attrs
                flag_modified(conversation, "additional_attributes")
                await conversation.save(self.db)

        await self._ensure_channel_phone(from_phone)

        if call_sid:
            # Twilio retries the voice webhook; two copies must not both record.
            await uc_advisory_xact_lock(
                self.db, message_lock_key(self.inbox.id, f"call:{call_sid}")
            )
            existing = await self.db.exec(
                select(UcMessage).where(UcMessage.source_id == call_sid)
            )
            if existing.first():
                logger.info("call_incoming_duplicate_ignored", call_sid=call_sid)
                return (0, 0, call_sid)

        msg_builder = MessageBuilder(
            db=self.db,
            carrier_id=record_inbox.carrier_id,
            conversation_id=conversation.id,
            inbox_id=record_inbox.id,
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
        await mark_contact_inbox_used(self.db, contact_inbox_id)

        carrier_name: str | None = None
        if conversation.carrier_id is not None:
            carrier_obj = await Carrier.find(self.db, conversation.carrier_id)
            carrier_name = carrier_obj.name if carrier_obj else None
        base_event: dict = {
            "carrier_id": conversation.carrier_id,
            "carrier_name": carrier_name,
            "inbox_id": record_inbox.id,
            "conversation_id": conversation.id,
            "message_id": message.id,
        }
        if audience_carrier_ids is not None:
            base_event["audience_carrier_ids"] = audience_carrier_ids
        await self.dispatcher.dispatch(
            UcEventType.MESSAGE_CREATED,
            {
                **base_event,
                "event": UcEventType.MESSAGE_CREATED.value,
                "message_type": MessageType.incoming,
                "channel_type": ChannelType.phone_call,
                "contact_id": contact.id,
                "contact_name": contact.name,
                "content_preview": f"Incoming call from {from_phone}",
            },
        )
        if created:
            await self.dispatcher.dispatch(
                UcEventType.CONVERSATION_CREATED,
                {
                    **base_event,
                    "channel_type": ChannelType.phone_call,
                    "event": UcEventType.CONVERSATION_CREATED.value,
                },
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
        if reopened_from and conversation.status != reopened_from:
            await self.dispatcher.dispatch(
                UcEventType.CONVERSATION_STATUS_CHANGED,
                {
                    **base_event,
                    "event": UcEventType.CONVERSATION_STATUS_CHANGED.value,
                    "old_status": reopened_from,
                    "new_status": conversation.status,
                },
            )
        inbox_updated_event: dict = {
            "carrier_id": conversation.carrier_id,
            "inbox_id": record_inbox.id,
            "event": UcEventType.INBOX_UPDATED.value,
        }
        if audience_carrier_ids is not None:
            inbox_updated_event["audience_carrier_ids"] = audience_carrier_ids
        await self.dispatcher.dispatch(
            UcEventType.INBOX_UPDATED,
            inbox_updated_event,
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
        # First messages from one sender arrive together; one record each.
        await uc_advisory_xact_lock(
            self.db, channel_lock_key("phone", self.inbox.id, phone_number)
        )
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
