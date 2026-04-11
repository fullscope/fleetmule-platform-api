import uuid

import structlog
from sqlmodel.ext.asyncio.session import AsyncSession

from src.unifiedchat.builders.contact_inbox_builder import ContactInboxBuilder
from src.unifiedchat.builders.conversation_builder import ConversationBuilder
from src.unifiedchat.builders.message_builder import MessageBuilder
from src.unifiedchat.events.dispatcher import EventDispatcher
from src.unifiedchat.events.types import EventType
from src.unifiedchat.models.channels.phone import ChannelPhone
from src.unifiedchat.models.inbox import UcInbox
from src.unifiedchat.models.message import ChannelType, ContentType

logger = structlog.get_logger(__name__)


class InboundCallBuilder:
    """Build conversation and message records for an inbound voice call."""

    def __init__(
        self,
        db: AsyncSession,
        channel: ChannelPhone,
        inbox: UcInbox,
        dispatcher: EventDispatcher,
    ):
        self.db = db
        self.channel = channel
        self.inbox = inbox
        self.dispatcher = dispatcher

    async def process(
        self,
        call_sid: str,
        from_number: str,
        to_number: str,
        conference_sid: str | None = None,
    ):
        # Step 1: identify contact by phone number
        builder = ContactInboxBuilder(
            db=self.db,
            inbox_id=self.inbox.id,
            source_id=from_number,
        )
        contact, contact_inbox = await builder.find_or_create(phone_number=from_number)

        # Step 2: find or create conversation (unified per contact+inbox)
        if not conference_sid:
            conference_sid = str(uuid.uuid4())
        conv_builder = ConversationBuilder(
            db=self.db,
            inbox_id=self.inbox.id,
            contact_id=contact.id,
            lock_to_single=self.inbox.lock_to_single_conversation,
        )
        conversation, created = await conv_builder.find_or_create()

        # Step 3: create voice message
        msg_builder = MessageBuilder(
            db=self.db,
            conversation_id=conversation.id,
            inbox_id=self.inbox.id,
        )
        message = await msg_builder.create(
            content="Voice Call",
            content_type=ContentType.voice_call,
            channel_type=ChannelType.phone_call,
            source_id=call_sid,
            contact_id=contact.id,
            content_attributes={
                "data": {
                    "call_sid": call_sid,
                    "call_direction": "inbound",
                    "conference_sid": conference_sid,
                    "status": "ringing",
                    "from": from_number,
                    "to": to_number,
                }
            },
        )

        # Step 4: dispatch events
        payload = {
            "account_id": conversation.account_id,
            "inbox_id": self.inbox.id,
            "conversation_id": conversation.id,
            "message_id": message.id,
            "event": EventType.CONVERSATION_CREATED.value,
        }
        await self.dispatcher.dispatch(EventType.CONVERSATION_CREATED, payload)

        await self.dispatcher.dispatch(
            EventType.INBOX_UPDATED,
            {
                "account_id": conversation.account_id,
                "inbox_id": self.inbox.id,
                "event": EventType.INBOX_UPDATED.value,
            },
        )

        # Notify frontend about the incoming call (ringing)
        await self.dispatcher.dispatch(
            EventType.CALL_STATUS_UPDATED,
            {
                "account_id": conversation.account_id,
                "conversation_id": conversation.id,
                "message_id": message.id,
                "event": EventType.CALL_STATUS_UPDATED.value,
                "call_status": "ringing",
                "call_direction": "inbound",
                "call_sid": call_sid,
                "from": from_number,
                "to": to_number,
                "contact_name": contact.name,
                "contact_phone": contact.phone_number,
            },
        )

        return conversation, conference_sid
