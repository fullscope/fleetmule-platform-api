import uuid

import structlog
from sqlmodel.ext.asyncio.session import AsyncSession

from src.unifiedchat.builders.contact_inbox_builder import ContactInboxBuilder
from src.unifiedchat.builders.conversation_builder import ConversationBuilder
from src.unifiedchat.builders.message_builder import MessageBuilder
from src.unifiedchat.events.dispatcher import EventDispatcher
from src.unifiedchat.events.types import EventType
from src.unifiedchat.models.channels.voice import ChannelVoice
from src.unifiedchat.models.inbox import UcInbox
from src.unifiedchat.models.message import ContentType

logger = structlog.get_logger(__name__)


class InboundCallBuilder:
    """Build conversation and message records for an inbound voice call."""

    def __init__(
        self,
        db: AsyncSession,
        channel: ChannelVoice,
        inbox: UcInbox,
        dispatcher: EventDispatcher,
    ):
        self.db = db
        self.channel = channel
        self.inbox = inbox
        self.dispatcher = dispatcher

    async def process(self, call_sid: str, from_number: str, to_number: str):
        # Step 1: identify contact by phone number
        builder = ContactInboxBuilder(
            db=self.db,
            inbox_id=self.inbox.id,
            source_id=from_number,
        )
        contact, contact_inbox = await builder.find_or_create(phone_number=from_number)

        # Step 2: create conversation with call metadata
        conference_sid = str(uuid.uuid4())
        conv_builder = ConversationBuilder(
            db=self.db,
            inbox_id=self.inbox.id,
            contact_id=contact.id,
        )
        conversation, created = await conv_builder.find_or_create(
            identifier=call_sid,
            additional_attributes={
                "call_sid": call_sid,
                "call_direction": "inbound",
                "call_status": "ringing",
                "conference_sid": conference_sid,
            },
        )

        # Step 3: create voice message
        msg_builder = MessageBuilder(
            db=self.db,
            conversation_id=conversation.id,
            inbox_id=self.inbox.id,
        )
        message = await msg_builder.create(
            content="Voice Call",
            content_type=ContentType.voice_call,
            source_id=call_sid,
            contact_id=contact.id,
            content_attributes={
                "data": {
                    "call_sid": call_sid,
                    "status": "ringing",
                    "from": from_number,
                    "to": to_number,
                }
            },
        )

        # Step 4: dispatch events
        payload = {
            "conversation_id": conversation.id,
            "message_id": message.id,
            "event": EventType.CONVERSATION_CREATED.value,
        }
        await self.dispatcher.dispatch(EventType.CONVERSATION_CREATED, payload)

        return conversation, conference_sid
