import structlog
from sqlmodel.ext.asyncio.session import AsyncSession

from src.unifiedchat.builders.contact_inbox_builder import ContactInboxBuilder
from src.unifiedchat.builders.conversation_builder import ConversationBuilder
from src.unifiedchat.builders.message_builder import MessageBuilder
from src.unifiedchat.events.dispatcher import EventDispatcher
from src.unifiedchat.events.types import EventType
from src.unifiedchat.models.channels.phone import ChannelPhone
from src.unifiedchat.models.conversation import ConversationStatus
from src.unifiedchat.models.inbox import UcInbox
from src.unifiedchat.models.message import ChannelType, ContentType

logger = structlog.get_logger(__name__)


class TwilioIncomingMessageService:
    """Process an inbound Twilio SMS into the unified inbox."""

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

    async def process(self, payload: dict):
        from_number = payload.get("From", "")
        message_sid = payload.get("MessageSid", "")
        body = payload.get("Body", "")
        num_media = int(payload.get("NumMedia", 0))

        if not from_number:
            logger.warning("twilio_sms_no_sender")
            return

        # Step 1: identify contact
        contact, contact_inbox = await self._set_contact(from_number)

        # Step 2: find or create conversation
        conversation, created = await self._set_conversation(contact.id)

        if not created and conversation.status == ConversationStatus.archived:
            logger.info(
                "twilio_message_ignored_archived_conversation",
                conversation_id=conversation.id,
                from_number=from_number,
            )
            return

        # Step 3: create message
        content_type = ContentType.text
        content_attributes = {}

        if num_media > 0:
            content_type = ContentType.image
            media_urls = []
            for i in range(num_media):
                url = payload.get(f"MediaUrl{i}")
                media_type = payload.get(f"MediaContentType{i}")
                if url:
                    media_urls.append({"url": url, "content_type": media_type})
            content_attributes["media"] = media_urls

        builder = MessageBuilder(
            db=self.db,
            conversation_id=conversation.id,
            inbox_id=self.inbox.id,
        )
        message = await builder.create(
            content=body or None,
            content_type=content_type,
            source_id=message_sid,
            contact_id=contact.id,
            content_attributes=content_attributes,
            channel_type=ChannelType.sms,
        )

        # Step 4: dispatch events
        event_payload = {
            "account_id": conversation.account_id,
            "inbox_id": self.inbox.id,
            "conversation_id": conversation.id,
            "message_id": message.id,
            "event": EventType.MESSAGE_CREATED.value,
        }
        await self.dispatcher.dispatch(EventType.MESSAGE_CREATED, event_payload)

        if created:
            event_payload["event"] = EventType.CONVERSATION_CREATED.value
            await self.dispatcher.dispatch(
                EventType.CONVERSATION_CREATED, event_payload
            )

        await self.dispatcher.dispatch(
            EventType.INBOX_UPDATED,
            {
                "account_id": conversation.account_id,
                "inbox_id": self.inbox.id,
                "event": EventType.INBOX_UPDATED.value,
            },
        )

    async def _set_contact(self, phone_number: str):
        builder = ContactInboxBuilder(
            db=self.db,
            inbox_id=self.inbox.id,
            source_id=phone_number,
        )
        return await builder.find_or_create(phone_number=phone_number)

    async def _set_conversation(self, contact_id: int):
        builder = ConversationBuilder(
            db=self.db,
            inbox_id=self.inbox.id,
            contact_id=contact_id,
            lock_to_single=self.inbox.lock_to_single_conversation,
        )
        return await builder.find_or_create()
