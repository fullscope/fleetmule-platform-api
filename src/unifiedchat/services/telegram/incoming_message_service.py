import structlog
from sqlmodel.ext.asyncio.session import AsyncSession

from src.unifiedchat.builders.contact_inbox_builder import ContactInboxBuilder
from src.unifiedchat.builders.conversation_builder import ConversationBuilder
from src.unifiedchat.builders.message_builder import MessageBuilder
from src.unifiedchat.events.dispatcher import EventDispatcher
from src.unifiedchat.events.types import EventType
from src.unifiedchat.models.channels.telegram import ChannelTelegram
from src.unifiedchat.models.inbox import UcInbox
from src.unifiedchat.models.message import ChannelType, ContentType

logger = structlog.get_logger(__name__)


class TelegramIncomingMessageService:
    """Process an incoming Telegram message into the unified inbox."""

    def __init__(
        self,
        db: AsyncSession,
        channel: ChannelTelegram,
        inbox: UcInbox,
        dispatcher: EventDispatcher,
    ):
        self.db = db
        self.channel = channel
        self.inbox = inbox
        self.dispatcher = dispatcher

    async def process(self, message_data: dict):
        sender = message_data.get("from", {})
        telegram_user_id = str(sender.get("id", ""))
        if not telegram_user_id:
            logger.warning("telegram_message_no_sender")
            return

        # Step 1: identify contact
        contact, contact_inbox = await self._set_contact(sender, telegram_user_id)

        # Step 2: find or create conversation
        conversation, created = await self._set_conversation(contact.id)

        # Step 3: create message
        content, content_type = self._extract_content(message_data)
        message_id = str(message_data.get("message_id", ""))

        builder = MessageBuilder(
            db=self.db,
            conversation_id=conversation.id,
            inbox_id=self.inbox.id,
        )
        message = await builder.create(
            content=content,
            content_type=content_type,
            source_id=message_id,
            contact_id=contact.id,
            channel_type=ChannelType.telegram,
        )

        # Step 4: dispatch events
        payload = {
            "account_id": conversation.account_id,
            "inbox_id": self.inbox.id,
            "conversation_id": conversation.id,
            "message_id": message.id,
            "event": EventType.MESSAGE_CREATED.value,
        }
        await self.dispatcher.dispatch(EventType.MESSAGE_CREATED, payload)

        if created:
            payload["event"] = EventType.CONVERSATION_CREATED.value
            await self.dispatcher.dispatch(EventType.CONVERSATION_CREATED, payload)

        await self.dispatcher.dispatch(
            EventType.INBOX_UPDATED,
            {
                "account_id": conversation.account_id,
                "inbox_id": self.inbox.id,
                "event": EventType.INBOX_UPDATED.value,
            },
        )

    async def _set_contact(self, sender: dict, telegram_user_id: str):
        name_parts = [
            sender.get("first_name", ""),
            sender.get("last_name", ""),
        ]
        name = " ".join(p for p in name_parts if p) or None

        builder = ContactInboxBuilder(
            db=self.db,
            inbox_id=self.inbox.id,
            source_id=telegram_user_id,
        )
        return await builder.find_or_create(
            name=name,
            telegram_id=telegram_user_id,
            avatar_url=None,
            additional_attributes={"username": sender.get("username")},
        )

    async def _set_conversation(self, contact_id: int):
        builder = ConversationBuilder(
            db=self.db,
            inbox_id=self.inbox.id,
            contact_id=contact_id,
            lock_to_single=self.inbox.lock_to_single_conversation,
        )
        return await builder.find_or_create()

    def _extract_content(self, message_data: dict) -> tuple[str | None, ContentType]:
        """Extract content and content_type from Telegram message."""
        if text := message_data.get("text"):
            return text, ContentType.text
        if message_data.get("photo"):
            caption = message_data.get("caption", "")
            return caption or "Photo", ContentType.image
        if message_data.get("document"):
            return message_data.get("caption", "Document"), ContentType.file
        if message_data.get("audio"):
            return message_data.get("caption", "Audio"), ContentType.audio
        if message_data.get("video"):
            return message_data.get("caption", "Video"), ContentType.video
        if message_data.get("voice"):
            return "Voice message", ContentType.audio
        if message_data.get("sticker"):
            emoji = message_data["sticker"].get("emoji", "Sticker")
            return emoji, ContentType.sticker
        if message_data.get("contact"):
            contact = message_data["contact"]
            return contact.get("phone_number", "Contact"), ContentType.contact
        if message_data.get("location"):
            loc = message_data["location"]
            return f"{loc.get('latitude')},{loc.get('longitude')}", ContentType.location
        return None, ContentType.text
