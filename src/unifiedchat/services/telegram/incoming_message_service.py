import structlog
from sqlmodel import select
from sqlmodel.ext.asyncio.session import AsyncSession

from src.unifiedchat.builders.contact_inbox_builder import ContactInboxBuilder
from src.unifiedchat.builders.conversation_builder import ConversationBuilder
from src.unifiedchat.builders.message_builder import MessageBuilder
from src.unifiedchat.events.dispatcher import EventDispatcher
from src.unifiedchat.events.types import EventType
from src.unifiedchat.models.channels.telegram import ChannelTelegram
from src.unifiedchat.models.conversation import ConversationStatus
from src.unifiedchat.models.inbox import UcInbox
from src.unifiedchat.models.message import ChannelType, ContentType

logger = structlog.get_logger(__name__)

_GROUP_CHAT_TYPES = {"group", "supergroup"}


class TelegramIncomingMessageService:
    """Process an incoming Telegram message into the unified inbox."""

    def __init__(
        self,
        db: AsyncSession,
        chat_id: str,
        chat_type: str,
        chat_title: str | None,
        inbox: UcInbox,
        dispatcher: EventDispatcher,
    ):
        self.db = db
        self.chat_id = chat_id
        self.chat_type = chat_type
        self.chat_title = chat_title
        self.inbox = inbox
        self.dispatcher = dispatcher
        self.is_group = chat_type in _GROUP_CHAT_TYPES

    async def process(self, message_data: dict):
        sender = message_data.get("from", {})
        if not sender.get("id"):
            logger.warning(
                "telegram_message_missing_sender_id", message_data=message_data
            )
            return

        sender_id_str = str(sender["id"])

        # For group/supergroup chats, the contact is identified by the
        # sender's user ID, not the group chat_id.  For private chats
        # chat_id == sender_id so behaviour is unchanged.
        contact_telegram_id = sender_id_str if self.is_group else self.chat_id
        contact_source_id = sender_id_str if self.is_group else self.chat_id

        # Step 1: identify contact
        contact, contact_inbox = await self._set_contact(
            sender, contact_telegram_id, contact_source_id
        )

        # Step 2: find or create conversation
        # For groups, key the conversation by the group chat_id so all
        # members' messages land in the same conversation thread.
        conversation, created = await self._set_conversation(
            contact_id=contact.id,
            identifier=self.chat_id if self.is_group else None,
        )

        if not created and conversation.status == ConversationStatus.archived:
            logger.info(
                "telegram_message_ignored_archived_conversation",
                conversation_id=conversation.id,
                chat_id=self.chat_id,
            )
            return

        # Store group chat metadata on conversation columns
        if self.is_group and created:
            conversation.telegram_chat_type = self.chat_type
            conversation.telegram_chat_title = self.chat_title
            conversation.additional_attributes = {
                **conversation.additional_attributes,
                "telegram_chat_id": self.chat_id,
            }
            await conversation.save(self.db)

        # Step 3: ensure ChannelTelegram record exists
        await self._ensure_channel_telegram()

        # Step 4: create message
        content, content_type = self._extract_content(message_data)
        message_id = str(message_data.get("message_id", ""))

        # For group chats, resolve sender name and store extra info
        # in content_attributes for reference.
        sender_name: str | None = None
        content_attributes: dict = {}
        if self.is_group:
            sender_name_parts = [
                sender.get("first_name", ""),
                sender.get("last_name", ""),
            ]
            sender_name = " ".join(p for p in sender_name_parts if p) or None
            content_attributes["sender_username"] = sender.get("username")
            content_attributes["sender_telegram_id"] = sender_id_str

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
            content_attributes=content_attributes,
            sender_name=sender_name,
        )

        # Step 5: dispatch events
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

    async def _set_contact(self, sender: dict, telegram_id: str, source_id: str):
        name_parts = [
            sender.get("first_name", ""),
            sender.get("last_name", ""),
        ]
        name = " ".join(p for p in name_parts if p) or None

        builder = ContactInboxBuilder(
            db=self.db,
            inbox_id=self.inbox.id,
            source_id=source_id,
        )
        return await builder.find_or_create(
            name=name,
            telegram_id=telegram_id,
            avatar_url=None,
            telegram_username=sender.get("username"),
        )

    async def _set_conversation(self, contact_id: int, identifier: str | None = None):
        builder = ConversationBuilder(
            db=self.db,
            inbox_id=self.inbox.id,
            contact_id=contact_id,
            lock_to_single=self.inbox.lock_to_single_conversation,
        )
        additional_attributes = None
        if self.is_group:
            additional_attributes = {"telegram_chat_id": self.chat_id}
        return await builder.find_or_create(
            identifier=identifier,
            additional_attributes=additional_attributes,
        )

    async def _ensure_channel_telegram(self):
        """Create or update the ChannelTelegram record for this chat."""
        result = await self.db.exec(
            select(ChannelTelegram).where(
                ChannelTelegram.chat_id == self.chat_id,
            )
        )
        channel = result.first()
        if channel:
            if (
                channel.chat_type != self.chat_type
                or channel.chat_title != self.chat_title
            ):
                channel.chat_type = self.chat_type
                channel.chat_title = self.chat_title
                await channel.save(self.db)
        else:
            channel = ChannelTelegram(
                chat_id=self.chat_id,
                chat_type=self.chat_type,
                chat_title=self.chat_title,
                inbox_id=self.inbox.id,
            )
            await channel.save(self.db)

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
