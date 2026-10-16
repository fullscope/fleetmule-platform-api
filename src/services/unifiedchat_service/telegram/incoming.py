from dataclasses import dataclass, field

import httpx
import structlog
from fleetmule_core.models.carrier import Carrier
from fleetmule_core.models.uc_channel_telegram import ChannelTelegram
from fleetmule_core.models.uc_conversation import ConversationStatus, UcConversation
from fleetmule_core.models.uc_inbox import UcInbox
from fleetmule_core.models.uc_message import (
    ChannelType,
    ContentType,
    MessageType,
    UcMessage,
)
from fleetmule_core.services import user_service
from sqlmodel import select
from sqlmodel.ext.asyncio.session import AsyncSession

from src.events.dispatcher import UcEventDispatcher
from src.services.unifiedchat_service.builders.contact_inbox_builder import (
    ContactInboxBuilder,
)
from src.services.unifiedchat_service.builders.conversation_builder import (
    ConversationBuilder,
)
from src.services.unifiedchat_service.builders.message_builder import MessageBuilder
from src.services.unifiedchat_service.conversation_member_service import add_member
from src.services.unifiedchat_service.inbox_resolver import resolve_record_inbox
from src.services.unifiedchat_service.ingest_completion import (
    IngestFacts,
    dispatch_inbound_events,
    finish_ingest,
    owes_steps,
    pending_attributes,
)
from src.services.unifiedchat_service.ingest_locks import (
    channel_lock_key,
    message_lock_key,
    uc_advisory_xact_lock,
)
from src.services.unifiedchat_service.telegram.rich_message import (
    rich_message_to_text,
)
from src.services.unifiedchat_service.telegram.update import select_chat_messages
from src.settings import settings as uc_settings

logger = structlog.get_logger(__name__)

_GROUP_CHAT_TYPES = {"group", "supergroup"}


@dataclass
class PreparedMessage:
    """Pre-built message content, bypassing ``_extract_content``.

    Used by the media-group finalize path to create one grouped message whose
    ``content_attributes.attachments`` holds every album image.
    """

    content: str | None
    content_type: str
    content_attributes: dict = field(default_factory=dict)


class TelegramIncomingMessageService:
    """Process an incoming Telegram message into the unified inbox."""

    def __init__(
        self,
        db: AsyncSession,
        chat_id: str,
        chat_type: str,
        chat_title: str | None,
        inbox: UcInbox,
        dispatcher: UcEventDispatcher,
    ):
        self.db = db
        self.chat_id = chat_id
        self.chat_type = chat_type
        self.chat_title = chat_title
        self.inbox = inbox
        self.dispatcher = dispatcher
        self.is_group = chat_type in _GROUP_CHAT_TYPES

    async def process(
        self, message_data: dict, *, prepared: PreparedMessage | None = None
    ):
        sender = message_data.get("from", {})
        if not sender.get("id"):
            logger.warning(
                "telegram_message_missing_sender_id", message_data=message_data
            )
            return

        sender_id_str = str(sender["id"])

        if prepared is not None:
            # Media-group finalize supplies the content + attachments array.
            content = prepared.content
            content_type = prepared.content_type
            base_attrs = dict(prepared.content_attributes)
        else:
            content, content_type, media_attrs = await self._extract_content(
                message_data
            )
            base_attrs = media_attrs or {}

        # A message with nothing to show is a Telegram service event — a
        # member joining or leaving the group, a pinned message, a title or
        # photo change — or a kind the inbox does not render (poll, dice).
        # Stored, it rendered as an empty bubble in the thread, so it is
        # dropped before it creates a contact, a conversation or a message.
        if not content and not base_attrs:
            logger.info(
                "telegram_message_ignored_no_content",
                chat_id=self.chat_id,
                message_id=message_data.get("message_id"),
            )
            return

        # For group/supergroup chats, the contact is identified by the
        # sender's user ID, not the group chat_id.  For private chats
        # chat_id == sender_id so behaviour is unchanged.
        contact_telegram_id = (
            self.chat_id
        )  # sender_id_str if self.is_group else self.chat_id
        contact_source_id = (
            self.chat_id
        )  # sender_id_str if self.is_group else self.chat_id

        # Step 1: identify contact
        if self.is_group is True:
            contact, contact_inbox = await self._set_group_contact(
                self.chat_title, contact_telegram_id, contact_source_id
            )
        else:
            contact, contact_inbox = await self._set_contact(
                sender, contact_telegram_id, contact_source_id
            )

        record_inbox = await resolve_record_inbox(
            self.db, self.inbox, contact, "telegram"
        )

        message_id = str(message_data.get("message_id", ""))
        if message_id:
            existing = await self._find_ingested(record_inbox, message_id)
            if existing is not None:
                await self._redelivered(existing, contact, record_inbox, sender)
                return

        # Step 2: find or create conversation
        # For groups, key the conversation by the group chat_id so all
        # members' messages land in the same conversation thread.
        conversation, created = await self._set_conversation(
            record_inbox=record_inbox,
            contact_id=contact.id,
            identifier=self.chat_id if self.is_group else None,
        )

        # A group's conversation is found by its chat id, and a lock-to-single
        # inbox's by its contact, whatever their status. One the operator
        # archived is reopened by the new message rather than the message
        # being dropped.
        facts = IngestFacts(
            conversation_created=created,
            reopened_from=(
                ConversationStatus.archived
                if not created and conversation.status == ConversationStatus.archived
                else None
            ),
        )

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
        # For group chats, resolve sender name and store extra info
        # in content_attributes for reference.
        sender_name = self._sender_name(sender)
        content_attributes: dict = {}
        if self.is_group:
            content_attributes["sender_username"] = sender.get("username")
            content_attributes["sender_telegram_id"] = sender_id_str

        # Merge media attributes (photo file_id, album attachments, etc.)
        if base_attrs:
            content_attributes.update(base_attrs)

        # Extract reply-to and quote data from Telegram message
        reply_to = message_data.get("reply_to_message")
        if reply_to:
            reply_sender = reply_to.get("from", {})
            reply_name_parts = [
                reply_sender.get("first_name", ""),
                reply_sender.get("last_name", ""),
            ]
            # Resolve the best available text from the replied-to message:
            # text > rich message (Molly's answers) > caption (photo/video
            # replies) > forum topic name
            reply_text = reply_to.get("text")
            if not reply_text:
                reply_text = rich_message_to_text(reply_to.get("rich_message"))
            if not reply_text:
                reply_text = reply_to.get("caption")
            if not reply_text and reply_to.get("forum_topic_created"):
                topic = reply_to["forum_topic_created"]
                reply_text = f"Topic: {topic.get('name', '')}"

            reply_attrs: dict = {
                "message_id": reply_to.get("message_id"),
                "sender_name": " ".join(p for p in reply_name_parts if p) or None,
                "text": reply_text,
            }
            # Flag if the replied-to message had a photo
            if reply_to.get("photo"):
                reply_attrs["has_photo"] = True
            content_attributes["reply_to_message"] = reply_attrs

        quote_data = message_data.get("quote")
        if quote_data:
            content_attributes["quote"] = {
                "text": quote_data.get("text"),
                "position": quote_data.get("position"),
                "is_manual": quote_data.get("is_manual", False),
            }

        if message_id:
            await uc_advisory_xact_lock(
                self.db,
                message_lock_key(record_inbox.id, f"tg:{self.chat_id}:{message_id}"),
            )
            existing = await self._find_ingested(record_inbox, message_id)
            if existing is not None:
                await self._redelivered(existing, contact, record_inbox, sender)
                return

        builder = MessageBuilder(
            db=self.db,
            conversation_id=conversation.id,
            inbox_id=record_inbox.id,
            carrier_id=record_inbox.carrier_id,
        )
        message = await builder.create(
            content=content,
            content_type=content_type,
            source_id=message_id,
            contact_id=contact.id,
            channel_type=ChannelType.telegram,
            content_attributes={
                **content_attributes,
                **pending_attributes(
                    facts,
                    resume={
                        "kind": "telegram",
                        "transport_inbox_id": self.inbox.id,
                        "chat_id": self.chat_id,
                        "chat_type": self.chat_type,
                        "chat_title": self.chat_title,
                        "sender": {
                            key: sender.get(key)
                            for key in ("id", "first_name", "last_name", "username")
                        },
                    },
                ),
            },
            sender_name=sender_name,
        )

        await self._finish(message, conversation, contact, record_inbox, sender)

    async def _find_ingested(
        self, record_inbox: UcInbox, message_id: str
    ) -> UcMessage | None:
        """The message this inbox already stored for this chat's ``message_id``."""
        result = await self.db.exec(
            select_chat_messages(message_id, self.chat_id)
            .where(
                UcMessage.inbox_id == record_inbox.id,
                UcMessage.message_type == MessageType.incoming,
            )
            .order_by(UcMessage.id)
            .limit(1)
        )
        return result.first()

    async def _redelivered(
        self, message: UcMessage, contact, record_inbox: UcInbox, sender: dict
    ) -> None:
        """Handle a message this inbox already stored: finish it, or skip it."""
        if not owes_steps(message):
            logger.info(
                "telegram_message_duplicate_skipped",
                inbox_id=record_inbox.id,
                message_id=message.id,
            )
            return
        conversation = await UcConversation.find(self.db, message.conversation_id)
        if conversation is None:
            return
        logger.info(
            "telegram_message_resumed", inbox_id=record_inbox.id, message_id=message.id
        )
        await self._finish(message, conversation, contact, record_inbox, sender)

    def _sender_name(self, sender: dict) -> str | None:
        if not self.is_group:
            return None
        sender_name_parts = [
            sender.get("first_name", ""),
            sender.get("last_name", ""),
        ]
        return " ".join(p for p in sender_name_parts if p) or None

    async def _finish(
        self,
        message: UcMessage,
        conversation: UcConversation,
        contact,
        record_inbox: UcInbox,
        sender: dict,
    ) -> None:
        message_id = message.id
        sender_id_str = str(sender["id"])

        # Group/supergroup: if the Telegram sender is a linked staff user
        # (their telegram_chat_id matches the sender's Telegram user id),
        # assign them as a member of the conversation. Unmatched senders are
        # external contacts and add no member.
        if self.is_group:
            # Shared lookup: fleetmule-core decides which user a Telegram id
            # names — one holder per id from ENG-1016, the live row before —
            # rather than seating whichever row came back first.
            staff_user = await user_service.find_by_telegram_id(self.db, sender_id_str)
            if staff_user is not None:
                await add_member(self.db, conversation.id, staff_user.id)

        async def record_usage() -> None:
            # Telegram costs the platform nothing per message.
            return None

        async def dispatch_events(facts: IngestFacts) -> None:
            await self._dispatch_events(
                message, conversation, contact, record_inbox, sender, facts
            )

        await finish_ingest(
            self.db,
            message_id,
            record_usage=record_usage,
            dispatch_events=dispatch_events,
        )

    async def _dispatch_events(
        self,
        message: UcMessage,
        conversation: UcConversation,
        contact,
        record_inbox: UcInbox,
        sender: dict,
        facts: IngestFacts,
    ) -> None:
        content = message.content
        content_attributes = message.content_attributes or {}
        sender_name = self._sender_name(sender)
        attachments = content_attributes.get("attachments")
        if content:
            preview_source = content
        elif attachments:
            all_images = all(
                str(a.get("mime_type", "")).startswith("image/") for a in attachments
            )
            label = "photos" if all_images else "items"
            preview_source = f"[Album: {len(attachments)} {label}]"
        elif "telegram_file_id" in content_attributes:
            preview_source = "[Media]"
        else:
            preview_source = ""
        content_preview = (
            preview_source[:140] + "…" if len(preview_source) > 140 else preview_source
        ) or None
        # Group messages: prefix the preview with the sender so the toast
        # shows who in the group sent it.
        if self.is_group and sender_name and content_preview:
            content_preview = f"{sender_name}: {content_preview}"
        contact_display_name = self.chat_title if self.is_group else contact.name
        # Identifier shown in toast titles when contact has no name.
        # Groups: prefer the chat title (chat_id is meaningless to operators).
        # 1:1 chats: @username if present, else fall back to the numeric telegram_id.
        if self.is_group:
            contact_identifier = self.chat_title or self.chat_id
        else:
            sender_username = sender.get("username")
            contact_identifier = (
                f"@{sender_username}" if sender_username else str(sender["id"])
            )
        carrier_name: str | None = None
        if conversation.carrier_id is not None:
            carrier_obj = await Carrier.find(self.db, conversation.carrier_id)
            carrier_name = carrier_obj.name if carrier_obj else None
        payload = {
            "carrier_id": conversation.carrier_id,
            "carrier_name": carrier_name,
            "inbox_id": record_inbox.id,
            "conversation_id": conversation.id,
            "message_id": message.id,
            "message_type": "incoming",
            "channel_type": ChannelType.telegram,
            "contact_id": contact.id,
            "contact_name": contact_display_name,
            "contact_identifier": contact_identifier,
            "content_preview": content_preview,
        }
        await dispatch_inbound_events(
            self.dispatcher,
            payload,
            facts,
            conversation_status=conversation.status,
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
            carrier_id=self.inbox.carrier_id,
        )
        return await builder.find_or_create(
            name=name,
            telegram_id=telegram_id,
            avatar_url=None,
            telegram_username=sender.get("username"),
        )

    async def _set_group_contact(self, name: str, telegram_id: str, source_id: str):
        builder = ContactInboxBuilder(
            db=self.db,
            inbox_id=self.inbox.id,
            source_id=source_id,
            carrier_id=self.inbox.carrier_id,
        )
        return await builder.find_or_create(
            name=name,
            telegram_id=telegram_id,
            avatar_url=None,
            telegram_username=None,
        )

    async def _set_conversation(
        self,
        record_inbox: UcInbox,
        contact_id: int,
        identifier: str | None = None,
    ):
        builder = ConversationBuilder(
            db=self.db,
            inbox_id=record_inbox.id,
            contact_id=contact_id,
            carrier_id=record_inbox.carrier_id,
            lock_to_single=record_inbox.lock_to_single_conversation,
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
        # A chat's first messages arrive together, and ``chat_id`` is unique:
        # unlocked, the second insert fails the whole delivery.
        await uc_advisory_xact_lock(self.db, channel_lock_key("telegram", self.chat_id))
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

    async def _extract_content(
        self, message_data: dict
    ) -> tuple[str | None, ContentType, dict | None]:
        """Extract content, content_type, and optional media attributes."""
        if text := message_data.get("text"):
            return text, ContentType.text, None
        # A Bot API 10.1 rich message carries no ``text``; see rich_message.py.
        if text := rich_message_to_text(message_data.get("rich_message")):
            return text, ContentType.text, None
        if photos := message_data.get("photo"):
            caption = message_data.get("caption", "")
            # Pick the largest photo (last in the array) for display
            largest = photos[-1] if photos else {}
            media_attrs = await self._media_attrs(
                largest,
                image_width=largest.get("width"),
                image_height=largest.get("height"),
            )
            return caption or None, ContentType.image, media_attrs
        if doc := message_data.get("document"):
            return (
                message_data.get("caption") or doc.get("file_name", "Document"),
                ContentType.file,
                await self._media_attrs(doc),
            )
        # Audio, video and voice go through the same reference capture as a
        # document. They used to return no attributes at all, which left the
        # file unreachable by anything downstream — the attachment proxy looks
        # a message up by ``telegram_file_id``, and so does every pipeline that
        # pulls a message's files onto a task or a claim. A driver's dashcam
        # clip of the collision is the single most valuable piece of evidence a
        # claim can carry, and it was arriving as the word "Video".
        if audio := message_data.get("audio"):
            return (
                message_data.get("caption") or audio.get("title") or "Audio",
                ContentType.audio,
                await self._media_attrs(audio),
            )
        if video := message_data.get("video"):
            return (
                message_data.get("caption") or "Video",
                ContentType.video,
                await self._media_attrs(
                    video,
                    image_width=video.get("width"),
                    image_height=video.get("height"),
                ),
            )
        if note := message_data.get("video_note"):
            return "Video message", ContentType.video, await self._media_attrs(note)
        if voice := message_data.get("voice"):
            return "Voice message", ContentType.audio, await self._media_attrs(voice)
        if message_data.get("sticker"):
            emoji = message_data["sticker"].get("emoji", "Sticker")
            return emoji, ContentType.sticker, None
        if message_data.get("contact"):
            contact = message_data["contact"]
            return contact.get("phone_number", "Contact"), ContentType.contact, None
        if message_data.get("location"):
            loc = message_data["location"]
            return (
                f"{loc.get('latitude')},{loc.get('longitude')}",
                ContentType.location,
                None,
            )
        return None, ContentType.text, None

    async def _media_attrs(self, payload: dict, **extra) -> dict:
        """Content attributes for one Telegram media object.

        ``telegram_file_id`` is the whole point: it is the only handle anything
        downstream has on the bytes. ``telegram_file_path`` is resolved eagerly
        so the attachment proxy can skip a getFile round-trip, and its absence
        is not an error — the proxy re-resolves, and so does the file fetcher.
        """
        file_id = payload.get("file_id")
        optional = {
            "telegram_file_unique_id": payload.get("file_unique_id"),
            "file_name": payload.get("file_name"),
            "file_size": payload.get("file_size"),
            "mime_type": payload.get("mime_type"),
            **extra,
        }
        # ``telegram_file_id`` is always present, even as None: the proxy and
        # the file fetchers both look messages up by that key, and a media
        # message that carries no key at all is a different shape to them than
        # one whose key is empty. The rest are omitted when absent — a photo
        # has no ``mime_type`` and saying so with a null helps nobody.
        attrs: dict = {"telegram_file_id": file_id}
        attrs.update({k: v for k, v in optional.items() if v is not None})
        if file_id:
            file_path = await self._resolve_telegram_file_path(file_id)
            if file_path:
                attrs["telegram_file_path"] = file_path
        return attrs

    @staticmethod
    async def _resolve_telegram_file_path(file_id: str) -> str | None:
        """Call Telegram getFile to resolve a file_id into a file_path."""
        bot_token = uc_settings.unifiedchat.telegram.bot_token.get_secret_value()
        if not bot_token:
            return None
        try:
            async with httpx.AsyncClient(timeout=10.0) as http:
                resp = await http.get(
                    f"https://api.telegram.org/bot{bot_token}/getFile",
                    params={"file_id": file_id},
                )
                if resp.status_code == 200 and resp.json().get("ok"):
                    return resp.json()["result"]["file_path"]
        except Exception:
            logger.warning("telegram_resolve_file_path_failed", file_id=file_id)
        return None
