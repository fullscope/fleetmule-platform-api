from typing import Any

import structlog
from fastapi import HTTPException, UploadFile, status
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

from src.services.telegram_share_service import TelegramShareService
from src.services.unifiedchat_service.builders.message_builder import MessageBuilder
from src.settings import settings
from src.utils.filenames import resolve_content_type, storable_mime_type

logger = structlog.get_logger(__name__)

_TELEGRAM_API_BASE = "https://api.telegram.org"

# Map MIME type prefix to (content_type, telegram_method, telegram_field)
_MIME_TO_TELEGRAM: list[tuple[str, str, str, str]] = [
    ("image/", ContentType.image, "sendPhoto", "photo"),
    ("audio/", ContentType.audio, "sendAudio", "audio"),
    ("video/", ContentType.video, "sendVideo", "video"),
]

# sendMediaGroup InputMedia type per MIME prefix
_MIME_TO_MEDIA_GROUP_TYPE: list[tuple[str, str]] = [
    ("image/", "photo"),
    ("audio/", "audio"),
    ("video/", "video"),
]

_MEDIA_TYPE_TO_CONTENT_TYPE = {
    "photo": ContentType.image,
    "video": ContentType.video,
    "audio": ContentType.audio,
    "document": ContentType.file,
}


def _resolve_telegram_method(mime_type: str) -> tuple[str, str, str]:
    """Return (content_type, tg_method, tg_field) based on MIME type."""
    for prefix, ct, method, field in _MIME_TO_TELEGRAM:
        if mime_type.startswith(prefix):
            return ct, method, field
    return ContentType.file, "sendDocument", "document"


def _resolve_media_group_type(mime_type: str) -> str:
    """Return the InputMedia type string for sendMediaGroup."""
    for prefix, media_type in _MIME_TO_MEDIA_GROUP_TYPE:
        if mime_type.startswith(prefix):
            return media_type
    return "document"


class SendTelegramService:
    """Send outbound messages via Telegram Bot API and record the message."""

    def __init__(
        self,
        db: AsyncSession,
        inbox: UcInbox,
        conversation: UcConversation,
    ):
        self.db = db
        self.inbox = inbox
        self.conversation = conversation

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
        """Send a text message to Telegram and persist the outgoing message."""
        bot_token = self._require_bot_token()
        chat_id = await self._resolve_chat_id()

        attrs = content_attributes or {}
        reply_to = attrs.get("reply_to_message")
        reply_to_message_id = (
            reply_to.get("message_id") if isinstance(reply_to, dict) else None
        )

        send_url = f"{_TELEGRAM_API_BASE}/bot{bot_token}/sendMessage"
        share_service = TelegramShareService(bot_token)
        source_id = await share_service.send_and_get_message_id(
            send_url,
            chat_id,
            # Transmit the name-appended text but persist plain ``content``.
            transport_content or content,
            "Markdown",
            reply_to_message_id=reply_to_message_id,
        )
        if source_id is None:
            raise HTTPException(
                status.HTTP_502_BAD_GATEWAY,
                "Telegram API error while sending message",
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
            source_id=str(source_id),
            channel_type=ChannelType.telegram,
            content_attributes=attrs,
            private=private,
            status=MessageStatus.sent,
            sender_name=sender_name,
            sender_email=sender_email,
        )

        logger.info(
            "telegram_text_message_created",
            message_id=message.id,
            conversation_id=self.conversation.id,
            source_id=source_id,
        )
        return message

    async def send_file(
        self,
        file: UploadFile,
        caption: str,
        sender_id: int,
        sender_name: str | None = None,
        sender_email: str | None = None,
    ) -> UcMessage:
        """Send a single file to Telegram and persist the outgoing message."""
        bot_token = self._require_bot_token()
        chat_id = await self._resolve_chat_id()

        file_bytes = await file.read()
        file_name = file.filename or "file"
        # Typed from the bytes: this type is stored on the message, and the
        # attachment proxy serves the file under it from the API's own origin.
        mime_type = storable_mime_type(
            resolve_content_type(
                file_bytes, file.content_type or "application/octet-stream", file_name
            )
        )
        content_type, tg_method, tg_field = _resolve_telegram_method(mime_type)

        share_service = TelegramShareService(bot_token)
        tg_result = await share_service.send_media(
            chat_id=chat_id,
            method=tg_method,
            field_name=tg_field,
            file_name=file_name,
            file_bytes=file_bytes,
            mime_type=mime_type,
            caption=caption or None,
        )
        if not tg_result:
            raise HTTPException(
                status.HTTP_502_BAD_GATEWAY,
                "Telegram API error while sending file",
            )

        source_id = str(tg_result["message_id"])

        content_attributes: dict = {
            "file_name": file_name,
            "mime_type": mime_type,
            "file_size": len(file_bytes),
        }
        tg_file_info = (
            tg_result.get("photo", [{}])[-1]
            if content_type == ContentType.image
            else tg_result.get("document")
            or tg_result.get("audio")
            or tg_result.get("video")
        )
        if tg_file_info:
            content_attributes["telegram_file_id"] = tg_file_info.get("file_id")
            content_attributes["telegram_file_unique_id"] = tg_file_info.get(
                "file_unique_id"
            )
            if content_type == ContentType.image:
                content_attributes["image_width"] = tg_file_info.get("width")
                content_attributes["image_height"] = tg_file_info.get("height")

        builder = MessageBuilder(
            db=self.db,
            carrier_id=self.conversation.carrier_id,
            conversation_id=self.conversation.id,
            inbox_id=self.inbox.id,
        )
        message = await builder.create(
            content=caption or file_name,
            content_type=content_type,
            message_type=MessageType.outgoing,
            sender_id=sender_id,
            source_id=source_id,
            channel_type=ChannelType.telegram,
            content_attributes=content_attributes,
            status=MessageStatus.sent,
            sender_name=sender_name,
            sender_email=sender_email,
        )

        logger.info(
            "telegram_file_message_created",
            message_id=message.id,
            conversation_id=self.conversation.id,
            tg_method=tg_method,
            source_id=source_id,
        )
        return message

    async def send_media_group(
        self,
        files: list[UploadFile],
        caption: str,
        sender_id: int,
        sender_name: str | None = None,
        sender_email: str | None = None,
    ) -> UcMessage:
        """Send multiple files to Telegram as a single grouped message."""
        bot_token = self._require_bot_token()
        chat_id = await self._resolve_chat_id()

        # Read files and collect raw payloads.
        raw_files: list[tuple[str, bytes, str]] = []
        for idx, f in enumerate(files):
            file_bytes = await f.read()
            mime_type = f.content_type or "application/octet-stream"
            file_name = f.filename or f"file_{idx}"
            raw_files.append((file_name, file_bytes, mime_type))

        # Telegram sendMediaGroup compatibility:
        #   photo + video can mix; document-only; audio-only.
        # Fall back to all "document" if the set isn't compatible.
        per_file_types = [_resolve_media_group_type(mime) for _, _, mime in raw_files]
        type_set = set(per_file_types)
        compatible = (
            type_set <= {"photo", "video"}
            or type_set == {"document"}
            or type_set == {"audio"}
        )
        if not compatible:
            per_file_types = ["document"] * len(raw_files)

        media_items: list[dict] = []
        multipart_files: dict[str, tuple[str, bytes, str]] = {}
        file_infos: list[dict] = []

        for idx, (file_name, file_bytes, mime_type) in enumerate(raw_files):
            attach_key = f"file_{idx}"
            media_item: dict[str, str] = {
                "type": per_file_types[idx],
                "media": f"attach://{attach_key}",
            }
            # Only the first item carries the caption
            if idx == 0 and caption:
                media_item["caption"] = caption

            media_items.append(media_item)
            multipart_files[attach_key] = (file_name, file_bytes, mime_type)
            file_infos.append(
                {
                    "file_name": file_name,
                    "mime_type": mime_type,
                    "size": len(file_bytes),
                }
            )

        share_service = TelegramShareService(bot_token)
        tg_results = await share_service.send_media_group(
            chat_id=chat_id,
            media_items=media_items,
            multipart_files=multipart_files,
        )
        if not tg_results:
            raise HTTPException(
                status.HTTP_502_BAD_GATEWAY,
                "Telegram API error while sending media group",
            )

        source_id = str(tg_results[0]["message_id"])

        attachments_meta: list[dict[str, Any]] = []
        for idx, tg_msg in enumerate(tg_results):
            info = file_infos[idx] if idx < len(file_infos) else {}
            meta: dict[str, Any] = {
                "file_name": info.get("file_name", f"file_{idx}"),
                "mime_type": info.get("mime_type", "application/octet-stream"),
                "file_size": info.get("size", 0),
                "telegram_message_id": tg_msg.get("message_id"),
            }
            tg_file_info = (
                tg_msg.get("photo", [{}])[-1]
                if tg_msg.get("photo")
                else tg_msg.get("document")
                or tg_msg.get("audio")
                or tg_msg.get("video")
            )
            if tg_file_info:
                meta["telegram_file_id"] = tg_file_info.get("file_id")
                meta["telegram_file_unique_id"] = tg_file_info.get("file_unique_id")
            attachments_meta.append(meta)

        file_names = ", ".join(info["file_name"] for info in file_infos)
        content_attributes: dict = {
            "file_name": file_infos[0]["file_name"],
            "mime_type": file_infos[0]["mime_type"],
            "file_size": file_infos[0]["size"],
            "attachments": attachments_meta,
        }

        resolved_content_type = _MEDIA_TYPE_TO_CONTENT_TYPE.get(
            per_file_types[0], ContentType.file
        )

        builder = MessageBuilder(
            db=self.db,
            carrier_id=self.conversation.carrier_id,
            conversation_id=self.conversation.id,
            inbox_id=self.inbox.id,
        )
        message = await builder.create(
            content=caption or file_names,
            content_type=resolved_content_type,
            message_type=MessageType.outgoing,
            sender_id=sender_id,
            source_id=source_id,
            channel_type=ChannelType.telegram,
            content_attributes=content_attributes,
            status=MessageStatus.sent,
            sender_name=sender_name,
            sender_email=sender_email,
        )

        logger.info(
            "telegram_media_group_message_created",
            message_id=message.id,
            conversation_id=self.conversation.id,
            file_count=len(files),
            source_id=source_id,
        )
        return message

    def _require_bot_token(self) -> str:
        """Return the configured bot token or raise 503."""
        bot_token = settings.unifiedchat.telegram.bot_token.get_secret_value()
        if not bot_token:
            raise HTTPException(
                status.HTTP_503_SERVICE_UNAVAILABLE,
                "Telegram bot not configured",
            )
        return bot_token

    async def _resolve_chat_id(self) -> str:
        """Resolve the Telegram chat_id for this conversation.

        Prefers conversation.additional_attributes["telegram_chat_id"],
        falls back to the contact's telegram_id.
        """

        contact = await UcContact.find(self.db, self.conversation.contact_id)
        attrs = self.conversation.additional_attributes or {}
        chat_id = attrs.get("telegram_chat_id") or (
            contact.telegram_id if contact else None
        )
        if not chat_id:
            raise HTTPException(
                status.HTTP_400_BAD_REQUEST,
                "Cannot resolve Telegram chat ID for this conversation",
            )
        return chat_id
