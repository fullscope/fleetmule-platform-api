import httpx
import structlog
from sqlmodel.ext.asyncio.session import AsyncSession

from src.unifiedchat.builders.message_builder import MessageBuilder
from src.unifiedchat.config import settings
from src.unifiedchat.models.channels.telegram import ChannelTelegram
from src.unifiedchat.models.conversation import UcConversation
from src.unifiedchat.models.inbox import UcInbox
from src.unifiedchat.models.message import MessageStatus, MessageType, UcMessage

logger = structlog.get_logger(__name__)

_TELEGRAM_API_BASE = "https://api.telegram.org"


class SendTelegramService:
    """Send an outbound message via Telegram Bot API and record the message."""

    def __init__(
        self,
        db: AsyncSession,
        channel: ChannelTelegram,
        inbox: UcInbox,
        conversation: UcConversation,
    ):
        self.db = db
        self.channel = channel
        self.inbox = inbox
        self.conversation = conversation

    async def send(
        self,
        text: str,
        sender_id: int,
        parse_mode: str = "Markdown",
    ) -> UcMessage | None:
        """Send a text message to the Telegram chat and persist it.

        Returns the created UcMessage on success, None on failure.
        """
        bot_token = settings.telegram_bot_token
        if not bot_token:
            logger.error("telegram_bot_token_missing")
            return None

        chat_id = self.channel.chat_id
        send_url = f"{_TELEGRAM_API_BASE}/bot{bot_token}/sendMessage"

        source_id = await self._call_telegram_api(send_url, chat_id, text, parse_mode)
        if source_id is None:
            return None

        builder = MessageBuilder(
            db=self.db,
            account_id=self.conversation.account_id,
            conversation_id=self.conversation.id,
            inbox_id=self.inbox.id,
        )
        message = await builder.create(
            content=text,
            message_type=MessageType.outgoing,
            source_id=str(source_id),
            sender_id=sender_id,
        )
        logger.info(
            "telegram_message_sent",
            chat_id=chat_id,
            source_id=source_id,
        )
        return message

    async def deliver(self, message: UcMessage) -> bool:
        """Deliver an already-persisted outgoing message to Telegram.

        Updates the message source_id on success or marks it failed.
        Returns True on success, False on failure.
        """
        bot_token = settings.telegram_bot_token
        if not bot_token:
            logger.error("telegram_bot_token_missing")
            return False

        chat_id = self.channel.chat_id
        send_url = f"{_TELEGRAM_API_BASE}/bot{bot_token}/sendMessage"

        # Extract reply_to_message_id from content_attributes for threaded replies
        attrs = message.content_attributes or {}
        reply_to = attrs.get("reply_to_message")
        reply_msg_id = (
            reply_to.get("message_id") if isinstance(reply_to, dict) else None
        )

        source_id = await self._call_telegram_api(
            send_url,
            chat_id,
            message.content or "",
            "Markdown",
            reply_to_message_id=reply_msg_id,
        )
        if source_id is None:
            message.status = MessageStatus.failed
            await message.save(self.db)
            return False

        message.source_id = str(source_id)
        message.status = MessageStatus.sent
        await message.save(self.db)

        logger.info(
            "telegram_message_delivered",
            chat_id=chat_id,
            message_id=message.id,
            source_id=source_id,
        )
        return True

    async def _call_telegram_api(
        self,
        url: str,
        chat_id: str,
        text: str,
        parse_mode: str | None,
        reply_to_message_id: int | str | None = None,
    ) -> int | None:
        """Call Telegram sendMessage API. Returns the Telegram message_id or None."""
        try:
            async with httpx.AsyncClient(timeout=30.0) as http:
                payload: dict = {"chat_id": chat_id, "text": text}
                if parse_mode:
                    payload["parse_mode"] = parse_mode
                if reply_to_message_id:
                    payload["reply_to_message_id"] = reply_to_message_id

                response = await http.post(url, json=payload)

                if response.status_code == 200 and response.json().get("ok"):
                    return response.json()["result"]["message_id"]

                # Retry without parse_mode if Telegram can't parse entities
                if (
                    response.status_code == 400
                    and "can't parse entities" in response.text.lower()
                    and parse_mode
                ):
                    logger.warning(
                        "telegram_parse_mode_fallback",
                        chat_id=chat_id,
                        original_parse_mode=parse_mode,
                    )
                    fallback_payload: dict = {"chat_id": chat_id, "text": text}
                    if reply_to_message_id:
                        fallback_payload["reply_to_message_id"] = reply_to_message_id
                    response = await http.post(url, json=fallback_payload)
                    if response.status_code == 200 and response.json().get("ok"):
                        return response.json()["result"]["message_id"]

                logger.warning(
                    "telegram_send_failed",
                    chat_id=chat_id,
                    status_code=response.status_code,
                    response_body=response.text[:200],
                )
                return None
        except Exception as exc:
            logger.error(
                "telegram_send_error",
                chat_id=chat_id,
                error=str(exc),
            )
            return None
