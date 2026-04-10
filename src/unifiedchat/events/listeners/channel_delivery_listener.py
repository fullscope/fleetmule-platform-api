import structlog
from sqlmodel import select

from src.unifiedchat.events.dispatcher import EventContext
from src.unifiedchat.models.channels.telegram import ChannelTelegram
from src.unifiedchat.models.conversation import UcConversation
from src.unifiedchat.models.inbox import UcInbox
from src.unifiedchat.models.message import MessageType, UcMessage

logger = structlog.get_logger(__name__)


async def on_channel_delivery_event(payload: dict, ctx: EventContext):
    """Deliver outgoing messages to the external channel (e.g. Telegram).

    Listens to MESSAGE_CREATED events. If the message is outgoing and the
    inbox channel is Telegram, sends the message via the Telegram Bot API.
    """
    message_id = payload.get("message_id")
    if not message_id:
        return

    async with ctx.db_session_factory() as db:
        message = await UcMessage.find(db, message_id)
        if not message:
            return

        # Only deliver outgoing messages that haven't been sourced yet
        if message.message_type != MessageType.outgoing:
            return
        if message.source_id:
            return
        if message.private:
            return

        inbox = await UcInbox.find(db, message.inbox_id)
        if not inbox:
            return

        if inbox.channel_type == "telegram":
            await _deliver_telegram(db, message, inbox)


async def _deliver_telegram(db, message: UcMessage, inbox: UcInbox):
    """Send the message to Telegram via the Bot API."""
    result = await db.exec(
        select(ChannelTelegram).where(ChannelTelegram.inbox_id == inbox.id)
    )
    channel = result.first()
    if not channel:
        logger.warning(
            "telegram_channel_not_found",
            inbox_id=inbox.id,
            message_id=message.id,
        )
        return

    conversation = await UcConversation.find(db, message.conversation_id)
    if not conversation:
        return

    from src.unifiedchat.services.telegram.send_telegram_service import (
        SendTelegramService,
    )

    service = SendTelegramService(
        db=db,
        channel=channel,
        inbox=inbox,
        conversation=conversation,
    )
    await service.deliver(message)
