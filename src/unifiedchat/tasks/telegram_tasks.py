import asyncio

import structlog

logger = structlog.get_logger(__name__)


def process_telegram_event(payload: dict):
    """Celery task: process a Telegram webhook event."""
    asyncio.get_event_loop().run_until_complete(
        _process_telegram_event_async(payload)
    )


async def _process_telegram_event_async(payload: dict):
    # Extract chat_id from message or edited_message
    message_data = payload.get("message") or payload.get("edited_message") or {}
    chat = message_data.get("chat", {})
    chat_id = str(chat.get("id", ""))

    logger.info("telegram_task_started", chat_id=chat_id)

    if not chat_id:
        logger.error("telegram_task_no_chat_id")
        return

    from redis.asyncio import Redis
    from sqlmodel import select

    from src.db.session import AsyncSessionPool
    from src.settings import settings
    from src.unifiedchat.events.dispatcher import EventDispatcher
    from src.unifiedchat.events.listeners import register_listeners
    from src.unifiedchat.models.channels.telegram import ChannelTelegram
    from src.unifiedchat.models.inbox import UcInbox
    from src.unifiedchat.services.telegram.incoming_message_service import (
        TelegramIncomingMessageService,
    )
    from src.unifiedchat.services.telegram.update_message_service import (
        TelegramUpdateMessageService,
    )

    async with AsyncSessionPool() as db:
        # Find channel by chat_id
        result = await db.exec(
            select(ChannelTelegram).where(ChannelTelegram.chat_id == chat_id)
        )
        channel = result.first()

        if channel:
            inbox = await UcInbox.find(db, channel.inbox_id)
        else:
            inbox = None

        # Auto-create inbox if not found
        if not inbox:
            inbox_result = await db.exec(
                select(UcInbox).where(UcInbox.channel_type == "telegram")
            )
            inbox = inbox_result.first()
            if not inbox:
                inbox = UcInbox(name="Telegram", channel_type="telegram")
                await inbox.save(db)
                logger.info("telegram_inbox_auto_created", inbox_id=inbox.id)

        # Auto-create channel if not found
        if not channel:
            chat_title = (
                chat.get("title")
                or chat.get("first_name", "")
                or ""
            )
            channel = ChannelTelegram(
                chat_id=chat_id,
                chat_title=chat_title or None,
                chat_type=chat.get("type"),
                inbox_id=inbox.id,
            )
            await channel.save(db)
            logger.info(
                "telegram_channel_auto_created",
                channel_id=channel.id,
                chat_id=chat_id,
            )

        redis = Redis.from_url(settings.REDIS_URL)
        dispatcher = EventDispatcher(
            redis=redis, db_session_factory=AsyncSessionPool, celery=None
        )
        register_listeners(dispatcher)

        if "edited_message" in payload and payload["edited_message"]:
            service = TelegramUpdateMessageService(db=db)
            await service.process(payload["edited_message"])
        elif "message" in payload and payload["message"]:
            service = TelegramIncomingMessageService(
                db=db, channel=channel, inbox=inbox, dispatcher=dispatcher
            )
            await service.process(payload["message"])

        logger.info("telegram_task_completed", chat_id=chat_id)
        await redis.aclose()
