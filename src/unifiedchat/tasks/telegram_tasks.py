import asyncio

import structlog

logger = structlog.get_logger(__name__)


def process_telegram_event(payload: dict, channel_id: int):
    """Celery task: process a Telegram webhook event."""
    asyncio.get_event_loop().run_until_complete(
        _process_telegram_event_async(payload, channel_id)
    )


async def _process_telegram_event_async(payload: dict, channel_id: int):
    logger.info("telegram_task_started", channel_id=channel_id)
    from src.db.session import AsyncSessionPool
    from src.unifiedchat.events.dispatcher import EventDispatcher
    from src.unifiedchat.models.channels.telegram import ChannelTelegram
    from src.unifiedchat.models.inbox import UcInbox
    from src.unifiedchat.services.telegram.incoming_message_service import (
        TelegramIncomingMessageService,
    )
    from src.unifiedchat.services.telegram.update_message_service import (
        TelegramUpdateMessageService,
    )

    async with AsyncSessionPool() as db:
        channel = await ChannelTelegram.find(db, channel_id)
        if not channel:
            logger.error("telegram_task_channel_not_found", channel_id=channel_id)
            return

        inbox = await UcInbox.find(db, channel.inbox_id)
        if not inbox:
            logger.error("telegram_task_inbox_not_found", inbox_id=channel.inbox_id)
            return

        # Detect: new message vs edited message
        if "edited_message" in payload and payload["edited_message"]:
            service = TelegramUpdateMessageService(db=db)
            await service.process(payload["edited_message"])
        elif "message" in payload and payload["message"]:
            from redis.asyncio import Redis

            # Create a minimal dispatcher (Redis not available in worker context
            # unless explicitly connected)
            try:
                from src.settings import settings

                redis = Redis.from_url(settings.REDIS_URL)
            except Exception:
                redis = Redis()

            dispatcher = EventDispatcher(
                redis=redis, db_session_factory=AsyncSessionPool, celery=None
            )
            from src.unifiedchat.events.listeners import register_listeners

            register_listeners(dispatcher)

            service = TelegramIncomingMessageService(
                db=db, channel=channel, inbox=inbox, dispatcher=dispatcher
            )
            await service.process(payload["message"])
            logger.info("telegram_task_completed", channel_id=channel_id)

            await redis.aclose()
