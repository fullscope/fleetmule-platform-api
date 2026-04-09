import asyncio

import structlog

logger = structlog.get_logger(__name__)


def process_voice_status_update(payload: dict):
    """Celery task: process a Twilio voice call status update."""
    asyncio.get_event_loop().run_until_complete(_process_voice_status_async(payload))


async def _process_voice_status_async(payload: dict):
    logger.info(
        "voice_status_task_started",
        call_sid=payload.get("CallSid"),
        call_status=payload.get("CallStatus"),
    )
    from redis.asyncio import Redis

    from src.db.session import AsyncSessionPool
    from src.settings import settings
    from src.unifiedchat.events.dispatcher import EventDispatcher
    from src.unifiedchat.events.listeners import register_listeners
    from src.unifiedchat.services.voice.status_update_service import StatusUpdateService

    async with AsyncSessionPool() as db:
        redis = Redis.from_url(settings.REDIS_URL)
        dispatcher = EventDispatcher(
            redis=redis, db_session_factory=AsyncSessionPool, celery=None
        )
        register_listeners(dispatcher)

        service = StatusUpdateService(db=db, dispatcher=dispatcher)
        await service.process(payload)
        logger.info(
            "voice_status_task_completed", call_sid=payload.get("CallSid")
        )

        await redis.aclose()
