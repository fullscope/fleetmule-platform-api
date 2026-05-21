"""Celery tasks for unified-chat conversation-level work.

Currently houses ``process_conversation_summary``, the debounced
AI-summarisation pass that listens for new content on driver-linked
conversations and appends a current-status summary to the driver's
Activity timeline.
"""

from __future__ import annotations

import structlog

from src.events.listeners.conversation_summary import DEBOUNCE_KEY_TEMPLATE
from src.workers.async_bridge import get_async_db_with_factory, run_async
from src.workers.celery_app import app

logger = structlog.get_logger(__name__)


@app.task(
    name="src.workers.tasks.uc_conversations.process_conversation_summary",
    soft_time_limit=180,
    time_limit=300,
    autoretry_for=(Exception,),
    retry_backoff=True,
    retry_backoff_max=300,
    retry_jitter=True,
    max_retries=3,
    dont_autoretry_for=(SystemExit, KeyboardInterrupt),
)
def process_conversation_summary(payload: dict) -> None:
    run_async(_process_conversation_summary_async(payload))


async def _process_conversation_summary_async(payload: dict) -> None:
    conversation_id = payload.get("conversation_id")
    trigger_message_id = payload.get("trigger_message_id")

    logger.info(
        "conversation_summary_task_started",
        conversation_id=conversation_id,
        trigger_message_id=trigger_message_id,
    )

    if not conversation_id:
        logger.info("conversation_summary_task_skipped_no_conversation")
        return

    from redis.asyncio import Redis

    from src.events.dispatcher import UcEventDispatcher
    from src.events.listeners import register_listeners
    from src.services.unifiedchat_service.conversation.summary_service import (
        ConversationSummaryService,
    )
    from src.settings import settings

    debounce_key = DEBOUNCE_KEY_TEMPLATE.format(conversation_id=conversation_id)

    async with get_async_db_with_factory() as (db, session_factory):
        redis = Redis.from_url(settings.REDIS_URL)
        try:
            # Free the debounce slot first so any new content arriving
            # while we run schedules a fresh follow-up task.
            try:
                await redis.delete(debounce_key)
            except Exception:
                logger.warning(
                    "conversation_summary_debounce_release_failed",
                    conversation_id=conversation_id,
                    exc_info=True,
                )

            dispatcher = UcEventDispatcher(
                redis=redis, db_session_factory=session_factory, celery=None
            )
            register_listeners(dispatcher)

            service = ConversationSummaryService(db=db, dispatcher=dispatcher)
            await service.process(payload)
            logger.info(
                "conversation_summary_task_completed",
                conversation_id=conversation_id,
            )
        finally:
            await redis.aclose()
