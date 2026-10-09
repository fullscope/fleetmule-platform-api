"""Celery tasks: finish inbound messages whose delivery stopped part-way.

See ``services.unifiedchat_service.ingest_recovery``. The sweep is the backstop
for every channel; ``resume_ingest`` is queued by a path that knows it failed
after storing a message and has no provider redelivery to fall back on.
"""

from __future__ import annotations

from contextlib import asynccontextmanager
from datetime import UTC, datetime

import structlog
from celery.exceptions import SoftTimeLimitExceeded

from src.workers.async_bridge import get_async_db_with_factory, run_async
from src.workers.celery_app import app

logger = structlog.get_logger(__name__)


@app.task(
    name="src.workers.tasks.uc_ingest_recovery.finish_pending_ingests",
    soft_time_limit=240,
    time_limit=280,
)
def finish_pending_ingests() -> dict:
    """Finish inbound messages left owing steps (beat, every few minutes)."""
    return run_async(_sweep())


@app.task(
    name="src.workers.tasks.uc_ingest_recovery.resume_ingest",
    soft_time_limit=120,
    time_limit=180,
    autoretry_for=(Exception,),
    retry_backoff=True,
    retry_backoff_max=300,
    retry_jitter=True,
    max_retries=3,
    dont_autoretry_for=(SystemExit, KeyboardInterrupt),
)
def resume_ingest(message_id: int) -> bool:
    """Finish one stored inbound message's owed steps."""
    return run_async(_resume_one(message_id))


@app.task(
    name="src.workers.tasks.uc_ingest_recovery.retry_ringcentral_sms",
    soft_time_limit=120,
    time_limit=180,
    autoretry_for=(Exception,),
    retry_backoff=True,
    retry_backoff_max=300,
    retry_jitter=True,
    max_retries=3,
    dont_autoretry_for=(SystemExit, KeyboardInterrupt),
)
def retry_ringcentral_sms(inbox_id: int, payload: dict) -> None:
    """Ingest a RingCentral text whose inline webhook handling failed."""
    run_async(_retry_ringcentral_sms(inbox_id, payload))


async def _retry_ringcentral_sms(inbox_id: int, payload: dict) -> None:
    from fleetmule_core.models.uc_inbox import UcInbox

    from src.services.unifiedchat_service.ringcentral_sms.incoming import (
        RingCentralSmsIncomingService,
    )

    async with _dispatching() as (db, dispatcher):
        inbox = await UcInbox.find(db, inbox_id)
        if inbox is None:
            logger.info("rc_sms_retry_no_inbox", inbox_id=inbox_id)
            return
        await RingCentralSmsIncomingService(
            db=db, inbox=inbox, dispatcher=dispatcher
        ).process(payload)


async def _resume_one(message_id: int) -> bool:
    from src.services.unifiedchat_service.ingest_recovery import (
        resume_ingest as resume,
    )

    async with _dispatching() as (db, dispatcher):
        return await resume(db, message_id, dispatcher)


async def _sweep() -> dict:
    from src.services.unifiedchat_service.ingest_recovery import (
        pending_message_ids,
    )
    from src.services.unifiedchat_service.ingest_recovery import (
        resume_ingest as resume,
    )

    resumed = failed = 0
    async with _dispatching() as (db, dispatcher):
        message_ids = await pending_message_ids(db, now=datetime.now(UTC))
        await db.commit()
        for message_id in message_ids:
            try:
                if await resume(db, message_id, dispatcher):
                    resumed += 1
            except SoftTimeLimitExceeded:
                # Out of time: what is left stays owed for the next sweep. Kept
                # going, the loop would run on until the hard limit kills it.
                await db.rollback()
                summary = {
                    "found": len(message_ids),
                    "resumed": resumed,
                    "failed": failed,
                }
                logger.warning(
                    "uc_ingest_sweep_time_limit", message_id=message_id, **summary
                )
                return summary
            except Exception:
                # One message must not hold up the rest; it stays owed and the
                # next sweep tries it again.
                failed += 1
                await db.rollback()
                logger.exception("uc_ingest_sweep_failed", message_id=message_id)
    summary = {"found": len(message_ids), "resumed": resumed, "failed": failed}
    if message_ids:
        logger.info("uc_ingest_sweep_completed", **summary)
    return summary


@asynccontextmanager
async def _dispatching():
    """A session plus an event dispatcher, wired as the inbound tasks wire them."""
    from redis.asyncio import Redis

    from src.events.dispatcher import UcEventDispatcher
    from src.events.listeners import register_listeners
    from src.settings import settings

    async with get_async_db_with_factory() as (db, session_factory):
        redis = Redis.from_url(settings.REDIS_URL)
        dispatcher = UcEventDispatcher(
            redis=redis, db_session_factory=session_factory, celery=None
        )
        register_listeners(dispatcher)
        try:
            yield db, dispatcher
        finally:
            await redis.aclose()
