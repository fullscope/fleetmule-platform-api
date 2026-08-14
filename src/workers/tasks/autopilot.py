"""Celery tasks for Molly Autopilot.

Two entry points:

``process_message_triage``
    Fired per inbound message by the ``autopilot_triage`` listener. Classifies
    the message and acts as far as the carrier's policy allows. Retries on
    failure, because a transient model or network error should not cost the
    carrier a claim — the classification upsert plus the claim-thread/task dedup
    keys make re-running safe. The per-message enqueue key is released only when
    a run *fails*, so a message that was never read can be picked up by a later
    event; releasing it on the way in would leave the listener's idempotency
    guard covering only the task's own countdown.

``sweep_claim_deadlines``
    Beat-scheduled safety net for claims drifting toward their response
    deadline. Does not retry: a missed pass is picked up by the next one an hour
    later, and a retrying sweep would re-alert on claims the first pass already
    covered.
"""

from __future__ import annotations

import structlog

from src.events.listeners.autopilot_triage import TRIAGE_KEY_TEMPLATE
from src.workers.async_bridge import get_async_db, get_async_db_with_factory, run_async
from src.workers.celery_app import app

logger = structlog.get_logger(__name__)


@app.task(
    name="src.workers.tasks.autopilot.process_message_triage",
    soft_time_limit=180,
    time_limit=240,
    autoretry_for=(Exception,),
    retry_backoff=True,
    retry_backoff_max=300,
    retry_jitter=True,
    max_retries=3,
    dont_autoretry_for=(SystemExit, KeyboardInterrupt),
)
def process_message_triage(payload: dict) -> None:
    run_async(_process_message_triage_async(payload))


async def _process_message_triage_async(payload: dict) -> None:
    message_id = payload.get("message_id")
    if not message_id:
        logger.info("autopilot_triage_task_skipped_no_message")
        return

    from redis.asyncio import Redis

    from src.events.dispatcher import UcEventDispatcher
    from src.events.listeners import register_listeners
    from src.services.autopilot.triage_service import triage_message
    from src.settings import settings

    logger.info("autopilot_triage_task_started", message_id=message_id)

    async with get_async_db_with_factory() as (db, session_factory):
        redis = Redis.from_url(settings.REDIS_URL)
        try:
            dispatcher = UcEventDispatcher(
                redis=redis, db_session_factory=session_factory, celery=None
            )
            register_listeners(dispatcher)

            result = await triage_message(
                db, message_id=int(message_id), dispatcher=dispatcher
            )
            await db.commit()
            logger.info(
                "autopilot_triage_task_completed",
                message_id=message_id,
                category=result.category,
                disposition=result.disposition,
                actions=result.actions_taken,
                skipped_reason=result.skipped_reason,
            )
        except Exception:
            # This run read nothing. Drop the enqueue guard so a later event on
            # the same message — the transcript landing on a call, a retry of
            # the ingest that created it — can schedule another attempt. Celery
            # will also retry this task; both paths are safe because the
            # classification is an upsert and the claim writes dedup per message.
            try:
                await redis.delete(TRIAGE_KEY_TEMPLATE.format(message_id=message_id))
            except Exception:
                logger.warning(
                    "autopilot_triage_key_release_failed",
                    message_id=message_id,
                    exc_info=True,
                )
            raise
        finally:
            await redis.aclose()


@app.task(
    name="src.workers.tasks.autopilot.sweep_claim_deadlines",
    soft_time_limit=540,
    time_limit=600,
    # No autoretry: the next scheduled pass is the retry, and a retrying sweep
    # would re-alert on claims this pass already escalated.
    max_retries=0,
)
def sweep_claim_deadlines() -> None:
    run_async(_sweep_claim_deadlines_async())


async def _sweep_claim_deadlines_async() -> None:
    from src.services.autopilot.claim_sla import sweep_claim_deadlines as sweep

    async with get_async_db() as db:
        result = await sweep(db)
        await db.commit()
        logger.info(
            "autopilot_claim_sla_task_completed",
            examined=result.examined,
            escalated=result.escalated,
        )
