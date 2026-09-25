"""Drop Motive webhook ledger rows older than 30 days."""

from __future__ import annotations

import structlog

from src.workers.async_bridge import get_async_db, run_async
from src.workers.celery_app import app

logger = structlog.get_logger(__name__)

#: Far beyond Motive's ~7-hour retry ladder, while keeping the table small.
RETENTION_DAYS = 30

#: Bound each delete so a large backlog cannot hold a long transaction.
_BATCH_LIMIT = 5000


@app.task(name="src.workers.tasks.motive_retention.sweep_motive_webhook_events")
def sweep_motive_webhook_events() -> dict:
    """Delete ledger rows older than the retention window."""
    return run_async(_sweep())


async def _sweep() -> dict:
    from datetime import UTC, datetime, timedelta

    from fleetmule_core.models.motive_webhook_event import MotiveWebhookEvent
    from sqlmodel import delete, select

    cutoff = datetime.now(UTC) - timedelta(days=RETENTION_DAYS)

    async with get_async_db() as db:
        stale = await db.exec(
            select(MotiveWebhookEvent.id)
            .where(MotiveWebhookEvent.processed_at < cutoff)
            .limit(_BATCH_LIMIT)
        )
        ids = list(stale.all())
        if not ids:
            logger.info("motive_retention_sweep_noop", cutoff=cutoff.isoformat())
            return {"deleted": 0}

        await db.exec(delete(MotiveWebhookEvent).where(MotiveWebhookEvent.id.in_(ids)))
        await db.commit()

    logger.info(
        "motive_retention_sweep_complete",
        deleted=len(ids),
        cutoff=cutoff.isoformat(),
        batch_limited=len(ids) == _BATCH_LIMIT,
    )
    return {"deleted": len(ids)}
