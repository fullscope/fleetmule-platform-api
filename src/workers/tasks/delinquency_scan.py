"""Celery task: daily delinquency-flow scan.

Re-evaluates every billing account so time-based (``max_days``) advancement
happens even when an owner's balance hasn't changed.  The advancement logic
itself lives in fleetmule-core's ``delinquency_service`` (single source of
truth); this task only sweeps the accounts on a schedule.
"""

from __future__ import annotations

import structlog

from src.workers.async_bridge import get_async_db, run_async
from src.workers.celery_app import app

logger = structlog.get_logger(__name__)


@app.task(
    name="src.workers.tasks.delinquency_scan.scan_delinquency",
    bind=True,
    max_retries=3,
)
def scan_delinquency(self) -> dict:
    """Daily sweep: advance every billing account to its correct step."""
    try:
        return run_async(_async_scan())
    except Exception as exc:
        logger.error("delinquency_scan_task_failed", error=str(exc), exc_info=True)
        raise


async def _async_scan() -> dict:
    from fleetmule_core.services.billing import delinquency_service

    async with get_async_db() as db:
        count = await delinquency_service.evaluate_all(db)

    logger.info("delinquency_scan_task_complete", account_count=count)
    return {"account_count": count}
