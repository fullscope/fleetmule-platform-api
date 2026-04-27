"""Celery task: process PEV retries for pending verification requests."""

import structlog

from src.workers.async_bridge import get_async_db, run_async
from src.workers.celery_app import app

logger = structlog.get_logger()


@app.task(
    name="src.workers.tasks.pev_retry.process_pev_retries",
    soft_time_limit=120,
    time_limit=180,
    autoretry_for=(Exception,),
    retry_backoff=True,
    retry_backoff_max=600,
    retry_jitter=True,
    max_retries=3,
    dont_autoretry_for=(SystemExit, KeyboardInterrupt),
)
def process_pev_retries():
    """Poll for PEV requests due for retry or scheduled follow-up emails."""
    run_async(_process_pev_retries())


async def _process_pev_retries():
    from fleetmule_core.services.pev_service import pev_service

    async with get_async_db() as db:
        retry_count = await pev_service.process_retries(db)
        scheduled_count = await pev_service.process_scheduled_sends(db)
        if retry_count or scheduled_count:
            logger.info(
                "pev_followups_processed",
                retry_count=retry_count,
                scheduled_count=scheduled_count,
            )
