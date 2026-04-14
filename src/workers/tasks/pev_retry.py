"""Celery task: process PEV retries for pending verification requests."""

import structlog

from src.workers.async_bridge import get_async_db, run_async
from src.workers.celery_app import app

logger = structlog.get_logger()


@app.task(name="src.workers.tasks.pev_retry.process_pev_retries")
def process_pev_retries():
    """Poll for PEV requests due for retry and send follow-up emails."""
    run_async(_process_pev_retries())


async def _process_pev_retries():
    from fleetmule_core.services.pev_service import pev_service

    async with get_async_db() as db:
        count = await pev_service.process_retries(db)
        if count:
            logger.info("pev_retries_processed", count=count)
