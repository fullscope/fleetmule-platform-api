"""
Celery task: take a screenshot of a completed Clearinghouse query card.

Triggered by ``poll_clearinghouse_consents`` after a driver accepts consent
for a full query. Logs into FMCSA Clearinghouse via Playwright, finds the
card matching the driver's query_id, screenshots it, and replaces the stored
pending-card screenshot with the completed one.
"""

from __future__ import annotations

import structlog

from src.workers.async_bridge import run_async
from src.workers.celery_app import app

logger = structlog.get_logger(__name__)


@app.task(
    name="src.workers.tasks.clearinghouse_screenshot.take_clearinghouse_result_screenshot",
    bind=True,
    autoretry_for=(Exception,),
    retry_backoff=True,
    retry_backoff_max=300,
    retry_jitter=True,
    max_retries=3,
    dont_autoretry_for=(SystemExit, KeyboardInterrupt),
    soft_time_limit=540,
    time_limit=600,
    queue="clearinghouse",
)
def take_clearinghouse_result_screenshot(self, driver_id: int) -> None:
    """Screenshot the completed query card for a driver and update the stored S3 key."""
    try:
        run_async(_take_screenshot(driver_id))
    except Exception as exc:
        logger.error(
            "clearinghouse_result_screenshot_task_failed",
            driver_id=driver_id,
            error=str(exc),
            exc_info=True,
        )
        try:
            self.retry(exc=exc)
        except self.MaxRetriesExceededError:
            logger.warning(
                "clearinghouse_screenshot_permanently_failed",
                driver_id=driver_id,
            )
            raise


async def _take_screenshot(driver_id: int) -> None:
    from fleetmule_core.integrations.clearinghouse import get_clearinghouse_check
    from fleetmule_core.integrations.clearinghouse.screenshot import (
        upload_clearinghouse_screenshot,
    )
    from fleetmule_core.models.driver import Driver

    from src.workers.async_bridge import get_async_db

    async with get_async_db() as db:
        driver = await Driver.find(db, driver_id)
        if not driver:
            logger.warning(
                "clearinghouse_screenshot_driver_not_found", driver_id=driver_id
            )
            return

        query_id = driver.clearinghouse_query_id
        if not query_id:
            logger.warning("clearinghouse_screenshot_no_query_id", driver_id=driver_id)
            return

        service = get_clearinghouse_check()
        if not service.is_configured():
            logger.info("clearinghouse_screenshot_not_configured", driver_id=driver_id)
            return

        screenshot_bytes = await service.screenshot_query_card(query_id)
        if not screenshot_bytes:
            logger.warning(
                "clearinghouse_screenshot_empty", driver_id=driver_id, query_id=query_id
            )
            return

        s3_key = await upload_clearinghouse_screenshot(
            db=db,
            driver=driver,
            screenshot_bytes=screenshot_bytes,
            uploaded_by_id=None,
            document_type="clearinghouse_full_query",
        )

        driver.clearinghouse_screenshot_s3_key = s3_key
        await driver.save(db)

        logger.info(
            "clearinghouse_result_screenshot_updated",
            driver_id=driver_id,
            query_id=query_id,
            s3_key=s3_key,
        )
