"""Celery task: daily scan for upcoming permit renewals."""

from __future__ import annotations

import structlog

from src.workers.async_bridge import get_async_db, run_async
from src.workers.celery_app import app

logger = structlog.get_logger(__name__)


@app.task(
    name="src.workers.tasks.permit_renewal.scan_and_process_renewals",
    bind=True,
    max_retries=3,
    queue="permits",
)
def scan_and_process_renewals(self) -> dict:
    """Daily scan: trigger auto-renewals and alert team for manual renewals."""
    try:
        return run_async(_async_scan_and_process())
    except Exception as exc:
        logger.error(
            "permit_renewal_scan_task_failed",
            error=str(exc),
            exc_info=True,
        )
        raise


async def _async_scan_and_process() -> dict:
    """Async implementation: delegate to the permit renewal service."""
    from src.services.permit_renewal_service import process_auto_renewals

    async with get_async_db() as db:
        summary = await process_auto_renewals(db)

    logger.info(
        "permit_renewal_scan_task_complete",
        auto_renewed=summary["auto_renewed"],
        manual_alerts_created=summary["manual_alerts_created"],
        total_upcoming=summary["total_upcoming"],
    )
    return summary
