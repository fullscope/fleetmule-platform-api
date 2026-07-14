"""Celery task: daily subscription scan.

Re-evaluates every active carrier subscription so a truck-count that has grown
past the current tier is caught proactively — the matched higher tier is
scheduled for the next billing date and the owner gets a one-time advance-notice
notification, even if they never open the Billing tab.  The core scheduling +
notification logic lives in fleetmule-core's ``subscription_service`` (single
source of truth); the api ``subscription_billing.evaluate_all_and_sync`` wraps it
to also push a scheduled tier change to Stripe (proration none → bills next
cycle).  This task only sweeps the subscriptions on a schedule.
"""

from __future__ import annotations

import structlog

from src.workers.async_bridge import get_async_db, run_async
from src.workers.celery_app import app

logger = structlog.get_logger(__name__)


@app.task(
    name="src.workers.tasks.subscription_scan.scan_subscriptions",
    bind=True,
    max_retries=3,
)
def scan_subscriptions(self) -> dict:
    """Daily sweep: schedule due tier upgrades + send advance-notice alerts."""
    try:
        return run_async(_async_scan())
    except Exception as exc:
        logger.error("subscription_scan_task_failed", error=str(exc), exc_info=True)
        raise


async def _async_scan() -> dict:
    from src.services import subscription_billing
    from src.settings import get_settings

    if not get_settings().SUBSCRIPTION_ENABLED:
        logger.info(
            "subscription_scan_skipped", reason="APP_SUBSCRIPTION_ENABLED=false"
        )
        return {"subscription_count": 0, "skipped": True}

    async with get_async_db() as db:
        # evaluate + push any scheduled tier change to Stripe (proration none)
        count = await subscription_billing.evaluate_all_and_sync(db)

    logger.info("subscription_scan_task_complete", subscription_count=count)
    return {"subscription_count": count}
