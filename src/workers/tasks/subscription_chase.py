"""Celery task: daily subscription chase.

Platform access is deliberately *not* blocked when an owner has no subscription,
so a client whose free-use period lapsed can keep working indefinitely without
paying.  This sweep is the nudge: every day it walks the carrier-owners who hold
at least one live carrier and, for those with no subscription in the paid funnel
and no open free-use window, sends a "subscribe to keep using Fleetmule"
notification (in-app + email) to everyone who can actually pay — the owner plus
any delegated Admin + Billing Manager.

The candidate selection + notification logic lives in fleetmule-core's
``subscription_service.evaluate_subscription_chase`` (single source of truth);
this task only sweeps on a schedule.  Kept separate from ``subscription_scan``
(which re-evaluates *paying* subscriptions) so the chase carries its own send
time: 10:00 UTC = 2:00 AM PST.
"""

from __future__ import annotations

import structlog

from src.workers.async_bridge import get_async_db, run_async
from src.workers.celery_app import app

logger = structlog.get_logger(__name__)


@app.task(
    name="src.workers.tasks.subscription_chase.scan_subscription_chase",
    bind=True,
    max_retries=3,
)
def scan_subscription_chase(self) -> dict:
    """Daily sweep: chase every owner using the platform without a subscription."""
    try:
        return run_async(_async_scan())
    except Exception as exc:
        logger.error("subscription_chase_task_failed", error=str(exc), exc_info=True)
        raise


async def _async_scan() -> dict:
    from fleetmule_core.services.billing import subscription_service

    from src.settings import get_settings

    if not get_settings().SUBSCRIPTION_ENABLED:
        logger.info(
            "subscription_chase_skipped", reason="APP_SUBSCRIPTION_ENABLED=false"
        )
        return {"notified_count": 0, "skipped": True}

    async with get_async_db() as db:
        notified = await subscription_service.evaluate_subscription_chase(db)

    logger.info("subscription_chase_task_complete", notified_count=notified)
    return {"notified_count": notified}
