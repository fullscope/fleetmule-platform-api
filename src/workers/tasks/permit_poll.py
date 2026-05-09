"""Celery periodic task: poll for auto-sync permit configs and dispatch syncs.

Runs on the Celery beat schedule (default: hourly).  Finds all carriers that
have ``auto_sync=True`` on an active CarrierPermitConfig and dispatches a
``sync_permit_inventory`` task for each one whose sync interval has elapsed.
"""

from __future__ import annotations

import structlog

from src.workers.async_bridge import get_async_db, run_async
from src.workers.celery_app import app

logger = structlog.get_logger(__name__)


@app.task(
    name="src.workers.tasks.permit_poll.poll_permit_sync",
    queue="permits",
)
def poll_permit_sync() -> dict:
    """Periodic: find carriers with auto_sync enabled and dispatch sync for each."""
    return run_async(_poll_sync())


async def _poll_sync() -> dict:
    """Query auto-sync configs and dispatch inventory syncs where interval elapsed."""
    from datetime import UTC, datetime

    from fleetmule_core.models.carrier_permit_config import CarrierPermitConfig
    from sqlmodel import select

    async with get_async_db() as db:
        stmt = select(CarrierPermitConfig).where(
            CarrierPermitConfig.auto_sync == True,  # noqa: E712
            CarrierPermitConfig.is_active == True,  # noqa: E712
        )
        result = await db.execute(stmt)
        configs = list(result.scalars().all())

        dispatched = 0
        skipped = 0
        now = datetime.now(UTC)

        for config in configs:
            # Check if enough time has elapsed since last sync
            if config.last_sync_at:
                elapsed_seconds = (now - config.last_sync_at).total_seconds()
                interval_seconds = config.sync_interval_minutes * 60
                if elapsed_seconds < interval_seconds:
                    skipped += 1
                    continue

            app.send_task(
                "src.workers.tasks.permit_sync.sync_permit_inventory",
                args=[config.client_id, config.permit_type.value, None],
                queue="permits",
            )
            dispatched += 1
            logger.info(
                "permit_poll_sync_dispatched",
                carrier_id=config.client_id,
                permit_type=config.permit_type,
            )

        logger.info(
            "permit_poll_sync_complete",
            dispatched=dispatched,
            skipped=skipped,
            total_configs=len(configs),
        )
        return {
            "dispatched": dispatched,
            "skipped": skipped,
            "total_configs": len(configs),
        }
