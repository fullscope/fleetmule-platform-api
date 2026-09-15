"""Celery periodic task: poll active QuickManage integrations and dispatch
fleet syncs whose sync_interval_minutes has elapsed. Mirrors
``datatruck_poll`` but scoped to provider=quickmanage.
"""

from __future__ import annotations

import structlog

from src.workers.async_bridge import get_async_db, run_async
from src.workers.celery_app import app

logger = structlog.get_logger(__name__)


@app.task(name="src.workers.tasks.quickmanage_poll.poll_quickmanage_sync")
def poll_quickmanage_sync() -> None:
    return run_async(_poll())


async def _poll() -> None:
    from datetime import UTC, datetime

    from fleetmule_core.models.carrier_integration import (
        CarrierIntegration,
        IntegrationStatus,
        TelematicsProvider,
    )
    from sqlmodel import select

    async with get_async_db() as db:
        result = await db.exec(
            select(CarrierIntegration).where(
                CarrierIntegration.status == IntegrationStatus.active,
                CarrierIntegration.provider == TelematicsProvider.quickmanage,
            )
        )
        integrations = list(result.all())

        dispatched = 0
        skipped = 0
        now = datetime.now(UTC)

        for integration in integrations:
            if integration.last_sync_at is not None:
                last_sync_at = integration.last_sync_at
                # SQLite (tests) hands back naive datetimes from
                # DateTime(timezone=True) columns the way Postgres does —
                # treat a naive value as UTC (the only timezone ever written
                # here) so the comparison below never raises TypeError.
                if last_sync_at.tzinfo is None:
                    last_sync_at = last_sync_at.replace(tzinfo=UTC)
                elapsed = (now - last_sync_at).total_seconds()
                interval_seconds = integration.sync_interval_minutes * 60
                if elapsed < interval_seconds:
                    skipped += 1
                    continue

            app.send_task(
                "src.workers.tasks.quickmanage_sync.sync_quickmanage_for_integration",
                args=[integration.id],
            )
            dispatched += 1
            logger.info(
                "quickmanage_poll_dispatched",
                integration_id=integration.id,
                carrier_id=integration.client_id,
            )

        logger.info(
            "quickmanage_poll_complete",
            dispatched=dispatched,
            skipped=skipped,
            total_integrations=len(integrations),
        )
