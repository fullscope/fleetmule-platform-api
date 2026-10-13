"""Celery task: daily maintenance-alert sync.

Every write that changes what is due — a PM schedule edited, a service logged,
an odometer reading, a work order opened or closed — already brings the
carrier's maintenance alerts up to date in the same transaction (core's
``fleet_service.sync_maintenance_alerts``). What no write covers is time: a
date-based PM schedule falls due, and a work order crosses seven days open,
with nobody touching anything. This sweep is that clock.

It visits only carriers that hold something to evaluate — a PM schedule, an
open work order, or a maintenance alert to clear — and each in its own session
and transaction, so one carrier's failure costs only that carrier's pass.
"""

from __future__ import annotations

import structlog

from src.workers.async_bridge import get_async_db, run_async
from src.workers.celery_app import app

logger = structlog.get_logger(__name__)

_CORE_MISSING_LOGGED = False


@app.task(
    name="src.workers.tasks.maintenance_alerts.sync_all_maintenance_alerts",
    bind=True,
    max_retries=3,
)
def sync_all_maintenance_alerts(self) -> dict:
    """Daily sweep: re-evaluate every carrier's PM schedules and work orders."""
    try:
        return run_async(_async_sync())
    except Exception as exc:
        logger.error("maintenance_alert_sync_failed", error=str(exc), exc_info=True)
        raise


async def _carrier_ids() -> list[int]:
    from fleetmule_core.models.carrier import Carrier
    from fleetmule_core.models.fleet_maintenance import (
        MaintenanceAlert,
        PMSchedule,
        WorkOrder,
        WorkOrderStatus,
    )
    from sqlmodel import select, union

    candidates = union(
        select(PMSchedule.client_id),
        select(WorkOrder.client_id).where(
            WorkOrder.status.in_([WorkOrderStatus.open, WorkOrderStatus.in_progress])
        ),
        select(MaintenanceAlert.client_id),
    ).subquery()
    async with get_async_db() as db:
        rows = await db.execute(
            select(Carrier.id)
            .where(Carrier.id.in_(select(candidates.c[0])))
            .where(Carrier.deleted_at.is_(None))
            .order_by(Carrier.id)
        )
        return [int(row[0]) for row in rows.all()]


async def _async_sync() -> dict:
    from fleetmule_core.services import fleet_service

    # At a core pin that predates the sync (A7) there is nothing to run: say so
    # once per process and do nothing, rather than failing every carrier daily.
    # Delete with the pin bump past that release.
    if not hasattr(fleet_service, "sync_maintenance_alerts"):
        global _CORE_MISSING_LOGGED
        if not _CORE_MISSING_LOGGED:
            logger.info("maintenance_alert_sync_unavailable_at_core_pin")
            _CORE_MISSING_LOGGED = True
        return {"synced": 0, "failed": 0, "skipped": "core_pin"}

    synced = failed = 0
    for client_id in await _carrier_ids():
        try:
            async with get_async_db() as db:
                await fleet_service.sync_maintenance_alerts(db, client_id=client_id)
                await db.commit()
            synced += 1
        except Exception as exc:
            failed += 1
            logger.warning(
                "maintenance_alert_sync_carrier_failed",
                client_id=client_id,
                error=str(exc),
            )

    totals = {"synced": synced, "failed": failed}
    logger.info("maintenance_alert_sync_complete", **totals)
    return totals
