"""Service for scanning and triggering permit renewals."""

from datetime import UTC, datetime, timedelta

import structlog
from fleetmule_core.models.permit import PermitStatus, VehiclePermit
from fleetmule_core.models.task import Task, TaskPriority
from fleetmule_core.services import agent_task_service
from fleetmule_core.services.assignee_resolver import Capability, resolve_assignee
from sqlalchemy.ext.asyncio import AsyncSession
from sqlmodel import select

logger = structlog.get_logger()


async def scan_upcoming_renewals(
    db: AsyncSession, days_ahead: int = 30, *, client_id: int | None = None
) -> list[VehiclePermit]:
    """Return completed permits whose renewal_due_at falls within days_ahead days.

    Only permits with status=completed are considered candidates for renewal.
    Results are sorted by renewal_due_at ascending (most urgent first).

    *client_id* scopes the scan to one carrier. It is optional because the
    original caller is a platform-wide sweep that reports across carriers, but
    anything answering *a* carrier's question must pass it — the permit
    reminder does, and a scan without it would put another carrier's fleet in
    this one's message.
    """
    now = datetime.now(UTC)
    cutoff = now + timedelta(days=days_ahead)

    stmt = (
        select(VehiclePermit)
        .where(
            VehiclePermit.renewal_due_at.is_not(None),
            VehiclePermit.renewal_due_at <= cutoff,
            VehiclePermit.renewal_due_at >= now,
            VehiclePermit.status == PermitStatus.completed,
        )
        .order_by(VehiclePermit.renewal_due_at.asc())
    )
    if client_id is not None:
        stmt = stmt.where(VehiclePermit.client_id == client_id)

    result = await db.execute(stmt)
    return list(result.scalars().all())


async def trigger_renewal(db: AsyncSession, permit: VehiclePermit) -> VehiclePermit:
    """Create a new permit record as a renewal of the given permit.

    Copies the identifying fields (permit_type, client_id, vehicle_id, state_code),
    sets status=triggered, links renewed_from_id, and dispatches the Celery
    automation task.  Returns the newly created permit.
    """
    new_permit = VehiclePermit(
        permit_type=permit.permit_type,
        client_id=permit.client_id,
        vehicle_id=permit.vehicle_id,
        state_code=permit.state_code,
        status=PermitStatus.triggered,
        renewed_from_id=permit.id,
        renewal_triggered_at=datetime.now(UTC),
    )
    await new_permit.save(db)

    from src.workers.celery_app import app as celery_app

    celery_app.send_task(
        "src.workers.tasks.permit_automation.run_permit_automation",
        args=[new_permit.id],
        queue="permits",
    )

    logger.info(
        "permit_renewal_triggered",
        new_permit_id=new_permit.id,
        original_permit_id=permit.id,
        client_id=permit.client_id,
        permit_type=permit.permit_type,
    )
    return new_permit


async def _create_renewal_alert_task(db: AsyncSession, permit: VehiclePermit) -> Task:
    """Create an ops Task alerting the team that a permit needs manual renewal."""
    renewal_date = (
        permit.renewal_due_at.strftime("%Y-%m-%d") if permit.renewal_due_at else "soon"
    )
    assignment = await resolve_assignee(
        db,
        carrier_id=permit.client_id,
        entity_type="vehicle",
        entity_id=permit.vehicle_id,
        capability=Capability.permits,
    )
    # One task per permit and renewal date: the daily scan finds the same
    # permit every day until it is renewed, and that is one fact.
    due_key = (
        permit.renewal_due_at.strftime("%Y-%m-%d") if permit.renewal_due_at else "none"
    )
    task, _ = await agent_task_service.create_or_touch(
        db,
        client_id=permit.client_id,
        dedup_key=f"permit_renewal:{permit.id}:{due_key}",
        title=f"Manual renewal needed: {permit.permit_type} (permit #{permit.id})",
        description=(
            f"Permit #{permit.id} ({permit.permit_type}) for vehicle "
            f"{permit.vehicle_id} is due for renewal by {renewal_date}.\n"
            "Auto-renewal is disabled for this permit. Please renew manually."
        ),
        module="permits",
        linked_entity_type="vehicle",
        linked_entity_id=permit.vehicle_id,
        assignment=assignment,
        priority=TaskPriority.high,
        source_row=f"vehicle_permit:{permit.id}",
    )
    await db.commit()

    logger.info(
        "permit_renewal_alert_task_created",
        task_id=task.id,
        permit_id=permit.id,
        permit_type=permit.permit_type,
    )
    return task


async def process_auto_renewals(db: AsyncSession, days_ahead: int = 30) -> dict:
    """Scan for upcoming renewals and act on each permit's auto_renew flag.

    - Permits with auto_renew=True  → trigger_renewal()
    - Permits with auto_renew=False → create an ops Task for manual intervention

    Returns a summary dict with counts:
        {"auto_renewed": N, "manual_alerts_created": N, "total_upcoming": N}
    """
    upcoming = await scan_upcoming_renewals(db, days_ahead=days_ahead)
    total = len(upcoming)
    auto_renewed = 0
    manual_alerts = 0

    for permit in upcoming:
        if permit.auto_renew:
            await trigger_renewal(db, permit)
            auto_renewed += 1
        else:
            await _create_renewal_alert_task(db, permit)
            manual_alerts += 1

    summary = {
        "auto_renewed": auto_renewed,
        "manual_alerts_created": manual_alerts,
        "total_upcoming": total,
    }
    logger.info("permit_renewal_scan_complete", **summary)
    return summary
