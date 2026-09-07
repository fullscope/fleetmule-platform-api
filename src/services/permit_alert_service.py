"""Permit alert service — creates ops tasks on permit automation failure."""

import structlog
from fleetmule_core.models.permit import VehiclePermit
from fleetmule_core.models.task import Task, TaskPriority, TaskStatus
from sqlalchemy.ext.asyncio import AsyncSession

logger = structlog.get_logger()


async def create_permit_failure_task(
    db: AsyncSession,
    permit: VehiclePermit,
    error_message: str,
    screenshot_s3_key: str | None = None,
) -> Task:
    """Create an ops task for a failed permit automation."""
    description_parts = [
        f"Permit automation failed for permit #{permit.id}.",
        f"Type: {permit.permit_type}",
        f"Vehicle ID: {permit.vehicle_id}",
        f"Error: {error_message}",
    ]
    if screenshot_s3_key:
        description_parts.append(f"Screenshot: {screenshot_s3_key}")
    if permit.retry_count > 0:
        description_parts.append(f"Retry count: {permit.retry_count}")

    task = Task(
        client_id=permit.client_id,
        title=f"Permit automation failed: {permit.permit_type} (permit #{permit.id})",
        description="\n".join(description_parts),
        priority=TaskPriority.high,
        status=TaskStatus.todo,
        module="permits",
        linked_entity_type="vehicle",
        linked_entity_id=permit.vehicle_id,
    )
    await task.save(db)

    logger.info(
        "permit_failure_task_created",
        task_id=task.id,
        permit_id=permit.id,
        permit_type=permit.permit_type,
    )

    # The ops task above tells the carrier's team a permit needs attention;
    # this tells engineering the automation broke — Linear issue plus a
    # Slack/Telegram ping. Both matter, and neither substitutes for the
    # other. `report_permit_failure` never raises on its own, but the call
    # is still wrapped here as defense in depth: an alerting problem must
    # never turn into a permit-automation problem.
    try:
        from src.services.permit_dev_alert_service import report_permit_failure

        # `db` is *not* threaded through here: this function's own DB work is
        # already done (the ops task above is saved/committed), and
        # `report_permit_failure` doesn't query through its `db` param today
        # — passing `None` makes that explicit instead of implying this call
        # holds/needs the caller's session across up to ~25s of network I/O.
        await report_permit_failure(
            None,
            source="automation",
            portal=str(permit.permit_type),
            carrier_id=permit.client_id,
            error_message=error_message,
            summary={
                "title": f"{permit.permit_type} permit automation failed",
                "detail": error_message,
                "category": "permit_automation_failed",
                "evidence": {
                    "permit_id": permit.id,
                    "vehicle_id": permit.vehicle_id,
                    "retry_count": permit.retry_count,
                    "screenshot_s3_key": screenshot_s3_key,
                },
            },
            screenshot_s3_key=screenshot_s3_key,
            permit_id=permit.id,
            vehicle_id=permit.vehicle_id,
            # Keeps the fingerprint/title stable relative to the pre-existing
            # direct `report_permit_failure_to_linear` call this replaced,
            # which always used this operation label for the scheduled path.
            operation="Scheduled permit automation",
        )
    except Exception as exc:  # noqa: BLE001 — reporting must not break the alert
        logger.warning("permit_failure_linear_report_skipped", error=str(exc))

    return task
