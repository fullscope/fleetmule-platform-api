"""Tier 1 — Deterministic automation task runner."""

from datetime import UTC, datetime, timedelta

import structlog
from celery.exceptions import SoftTimeLimitExceeded
from fleetmule_core.models.scheduled_task import ScheduledTaskType

from src.workers.async_bridge import get_async_db, run_async
from src.workers.celery_app import app

logger = structlog.get_logger()

# A run in "running" status older than this many seconds is considered a zombie
# (worker was killed mid-execution). Must be greater than task time_limit (300s).
_ZOMBIE_THRESHOLD_SECONDS = 360


def _ensure_utc(dt: datetime) -> datetime:
    """Attach UTC tzinfo to naive datetimes; pass-through aware ones."""
    return dt.replace(tzinfo=UTC) if dt.tzinfo is None else dt


@app.task(
    name="src.workers.tasks.automation_runner.execute_automation",
    soft_time_limit=240,
    time_limit=300,
    # Only retry on SoftTimeLimitExceeded — hard kills (SIGKILL) are handled
    # by the zombie-run reclaim path in the idempotency guard on re-dispatch.
    # Exception is NOT listed here because a generic retry with the same run_id
    # would immediately bail on the idempotency guard (status=running).
    # Instead, errors are written to the run record and the scheduler creates
    # a fresh run on the next poll.
    dont_autoretry_for=(Exception,),
    max_retries=0,
    acks_late=True,
    reject_on_worker_lost=True,
)
def execute_automation(task_id: int, run_id: int):
    """Execute a deterministic (Tier 1) automation."""
    try:
        run_async(_execute_automation_async(task_id, run_id))
    except SoftTimeLimitExceeded:
        # SoftTimeLimitExceeded is raised in the sync wrapper, interrupting
        # run_until_complete before the async exception handler can write
        # status=failed. Mark the run as timed-out now, then re-raise so
        # Celery records the task as failed (not retried).
        run_async(_mark_run_timeout(run_id))
        raise


async def _execute_automation_async(task_id: int, run_id: int):
    from fleetmule_core.models.scheduled_task import (
        RunStatus,
        ScheduledTask,
        ScheduledTaskRun,
    )
    from sqlalchemy import text

    async with get_async_db() as db:
        task = await db.get(ScheduledTask, task_id)

        if not task:
            logger.error(
                "automation_runner_missing_records",
                task_id=task_id,
                run_id=run_id,
            )
            return

        # Idempotency guard — use SELECT FOR UPDATE SKIP LOCKED to prevent
        # a redelivered Celery task from re-executing an already-running or
        # completed run (e.g. after SIGTERM on a rolling deploy).
        try:
            row = await db.execute(
                text(
                    "SELECT status FROM scheduled_task_runs "
                    "WHERE id = :run_id FOR UPDATE SKIP LOCKED"
                ),
                {"run_id": run_id},
            )
            result_row = row.fetchone()
        except Exception:
            # SQLite (tests) doesn't support FOR UPDATE SKIP LOCKED — fall back
            # to a plain read so tests still exercise the rest of the function.
            # Roll back any aborted transaction first so subsequent queries
            # don't raise InFailedSQLTransactionError on asyncpg.
            await db.rollback()
            # Re-fetch task after rollback: rollback() expires ALL in-session
            # objects regardless of expire_on_commit. Reading an expired attribute
            # (e.g. task.task_type) in an async context raises MissingGreenlet.
            task = await db.get(ScheduledTask, task_id)
            if task is None:
                logger.error(
                    "automation_runner_missing_records",
                    task_id=task_id,
                    run_id=run_id,
                )
                return
            run_obj = await db.get(ScheduledTaskRun, run_id)
            result_row = (run_obj.status,) if run_obj else None

        if result_row is None:
            # Row is locked by another worker or doesn't exist — skip
            logger.info(
                "automation_runner_run_locked_or_missing",
                task_id=task_id,
                run_id=run_id,
            )
            return

        current_status = result_row[0]

        if current_status == RunStatus.success:
            # Already completed successfully — skip.
            logger.info(
                "automation_runner_run_already_processed",
                task_id=task_id,
                run_id=run_id,
                status=current_status,
            )
            return

        run = await db.get(ScheduledTaskRun, run_id)
        if not run:
            logger.error(
                "automation_runner_missing_records",
                task_id=task_id,
                run_id=run_id,
            )
            return

        if current_status == RunStatus.running:
            # Could be a live worker or a zombie left by a killed ECS task.
            # Reclaim the run if it has been stuck longer than the hard time limit.
            elapsed = (
                (datetime.now(UTC) - _ensure_utc(run.started_at)).total_seconds()
                if run.started_at
                else _ZOMBIE_THRESHOLD_SECONDS + 1
            )
            if elapsed < _ZOMBIE_THRESHOLD_SECONDS:
                # Another worker appears to be actively executing — skip.
                logger.info(
                    "automation_runner_run_locked_active",
                    task_id=task_id,
                    run_id=run_id,
                    elapsed_s=int(elapsed),
                )
                return
            # Zombie run — reclaim it as failed so we can re-execute.
            logger.warning(
                "automation_runner_run_zombie_reclaimed",
                task_id=task_id,
                run_id=run_id,
                elapsed_s=int(elapsed),
            )
            run.status = RunStatus.failed
            run.finished_at = datetime.now(UTC)
            run.error_message = (
                f"Auto-reclaimed: worker was killed after {int(elapsed)}s "
                "(ECS task replaced or OOM). Re-executing now."
            )
            db.add(run)
            await db.commit()
            # Fall through to re-execute below

        if current_status == RunStatus.failed:
            # Previously failed — re-execute (e.g. manual retry via Trigger Now).
            logger.info(
                "automation_runner_run_retrying",
                task_id=task_id,
                run_id=run_id,
            )

        run.status = RunStatus.running
        run.started_at = datetime.now(UTC)
        db.add(run)
        await db.commit()

        try:
            handler = AUTOMATION_HANDLERS.get(task.task_type)
            if not handler:
                raise ValueError(f"No handler for task type: {task.task_type}")

            result = await handler(db, task, run)

            run.status = RunStatus.success
            run.output_text = result.get("output_text", "")
            run.output_data = result.get("output_data")

        except Exception as exc:
            logger.error(
                "automation_runner_error",
                task_id=task_id,
                run_id=run_id,
                exc_info=True,
            )
            # Roll back any partial writes from the failed handler before
            # writing the failure status — asyncpg leaves the session in a
            # broken state after any DB error and every subsequent query will
            # raise InFailedSQLTransactionError until an explicit ROLLBACK.
            error_message = str(exc)
            await db.rollback()
            # Re-fetch run and task after rollback: SQLAlchemy expires ALL
            # in-session objects on rollback() regardless of expire_on_commit.
            # Reading an expired attribute (e.g. run.started_at) in an async
            # context raises MissingGreenlet — the root cause of the stuck-run
            # bug.  Fresh fetches guarantee clean, non-expired objects.
            run = await db.get(ScheduledTaskRun, run_id)
            task = await db.get(ScheduledTask, task_id)
            if run is None:
                logger.error(
                    "automation_runner_run_missing_after_rollback",
                    task_id=task_id,
                    run_id=run_id,
                )
                return
            run.status = RunStatus.failed
            run.error_message = error_message

        run.finished_at = datetime.now(UTC)
        started = run.started_at  # read once — safe on the freshly-fetched object
        if started:
            run.duration_ms = int(
                (run.finished_at - _ensure_utc(started)).total_seconds() * 1000
            )

        try:
            db.add(run)
            await db.commit()

            # Update task stats (task may be None if re-fetch failed above)
            if task is not None:
                task.last_run_at = started
                task.run_count = (task.run_count or 0) + 1
                db.add(task)
                await db.commit()
        except Exception:
            # A commit failure here (e.g. a serialisation error or connection
            # drop) must not leave the session permanently broken.  Roll back
            # so the context-manager can close cleanly, then re-raise so
            # Celery marks the task as failed.
            logger.error(
                "automation_runner_commit_error",
                task_id=task_id,
                run_id=run_id,
                exc_info=True,
            )
            await db.rollback()
            raise

        # Deliver output if successful
        if run.status == RunStatus.success:
            try:
                from fleetmule_core.services.tasks_service import deliver_output

                await deliver_output(db, task, run)
            except Exception:
                logger.error(
                    "automation_delivery_error",
                    task_id=task_id,
                    run_id=run_id,
                    exc_info=True,
                )


@app.task(
    name="src.workers.tasks.automation_runner.reap_zombie_runs",
    soft_time_limit=60,
    time_limit=90,
    max_retries=0,
)
def reap_zombie_runs():
    """Periodic beat task: reset runs stuck in 'running' for > time_limit seconds.

    Workers killed with SIGKILL (OOM, ECS replace) cannot write their own
    failure status. This task catches those orphans every 5 minutes and marks
    them as 'failed' so they appear correctly in the UI and don't block future
    runs via the idempotency guard.
    """
    run_async(_reap_zombie_runs_async())


async def _reap_zombie_runs_async() -> None:
    from sqlalchemy import text

    cutoff = datetime.now(UTC) - timedelta(seconds=_ZOMBIE_THRESHOLD_SECONDS)

    async with get_async_db() as db:
        result = await db.execute(
            text(
                "UPDATE scheduled_task_runs "
                "SET status = 'failed', "
                "    finished_at = NOW(), "
                "    error_message = 'Auto-reclaimed by zombie reaper: worker killed before completion' "
                "WHERE status = 'running' "
                "  AND (started_at IS NULL OR started_at < :cutoff) "
                "RETURNING id"
            ),
            {"cutoff": cutoff},
        )
        reaped_ids = [row[0] for row in result.fetchall()]
        if reaped_ids:
            await db.commit()
            logger.warning(
                "automation_runner_zombie_runs_reaped",
                count=len(reaped_ids),
                run_ids=reaped_ids,
            )


async def _mark_run_timeout(run_id: int) -> None:
    """Best-effort: mark a run as timed-out after SoftTimeLimitExceeded."""
    from fleetmule_core.models.scheduled_task import RunStatus, ScheduledTaskRun

    try:
        async with get_async_db() as db:
            run = await db.get(ScheduledTaskRun, run_id)
            if run and run.status == RunStatus.running:
                run.status = RunStatus.timeout
                run.finished_at = datetime.now(UTC)
                run.error_message = "Timed out: exceeded 240s soft limit"
                if run.started_at:
                    run.duration_ms = int(
                        (run.finished_at - _ensure_utc(run.started_at)).total_seconds()
                        * 1000
                    )
                db.add(run)
                await db.commit()
                logger.warning(
                    "automation_runner_run_timed_out",
                    run_id=run_id,
                )
    except Exception:
        logger.error(
            "automation_runner_timeout_mark_failed",
            run_id=run_id,
            exc_info=True,
        )


# ---------------------------------------------------------------------------
# Automation Handlers
# ---------------------------------------------------------------------------


async def _handle_compliance_scan(db, task, _run):
    """Handle compliance_scan for both system and custom tasks.

    System tasks: run the actual scan to generate/update Alert records.
    Custom tasks: read existing alerts and build a delivery report.
    """
    if task.is_system:
        return await _compliance_scan_system(db, task)
    return await _compliance_scan_report(db, task)


async def _compliance_scan_system(db, task):
    """System task: run the compliance scan engine."""
    from fleetmule_core.services.compliance_service import generate_client_alerts

    scan_result = await generate_client_alerts(task.client_id, db)

    return {
        "output_text": (
            f"Compliance scan complete. "
            f"Generated: {scan_result['generated']}, "
            f"Updated: {scan_result['updated']}, "
            f"Resolved: {scan_result['auto_resolved']}, "
            f"Active: {scan_result['total_active']}."
        ),
        "output_data": scan_result,
    }


async def _compliance_scan_report(db, task):
    """Custom task: read existing alerts and build a report for delivery."""
    from fleetmule_core.models.carrier import Alert, AlertStatus
    from sqlmodel import select

    stmt = select(Alert).where(
        Alert.client_id == task.client_id,
        Alert.status == AlertStatus.active,
    )
    result = await db.exec(stmt)
    active_alerts = result.all()
    alert_count = len(active_alerts)

    by_category: dict[str, int] = {}
    by_severity: dict[str, int] = {}
    top_items: list[dict] = []

    for alert in active_alerts:
        cat = (
            alert.category.value
            if hasattr(alert.category, "value")
            else str(alert.category)
        )
        sev = (
            alert.severity.value
            if hasattr(alert.severity, "value")
            else str(alert.severity)
        )
        by_category[cat] = by_category.get(cat, 0) + 1
        by_severity[sev] = by_severity.get(sev, 0) + 1
        top_items.append(
            {
                "category": cat,
                "severity": sev,
                "title": alert.title,
                "entity_name": alert.entity_name,
                "due_date": (
                    str(alert.due_date.date())
                    if alert.due_date and hasattr(alert.due_date, "date")
                    else str(alert.due_date)
                    if alert.due_date
                    else None
                ),
            }
        )

    severity_order = {"critical": 0, "warning": 1, "info": 2}
    top_items.sort(key=lambda x: severity_order.get(x["severity"], 3))

    lines = [
        f"Compliance scan report. {alert_count} active alert(s) for this carrier.",
    ]
    if by_severity:
        lines.append("\nBy severity:")
        for sev in ["critical", "warning", "info"]:
            if sev in by_severity:
                lines.append(f"  {sev.upper()}: {by_severity[sev]}")
    if by_category:
        lines.append("\nBy category:")
        for cat, count in sorted(by_category.items()):
            lines.append(f"  {cat}: {count}")
    if top_items:
        lines.append("\nTop alerts (up to 10):")
        for item in top_items[:10]:
            due = f" (due {item['due_date']})" if item["due_date"] else ""
            name_part = f" — {item['entity_name']}" if item["entity_name"] else ""
            lines.append(
                f"  [{item['severity'].upper()}] {item['title']}{name_part}{due}"
            )

    return {
        "output_text": "\n".join(lines),
        "output_data": {
            "active_alerts": alert_count,
            "by_category": by_category,
            "by_severity": by_severity,
            "items": top_items,
        },
    }


async def _handle_expiration_reminder(db, task, _run):
    """Scan all expiry date fields across drivers, vehicles, and documents."""
    from fleetmule_core.models.carrier import Carrier as Client
    from fleetmule_core.models.document import (
        DocumentStatus,
        EntityDocument,
        EntityType,
    )
    from fleetmule_core.models.driver import Driver, Vehicle
    from sqlmodel import select

    config = task.config or {}
    days_ahead = config.get("days_ahead", 30)
    now = datetime.now(UTC)
    cutoff = now + timedelta(days=days_ahead)
    warning_cutoff = now + timedelta(days=7)

    expiring_items = []

    # Fetch all non-archived drivers for this client (used for CDL expiry check
    # and for building name lookup dict for document entity labels)
    stmt = select(Driver).where(
        Driver.client_id == task.client_id,
        Driver.archived_at.is_(None),
    )
    result = await db.exec(stmt)
    all_drivers = result.all()

    # --- Drivers: license_expiry ---
    for driver in all_drivers:
        expiry = driver.license_expiry
        if expiry is None:
            continue
        expiry = _ensure_utc(expiry)
        if expiry > cutoff:
            continue
        if expiry < now:
            urgency = "expired"
        elif expiry < warning_cutoff:
            urgency = "critical"
        else:
            urgency = "warning"
        expiring_items.append(
            {
                "entity": f"Driver: {driver.first_name} {driver.last_name}",
                "field": "CDL License",
                "expiry": str(expiry.date())
                if hasattr(expiry, "date")
                else str(expiry),
                "urgency": urgency,
                "days_until": (expiry - now).days,
            }
        )

    # --- Vehicles: registration_expiry and inspection_expiry ---
    stmt = select(Vehicle).where(
        Vehicle.client_id == task.client_id,
        Vehicle.archived_at.is_(None),
    )
    result = await db.exec(stmt)
    all_vehicles = result.all()

    for vehicle in all_vehicles:
        label = vehicle.unit_number or vehicle.vin or f"ID {vehicle.id}"
        for field_name, field_label in [
            ("registration_expiry", "Registration"),
            ("inspection_expiry", "Annual Inspection"),
        ]:
            expiry = getattr(vehicle, field_name)
            if expiry is None:
                continue
            expiry = _ensure_utc(expiry)
            if expiry > cutoff:
                continue
            if expiry < now:
                urgency = "expired"
            elif expiry < warning_cutoff:
                urgency = "critical"
            else:
                urgency = "warning"
            expiring_items.append(
                {
                    "entity": f"Vehicle: {label}",
                    "field": field_label,
                    "expiry": str(expiry.date())
                    if hasattr(expiry, "date")
                    else str(expiry),
                    "urgency": urgency,
                    "days_until": (expiry - now).days,
                }
            )

    # Build name lookup dicts for document entity labels
    driver_names = {d.id: f"{d.first_name} {d.last_name}" for d in all_drivers}
    vehicle_labels = {
        v.id: v.unit_number or v.vin or f"ID {v.id}" for v in all_vehicles
    }

    # Fetch client name for carrier-level document labels
    client_obj = await db.get(Client, task.client_id)
    client_name = client_obj.name if client_obj else f"ID {task.client_id}"

    # --- Entity documents: expiry_date (only valid/pending_review) ---
    # Exclude rejected/expired docs — they are already known-bad and alerting
    # on their expiry date is noise.
    stmt = select(EntityDocument).where(
        EntityDocument.client_id == task.client_id,
        EntityDocument.expiry_date.isnot(None),
        EntityDocument.expiry_date <= cutoff,
        EntityDocument.status.in_(
            [DocumentStatus.valid, DocumentStatus.pending_review]
        ),
    )
    result = await db.exec(stmt)
    for doc in result.all():
        expiry = _ensure_utc(doc.expiry_date)
        if expiry < now:
            urgency = "expired"
            # Auto-transition document status
            if doc.status != DocumentStatus.expired:
                doc.status = DocumentStatus.expired
                db.add(doc)
        elif expiry < warning_cutoff:
            urgency = "critical"
        else:
            urgency = "warning"

        # Resolve entity name from pre-fetched lookup dicts
        if doc.entity_type in (
            EntityType.driver.value,
            EntityType.candidate.value,
            "driver",
            "candidate",
        ):
            name = driver_names.get(doc.entity_id, f"ID {doc.entity_id}")
            if doc.entity_type in (EntityType.candidate.value, "candidate"):
                entity_label = f"Candidate: {name}"
            else:
                entity_label = f"Driver: {name}"
        elif doc.entity_type in (EntityType.vehicle.value, "vehicle"):
            entity_label = (
                f"Vehicle: {vehicle_labels.get(doc.entity_id, f'ID {doc.entity_id}')}"
            )
        elif doc.entity_type in (EntityType.carrier.value, "carrier"):
            entity_label = f"Carrier: {client_name}"
        else:
            entity_label = f"{doc.entity_type}: ID {doc.entity_id}"

        expiring_items.append(
            {
                "entity": entity_label,
                "field": str(doc.document_type),
                "expiry": str(expiry.date())
                if hasattr(expiry, "date")
                else str(expiry),
                "urgency": urgency,
                "days_until": (expiry - now).days,
            }
        )

    await db.commit()

    # Sort: expired first, then critical, then warning
    urgency_order = {"expired": 0, "critical": 1, "warning": 2}
    expiring_items.sort(key=lambda x: urgency_order.get(x["urgency"], 3))

    expired_count = sum(1 for i in expiring_items if i["urgency"] == "expired")
    critical_count = sum(1 for i in expiring_items if i["urgency"] == "critical")
    warning_count = sum(1 for i in expiring_items if i["urgency"] == "warning")

    lines = [f"Expiration Report ({len(expiring_items)} items found):\n"]
    if expired_count:
        lines.append(f"EXPIRED ({expired_count}):")
        for item in expiring_items:
            if item["urgency"] == "expired":
                lines.append(
                    f"  - {item['entity']} — {item['field']} expired {item['expiry']} ({abs(item['days_until'])}d overdue)"
                )
    if critical_count:
        lines.append(f"\nEXPIRING WITHIN 7 DAYS ({critical_count}):")
        for item in expiring_items:
            if item["urgency"] == "critical":
                lines.append(
                    f"  - {item['entity']} — {item['field']} expires {item['expiry']} ({item['days_until']}d)"
                )
    if warning_count:
        lines.append(f"\nEXPIRING WITHIN {days_ahead} DAYS ({warning_count}):")
        for item in expiring_items:
            if item["urgency"] == "warning":
                lines.append(
                    f"  - {item['entity']} — {item['field']} expires {item['expiry']} ({item['days_until']}d)"
                )
    if not expiring_items:
        lines.append("No expiring items found.")

    return {
        "output_text": "\n".join(lines),
        "output_data": {
            "expired": expired_count,
            "critical": critical_count,
            "warning": warning_count,
            "items": expiring_items,
        },
    }


async def _handle_inactive_candidate_followup(db, task, _run):
    """Find candidates with no recent activity and optionally auto-archive stale ones."""
    from fleetmule_core.models.carrier import Activity
    from fleetmule_core.models.driver import Driver, LifecycleStage
    from sqlmodel import func, select

    config = task.config or {}
    inactive_hours = config.get("inactive_hours", 24)
    archive_after_hours = config.get("archive_after_hours", 72)

    now = datetime.now(UTC)
    inactive_cutoff = now - timedelta(hours=inactive_hours)
    archive_cutoff = now - timedelta(hours=archive_after_hours)

    # Pipeline stages considered "early" (candidates still being worked)
    early_stages = [
        LifecycleStage.lead,
        LifecycleStage.screening,
        LifecycleStage.background_check,
    ]

    stmt = select(Driver).where(
        Driver.client_id == task.client_id,
        Driver.archived_at.is_(None),
        Driver.lifecycle_stage.in_(early_stages),
    )
    result = await db.exec(stmt)
    candidates = result.all()

    if not candidates:
        return {
            "output_text": "No early-pipeline candidates found.",
            "output_data": {"inactive": [], "archived": []},
        }

    candidate_ids = [c.id for c in candidates]

    # Fetch latest Activity.created_at per driver entity_id for entity_type="driver"
    latest_activity_stmt = (
        select(Activity.entity_id, func.max(Activity.created_at).label("last_activity"))
        .where(
            Activity.client_id == task.client_id,
            Activity.entity_type == "driver",
            Activity.entity_id.in_(candidate_ids),
        )
        .group_by(Activity.entity_id)
    )
    activity_result = await db.exec(latest_activity_stmt)
    activity_map: dict[int, datetime] = {
        row.entity_id: row.last_activity for row in activity_result.all()
    }

    inactive_list = []
    archived_list = []

    for driver in candidates:
        last_activity = activity_map.get(driver.id)

        # Determine "last seen" — use Activity timestamp if present, else driver created_at
        last_seen = last_activity if last_activity is not None else driver.created_at

        # Ensure both datetimes are timezone-aware for comparison
        if last_seen is not None and last_seen.tzinfo is None:
            last_seen = last_seen.replace(tzinfo=UTC)

        if last_seen is None or last_seen > inactive_cutoff:
            # Still active — skip
            continue

        hours_inactive = int((now - last_seen).total_seconds() / 3600)

        if last_seen <= archive_cutoff:
            # Auto-archive
            driver.archived_at = now
            driver.archived_reason = f"Auto-archived: no activity for {hours_inactive}h"
            db.add(driver)
            archived_list.append(
                {
                    "driver_id": driver.id,
                    "name": f"{driver.first_name} {driver.last_name}",
                    "stage": driver.lifecycle_stage.value
                    if hasattr(driver.lifecycle_stage, "value")
                    else str(driver.lifecycle_stage),
                    "hours_inactive": hours_inactive,
                }
            )
        else:
            inactive_list.append(
                {
                    "driver_id": driver.id,
                    "name": f"{driver.first_name} {driver.last_name}",
                    "stage": driver.lifecycle_stage.value
                    if hasattr(driver.lifecycle_stage, "value")
                    else str(driver.lifecycle_stage),
                    "hours_inactive": hours_inactive,
                }
            )

    if archived_list:
        await db.commit()

    lines = [
        "Inactive Candidate Follow-up Report:\n",
        f"Inactive threshold: {inactive_hours}h | Auto-archive threshold: {archive_after_hours}h\n",
    ]
    if inactive_list:
        lines.append(f"INACTIVE — needs follow-up ({len(inactive_list)}):")
        for c in inactive_list:
            lines.append(
                f"  - {c['name']} (stage: {c['stage']}, inactive {c['hours_inactive']}h)"
            )
    if archived_list:
        lines.append(f"\nAUTO-ARCHIVED ({len(archived_list)}):")
        for c in archived_list:
            lines.append(
                f"  - {c['name']} (stage: {c['stage']}, inactive {c['hours_inactive']}h)"
            )
    if not inactive_list and not archived_list:
        lines.append("All early-pipeline candidates have recent activity.")

    return {
        "output_text": "\n".join(lines),
        "output_data": {"inactive": inactive_list, "archived": archived_list},
    }


async def _handle_weekly_kpi_report(db, task, _run):
    """Aggregate fleet KPIs over the configured rolling period."""
    from fleetmule_core.models.document import EntityDocument
    from fleetmule_core.models.driver import Driver, LifecycleStage
    from fleetmule_core.models.driver_application import DriverApplication
    from sqlmodel import func, select

    config = task.config or {}
    days = config.get("days", 7)

    now = datetime.now(UTC)
    period_start = now - timedelta(days=days)

    # --- Drivers created in period ---
    stmt = select(func.count()).where(
        Driver.client_id == task.client_id,
        Driver.created_at >= period_start,
    )
    result = await db.exec(stmt)
    drivers_created = result.one()

    # --- Applications submitted in period ---
    # Join DriverApplication → Driver to scope by client_id
    stmt = (
        select(func.count())
        .select_from(DriverApplication)
        .join(Driver, Driver.id == DriverApplication.driver_id)
        .where(
            Driver.client_id == task.client_id,
            DriverApplication.submitted_at.isnot(None),
            DriverApplication.submitted_at >= period_start,
        )
    )
    result = await db.exec(stmt)
    applications_submitted = result.one()

    # --- Drivers moved to active stage in period ---
    # NOTE: Approximation — counts active drivers with updated_at in period.
    # May include drivers who were already active but had a profile update.
    stmt = select(func.count()).where(
        Driver.client_id == task.client_id,
        Driver.lifecycle_stage == LifecycleStage.active,
        Driver.updated_at.isnot(None),
        Driver.updated_at >= period_start,
    )
    result = await db.exec(stmt)
    drivers_activated = result.one()

    # --- Documents uploaded in period ---
    stmt = select(func.count()).where(
        EntityDocument.client_id == task.client_id,
        EntityDocument.created_at >= period_start,
    )
    result = await db.exec(stmt)
    documents_uploaded = result.one()

    # --- MVR results in period ---
    stmt = select(func.count()).where(
        Driver.client_id == task.client_id,
        Driver.mvr_result == "pass",
        Driver.mvr_completed_at.isnot(None),
        Driver.mvr_completed_at >= period_start,
    )
    result = await db.exec(stmt)
    mvr_pass = result.one()

    stmt = select(func.count()).where(
        Driver.client_id == task.client_id,
        Driver.mvr_result == "fail",
        Driver.mvr_completed_at.isnot(None),
        Driver.mvr_completed_at >= period_start,
    )
    result = await db.exec(stmt)
    mvr_fail = result.one()

    output_data = {
        "period_days": days,
        "drivers_created": drivers_created,
        "applications_submitted": applications_submitted,
        "drivers_activated": drivers_activated,
        "documents_uploaded": documents_uploaded,
        "mvr_pass": mvr_pass,
        "mvr_fail": mvr_fail,
    }

    lines = [
        f"Weekly KPI Report — Last {days} Days\n",
        f"  New drivers added:         {drivers_created}",
        f"  Applications submitted:    {applications_submitted}",
        f"  Drivers moved to active:   {drivers_activated}",
        f"  Documents uploaded:        {documents_uploaded}",
        f"  MVR results — Pass:        {mvr_pass}",
        f"  MVR results — Fail:        {mvr_fail}",
    ]

    return {
        "output_text": "\n".join(lines),
        "output_data": output_data,
    }


async def _handle_missing_documents_check(db, task, _run):
    """Find active drivers and vehicles missing required document types."""
    from fleetmule_core.models.document import (
        DocumentStatus,
        EntityDocument,
        EntityType,
    )
    from fleetmule_core.models.driver import Driver, LifecycleStage, Vehicle
    from sqlmodel import select

    # Required document types per entity class
    REQUIRED_DRIVER_DOCS = ["CDL", "Medical Card"]
    REQUIRED_VEHICLE_DOCS = ["Vehicle Registration", "Insurance Certificate"]

    missing_report = []

    # --- Active drivers ---
    stmt = select(Driver).where(
        Driver.client_id == task.client_id,
        Driver.archived_at.is_(None),
        Driver.lifecycle_stage == LifecycleStage.active,
    )
    result = await db.exec(stmt)
    active_drivers = result.all()

    for driver in active_drivers:
        # Fetch document_types already uploaded for this driver (valid or pending_review only)
        doc_stmt = select(EntityDocument.document_type).where(
            EntityDocument.client_id == task.client_id,
            EntityDocument.entity_type == EntityType.driver,
            EntityDocument.entity_id == driver.id,
            EntityDocument.status.in_(
                [DocumentStatus.valid, DocumentStatus.pending_review]
            ),
        )
        doc_result = await db.exec(doc_stmt)
        uploaded_types = set(doc_result.all())

        missing_types = [dt for dt in REQUIRED_DRIVER_DOCS if dt not in uploaded_types]
        if missing_types:
            missing_report.append(
                {
                    "entity": f"Driver: {driver.first_name} {driver.last_name}",
                    "entity_type": "driver",
                    "entity_id": driver.id,
                    "missing_documents": missing_types,
                }
            )

    # --- Active vehicles ---
    stmt = select(Vehicle).where(
        Vehicle.client_id == task.client_id,
        Vehicle.archived_at.is_(None),
    )
    result = await db.exec(stmt)
    active_vehicles = result.all()

    for vehicle in active_vehicles:
        label = vehicle.unit_number or vehicle.vin or f"ID {vehicle.id}"
        doc_stmt = select(EntityDocument.document_type).where(
            EntityDocument.client_id == task.client_id,
            EntityDocument.entity_type == EntityType.vehicle,
            EntityDocument.entity_id == vehicle.id,
            EntityDocument.status.in_(
                [DocumentStatus.valid, DocumentStatus.pending_review]
            ),
        )
        doc_result = await db.exec(doc_stmt)
        uploaded_types = set(doc_result.all())

        missing_types = [dt for dt in REQUIRED_VEHICLE_DOCS if dt not in uploaded_types]
        if missing_types:
            missing_report.append(
                {
                    "entity": f"Vehicle: {label}",
                    "entity_type": "vehicle",
                    "entity_id": vehicle.id,
                    "missing_documents": missing_types,
                }
            )

    lines = [f"Missing Documents Report ({len(missing_report)} entities with gaps):\n"]
    if missing_report:
        for entry in missing_report:
            docs_str = ", ".join(entry["missing_documents"])
            lines.append(f"  - {entry['entity']}: missing {docs_str}")
    else:
        lines.append("All active drivers and vehicles have required documents on file.")

    return {
        "output_text": "\n".join(lines),
        "output_data": {
            "missing": missing_report,
            "total_with_gaps": len(missing_report),
        },
    }


async def _handle_fmcsa_auto_sync(db, task, _run):
    """System task: sync FMCSA data for the client."""
    from fleetmule_core.integrations.fmcsa import get_socrata_service
    from fleetmule_core.models.carrier import Carrier as Client
    from fleetmule_core.services import fleet_service

    client_obj = await Client.find(db, task.client_id)
    if not client_obj or not client_obj.usdot_number:
        return {
            "output_text": "Skipped: client has no USDOT number configured.",
            "output_data": {"status": "skipped", "reason": "no_usdot"},
        }

    service = get_socrata_service()
    result = await service.sync_all(
        task.client_id,
        client_obj.usdot_number,
        db,
        link_fn=fleet_service.link_inspections_for_client,
    )

    # Build summary
    insp_count = result.get("inspections", {}).get("records_upserted", 0)
    viol_count = result.get("violations", {}).get("records_upserted", 0)
    crash_count = result.get("crashes", {}).get("records_upserted", 0)
    linking = result.get("linking", {})
    driver_linked = linking.get("driver_linked", 0)
    vehicle_linked = linking.get("vehicle_linked", 0)

    errors = [k for k, v in result.items() if isinstance(v, dict) and "error" in v]
    status_str = "partial" if errors else "success"

    output_text = (
        f"FMCSA sync {status_str}. "
        f"Inspections: {insp_count}, Violations: {viol_count}, Crashes: {crash_count}. "
        f"Linked: {driver_linked} drivers, {vehicle_linked} vehicles."
    )
    if errors:
        output_text += f" Errors in: {', '.join(errors)}."

    return {
        "output_text": output_text,
        "output_data": result,
    }


# Handler registry — maps ScheduledTaskType to async handler functions
AUTOMATION_HANDLERS = {
    ScheduledTaskType.compliance_scan: _handle_compliance_scan,
    ScheduledTaskType.fmcsa_auto_sync: _handle_fmcsa_auto_sync,
    ScheduledTaskType.expiration_reminder: _handle_expiration_reminder,
    ScheduledTaskType.inactive_candidate_followup: _handle_inactive_candidate_followup,
    ScheduledTaskType.weekly_kpi_report: _handle_weekly_kpi_report,
    ScheduledTaskType.missing_documents_check: _handle_missing_documents_check,
}
