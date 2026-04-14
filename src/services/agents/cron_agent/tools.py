"""Tools for the cron agent — read-only data fetchers and output senders."""

from __future__ import annotations

import structlog
from pydantic_ai import RunContext

from .deps import CronAgentDeps
from .tool_registry import register_tool

logger = structlog.get_logger(__name__)


# ---------------------------------------------------------------------------
# Data tools (read-only)
# ---------------------------------------------------------------------------


@register_tool(
    "list_drivers",
    "List all active drivers with status, CDL expiry, and drug test info",
    "data",
)
async def list_drivers(ctx: RunContext[CronAgentDeps]) -> str:
    """List all non-archived drivers for the client."""
    from fleetmule_core.models.driver import Driver
    from sqlmodel import select

    stmt = select(Driver).where(
        Driver.client_id == ctx.deps.client_id,
        Driver.archived_at.is_(None),
    )
    result = await ctx.deps.db.exec(stmt)
    drivers = result.all()

    if not drivers:
        return "No drivers found."

    lines = []
    for d in drivers:
        license_exp = d.license_expiry.date() if d.license_expiry else "N/A"
        hire_date = d.date_of_hire.date() if d.date_of_hire else "N/A"
        lines.append(
            f"- ID: {d.id} | {d.first_name} {d.last_name} | {d.email or 'N/A'} | {d.phone or 'N/A'}\n"
            f"  Status: {d.status} | Stage: {d.lifecycle_stage} | Type: {d.driver_type or 'N/A'}\n"
            f"  CDL: {d.license_number or 'N/A'} ({d.license_state or 'N/A'}) Class: {d.license_class or 'N/A'} | Exp: {license_exp}\n"
            f"  Screening: Drug={d.drug_test_status or 'N/A'} | BG={d.checkr_background_status or 'N/A'} | MVR={d.mvr_status or 'N/A'}({d.mvr_result or 'N/A'}) | CH={d.clearinghouse_status or 'N/A'} | PSP={d.psp_status or 'N/A'}({d.psp_result or 'N/A'})\n"
            f"  Onboarding: Orient={d.orientation_status or 'N/A'} | Road={d.road_test_status or 'N/A'} | Contract={d.contract_status or 'N/A'} | App={d.application_status or 'N/A'}({d.application_progress or 0}%)\n"
            f"  Source: {d.source or 'N/A'} | Hired: {hire_date}"
        )
    return f"Drivers ({len(drivers)}):\n" + "\n".join(lines)


@register_tool(
    "list_vehicles",
    "List all active vehicles with unit number, type, status, registration and inspection expiry",
    "data",
)
async def list_vehicles(ctx: RunContext[CronAgentDeps]) -> str:
    """List all non-archived vehicles for the client."""
    from fleetmule_core.models.driver import Vehicle
    from sqlmodel import select

    stmt = select(Vehicle).where(
        Vehicle.client_id == ctx.deps.client_id,
        Vehicle.archived_at.is_(None),
    )
    result = await ctx.deps.db.exec(stmt)
    vehicles = result.all()

    if not vehicles:
        return "No vehicles found."

    lines = []
    for v in vehicles:
        reg_expiry = v.registration_expiry.date() if v.registration_expiry else "N/A"
        insp_expiry = v.inspection_expiry.date() if v.inspection_expiry else "N/A"
        lines.append(
            f"- ID: {v.id} | Unit: {v.unit_number} | {v.year or ''} {v.make or ''} {v.model or ''} | VIN: {v.vin or 'N/A'}\n"
            f"  Type: {v.type} | Status: {v.status} | Plate: {v.license_plate or 'N/A'} ({v.license_plate_state or ''})\n"
            f"  Odometer: {v.odometer_miles or 'N/A'} mi | Reg Exp: {reg_expiry} | Insp Exp: {insp_expiry}"
        )
    return f"Vehicles ({len(vehicles)}):\n" + "\n".join(lines)


@register_tool(
    "get_driver_details",
    "Get detailed information for a single driver including all screening statuses",
    "data",
)
async def get_driver_details(ctx: RunContext[CronAgentDeps], driver_id: int) -> str:
    """Return full details for a single driver scoped to the client."""
    from fleetmule_core.models.driver import Driver

    driver = await ctx.deps.db.get(Driver, driver_id)
    if not driver or driver.client_id != ctx.deps.client_id:
        return f"Driver with ID {driver_id} not found."

    return (
        f"Driver: {driver.first_name} {driver.last_name} (ID: {driver.id})\n"
        f"  Status: {driver.status} | Stage: {driver.lifecycle_stage}\n"
        f"  Email: {driver.email or 'N/A'} | Phone: {driver.phone or 'N/A'}\n"
        f"  CDL: {driver.license_number or 'N/A'} ({driver.license_state or 'N/A'}) "
        f"Class: {driver.license_class or 'N/A'} | "
        f"Expiry: {driver.license_expiry.date() if driver.license_expiry else 'N/A'}\n"
        f"  Drug Test: {driver.drug_test_status or 'N/A'}\n"
        f"  Orientation: {driver.orientation_status or 'N/A'}\n"
        f"  Road Test: {driver.road_test_status or 'N/A'}\n"
        f"  Contract: {driver.contract_status or 'N/A'}\n"
        f"  Background Check: {driver.checkr_background_status or 'N/A'} "
        f"({driver.checkr_background_result or 'N/A'})\n"
        f"  MVR: {driver.mvr_status or 'N/A'} ({driver.mvr_result or 'N/A'})\n"
        f"  Clearinghouse: {driver.clearinghouse_status or 'N/A'}\n"
        f"  PSP: {driver.psp_status or 'N/A'} ({driver.psp_result or 'N/A'})\n"
        f"  Application: {driver.application_status or 'N/A'} "
        f"({driver.application_progress}%)\n"
        f"  Date of Hire: {driver.date_of_hire.date() if driver.date_of_hire else 'N/A'}"
    )


@register_tool(
    "get_expiring_documents",
    "Get entity documents expiring within the specified number of days",
    "data",
)
async def get_expiring_documents(
    ctx: RunContext[CronAgentDeps], days_ahead: int = 30
) -> str:
    """Return documents expiring within days_ahead days for the client."""
    from datetime import UTC, datetime, timedelta

    from fleetmule_core.models.document import EntityDocument
    from sqlmodel import select

    now = datetime.now(UTC)
    cutoff = now + timedelta(days=days_ahead)

    stmt = select(EntityDocument).where(
        EntityDocument.client_id == ctx.deps.client_id,
        EntityDocument.expiry_date.isnot(None),
        EntityDocument.expiry_date <= cutoff,
    )
    result = await ctx.deps.db.exec(stmt)
    docs = result.all()

    if not docs:
        return f"No documents expiring within {days_ahead} days."

    lines = []
    for doc in docs:
        expiry = doc.expiry_date
        expiry_str = expiry.date() if hasattr(expiry, "date") else str(expiry)
        status = "EXPIRED" if expiry < now else "EXPIRING"
        lines.append(
            f"- [{status}] Doc #{doc.id} | {doc.document_type} | Entity: {doc.entity_type} ID {doc.entity_id} | "
            f"Expiry: {expiry_str} | Status: {doc.status}"
        )

    return f"Expiring Documents ({len(docs)}) within {days_ahead} days:\n" + "\n".join(
        lines
    )


@register_tool(
    "get_active_alerts",
    "Get all active compliance alerts for the client",
    "data",
)
async def get_active_alerts(ctx: RunContext[CronAgentDeps]) -> str:
    """Return all alerts with status=active for the client."""
    from fleetmule_core.models.client import Alert, AlertStatus
    from sqlmodel import select

    stmt = select(Alert).where(
        Alert.client_id == ctx.deps.client_id,
        Alert.status == AlertStatus.active,
    )
    result = await ctx.deps.db.exec(stmt)
    alerts = result.all()

    if not alerts:
        return "No active alerts."

    lines = []
    for a in alerts:
        due_str = a.due_date.date() if a.due_date else "N/A"
        lines.append(
            f"- Alert #{a.id} | [{a.severity}] {a.category} | {a.title}\n"
            f"  Entity: {a.entity_type} ID {getattr(a, 'entity_id', 'N/A')} ({a.entity_name or ''}) | Due: {due_str}"
        )
    return f"Active Alerts ({len(alerts)}):\n" + "\n".join(lines)


@register_tool(
    "get_candidates_by_stage",
    "Get driver counts grouped by lifecycle stage for pipeline overview",
    "data",
)
async def get_candidates_by_stage(ctx: RunContext[CronAgentDeps]) -> str:
    """Return driver counts grouped by lifecycle_stage."""
    from collections import defaultdict

    from fleetmule_core.models.driver import Driver
    from sqlmodel import select

    stmt = select(Driver).where(
        Driver.client_id == ctx.deps.client_id,
        Driver.archived_at.is_(None),
    )
    result = await ctx.deps.db.exec(stmt)
    drivers = result.all()

    if not drivers:
        return "No drivers found."

    stage_counts: dict[str, int] = defaultdict(int)
    for d in drivers:
        stage_val = (
            d.lifecycle_stage.value
            if hasattr(d.lifecycle_stage, "value")
            else str(d.lifecycle_stage)
        )
        stage_counts[stage_val] += 1

    lines = [f"  {stage}: {count}" for stage, count in sorted(stage_counts.items())]
    return f"Drivers by Stage (total: {len(drivers)}):\n" + "\n".join(lines)


@register_tool(
    "get_inactive_candidates",
    "Get early-pipeline candidates with no updates in the specified number of hours",
    "data",
)
async def get_inactive_candidates(
    ctx: RunContext[CronAgentDeps], inactive_hours: int = 24
) -> str:
    """Return drivers in early pipeline stages with no recent updates."""
    from datetime import UTC, datetime, timedelta

    from fleetmule_core.models.driver import Driver, LifecycleStage
    from sqlmodel import select

    now = datetime.now(UTC)
    cutoff = now - timedelta(hours=inactive_hours)

    early_stages = [
        LifecycleStage.lead,
        LifecycleStage.screening,
        LifecycleStage.background_check,
    ]

    stmt = select(Driver).where(
        Driver.client_id == ctx.deps.client_id,
        Driver.archived_at.is_(None),
        Driver.lifecycle_stage.in_(early_stages),
    )
    result = await ctx.deps.db.exec(stmt)
    candidates = result.all()

    if not candidates:
        return "No early-pipeline candidates found."

    inactive = []
    for d in candidates:
        last_updated = d.updated_at or d.created_at
        if last_updated is not None and last_updated.tzinfo is None:
            last_updated = last_updated.replace(tzinfo=UTC)
        if last_updated is None or last_updated <= cutoff:
            hours_since = (
                int((now - last_updated).total_seconds() / 3600)
                if last_updated
                else None
            )
            stage_val = (
                d.lifecycle_stage.value
                if hasattr(d.lifecycle_stage, "value")
                else str(d.lifecycle_stage)
            )
            update_str = f"{hours_since}h ago" if hours_since is not None else "unknown"
            inactive.append(
                f"- ID: {d.id} | {d.first_name} {d.last_name} | {d.email or 'N/A'} | {d.phone or 'N/A'}\n"
                f"  Stage: {stage_val} | Status: {d.status} | Last update: {update_str}"
            )

    if not inactive:
        return (
            f"All early-pipeline candidates have been updated within {inactive_hours}h."
        )

    return (
        f"Inactive Candidates ({len(inactive)}) — no updates in {inactive_hours}h:\n"
        + "\n".join(inactive)
    )


@register_tool(
    "get_hiring_kpis",
    "Get aggregate hiring KPIs for the specified number of days",
    "data",
)
async def get_hiring_kpis(ctx: RunContext[CronAgentDeps], days: int = 7) -> str:
    """Return aggregate hiring metrics for the rolling period."""
    from datetime import UTC, datetime, timedelta

    from fleetmule_core.models.driver import Driver, LifecycleStage
    from sqlmodel import func, select

    now = datetime.now(UTC)
    period_start = now - timedelta(days=days)

    db = ctx.deps.db
    client_id = ctx.deps.client_id

    # Drivers created in period
    stmt = select(func.count()).where(
        Driver.client_id == client_id,
        Driver.created_at >= period_start,
    )
    result = await db.exec(stmt)
    drivers_created = result.one()

    # Drivers moved to active in period
    stmt = select(func.count()).where(
        Driver.client_id == client_id,
        Driver.lifecycle_stage == LifecycleStage.active,
        Driver.updated_at.isnot(None),
        Driver.updated_at >= period_start,
    )
    result = await db.exec(stmt)
    drivers_activated = result.one()

    # Drivers in pipeline (non-archived, early stages)
    early_stages = [
        LifecycleStage.lead,
        LifecycleStage.screening,
        LifecycleStage.background_check,
        LifecycleStage.offer,
        LifecycleStage.onboarding,
    ]
    stmt = select(func.count()).where(
        Driver.client_id == client_id,
        Driver.archived_at.is_(None),
        Driver.lifecycle_stage.in_(early_stages),
    )
    result = await db.exec(stmt)
    in_pipeline = result.one()

    # MVR results in period
    stmt = select(func.count()).where(
        Driver.client_id == client_id,
        Driver.mvr_result == "pass",
        Driver.mvr_completed_at.isnot(None),
        Driver.mvr_completed_at >= period_start,
    )
    result = await db.exec(stmt)
    mvr_pass = result.one()

    stmt = select(func.count()).where(
        Driver.client_id == client_id,
        Driver.mvr_result == "fail",
        Driver.mvr_completed_at.isnot(None),
        Driver.mvr_completed_at >= period_start,
    )
    result = await db.exec(stmt)
    mvr_fail = result.one()

    return (
        f"Hiring KPIs — Last {days} Days:\n"
        f"  New drivers added:        {drivers_created}\n"
        f"  Drivers moved to active:  {drivers_activated}\n"
        f"  Currently in pipeline:    {in_pipeline}\n"
        f"  MVR results — Pass:       {mvr_pass}\n"
        f"  MVR results — Fail:       {mvr_fail}"
    )


@register_tool(
    "get_vehicle_maintenance_due",
    "Get PM schedules that are due soon or overdue",
    "data",
)
async def get_vehicle_maintenance_due(ctx: RunContext[CronAgentDeps]) -> str:
    """Return PM schedules with status due_soon or overdue for the client."""
    from fleetmule_core.models.fleet_maintenance import PMSchedule, PMScheduleStatus
    from sqlmodel import select

    stmt = select(PMSchedule).where(
        PMSchedule.client_id == ctx.deps.client_id,
        PMSchedule.status.in_([PMScheduleStatus.due_soon, PMScheduleStatus.overdue]),
        PMSchedule.is_enabled == True,  # noqa: E712
    )
    result = await ctx.deps.db.exec(stmt)
    schedules = result.all()

    if not schedules:
        return "No maintenance due soon or overdue."

    lines = []
    for s in schedules:
        next_due = s.next_due_date or "N/A"
        next_miles = s.next_due_miles or "N/A"
        last_date = s.last_service_date or "N/A"
        last_miles = s.last_service_miles or "N/A"
        lines.append(
            f"- Schedule #{s.id} | [{s.status}] {s.service_name} | Vehicle ID: {s.vehicle_id}\n"
            f"  Next Due: {next_due} / {next_miles} mi | Interval: {s.interval_days or 'N/A'} days / {s.interval_miles or 'N/A'} mi\n"
            f"  Last Service: {last_date} / {last_miles} mi"
        )
    return f"Maintenance Due ({len(schedules)}):\n" + "\n".join(lines)


@register_tool(
    "get_open_work_orders",
    "Get all open or in-progress work orders for the client",
    "data",
)
async def get_open_work_orders(ctx: RunContext[CronAgentDeps]) -> str:
    """Return work orders with status open or in_progress for the client."""
    from fleetmule_core.models.fleet_maintenance import WorkOrder, WorkOrderStatus
    from sqlmodel import select

    stmt = select(WorkOrder).where(
        WorkOrder.client_id == ctx.deps.client_id,
        WorkOrder.status.in_([WorkOrderStatus.open, WorkOrderStatus.in_progress]),
    )
    result = await ctx.deps.db.exec(stmt)
    work_orders = result.all()

    if not work_orders:
        return "No open or in-progress work orders."

    lines = []
    for wo in work_orders:
        opened = wo.opened_at.date() if wo.opened_at else "N/A"
        lines.append(
            f"- WO #{wo.id} | [{wo.status}] {wo.work_order_number} | {wo.title}\n"
            f"  Priority: {wo.priority} | Vehicle ID: {wo.vehicle_id} | Opened: {opened}"
        )
    return f"Open Work Orders ({len(work_orders)}):\n" + "\n".join(lines)


@register_tool(
    "get_dvir_reports",
    "Get recent DVIR (Driver Vehicle Inspection Reports) with condition, status, and defect counts. Filter by days, vehicle_id, or status.",
    "data",
)
async def get_dvir_reports(
    ctx: RunContext[CronAgentDeps],
    days: int = 30,
    vehicle_id: int | None = None,
    status_filter: str | None = None,
) -> str:
    """Return recent DVIR reports for the client with defect counts."""
    from datetime import UTC, datetime, timedelta

    from fleetmule_core.models.fleet_maintenance import (
        DVIRDefect,
        DVIRReport,
        DVIRStatus,
    )
    from sqlmodel import func, select

    cutoff = datetime.now(UTC) - timedelta(days=days)

    stmt = select(DVIRReport).where(
        DVIRReport.client_id == ctx.deps.client_id,
        DVIRReport.submitted_at >= cutoff,
    )

    if vehicle_id is not None:
        stmt = stmt.where(DVIRReport.vehicle_id == vehicle_id)

    if status_filter is not None:
        try:
            status_enum = DVIRStatus(status_filter.lower())
            stmt = stmt.where(DVIRReport.status == status_enum)
        except ValueError:
            pass

    stmt = stmt.order_by(DVIRReport.submitted_at.desc()).limit(50)
    result = await ctx.deps.db.exec(stmt)
    reports = result.all()

    if not reports:
        return f"No DVIR reports found in the last {days} days."

    lines = []
    for r in reports:
        # Count defects for this report
        count_stmt = select(func.count()).where(DVIRDefect.dvir_id == r.id)
        count_result = await ctx.deps.db.exec(count_stmt)
        defect_count = count_result.one()

        insp_type = (
            r.inspection_type.value
            if hasattr(r.inspection_type, "value")
            else str(r.inspection_type)
        )
        condition = (
            r.overall_condition.value
            if hasattr(r.overall_condition, "value")
            else str(r.overall_condition)
        )
        status = r.status.value if hasattr(r.status, "value") else str(r.status)
        submitted = r.submitted_at.date() if r.submitted_at else "N/A"

        lines.append(
            f"- DVIR #{r.id} | {submitted} {insp_type} | Vehicle ID: {r.vehicle_id} | Condition: {condition} | Status: {status}\n"
            f"  Driver ID: {r.driver_id or 'N/A'} | Odometer: {r.odometer or 'N/A'} | Location: {r.location or 'N/A'} | Defects: {defect_count}"
        )

    header = f"DVIR Reports ({len(reports)}) — last {days} days"
    if len(reports) == 50:
        header += " (showing first 50)"
    return header + ":\n" + "\n".join(lines)


@register_tool(
    "get_dvir_open_defects",
    "Get open/unresolved DVIR defects with severity, category, and repair status. Filter by vehicle_id or severity.",
    "data",
)
async def get_dvir_open_defects(
    ctx: RunContext[CronAgentDeps],
    vehicle_id: int | None = None,
    severity_filter: str | None = None,
) -> str:
    """Return open DVIR defects for the client."""
    from fleetmule_core.models.fleet_maintenance import (
        DVIRDefect,
        DVIRDefectSeverity,
        DVIRDefectStatus,
    )
    from sqlmodel import select

    stmt = select(DVIRDefect).where(
        DVIRDefect.client_id == ctx.deps.client_id,
        DVIRDefect.status.in_(
            [
                DVIRDefectStatus.open,
                DVIRDefectStatus.acknowledged,
                DVIRDefectStatus.work_order_created,
            ]
        ),
    )

    if vehicle_id is not None:
        stmt = stmt.where(DVIRDefect.vehicle_id == vehicle_id)

    if severity_filter is not None:
        try:
            severity_enum = DVIRDefectSeverity(severity_filter.lower())
            stmt = stmt.where(DVIRDefect.severity == severity_enum)
        except ValueError:
            pass

    stmt = stmt.order_by(DVIRDefect.created_at.desc()).limit(50)
    result = await ctx.deps.db.exec(stmt)
    defects = result.all()

    if not defects:
        return "No open DVIR defects found."

    lines = []
    for d in defects:
        severity_val = (
            d.severity.value if hasattr(d.severity, "value") else str(d.severity)
        )
        category_val = (
            d.category.value if hasattr(d.category, "value") else str(d.category)
        )
        status_val = d.status.value if hasattr(d.status, "value") else str(d.status)
        severity_label = severity_val.upper().replace("_", " ")
        requires = "Yes" if d.requires_repair else "No"
        wo_str = str(d.work_order_id) if d.work_order_id else "N/A"

        lines.append(
            f"- Defect #{d.id} | [{severity_label}] {category_val} | Vehicle ID: {d.vehicle_id} | DVIR #{d.dvir_id}\n"
            f"  Description: {d.description}\n"
            f"  Status: {status_val} | WO ID: {wo_str} | Requires Repair: {requires}"
        )

    header = f"Open DVIR Defects ({len(defects)})"
    if len(defects) == 50:
        header += " (showing first 50)"
    return header + ":\n" + "\n".join(lines)


@register_tool(
    "get_fmcsa_inspections",
    "Get FMCSA (DOT) inspection records with violation counts, out-of-service status, and inspection level. Filter by days or state.",
    "data",
)
async def get_fmcsa_inspections(
    ctx: RunContext[CronAgentDeps],
    days: int = 365,
    state: str | None = None,
) -> str:
    """Return FMCSA inspection records for the client."""
    from datetime import date, timedelta

    from fleetmule_core.models.fmcsa import FmcsaInspection
    from sqlmodel import select

    cutoff = date.today() - timedelta(days=days)

    stmt = select(FmcsaInspection).where(
        FmcsaInspection.client_id == ctx.deps.client_id,
        FmcsaInspection.inspection_date >= cutoff,
    )

    if state is not None:
        stmt = stmt.where(FmcsaInspection.state == state.upper())

    stmt = stmt.order_by(FmcsaInspection.inspection_date.desc()).limit(50)
    result = await ctx.deps.db.exec(stmt)
    inspections = result.all()

    if not inspections:
        return f"No FMCSA inspections found in the last {days} days."

    lines = []
    for insp in inspections:
        level_str = f"Level {insp.level}" if insp.level is not None else "Level N/A"
        level_desc = f" ({insp.level_description})" if insp.level_description else ""
        vehicle_str = f"{insp.vehicle_make or 'N/A'}"
        vin_str = insp.vin or "N/A"
        state_str = insp.state or "N/A"
        hazmat_str = "Yes" if insp.hazmat else "No"
        oos_veh = "Yes" if insp.oos_vehicle else "No"
        oos_drv = "Yes" if insp.oos_driver else "No"

        lines.append(
            f"- Insp #{insp.id} | {insp.inspection_date} | Report: {insp.report_number} | State: {state_str} | {level_str}{level_desc}\n"
            f"  Vehicle: {vehicle_str} | VIN: {vin_str} | Hazmat: {hazmat_str}\n"
            f"  Violations: {insp.total_violations_count} total ({insp.driver_violations_count} driver, {insp.vehicle_violations_count} vehicle) | OOS: Vehicle={oos_veh}, Driver={oos_drv}"
        )

    header = f"FMCSA Inspections ({len(inspections)}) — last {days} days"
    if len(inspections) == 50:
        header += " (showing first 50)"
    return header + ":\n" + "\n".join(lines)


@register_tool(
    "get_fmcsa_violations",
    "Get FMCSA violation details across inspections with violation codes, BASIC categories, and OOS status. Filter by days or BASIC category.",
    "data",
)
async def get_fmcsa_violations(
    ctx: RunContext[CronAgentDeps],
    days: int = 365,
    basic_category: str | None = None,
) -> str:
    """Return FMCSA violation records for the client (joined through inspections)."""
    from datetime import date, timedelta

    from fleetmule_core.models.fmcsa import FmcsaInspection, FmcsaViolation
    from sqlmodel import col, select

    cutoff = date.today() - timedelta(days=days)

    stmt = (
        select(FmcsaViolation)
        .join(FmcsaInspection, FmcsaViolation.inspection_id == FmcsaInspection.id)
        .where(
            FmcsaInspection.client_id == ctx.deps.client_id,
            FmcsaInspection.inspection_date >= cutoff,
        )
    )

    if basic_category is not None:
        stmt = stmt.where(
            col(FmcsaViolation.basic_category).ilike(f"%{basic_category}%")
        )

    stmt = stmt.order_by(FmcsaInspection.inspection_date.desc()).limit(50)
    result = await ctx.deps.db.exec(stmt)
    violations = result.all()

    if not violations:
        return f"No FMCSA violations found in the last {days} days."

    # Bulk fetch parent inspections for display context
    inspection_ids = list({v.inspection_id for v in violations})
    insp_stmt = select(FmcsaInspection).where(FmcsaInspection.id.in_(inspection_ids))
    insp_result = await ctx.deps.db.exec(insp_stmt)
    inspections_by_id = {i.id: i for i in insp_result.all()}

    lines = []
    for v in violations:
        vtype = (
            v.violation_type.value
            if hasattr(v.violation_type, "value")
            else str(v.violation_type)
        )
        oos_str = "Yes" if v.oos_status else "No"
        severity_str = str(v.severity) if v.severity is not None else "N/A"
        basic_str = v.basic_category or "N/A"
        desc_str = v.violation_description or "N/A"

        parent = inspections_by_id.get(v.inspection_id)
        insp_context = (
            f"{parent.report_number} ({parent.inspection_date})"
            if parent
            else f"Inspection #{v.inspection_id}"
        )

        lines.append(
            f"- Viol #{v.id} | Code: {v.violation_code} | BASIC: {basic_str} | Type: {vtype} | OOS: {oos_str}\n"
            f"  Description: {desc_str} | Severity: {severity_str}\n"
            f"  Inspection: {insp_context}"
        )

    header = f"FMCSA Violations ({len(violations)}) — last {days} days"
    if len(violations) == 50:
        header += " (showing first 50)"
    return header + ":\n" + "\n".join(lines)


def _format_extracted_data(data: dict) -> str:
    """Format an extracted_data dict as indented key-value lines.

    Skips None values and internal fields like confidence_score.
    """
    skip_keys = {"confidence_score"}
    lines = []
    for key, value in data.items():
        if key in skip_keys or value is None:
            continue
        label = key.replace("_", " ").title()
        if isinstance(value, list):
            value = ", ".join(str(v) for v in value) if value else "None"
        lines.append(f"    {label}: {value}")
    return "\n".join(lines)


@register_tool(
    "read_document_content",
    "Read AI-extracted content from documents (CDL fields, medical card details, etc). Filter by document_type, entity_type, entity_id",
    "data",
)
async def read_document_content(
    ctx: RunContext[CronAgentDeps],
    document_type: str | None = None,
    entity_type: str | None = None,
    entity_id: int | None = None,
    include_unextracted: bool = False,
    limit: int = 25,
    offset: int = 0,
) -> str:
    """Return documents with their AI-extracted content, paginated."""
    from fleetmule_core.models.document import EntityDocument
    from sqlmodel import col, func, select

    # Cap limit
    limit = min(limit, 50)

    # Base query scoped to client
    base_stmt = select(EntityDocument).where(
        EntityDocument.client_id == ctx.deps.client_id
    )

    if not include_unextracted:
        base_stmt = base_stmt.where(EntityDocument.extracted_data.isnot(None))

    if document_type is not None:
        base_stmt = base_stmt.where(
            col(EntityDocument.document_type).ilike(f"%{document_type}%")
        )
    if entity_type is not None:
        base_stmt = base_stmt.where(EntityDocument.entity_type == entity_type)
    if entity_id is not None:
        base_stmt = base_stmt.where(EntityDocument.entity_id == entity_id)

    # Count total
    count_stmt = select(func.count()).select_from(base_stmt.subquery())
    count_result = await ctx.deps.db.exec(count_stmt)
    total = count_result.one()

    if total == 0:
        if include_unextracted:
            return "No documents found matching the given filters."
        return "No documents with extracted content found. Use include_unextracted=true to see all documents."

    # Fetch page
    page_stmt = base_stmt.order_by(EntityDocument.id).offset(offset).limit(limit)
    result = await ctx.deps.db.exec(page_stmt)
    docs = result.all()

    lines = [f"Document Content ({len(docs)} of {total} total):"]
    for doc in docs:
        expiry_str = doc.expiry_date.date() if doc.expiry_date else "N/A"
        lines.append(
            f"- Doc #{doc.id} | {doc.document_type} | "
            f"Entity: {doc.entity_type} ID {doc.entity_id} | "
            f"Status: {doc.status} | Expiry: {expiry_str}"
        )
        if doc.extracted_data:
            formatted = _format_extracted_data(doc.extracted_data)
            if formatted:
                lines.append(formatted)
        else:
            lines.append("    [No extracted data — run extract_document to process]")

    shown_up_to = offset + len(docs)
    if shown_up_to < total:
        lines.append(f"[use offset={shown_up_to} to see more]")

    return "\n".join(lines)


@register_tool(
    "extract_document",
    "Run AI extraction on a specific document that hasn't been processed yet. Returns the extracted fields.",
    "data",
)
async def extract_document(
    ctx: RunContext[CronAgentDeps],
    document_id: int,
) -> str:
    """Run AI extraction on a single document and return the extracted data."""
    from fleetmule_core.models.document import EntityDocument

    from src.services.document_extraction_service import extract_document_data

    # Validate document belongs to this client
    document = await ctx.deps.db.get(EntityDocument, document_id)
    if not document or document.client_id != ctx.deps.client_id:
        return f"Document with ID {document_id} not found."

    try:
        extracted_data = await extract_document_data(ctx.deps.db, document_id)
    except ValueError as exc:
        return f"Extraction failed for document {document_id}: {exc}"
    except Exception as exc:
        logger.error(
            "cron_agent_extract_document_error",
            document_id=document_id,
            error=str(exc),
        )
        return f"Unexpected error extracting document {document_id}: {exc}"

    if not extracted_data:
        return f"Document {document_id} extraction returned no data."

    formatted = _format_extracted_data(extracted_data)
    header = (
        f"Extracted data for Doc #{document_id} "
        f"({document.document_type} | Entity: {document.entity_type} ID {document.entity_id}):"
    )
    return (
        f"{header}\n{formatted}"
        if formatted
        else f"{header}\n    (no fields extracted)"
    )


# ---------------------------------------------------------------------------
# Output tools
# ---------------------------------------------------------------------------


@register_tool(
    "send_telegram_message",
    "Send a text message to the configured Telegram chat",
    "output",
)
async def send_telegram_message(ctx: RunContext[CronAgentDeps], message: str) -> str:
    """Send a message to all Telegram chats configured on the task."""
    chat_ids = ctx.deps.telegram_chat_ids or []
    if not chat_ids:
        return "Telegram delivery skipped: no chat_ids configured for this task."

    from src.services.telegram_share_service import TelegramShareService
    from src.settings import get_settings

    settings = get_settings()
    bot_token = getattr(settings, "TELEGRAM_BOT_TOKEN", None)
    if not bot_token:
        return "Telegram delivery skipped: TELEGRAM_BOT_TOKEN not configured."

    tg = TelegramShareService(bot_token)
    # Truncate to Telegram's 4096-char limit
    truncated = message[:4000]

    sent = []
    failed = []
    for chat_id in chat_ids:
        success = await tg.send_message(chat_id=chat_id, text=truncated)
        if success:
            sent.append(chat_id)
        else:
            failed.append(chat_id)

    parts = []
    if sent:
        ctx.deps.agent_delivered_channels.add("telegram")
        parts.append(f"Telegram message sent successfully to: {', '.join(sent)}")
    if failed:
        parts.append(f"Failed to send to: {', '.join(failed)}")
    return ". ".join(parts) if parts else "No Telegram actions taken."


@register_tool(
    "create_notification",
    "Create an in-app notification for all users of this client",
    "output",
)
async def create_notification(
    ctx: RunContext[CronAgentDeps], title: str, message: str
) -> str:
    """Create an in-app notification for all client users."""
    from fleetmule_core.models.notification import (
        NotificationPriority,
        NotificationType,
    )
    from fleetmule_core.services.notification_service import notify_client_users

    notifications = await notify_client_users(
        client_id=ctx.deps.client_id,
        type=NotificationType.system,
        title=title,
        message=message[:500],
        db=ctx.deps.db,
        priority=NotificationPriority.normal,
    )
    count = len(notifications)
    if count:
        ctx.deps.agent_delivered_channels.add("in_app")
        return f"In-app notification created for {count} user(s): '{title}'"
    return "In-app notification: no users to notify (no members or admins found)."


@register_tool(
    "send_email_report",
    "Send an email report to the configured recipients for this task",
    "output",
)
async def send_email_report(
    ctx: RunContext[CronAgentDeps], subject: str, body: str
) -> str:
    """Send an email report to the task's configured email recipients."""
    recipients = ctx.deps.email_recipients
    if not recipients:
        return "Email delivery skipped: no recipients configured for this task."

    from fleetmule_core.integrations.email import get_email_service

    email_service = get_email_service()
    sent = []
    failed = []
    for recipient in recipients:
        try:
            email_service._send_email_raw(
                to=recipient,
                subject=subject,
                html=f"<h2>{subject}</h2><pre>{body}</pre>",
                from_email=email_service.get_inbox("default"),
            )
            sent.append(recipient)
        except Exception as exc:
            logger.error(
                "cron_agent_email_send_failed",
                recipient=recipient,
                subject=subject,
                error=str(exc),
            )
            failed.append(recipient)

    parts = []
    if sent:
        ctx.deps.agent_delivered_channels.add("email")
        parts.append(f"Email sent to: {', '.join(sent)}")
    if failed:
        parts.append(f"Failed for: {', '.join(failed)}")
    return ". ".join(parts) if parts else "No email actions taken."
