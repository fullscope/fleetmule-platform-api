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
    from sqlmodel import select

    from src.db.models.driver import Driver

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
    from sqlmodel import select

    from src.db.models.driver import Vehicle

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
    from src.db.models.driver import Driver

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

    from sqlmodel import select

    from src.db.models.document import EntityDocument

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
    from sqlmodel import select

    from src.db.models.client import Alert, AlertStatus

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

    from sqlmodel import select

    from src.db.models.driver import Driver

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

    from sqlmodel import select

    from src.db.models.driver import Driver, LifecycleStage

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

    from sqlmodel import func, select

    from src.db.models.driver import Driver, LifecycleStage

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
    from sqlmodel import select

    from src.db.models.fleet_maintenance import PMSchedule, PMScheduleStatus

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
    from sqlmodel import select

    from src.db.models.fleet_maintenance import WorkOrder, WorkOrderStatus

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
    from sqlmodel import col, func, select

    from src.db.models.document import EntityDocument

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
    from src.db.models.document import EntityDocument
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
    from src.db.models.notification import NotificationPriority, NotificationType
    from src.services.notification_service import notify_client_users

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

    from src.services.email_service import get_email_service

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
