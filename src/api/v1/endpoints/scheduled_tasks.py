from datetime import UTC, datetime, timedelta
from typing import Any

import structlog
from fastapi import APIRouter, Depends, HTTPException, status
from fleetmule_core.models.scheduled_task import (
    RunStatus,
    ScheduledTask,
    ScheduledTaskRun,
    ScheduledTaskType,
    TriggeredBy,
)
from sqlmodel import func, select

from src.api.deps import (
    AsyncSessionDep,
    ClientDep,
    CurrentUser,
)
from src.api.v1.pagination import FleetPage, SortParams, apply_sorting, paginate
from src.deps.rbac import require_carrier_permission
from src.schemas.scheduled_task import (
    AvailableToolRead,
    ScheduledTaskCreate,
    ScheduledTaskRead,
    ScheduledTaskRunRead,
    ScheduledTaskUpdate,
    TaskTypeInfo,
)

router = APIRouter()

logger = structlog.get_logger(__name__)

AVAILABLE_TOOLS = [
    {
        "name": "list_drivers",
        "description": "List all drivers with ID, contact info, status, CDL details, and screening statuses",
        "category": "data",
    },
    {
        "name": "list_vehicles",
        "description": "List all vehicles with ID, unit number, VIN, make/model/year, plate, odometer, and expiry dates",
        "category": "data",
    },
    {
        "name": "get_driver_details",
        "description": "Get detailed info for a specific driver",
        "category": "data",
    },
    {
        "name": "get_expiring_documents",
        "description": "Find documents expiring within N days",
        "category": "data",
    },
    {
        "name": "get_active_alerts",
        "description": "Get current compliance alerts",
        "category": "data",
    },
    {
        "name": "get_candidates_by_stage",
        "description": "Get hiring pipeline summary by lifecycle stage",
        "category": "data",
    },
    {
        "name": "get_inactive_candidates",
        "description": "Find candidates with no recent activity",
        "category": "data",
    },
    {
        "name": "get_hiring_kpis",
        "description": "Get hiring KPI metrics for a time period",
        "category": "data",
    },
    {
        "name": "get_vehicle_maintenance_due",
        "description": "Find overdue preventive maintenance schedules",
        "category": "data",
    },
    {
        "name": "get_open_work_orders",
        "description": "List open maintenance work orders",
        "category": "data",
    },
    {
        "name": "get_dvir_reports",
        "description": "Get recent DVIR inspection reports with condition, status, and defect counts",
        "category": "data",
    },
    {
        "name": "get_dvir_open_defects",
        "description": "Get open/unresolved DVIR defects with severity, category, and repair status",
        "category": "data",
    },
    {
        "name": "get_fmcsa_inspections",
        "description": "Get FMCSA/DOT inspection records with violation counts and out-of-service status",
        "category": "data",
    },
    {
        "name": "get_fmcsa_violations",
        "description": "Get FMCSA violation details with codes, BASIC categories, and OOS status",
        "category": "data",
    },
    {
        "name": "send_telegram_message",
        "description": "Send a text message to the configured Telegram chat",
        "category": "output",
    },
    {
        "name": "create_notification",
        "description": "Create an in-app notification for client users",
        "category": "output",
    },
    {
        "name": "send_email_report",
        "description": "Send an email report to configured recipients",
        "category": "output",
    },
    {
        "name": "read_document_content",
        "description": "Read AI-extracted content from documents (CDL fields, medical card details, etc)",
        "category": "data",
    },
    {
        "name": "extract_document",
        "description": "Run AI extraction on a specific document to get structured field data",
        "category": "data",
    },
]

TASK_TYPES = [
    {
        "type": "compliance_scan",
        "name": "Compliance Scan",
        "description": "Scan drivers and vehicles for compliance issues and generate alerts",
        "config_schema": None,
    },
    {
        "type": "fmcsa_auto_sync",
        "name": "FMCSA Auto-Sync",
        "description": "Automatically sync inspection, violation, crash, and carrier data from FMCSA",
        "config_schema": None,
    },
    {
        "type": "expiration_reminder",
        "name": "Expiration Reminder",
        "description": "Alert when documents, licenses, or inspections are expiring soon",
        "config_schema": {
            "days_ahead": {
                "type": "integer",
                "default": 30,
                "description": "Number of days to look ahead",
            }
        },
    },
    {
        "type": "inactive_candidate_followup",
        "name": "Inactive Candidate Follow-up",
        "description": "Track and follow up on candidates with no recent activity",
        "config_schema": {
            "inactive_hours": {"type": "integer", "default": 24},
            "archive_after_hours": {"type": "integer", "default": 72},
        },
    },
    {
        "type": "weekly_kpi_report",
        "name": "Weekly KPI Report",
        "description": "Generate hiring and operations KPI summary",
        "config_schema": {"days": {"type": "integer", "default": 7}},
    },
    {
        "type": "missing_documents_check",
        "name": "Missing Documents Check",
        "description": "Find drivers and vehicles missing required documents",
        "config_schema": None,
    },
    {
        "type": "cron_agent",
        "name": "AI Agent",
        "description": "Custom AI-powered agent with your own prompt and selected data tools",
        "config_schema": None,
    },
]


@router.get(
    "/available-tools",
    response_model=list[AvailableToolRead],
    dependencies=[Depends(require_carrier_permission("automations.view"))],
    operation_id="list_available_tools",
)
async def list_available_tools(
    current_user: CurrentUser,
    client: ClientDep,
) -> Any:
    """List available cron agent tools."""
    return AVAILABLE_TOOLS


@router.get(
    "/task-types",
    response_model=list[TaskTypeInfo],
    dependencies=[Depends(require_carrier_permission("automations.view"))],
    operation_id="list_task_types",
)
async def list_task_types(
    current_user: CurrentUser,
    client: ClientDep,
) -> Any:
    """List available Tier 1 task types."""
    return TASK_TYPES


@router.get(
    "/",
    response_model=FleetPage[ScheduledTaskRead],
    dependencies=[Depends(require_carrier_permission("automations.view"))],
    operation_id="list_scheduled_tasks",
)
async def list_scheduled_tasks(
    db: AsyncSessionDep,
    current_user: CurrentUser,
    client: ClientDep,
    sort: SortParams = Depends(),
) -> Any:
    """List scheduled tasks for this client."""
    stmt = select(ScheduledTask).where(ScheduledTask.client_id == client.id)

    stmt = apply_sorting(
        stmt,
        sort,
        allowed_columns={"created_at": ScheduledTask.created_at},
        default_column=ScheduledTask.created_at,
    )

    return await paginate(db, stmt)


@router.post(
    "/",
    response_model=ScheduledTaskRead,
    status_code=status.HTTP_201_CREATED,
    dependencies=[Depends(require_carrier_permission("automations.manage"))],
    operation_id="create_scheduled_task",
)
async def create_scheduled_task(
    db: AsyncSessionDep,
    current_user: CurrentUser,
    client: ClientDep,
    task_in: ScheduledTaskCreate,
) -> Any:
    """Create a new scheduled task under this client."""
    data = task_in.model_dump(exclude_unset=True)

    # cron_agent-specific validations
    if data.get("task_type") == ScheduledTaskType.cron_agent.value:
        if not data.get("agent_prompt"):
            raise HTTPException(
                status_code=status.HTTP_422_UNPROCESSABLE_CONTENT,
                detail="agent_prompt is required for cron_agent task type",
            )
        if not data.get("agent_tools"):
            raise HTTPException(
                status_code=status.HTTP_422_UNPROCESSABLE_CONTENT,
                detail="agent_tools is required for cron_agent task type",
            )
        if data.get("agent_prompt") and len(data["agent_prompt"]) > 2000:
            raise HTTPException(
                status_code=status.HTTP_422_UNPROCESSABLE_CONTENT,
                detail="agent_prompt must not exceed 2000 characters",
            )
        # Enforce minimum interval of 720 minutes (12 hours) for cron_agent
        if data.get("interval_minutes") and data["interval_minutes"] < 720:
            raise HTTPException(
                status_code=status.HTTP_422_UNPROCESSABLE_CONTENT,
                detail="cron_agent tasks require a minimum interval of 12 hours (720 minutes)",
            )
        # Enforce max 3 cron_agents per client
        count_stmt = select(func.count(ScheduledTask.id)).where(
            ScheduledTask.client_id == client.id,
            ScheduledTask.task_type == ScheduledTaskType.cron_agent,
        )
        count_result = await db.execute(count_stmt)
        existing_count = count_result.scalar_one()
        if existing_count >= 3:
            raise HTTPException(
                status_code=status.HTTP_422_UNPROCESSABLE_CONTENT,
                detail="Maximum of 3 cron_agent tasks allowed per client",
            )

    # Calculate initial next_run_at
    interval_minutes = data.get("interval_minutes")
    next_run_at = (
        datetime.now(UTC) + timedelta(minutes=interval_minutes)
        if interval_minutes
        else None
    )

    task = ScheduledTask(
        client_id=client.id,
        created_by=current_user.id,
        next_run_at=next_run_at,
        **data,
    )
    await task.save(db)
    logger.info(
        "scheduled_task_created",
        task_id=task.id,
        client_id=client.id,
        task_type=task.task_type,
    )
    return task


@router.get(
    "/{scheduled_task_id}",
    response_model=ScheduledTaskRead,
    dependencies=[Depends(require_carrier_permission("automations.view"))],
    operation_id="get_scheduled_task",
)
async def get_scheduled_task(
    db: AsyncSessionDep,
    current_user: CurrentUser,
    client: ClientDep,
    scheduled_task_id: int,
) -> Any:
    """Get a single scheduled task."""
    task = await ScheduledTask.find(db, scheduled_task_id)
    if task is None or task.client_id != client.id:
        raise HTTPException(
            status_code=status.HTTP_404_NOT_FOUND,
            detail="Scheduled task not found",
        )
    return task


@router.patch(
    "/{scheduled_task_id}",
    response_model=ScheduledTaskRead,
    dependencies=[Depends(require_carrier_permission("automations.manage"))],
    operation_id="update_scheduled_task",
)
async def update_scheduled_task(
    db: AsyncSessionDep,
    current_user: CurrentUser,
    client: ClientDep,
    scheduled_task_id: int,
    task_in: ScheduledTaskUpdate,
) -> Any:
    """Update a scheduled task."""
    task = await ScheduledTask.find(db, scheduled_task_id)
    if task is None or task.client_id != client.id:
        raise HTTPException(
            status_code=status.HTTP_404_NOT_FOUND,
            detail="Scheduled task not found",
        )
    if task.is_system:
        # System tasks can only have their status toggled (pause/resume)
        update_fields = set(task_in.model_dump(exclude_unset=True).keys())
        if not update_fields.issubset({"status"}):
            raise HTTPException(
                status_code=status.HTTP_403_FORBIDDEN,
                detail="System automations can only be paused or resumed",
            )

    update_data = task_in.model_dump(exclude_unset=True)
    for field, value in update_data.items():
        setattr(task, field, value)

    # Recalculate next_run_at if interval_minutes changed
    if "interval_minutes" in update_data:
        task.next_run_at = datetime.now(UTC) + timedelta(
            minutes=update_data["interval_minutes"]
        )

    await task.save(db)
    return task


@router.delete(
    "/{scheduled_task_id}",
    status_code=status.HTTP_204_NO_CONTENT,
    dependencies=[Depends(require_carrier_permission("automations.manage"))],
    operation_id="delete_scheduled_task",
)
async def delete_scheduled_task(
    db: AsyncSessionDep,
    current_user: CurrentUser,
    client: ClientDep,
    scheduled_task_id: int,
) -> None:
    """Delete a scheduled task."""
    task = await ScheduledTask.find(db, scheduled_task_id)
    if task is None or task.client_id != client.id:
        raise HTTPException(
            status_code=status.HTTP_404_NOT_FOUND,
            detail="Scheduled task not found",
        )
    if task.is_system:
        raise HTTPException(
            status_code=status.HTTP_403_FORBIDDEN,
            detail="System automations cannot be deleted",
        )
    await task.delete(db)


@router.post(
    "/{scheduled_task_id}/trigger",
    response_model=ScheduledTaskRunRead,
    status_code=status.HTTP_201_CREATED,
    dependencies=[Depends(require_carrier_permission("automations.manage"))],
    operation_id="trigger_scheduled_task",
)
async def trigger_scheduled_task(
    db: AsyncSessionDep,
    current_user: CurrentUser,
    client: ClientDep,
    scheduled_task_id: int,
) -> Any:
    """Manually trigger a scheduled task run."""
    task = await ScheduledTask.find(db, scheduled_task_id)
    if task is None or task.client_id != client.id:
        raise HTTPException(
            status_code=status.HTTP_404_NOT_FOUND,
            detail="Scheduled task not found",
        )

    run = ScheduledTaskRun(
        scheduled_task_id=task.id,
        client_id=client.id,
        status=RunStatus.pending,
        triggered_by=TriggeredBy.manual,
    )
    await run.save(db)
    logger.info(
        "scheduled_task_triggered",
        task_id=task.id,
        run_id=run.id,
        client_id=client.id,
        triggered_by=TriggeredBy.manual.value,
    )

    # Dispatch to Celery worker
    try:
        if task.task_type == ScheduledTaskType.cron_agent:
            from src.workers.tasks.agent_runner import execute_cron_agent

            execute_cron_agent.delay(task.id, run.id)
        else:
            from src.workers.tasks.automation_runner import execute_automation

            execute_automation.delay(task.id, run.id)
    except Exception:
        logger.warning("celery_dispatch_failed", task_id=task.id, run_id=run.id)

    return run


@router.get(
    "/{scheduled_task_id}/runs",
    response_model=list[ScheduledTaskRunRead],
    dependencies=[Depends(require_carrier_permission("automations.view"))],
    operation_id="list_scheduled_task_runs",
)
async def list_scheduled_task_runs(
    db: AsyncSessionDep,
    current_user: CurrentUser,
    client: ClientDep,
    scheduled_task_id: int,
) -> Any:
    """List execution history for a scheduled task."""
    task = await ScheduledTask.find(db, scheduled_task_id)
    if task is None or task.client_id != client.id:
        raise HTTPException(
            status_code=status.HTTP_404_NOT_FOUND,
            detail="Scheduled task not found",
        )

    stmt = (
        select(ScheduledTaskRun)
        .where(ScheduledTaskRun.scheduled_task_id == scheduled_task_id)
        .order_by(ScheduledTaskRun.created_at.desc())
        .limit(10)
    )
    result = await db.exec(stmt)
    return result.all()
