from typing import Any

import structlog
from fastapi import APIRouter, Depends, HTTPException, status
from fleetmule_core.models.scheduled_task import (
    RunStatus,
    ScheduledTask,
    ScheduledTaskRun,
    ScheduledTaskStatus,
    ScheduledTaskType,
    ScheduleType,
    TriggeredBy,
)
from fleetmule_core.services.compliance_service import system_automations_pausable
from sqlmodel import func, select

from src.api.deps import (
    AsyncSessionDep,
    ClientDep,
    CurrentUser,
)
from src.api.v1.pagination import FleetPage, SortParams, apply_sorting, paginate
from src.deps.rbac import require_carrier_permission
from src.schemas.scheduled_task import (
    ScheduledTaskCreate,
    ScheduledTaskRead,
    ScheduledTaskRunRead,
    ScheduledTaskUpdate,
    TaskTypeInfo,
)
from src.services.schedule_service import (
    ScheduleValidationError,
    clear_unused_schedule_fields,
    compute_next_run,
    validate_schedule,
)

router = APIRouter()

logger = structlog.get_logger(__name__)

TASK_TYPES = [
    {
        "type": "compliance_scan",
        "name": "Compliance Scan",
        "description": (
            "Scan drivers and vehicles for compliance issues and generate "
            "alerts. Runs every 6 hours and is mandatory — it cannot be "
            "paused by anyone."
        ),
        "config_schema": None,
    },
    {
        "type": "fmcsa_auto_sync",
        "name": "FMCSA Auto-Sync",
        "description": "Automatically sync inspection, violation, crash, and carrier data from FMCSA",
        "config_schema": None,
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
        "type": "cron_agent",
        "name": "AI Agent",
        "description": (
            "Molly AI agent runs your custom prompt on a schedule with full "
            "platform access (drivers, fleet, compliance, hiring, documents)"
        ),
        "config_schema": None,
    },
    {
        "type": "document_ai_backfill",
        "name": "Document Analysis",
        "description": "Run AI extraction on documents that have not yet been processed",
        "config_schema": None,
    },
]

# A cron_agent run is a full Molly orchestrator invocation, so its cadence is
# capped as a cost control. Only the interval schedule can breach it — daily,
# weekly and once are all ≥ 24h apart by construction.
CRON_AGENT_MIN_INTERVAL_MINUTES = 720

# Fields that together define when a task runs. Touching any of them
# re-validates the schedule and recomputes next_run_at.
_SCHEDULE_FIELDS = frozenset(
    {
        "schedule_type",
        "interval_minutes",
        "run_at_time",
        "days_of_week",
        "timezone",
        "run_once_at",
    }
)


def _validate_schedule_or_422(task: ScheduledTask) -> None:
    """Validate *task*'s effective schedule, surfacing problems as 422s."""
    try:
        validate_schedule(
            schedule_type=task.schedule_type,
            interval_minutes=task.interval_minutes,
            run_at_time=task.run_at_time,
            days_of_week=task.days_of_week,
            timezone=task.timezone,
            run_once_at=task.run_once_at,
        )
    except ScheduleValidationError as exc:
        raise HTTPException(
            status_code=status.HTTP_422_UNPROCESSABLE_CONTENT,
            detail=str(exc),
        ) from exc

    if (
        task.task_type == ScheduledTaskType.cron_agent
        and task.schedule_type == ScheduleType.interval
        and (task.interval_minutes or 0) < CRON_AGENT_MIN_INTERVAL_MINUTES
    ):
        raise HTTPException(
            status_code=status.HTTP_422_UNPROCESSABLE_CONTENT,
            detail=(
                "cron_agent tasks require a minimum interval of 12 hours "
                f"({CRON_AGENT_MIN_INTERVAL_MINUTES} minutes). Use "
                "schedule_type=daily or weekly to run at a fixed time of day "
                "instead."
            ),
        )


@router.get(
    "/available-tools",
    response_model=list[dict],
    dependencies=[Depends(require_carrier_permission("automations.view"))],
    operation_id="list_available_tools",
    summary="[Deprecated] List available cron_agent tools (always empty)",
    description=(
        "Deprecated — cron_agent tasks no longer use a per-task tool "
        "registry; they run the full Molly orchestrator instead. Always "
        "returns an empty list. Do not call this before create_scheduled_task "
        "— it is not required and provides no useful data."
    ),
)
async def list_available_tools(
    current_user: CurrentUser,
    client: ClientDep,
) -> Any:
    """Deprecated — cron_agent tasks no longer use a per-task tool registry.

    They run the Molly orchestrator (all platform sub-agents) instead of a
    hand-picked tool list. Always returns ``[]``. Kept for one release so
    older frontend builds — which auto-hide the tool picker when this is
    empty — keep working against a newer API. Slated for removal.
    """
    return []


@router.get(
    "/task-types",
    response_model=list[TaskTypeInfo],
    dependencies=[Depends(require_carrier_permission("automations.view"))],
    operation_id="list_task_types",
    summary="List available scheduled task types and their config schemas",
    description=(
        "Returns the authoritative, live list of valid task_type values "
        "accepted by create_scheduled_task, each with a human-readable name, "
        "description, and (where applicable) a config_schema describing the "
        "shape of the optional `config` field for that type. Call this "
        "before create_scheduled_task if unsure which task_type or config "
        "keys to use."
    ),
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
    summary="List scheduled tasks (automations) for a carrier",
    description=(
        "Returns a paginated list of scheduled tasks configured for this "
        "carrier, including both user-created automations and system-managed "
        "ones (is_system=true). Sortable by created_at."
    ),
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
    summary="Create a scheduled task (automation) for a carrier",
    description=(
        "Creates a new scheduled task. See the task_type field description (or "
        "call list_task_types) for the full list of valid types. The schedule "
        "is set by schedule_type: 'interval' (every interval_minutes), 'daily' "
        "(at run_at_time each day), 'weekly' (at run_at_time on the weekdays "
        "in days_of_week, 0=Monday … 6=Sunday) or 'once' (a single run at "
        "run_once_at). run_at_time is interpreted in the task's timezone (an "
        "IANA name; UTC when unset). A schedule missing a field its type "
        "requires returns 422. Special rules for task_type=cron_agent: "
        "agent_prompt is required (max 2000 chars), an interval schedule must "
        "be at least 720 minutes (12 hours) — daily/weekly/once are always "
        "far enough apart — and a carrier may have at most 3 cron_agent tasks. "
        "The response includes the computed next_run_at and a human-readable "
        "schedule_summary."
    ),
)
async def create_scheduled_task(
    db: AsyncSessionDep,
    current_user: CurrentUser,
    client: ClientDep,
    task_in: ScheduledTaskCreate,
) -> Any:
    """Create a new scheduled task under this client."""
    data = task_in.model_dump(exclude_unset=True)

    # proactive_followup has exactly one management surface — the carrier's
    # assistant settings toggle. A second, directly-created task would send
    # duplicate nudges (cooldowns are tracked per task, not per carrier).
    if data.get("task_type") == ScheduledTaskType.proactive_followup.value:
        raise HTTPException(
            status_code=status.HTTP_422_UNPROCESSABLE_CONTENT,
            detail=(
                "proactive_followup tasks can't be created directly. Turn on "
                "Proactive follow-ups in the carrier's Molly settings instead "
                "(assistant.proactive_followups_enabled)."
            ),
        )

    # cron_agent-specific validations
    if data.get("task_type") == ScheduledTaskType.cron_agent.value:
        if not data.get("agent_prompt"):
            raise HTTPException(
                status_code=status.HTTP_422_UNPROCESSABLE_CONTENT,
                detail="agent_prompt is required for cron_agent task type",
            )
        if data.get("agent_prompt") and len(data["agent_prompt"]) > 2000:
            raise HTTPException(
                status_code=status.HTTP_422_UNPROCESSABLE_CONTENT,
                detail="agent_prompt must not exceed 2000 characters",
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

    task = ScheduledTask(
        client_id=client.id,
        created_by=current_user.id,
        **data,
    )
    # Validate first, then drop whatever schedule fields this schedule_type
    # does not use. Validating the raw input means an out-of-range weekday is
    # reported rather than silently normalised away.
    _validate_schedule_or_422(task)
    clear_unused_schedule_fields(task)
    task.next_run_at = compute_next_run(task)

    await task.save(db)
    logger.info(
        "scheduled_task_created",
        task_id=task.id,
        client_id=client.id,
        task_type=task.task_type,
        schedule_type=str(task.schedule_type),
        next_run_at=task.next_run_at,
    )
    return task


@router.get(
    "/{scheduled_task_id}",
    response_model=ScheduledTaskRead,
    dependencies=[Depends(require_carrier_permission("automations.view"))],
    operation_id="get_scheduled_task",
    summary="Get a single scheduled task by ID",
    description="Returns full details for one scheduled task, or 404 if it does not belong to this carrier.",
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
    summary="Update a scheduled task (partial update)",
    description=(
        "Partial update — only send the fields you want to change; "
        "task_type cannot be changed after creation (delete and recreate "
        "instead). Touching any schedule field (schedule_type, "
        "interval_minutes, run_at_time, days_of_week, timezone, run_once_at) "
        "re-validates the whole schedule and recomputes next_run_at from now; "
        "sending schedule_type also clears the fields the new type does not "
        "use. Setting status back to 'active' likewise re-arms the task from "
        "now, so resuming a paused automation waits for its next slot instead "
        "of firing immediately. If the task is system-managed "
        "(is_system=true), only the status field may be updated "
        "(pause/resume) — any other field returns 403. The compliance_scan "
        "system task is mandatory and can never be paused (403). The "
        "fmcsa_auto_sync and document_ai_backfill system tasks are also "
        "mandatory unless the carrier's automation policy explicitly allows "
        "pausing them (see the admin automation-policy endpoint) — "
        "otherwise pausing them also returns 403. Resuming (status=active) "
        "is always allowed."
    ),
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
    if task.task_type == ScheduledTaskType.proactive_followup:
        # Even the status-only edits system tasks normally allow are blocked
        # here: pausing this task from the automations UI would silently
        # contradict the still-enabled Molly settings switch.
        raise HTTPException(
            status_code=status.HTTP_403_FORBIDDEN,
            detail=(
                "This automation is managed by the carrier's Molly settings. "
                "Toggle Proactive follow-ups there instead."
            ),
        )
    if task.is_system:
        # System tasks can only have their status toggled (pause/resume)
        update_fields = set(task_in.model_dump(exclude_unset=True).keys())
        if not update_fields.issubset({"status"}):
            raise HTTPException(
                status_code=status.HTTP_403_FORBIDDEN,
                detail="System automations can only be paused or resumed",
            )

        requested_status = task_in.model_dump(exclude_unset=True).get("status")
        pausing = (
            requested_status is not None
            and str(requested_status).lower() != ScheduledTaskStatus.active.value
        )
        if pausing:
            if task.task_type == ScheduledTaskType.compliance_scan:
                raise HTTPException(
                    status_code=status.HTTP_403_FORBIDDEN,
                    detail="The compliance scan is mandatory and cannot be paused",
                )
            if not system_automations_pausable(client):
                raise HTTPException(
                    status_code=status.HTTP_403_FORBIDDEN,
                    detail="System automations are mandatory for this carrier",
                )

    update_data = task_in.model_dump(exclude_unset=True)
    for field, value in update_data.items():
        setattr(task, field, value)

    reactivated = (
        str(update_data.get("status", "")).lower() == ScheduledTaskStatus.active.value
    )
    if _SCHEDULE_FIELDS & update_data.keys() or reactivated:
        _validate_schedule_or_422(task)
        # Idempotent when the shape did not change — it only nulls the fields
        # the task's own schedule_type ignores, and normalises days_of_week.
        clear_unused_schedule_fields(task)
        task.next_run_at = compute_next_run(task)

    await task.save(db)
    logger.info(
        "scheduled_task_updated",
        task_id=task.id,
        client_id=client.id,
        fields=sorted(update_data.keys()),
        next_run_at=task.next_run_at,
    )
    return task


@router.delete(
    "/{scheduled_task_id}",
    status_code=status.HTTP_204_NO_CONTENT,
    dependencies=[Depends(require_carrier_permission("automations.manage"))],
    operation_id="delete_scheduled_task",
    summary="Delete a scheduled task",
    description="Permanently deletes a scheduled task. System-managed tasks (is_system=true) cannot be deleted — returns 403.",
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
    summary="Manually trigger an immediate run of a scheduled task",
    description=(
        "Creates a new run record and dispatches it to the Celery worker "
        "immediately, outside its normal interval schedule. Returns the "
        "created run (initially status=pending); poll list_scheduled_task_runs "
        "or get_scheduled_task to see final status/output."
    ),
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

    if task.task_type == ScheduledTaskType.proactive_followup:
        # Same policy as create and update: the settings toggle is this
        # automation's whole management surface, and a manual trigger would
        # also bypass the paused status the toggle controls.
        raise HTTPException(
            status_code=status.HTTP_403_FORBIDDEN,
            detail=(
                "This automation is managed by the carrier's Molly settings "
                "and runs on its own schedule; it can't be triggered manually."
            ),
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
    summary="List recent execution runs for a scheduled task",
    description="Returns up to the 10 most recent runs (scheduled and manually triggered) for a task, newest first.",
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
