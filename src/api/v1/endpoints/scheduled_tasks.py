from typing import Any

import structlog
from fastapi import APIRouter, Depends, HTTPException, Query, status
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

from src.api.agent_action import agent_action, agent_brief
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
from src.services.telegram_destination_service import partition_chat_ids
from src.workers.run_failure import close_unqueued_run

router = APIRouter()

# Same prefix as ``router``, deliberately carrying NO ``agent:*`` tag when it is
# mounted. A route is exposed as a Molly tool if and only if its router is
# tagged, and that is the only mechanism available here: the agent acts *as the
# signed-in user*, so no permission check can tell it apart from the person.
#
# What that protects is the daily brief's rollout gate. The brief is seeded
# paused because starting a recurring outbound message is a decision a human
# makes — but the generic update route below lets a system row's status be
# toggled, and it *is* tagged, so without this the agent could resume the very
# thing the pause exists to hold. Enabling the brief lives here instead, and
# the tagged route refuses to touch it.
brief_router = APIRouter()

logger = structlog.get_logger(__name__)


async def _refuse_unconnected_chat_ids(
    db: AsyncSessionDep, carrier_id: int, chat_ids: list[str] | None
) -> None:
    """422 naming any Telegram chat id this carrier has not connected.

    The platform bot sits in every carrier's groups, so an id taken as given
    sends this carrier's report — a cron_agent's covers drivers, fleet and
    compliance — into another carrier's chat or a stranger's DM. Callers pass
    only the ids being added, so a task already holding a chat that has since
    been disconnected stays editable.
    """
    if not chat_ids:
        return
    _connected, unconnected = await partition_chat_ids(db, carrier_id, chat_ids)
    if unconnected:
        logger.warning(
            "scheduled_task_telegram_destination_refused",
            carrier_id=carrier_id,
            unconnected_chat_ids=unconnected,
        )
        raise HTTPException(
            status_code=status.HTTP_422_UNPROCESSABLE_CONTENT,
            detail=(
                "Telegram chat IDs not connected to this carrier: "
                f"{', '.join(map(str, unconnected))}. Connect the chat to this "
                "carrier before sending a scheduled task to it."
            ),
        )


#: ``ScheduledTaskType.event_agent`` if this deploy's ``fleetmule-core`` has it.
#:
#: The member arrives in a core release later than the pin, and
#: ``ScheduledTaskType.event_agent`` raises ``AttributeError`` until it does —
#: from module scope in the case below, and from inside a request handler in
#: every comparison here. That is a 500 on ordinary scheduled-task routes over
#: a feature the deploy cannot run at all, which is the opposite of the "no-op
#: until the pin moves" this whole workstream is built around. ``None`` never
#: equals a real ``task_type``, so every comparison below is simply False.
_EVENT_AGENT_TYPE = getattr(ScheduledTaskType, "event_agent", None)

#: ``ScheduledTaskType.compliance_reminder``, resolved the same way and for the
#: same reason — it arrives in the same unreleased core. Every refusal below
#: compares against it, so at the old pin they are all simply False and these
#: routes behave exactly as they did before this change: there are no reminder
#: rows to refuse yet, because the seeder that would create them is gated on a
#: handler this app declares and core has no type for.
_COMPLIANCE_REMINDER_TYPE = getattr(ScheduledTaskType, "compliance_reminder", None)


def _is_llm_event_trigger(task) -> bool:
    """Is *task* an event trigger that wakes the orchestrator?

    Read off the row's own config rather than its catalog key, because the key
    is a label and ``mode`` is the fact that matters: a second model-calling
    entry added to the catalog later inherits this gate without anybody
    remembering to list it. A malformed config answers ``False`` — this decides
    a *refusal*, and refusing a row nobody can parse would make it unfixable
    through the API at all.
    """
    if _EVENT_AGENT_TYPE is None or task.task_type != _EVENT_AGENT_TYPE:
        return False
    config = task.config or {}
    return isinstance(config, dict) and config.get("mode") == "llm"


#: Where the daily brief is switched on and off. Named once because three
#: refusals below point at it, and a path that drifts in one of them sends the
#: caller — a person or a model — somewhere that 404s.
DAILY_BRIEF_ENABLEMENT_PATH = (
    "POST /carriers/{client_id}/scheduled-tasks/daily-brief/enablement"
)

#: Where a model-calling event trigger is switched on. Same reasoning, same
#: router, and named once for the same reason.
EVENT_AGENT_ENABLEMENT_PATH = (
    "POST /carriers/{client_id}/scheduled-tasks/{scheduled_task_id}/llm-enablement"
)

#: Where a compliance reminder is switched on and its lead time set. Named for
#: the same reason as the constants above: three refusals point at it — create,
#: update and trigger — and a path that drifts in one of them sends the caller,
#: a person or a model, somewhere that 404s.
COMPLIANCE_REMINDER_PATH = "PUT /carriers/{client_id}/compliance-reminders/{preset_id}"

#: What a carrier may change on its own brief row through the generic update
#: route. *When* it arrives, and nothing else: the switch has its own endpoint,
#: and name/description/channels are the platform's wording for a platform
#: feature. The brief is seeded at the platform default hour and zone because a
#: carrier has no timezone column to read one from — so without this, every
#: carrier is locked to a Central-time morning and the west coast gets a 5am
#: push it cannot move.
_DAILY_BRIEF_EDITABLE_FIELDS = frozenset({"run_at_time", "timezone"})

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
    openapi_extra=agent_brief(
        "Deprecated: always returns an empty list and is not needed before create_scheduled_task. Do not call it."
    ),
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
    openapi_extra=agent_brief(
        "Lists the task_type values create_scheduled_task accepts, each with a description and config schema. Not the to-do board (list_tasks)."
    ),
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
    openapi_extra=agent_brief(
        "Lists the carrier's automations (own and system-managed) with status, schedule and next run. Past executions: list_scheduled_task_runs.",
        params={"size": "Page size, 1-100 (default 50)."},
    ),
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
    openapi_extra=agent_action(
        "create_automation",
        brief="Creates a recurring or one-time automation; cron_agent runs Molly on a prompt and delivers output to the chosen channels (max 3 per carrier). Confirm first.",
    ),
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

    # The daily brief is seeded per carrier and starts paused, because a
    # recurring outbound message is a human's decision. This route is on the
    # agent-tagged router, so without this a second brief could simply be
    # created active — the seeded row's pause held, and the new one sending.
    # The uniqueness index does not stop it: it covers is_system rows only.
    if data.get("task_type") == ScheduledTaskType.daily_brief.value:
        raise HTTPException(
            status_code=status.HTTP_422_UNPROCESSABLE_CONTENT,
            detail=(
                "daily_brief tasks can't be created directly. Every carrier "
                "already has one; switch it on with "
                f"{DAILY_BRIEF_ENABLEMENT_PATH}."
            ),
        )

    # Event triggers are subscriptions the platform seeds, not schedules a
    # person writes — and this route is on the agent-tagged router, so without
    # this the assistant could author its own subscription to any event it
    # likes. Refused for the same reason as the two above, and with the same
    # shape of answer: the rows already exist, switch one on instead.
    if _EVENT_AGENT_TYPE is not None and (
        data.get("task_type") == _EVENT_AGENT_TYPE.value
    ):
        raise HTTPException(
            status_code=status.HTTP_422_UNPROCESSABLE_CONTENT,
            detail=(
                "event_agent tasks can't be created directly. Every carrier "
                "already has the shipped triggers; switch one on from the "
                "carrier's Molly settings."
            ),
        )

    # Compliance reminders are seeded from a shipped catalog, one row per
    # preset per carrier, and this route is on the agent-tagged router. Refused
    # for the same reason as the three above: the rows already exist, and a
    # hand-built one would name no preset, so nothing could schedule it and its
    # handler would fail on every run.
    if _COMPLIANCE_REMINDER_TYPE is not None and (
        data.get("task_type") == _COMPLIANCE_REMINDER_TYPE.value
    ):
        raise HTTPException(
            status_code=status.HTTP_422_UNPROCESSABLE_CONTENT,
            detail=(
                "compliance_reminder tasks can't be created directly. Every "
                "carrier already has a row per shipped preset; switch one on "
                f"with {COMPLIANCE_REMINDER_PATH}."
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

    await _refuse_unconnected_chat_ids(db, client.id, data.get("telegram_chat_ids"))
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
    openapi_extra=agent_brief(
        "Returns one automation's full config, status and next run time. Its execution history is list_scheduled_task_runs.",
        params={
            "scheduled_task_id": "Id of the automation (scheduled task); find it with list_scheduled_tasks."
        },
    ),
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
    openapi_extra=agent_action(
        "create_automation",
        brief="Edits, pauses or resumes an automation; a schedule edit recomputes the next run. System ones take status only and some refuse. Remove: delete_scheduled_task.",
        params={
            "scheduled_task_id": "Id of the automation (scheduled task); find it with list_scheduled_tasks."
        },
    ),
    summary="Update a scheduled task (partial update)",
    description=(
        # Refusals first, and the whole block kept under 400 characters: the
        # generated manifest truncates this field there, so anything below the
        # cut is read by no sub-agent. What a model most needs is which calls
        # it must not retry — the schedule mechanics below are recoverable by
        # reading the error, a wrongly-retried refusal is not.
        "Partial update; send only the fields you change. task_type is "
        "immutable. Refusals, not retryable: compliance_reminder 403 (use the "
        "compliance-reminders route); daily_brief 403 except "
        "run_at_time/timezone; proactive_followup 403; compliance_scan 403 on "
        "pause; fmcsa_auto_sync and document_ai_backfill 403 on pause unless "
        "carrier policy allows. Resuming is always allowed. "
        "Any other system row takes status only. Touching any schedule field "
        "(schedule_type, interval_minutes, run_at_time, days_of_week, "
        "timezone, run_once_at) re-validates the whole schedule and recomputes "
        "next_run_at from now; sending schedule_type also clears the fields "
        "the new type does not use."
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
    if task.task_type == ScheduledTaskType.daily_brief:
        # Not reachable from the agent surface — see ``brief_router``. Refused
        # here rather than merely undocumented, so there is exactly one way to
        # *start* this carrier's brief and it is not a tool.
        #
        # Which is about the switch, not the clock. Refusing every field would
        # freeze `run_at_time` and `timezone` at the platform default for every
        # carrier, with no API path to either — and the brief's whole promise is
        # that it arrives in the morning. `07:00 America/Chicago` is a 5am
        # Telegram push on the west coast, so a carrier that cannot move it
        # turns the feature off instead. The `is_system` branch below would
        # refuse these too, so they are allowed here explicitly.
        edited = set(task_in.model_dump(exclude_unset=True).keys())
        if not edited.issubset(_DAILY_BRIEF_EDITABLE_FIELDS):
            raise HTTPException(
                status_code=status.HTTP_403_FORBIDDEN,
                detail=(
                    "The daily brief is enabled and disabled through "
                    f"{DAILY_BRIEF_ENABLEMENT_PATH}. Only "
                    f"{', '.join(sorted(_DAILY_BRIEF_EDITABLE_FIELDS))} "
                    "can be changed here."
                ),
            )
        update_data = task_in.model_dump(exclude_unset=True)
        for field, value in update_data.items():
            setattr(task, field, value)
        task.next_run_at = compute_next_run(task)
        db.add(task)
        await db.commit()
        await db.refresh(task)
        return task

    if task.task_type == _COMPLIANCE_REMINDER_TYPE:
        # The same gate the daily brief has, and for the same reason: a
        # reminder is a recurring outbound message, and this route is a tool.
        # The ``is_system`` branch below would otherwise let its ``status`` be
        # toggled, so the assistant could start the very thing the paused seed
        # exists to hold — and the untagged reminder router would be
        # decorative.
        #
        # Refusing every field, unlike the brief. The brief allows
        # ``run_at_time``/``timezone`` because it has no other way to set them;
        # a reminder's schedule comes from its preset and its lead time has a
        # route of its own, so there is nothing here that route cannot do.
        raise HTTPException(
            status_code=status.HTTP_403_FORBIDDEN,
            detail=(
                "Compliance reminders are switched on and configured with "
                f"{COMPLIANCE_REMINDER_PATH}."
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
            # The mandatory-automation policy is about the sweeps that the
            # seeder forces back to ``active`` — FMCSA Auto-Sync and Document
            # Analysis. An event trigger is not one of those: its seeder
            # deliberately leaves an existing row alone, and one of the shipped
            # triggers arrives paused, so "paused" is a state the catalog
            # already expects. Without this exemption the automations page
            # shows a pause control that answers 403 on every carrier without
            # the flag — including for the trigger the platform paused itself.
            #
            # The other config-scheduled type does not need naming here: a
            # compliance reminder is refused outright above and never reaches
            # this branch.
            if task.task_type != _EVENT_AGENT_TYPE and (
                not system_automations_pausable(client)
            ):
                raise HTTPException(
                    status_code=status.HTTP_403_FORBIDDEN,
                    detail="System automations are mandatory for this carrier",
                )
        elif requested_status is not None and _is_llm_event_trigger(task):
            # Resuming, and the row calls a model. The catalog seeds this one
            # paused on purpose — it spends the AI allowance per event and its
            # output goes to people, and the approval primitive that would make
            # that safe is a later workstream. This route is tagged, and the
            # agent acts as the signed-in user, so nothing but the tag can keep
            # it from resuming the thing the pause exists to hold. Pausing is
            # still allowed from here: the direction that stops work needs no
            # gate.
            raise HTTPException(
                status_code=status.HTTP_403_FORBIDDEN,
                detail=(
                    "This trigger calls a model and is paused until a person "
                    f"starts it. Use {EVENT_AGENT_ENABLEMENT_PATH}."
                ),
            )

    update_data = task_in.model_dump(exclude_unset=True)
    if update_data.get("telegram_chat_ids"):
        held = set(map(str, task.telegram_chat_ids or []))
        await _refuse_unconnected_chat_ids(
            db,
            client.id,
            [c for c in update_data["telegram_chat_ids"] if str(c) not in held],
        )
    for field, value in update_data.items():
        setattr(task, field, value)

    reactivated = (
        str(update_data.get("status", "")).lower() == ScheduledTaskStatus.active.value
    )
    if task.task_type == _EVENT_AGENT_TYPE:
        # An event trigger has no schedule to validate or compute — it is woken
        # by a domain event. ``schedule_type`` carries the enum's default and
        # means nothing here, so putting this row through ``validate_schedule``
        # refuses it for a missing ``interval_minutes``: resuming the one
        # trigger that ships paused would be a 422 about a field that does not
        # apply, and the whole LLM path would be unreachable through the API.
        #
        # The other config-scheduled type never arrives here: a compliance
        # reminder is refused outright further up, so this needs no second
        # member and stays a comparison rather than a set test.
        #
        # Keyed on the set rather than on ``event_agent``, because the
        # validation skip is a property of every config-scheduled type and a
        # third one should inherit it rather than 422 on a field it has not
        # got. What actually arrives here today is an event trigger: the other
        # member is refused above.
        #
        # An event trigger is woken by a domain event, never by the clock.
        # ``next_run_at`` staying NULL is the only thing keeping these rows out
        # of ``poll_due_tasks`` — its ``next_run_at <= now`` drops a NULL
        # rather than matching it. Forced rather than merely left alone, so no
        # edit can hand the row to the scheduler, which would dispatch it to a
        # runner with no handler for the type.
        task.next_run_at = None
    elif _SCHEDULE_FIELDS & update_data.keys() or reactivated:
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
    openapi_extra=agent_action(
        "create_automation",
        brief="PERMANENTLY deletes an automation (scheduled task); it stops running. System-managed ones refuse. No undo. Confirm first.",
        params={"scheduled_task_id": "Id of the scheduled task; list_scheduled_tasks."},
    ),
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
    openapi_extra=agent_action(
        "create_automation",
        brief="Runs an automation once now; a cron_agent run calls Molly and delivers to the task's channels. Daily brief, reminders, follow-ups, event triggers refuse.",
        params={
            "scheduled_task_id": "Id of the automation (scheduled task); find it with list_scheduled_tasks."
        },
    ),
    summary="Manually trigger an immediate run of a scheduled task",
    description=(
        # Kept under 400 characters on purpose: the generated agent tool
        # manifest truncates this field there, and what a sub-agent never
        # reads is the refusals — so they go near the front, not after the
        # polling advice.
        "Runs a scheduled task now. Four types always refuse and must not be "
        "retried: proactive_followup, daily_brief and compliance_reminder return "
        "403 (outbound messages managed from their own settings pages); "
        "event_agent returns 422 (a run is about a specific event; a manual one "
        "has none). Otherwise returns the run: pending, or failed if dispatch "
        "raised; check list_scheduled_task_runs before retrying."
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

    if task.task_type == ScheduledTaskType.daily_brief:
        # Same policy as create and update. A trigger is not a schedule, but it
        # is still an unsolicited outbound message — to the carrier's Telegram
        # groups, which the per-day dedup key does not cover — and it would
        # send from a row a human deliberately left paused.
        raise HTTPException(
            status_code=status.HTTP_403_FORBIDDEN,
            detail=(
                "The daily brief runs on its own morning schedule and can't be "
                "triggered manually. Switch it on with "
                f"{DAILY_BRIEF_ENABLEMENT_PATH}."
            ),
        )

    if task.task_type == _COMPLIANCE_REMINDER_TYPE:
        # Same policy as the daily brief, and the same reason: a trigger is not
        # a schedule, but it is still an unsolicited outbound message, and it
        # would send from a row a carrier deliberately left switched off. The
        # period dedup key does not help — a paused reminder has claimed no key
        # for this period, so the manual run's message goes out.
        raise HTTPException(
            status_code=status.HTTP_403_FORBIDDEN,
            detail=(
                "Compliance reminders send on the obligation's own schedule "
                "and can't be triggered manually. Switch one on with "
                f"{COMPLIANCE_REMINDER_PATH}."
            ),
        )

    if task.task_type == _EVENT_AGENT_TYPE:
        # An event trigger runs *about* something: both runners are handed an
        # event id and read the record it names. A manual run has no event, so
        # there is nothing coherent for one to do.
        #
        # Refused here rather than left to fail downstream. Without this the
        # run dispatches to the automation runner, whose handler registry has
        # no entry for the type, and the carrier gets a failed run reading "No
        # handler for task type: event_agent" — which says the trigger is
        # broken when it is only the wrong way to use it.
        raise HTTPException(
            status_code=status.HTTP_422_UNPROCESSABLE_CONTENT,
            detail=(
                "Event triggers run when their event happens and can't be "
                "triggered manually — there would be no event for the run to "
                "be about. Switch the trigger on and it fires on the next "
                "matching event."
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
    except Exception as exc:
        # A run whose message never reached the broker is executed by nothing,
        # and ``reap_zombie_runs`` only looks at ``running`` rows, so left
        # ``pending`` it would read as work still to come for good. Closed
        # instead, and returned as it then stands.
        logger.warning(
            "celery_dispatch_failed",
            task_id=task.id,
            run_id=run.id,
            error=type(exc).__name__,
        )
        await close_unqueued_run(db, run)

    return run


@router.get(
    "/{scheduled_task_id}/runs",
    response_model=list[ScheduledTaskRunRead],
    dependencies=[Depends(require_carrier_permission("automations.view"))],
    operation_id="list_scheduled_task_runs",
    openapi_extra=agent_brief(
        "Returns the 10 latest runs of one automation, newest first, with status and whether scheduled or manual. Check before re-triggering.",
        params={
            "scheduled_task_id": "Id of the automation (scheduled task); find it with list_scheduled_tasks."
        },
    ),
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


@brief_router.post(
    "/{scheduled_task_id}/llm-enablement",
    response_model=ScheduledTaskRead,
    dependencies=[Depends(require_carrier_permission("automations.manage"))],
    operation_id="set_event_agent_enablement",
)
async def set_event_agent_enablement(
    scheduled_task_id: int,
    db: AsyncSessionDep,
    current_user: CurrentUser,
    client: ClientDep,
    enabled: bool = Query(
        ..., description="True to start this model-calling trigger, false to stop it."
    ),
) -> Any:
    """Start or stop an event trigger that calls a model.

    On this router for the same reason the brief's switch is: it carries no
    ``agent:*`` tag, so it is not a tool, and the tagged update route refuses
    to resume one of these. A trigger that spends the AI allowance per event
    and writes prose to people is started by a person.

    Pausing works from either door — the direction that stops work needs no
    gate — and this one accepts ``enabled=false`` so a caller that has this
    path does not need the other.
    """
    result = await db.exec(
        select(ScheduledTask).where(
            ScheduledTask.id == scheduled_task_id,
            ScheduledTask.client_id == client.id,
        )
    )
    task = result.one_or_none()
    if task is None:
        raise HTTPException(
            status_code=status.HTTP_404_NOT_FOUND, detail="Scheduled task not found"
        )
    if not _is_llm_event_trigger(task):
        raise HTTPException(
            status_code=status.HTTP_400_BAD_REQUEST,
            detail=(
                "This route is only for event triggers that call a model. "
                "Every other automation is paused and resumed through "
                "PATCH /carriers/{client_id}/scheduled-tasks/{scheduled_task_id}."
            ),
        )

    task.status = ScheduledTaskStatus.active if enabled else ScheduledTaskStatus.paused
    # Left NULL either way. An event trigger is woken by a domain event, and
    # ``poll_due_tasks`` matches ``next_run_at <= now`` — a value here would put
    # a subscription on the scheduler as well.
    task.next_run_at = None
    db.add(task)
    await db.commit()
    await db.refresh(task)

    logger.info(
        "event_agent_enablement_changed",
        client_id=client.id,
        scheduled_task_id=task.id,
        catalog_key=(task.config or {}).get("catalog_key"),
        enabled=enabled,
        actor_user_id=current_user.id,
    )
    return task


@brief_router.post(
    "/daily-brief/enablement",
    response_model=ScheduledTaskRead,
    dependencies=[Depends(require_carrier_permission("automations.manage"))],
    operation_id="set_daily_brief_enablement",
)
async def set_daily_brief_enablement(
    db: AsyncSessionDep,
    current_user: CurrentUser,
    client: ClientDep,
    enabled: bool = Query(
        ..., description="True to start this carrier's daily brief, false to stop it."
    ),
) -> Any:
    """Start or stop this carrier's daily brief.

    Deliberately the only way to do either: the generic update route refuses
    ``daily_brief`` rows, and this router carries no ``agent:*`` tag, so a
    recurring outbound message can only be started by a person.
    """
    # ``one_or_none`` without a ``limit``: a second system brief for one
    # carrier is what ``uq_daily_brief_per_carrier`` exists to prevent, so a
    # second row here means that index is missing or was dropped. Raising says
    # so; a limit would quietly toggle whichever row came back first and leave
    # the other running.
    result = await db.exec(
        select(ScheduledTask).where(
            ScheduledTask.client_id == client.id,
            ScheduledTask.task_type == ScheduledTaskType.daily_brief,
            ScheduledTask.is_system.is_(True),
        )
    )
    task = result.one_or_none()
    if task is None:
        raise HTTPException(
            status_code=status.HTTP_404_NOT_FOUND,
            detail=(
                "This carrier has no daily brief automation. The row is "
                "seeded automatically for every carrier, so its absence "
                "means the seeding step has not run for this one — it "
                "cannot be created through create_scheduled_task."
            ),
        )

    task.status = ScheduledTaskStatus.active if enabled else ScheduledTaskStatus.paused
    # Computed rather than left where it was: a row resumed with a stale
    # ``next_run_at`` in the past runs immediately, so a carrier that switched
    # the brief on at 4pm would get one at 4pm.
    task.next_run_at = compute_next_run(task) if enabled else None
    db.add(task)
    await db.commit()
    await db.refresh(task)

    logger.info(
        "daily_brief_enablement_changed",
        client_id=client.id,
        enabled=enabled,
        actor_user_id=current_user.id,
        next_run_at=task.next_run_at.isoformat() if task.next_run_at else None,
    )
    return task
