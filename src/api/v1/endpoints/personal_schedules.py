"""``/users/me/schedules`` - a user's own scheduled Molly runs.

Not carrier-nested and not behind a carrier permission: a personal schedule
belongs to one user, any active user may keep their own, and nobody can see
anyone else's (another user's id is a 404). There is deliberately no ``agent:*``
tag on the router - Molly manages these through hand-written orchestrator
tools, not through generated REST tools.
"""

from __future__ import annotations

from typing import Any

import structlog
from fastapi import APIRouter, HTTPException, Query, status
from fleetmule_core.models.scheduled_task import (
    RunStatus,
    ScheduledTask,
    ScheduledTaskRun,
    ScheduledTaskStatus,
    ScheduledTaskType,
    ScheduleType,
    TriggeredBy,
)
from fleetmule_core.services.user_service import telegram_delivery_target
from sqlalchemy import func
from sqlmodel import col, select

from src.api.deps import AsyncSessionDep, CurrentUser
from src.schemas.personal_schedule import (
    PersonalSchedule,
    PersonalScheduleCreate,
    PersonalScheduleList,
    PersonalScheduleRunList,
    PersonalScheduleUpdate,
)
from src.schemas.scheduled_task import ScheduledTaskRunRead
from src.services.personal_schedule_service import (
    MAX_ACTIVE_SCHEDULES,
    MIN_INTERVAL_MINUTES,
    PERSONAL_SCOPE,
)
from src.services.schedule_service import (
    ScheduleValidationError,
    clear_unused_schedule_fields,
    compute_next_run,
    validate_schedule,
)
from src.workers.run_failure import close_unqueued_run

router = APIRouter()
logger = structlog.get_logger(__name__)

_NOT_FOUND = "Schedule not found"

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


def _unprocessable(detail: str) -> HTTPException:
    return HTTPException(
        status_code=status.HTTP_422_UNPROCESSABLE_CONTENT, detail=detail
    )


def _owned(user_id: int):
    """WHERE clauses selecting *user_id*'s own personal schedules."""
    return (
        col(ScheduledTask.scope) == PERSONAL_SCOPE,
        col(ScheduledTask.created_by) == user_id,
    )


async def _get_owned(db, user_id: int, schedule_id: int) -> ScheduledTask:
    task = (
        await db.exec(
            select(ScheduledTask).where(
                ScheduledTask.id == schedule_id, *_owned(user_id)
            )
        )
    ).first()
    if task is None:
        raise HTTPException(status_code=status.HTTP_404_NOT_FOUND, detail=_NOT_FOUND)
    return task


async def _last_run_statuses(db, task_ids: list[int]) -> dict[int, str]:
    """Status of each task's most recent run, by task id."""
    if not task_ids:
        return {}
    newest = (
        select(
            ScheduledTaskRun.scheduled_task_id,
            func.max(ScheduledTaskRun.id).label("run_id"),
        )
        .where(col(ScheduledTaskRun.scheduled_task_id).in_(task_ids))
        .group_by(ScheduledTaskRun.scheduled_task_id)
        .subquery()
    )
    rows = (
        await db.exec(
            select(ScheduledTaskRun.scheduled_task_id, ScheduledTaskRun.status).join(
                newest, ScheduledTaskRun.id == newest.c.run_id
            )
        )
    ).all()
    return {task_id: str(getattr(s, "value", s)) for task_id, s in rows}


def _read(task: ScheduledTask, last_status: str | None) -> PersonalSchedule:
    return PersonalSchedule(
        id=task.id,
        name=task.name,
        prompt=task.agent_prompt or "",
        schedule_type=str(getattr(task.schedule_type, "value", task.schedule_type)),
        run_once_at=task.run_once_at,
        interval_minutes=task.interval_minutes,
        run_at_time=task.run_at_time,
        days_of_week=task.days_of_week,
        timezone=task.timezone,
        delivery_channels=list(task.delivery_channels or []),
        status=str(getattr(task.status, "value", task.status)),
        next_run_at=task.next_run_at,
        last_run_at=task.last_run_at,
        last_run_status=last_status,
        created_at=task.created_at,
        updated_at=task.updated_at,
    )


async def _read_one(db, task: ScheduledTask) -> PersonalSchedule:
    statuses = await _last_run_statuses(db, [task.id])
    return _read(task, statuses.get(task.id))


async def _count_active(db, user_id: int, *, excluding: int | None = None) -> int:
    stmt = select(func.count(ScheduledTask.id)).where(
        *_owned(user_id), ScheduledTask.status == ScheduledTaskStatus.active
    )
    if excluding is not None:
        stmt = stmt.where(ScheduledTask.id != excluding)
    return (await db.execute(stmt)).scalar_one()


async def _check_active_limit(
    db, user_id: int, *, excluding: int | None = None
) -> None:
    if await _count_active(db, user_id, excluding=excluding) >= MAX_ACTIVE_SCHEDULES:
        raise _unprocessable(
            f"You can have at most {MAX_ACTIVE_SCHEDULES} active schedules. "
            "Pause or delete one first."
        )


def _validate(task: ScheduledTask) -> None:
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
        raise _unprocessable(str(exc)) from exc
    if (
        task.schedule_type == ScheduleType.interval
        and (task.interval_minutes or 0) < MIN_INTERVAL_MINUTES
    ):
        raise _unprocessable(
            f"A repeating schedule must be at least {MIN_INTERVAL_MINUTES} "
            "minutes (1 hour) apart. Use daily or weekly to run at a fixed time."
        )


def _clean_channels(channels: list[str], user) -> list[str]:
    cleaned = list(dict.fromkeys(channels))
    if not cleaned:
        raise _unprocessable("delivery_channels must name at least one channel")
    if "telegram" in cleaned and telegram_delivery_target(user) is None:
        raise _unprocessable(
            "Telegram is not linked to your account. Link it first or choose "
            "in_app delivery."
        )
    return cleaned


async def _default_timezone(db, user_id: int) -> str:
    """The user's own zone: their digest preference, else the platform default."""
    try:
        from fleetmule_core.models.agent_digest import (  # noqa: PLC0415
            DEFAULT_DIGEST_TIMEZONE,
        )
        from fleetmule_core.services.agent_digest import (  # noqa: PLC0415
            service as digest_service,
        )

        preference = await digest_service.get_preference(db, user_id)
        chosen = None if preference is None else preference.timezone
        return chosen or DEFAULT_DIGEST_TIMEZONE
    except (ImportError, AttributeError):
        return "UTC"


@router.get("/", response_model=PersonalScheduleList, summary="List my schedules")
async def list_my_schedules(db: AsyncSessionDep, current_user: CurrentUser) -> Any:
    tasks = list(
        (
            await db.exec(
                select(ScheduledTask)
                .where(*_owned(current_user.id))
                .order_by(col(ScheduledTask.created_at).desc(), col(ScheduledTask.id))
            )
        ).all()
    )
    statuses = await _last_run_statuses(db, [t.id for t in tasks])
    return PersonalScheduleList(
        items=[_read(t, statuses.get(t.id)) for t in tasks], total=len(tasks)
    )


@router.post(
    "/",
    response_model=PersonalSchedule,
    status_code=status.HTTP_201_CREATED,
    summary="Create a schedule for myself",
)
async def create_my_schedule(
    db: AsyncSessionDep, current_user: CurrentUser, body: PersonalScheduleCreate
) -> Any:
    await _check_active_limit(db, current_user.id)

    if body.delivery_channels is None:
        channels = (
            ["telegram"] if telegram_delivery_target(current_user) else ["in_app"]
        )
    else:
        channels = _clean_channels(list(body.delivery_channels), current_user)

    task = ScheduledTask(
        client_id=None,
        scope=PERSONAL_SCOPE,
        created_by=current_user.id,
        name=body.name.strip(),
        task_type=ScheduledTaskType.cron_agent,
        agent_prompt=body.prompt.strip(),
        schedule_type=body.schedule_type,
        interval_minutes=body.interval_minutes,
        run_at_time=body.run_at_time,
        days_of_week=body.days_of_week,
        run_once_at=body.run_once_at,
        timezone=body.timezone or await _default_timezone(db, current_user.id),
        delivery_channels=channels,
        is_system=False,
    )
    # Validate the input as sent, then drop what this schedule_type ignores.
    _validate(task)
    clear_unused_schedule_fields(task)
    task.next_run_at = compute_next_run(task)
    await task.save(db)
    logger.info(
        "personal_schedule_created",
        task_id=task.id,
        user_id=current_user.id,
        schedule_type=str(task.schedule_type),
        next_run_at=task.next_run_at,
    )
    return _read(task, None)


@router.get("/{schedule_id}", response_model=PersonalSchedule, summary="Get a schedule")
async def get_my_schedule(
    db: AsyncSessionDep, current_user: CurrentUser, schedule_id: int
) -> Any:
    return await _read_one(db, await _get_owned(db, current_user.id, schedule_id))


@router.patch(
    "/{schedule_id}", response_model=PersonalSchedule, summary="Update a schedule"
)
async def update_my_schedule(
    db: AsyncSessionDep,
    current_user: CurrentUser,
    schedule_id: int,
    body: PersonalScheduleUpdate,
) -> Any:
    task = await _get_owned(db, current_user.id, schedule_id)
    data = body.model_dump(exclude_unset=True)

    for required in ("name", "prompt", "schedule_type", "status"):
        if required in data and data[required] is None:
            raise _unprocessable(f"{required} cannot be null")

    if "prompt" in data:
        task.agent_prompt = data.pop("prompt").strip()
    if "name" in data:
        task.name = data.pop("name").strip()
    if "delivery_channels" in data:
        channels = data.pop("delivery_channels")
        task.delivery_channels = _clean_channels(list(channels or []), current_user)
    new_status = data.pop("status", None)

    schedule_changed = bool(_SCHEDULE_FIELDS & data.keys())
    for field, value in data.items():
        setattr(task, field, value)

    resuming = new_status == "active" and task.status != ScheduledTaskStatus.active
    if resuming:
        await _check_active_limit(db, current_user.id, excluding=task.id)
    if new_status is not None:
        task.status = ScheduledTaskStatus(new_status)

    if schedule_changed or resuming:
        _validate(task)
        clear_unused_schedule_fields(task)
        if task.status == ScheduledTaskStatus.active:
            task.next_run_at = compute_next_run(task)

    await task.save(db)
    logger.info(
        "personal_schedule_updated",
        task_id=task.id,
        user_id=current_user.id,
        fields=sorted(body.model_dump(exclude_unset=True).keys()),
    )
    return await _read_one(db, task)


@router.delete(
    "/{schedule_id}",
    status_code=status.HTTP_204_NO_CONTENT,
    summary="Delete a schedule",
)
async def delete_my_schedule(
    db: AsyncSessionDep, current_user: CurrentUser, schedule_id: int
) -> None:
    task = await _get_owned(db, current_user.id, schedule_id)
    await task.delete(db)
    logger.info(
        "personal_schedule_deleted", task_id=schedule_id, user_id=current_user.id
    )


@router.post(
    "/{schedule_id}/trigger",
    response_model=ScheduledTaskRunRead,
    status_code=status.HTTP_201_CREATED,
    summary="Run a schedule now",
)
async def trigger_my_schedule(
    db: AsyncSessionDep, current_user: CurrentUser, schedule_id: int
) -> Any:
    task = await _get_owned(db, current_user.id, schedule_id)
    run = ScheduledTaskRun(
        scheduled_task_id=task.id,
        client_id=None,
        status=RunStatus.pending,
        triggered_by=TriggeredBy.manual,
    )
    await run.save(db)
    try:
        from src.workers.tasks.agent_runner import execute_cron_agent  # noqa: PLC0415

        execute_cron_agent.delay(task.id, run.id)
    except Exception as exc:
        logger.warning(
            "celery_dispatch_failed",
            task_id=task.id,
            run_id=run.id,
            error=type(exc).__name__,
        )
        await close_unqueued_run(db, run)
    return run


@router.get(
    "/{schedule_id}/runs",
    response_model=PersonalScheduleRunList,
    summary="Run history of a schedule",
)
async def list_my_schedule_runs(
    db: AsyncSessionDep,
    current_user: CurrentUser,
    schedule_id: int,
    limit: int = Query(20, ge=1, le=100),
    offset: int = Query(0, ge=0),
) -> Any:
    await _get_owned(db, current_user.id, schedule_id)
    total = (
        await db.execute(
            select(func.count(ScheduledTaskRun.id)).where(
                ScheduledTaskRun.scheduled_task_id == schedule_id
            )
        )
    ).scalar_one()
    runs = (
        await db.exec(
            select(ScheduledTaskRun)
            .where(ScheduledTaskRun.scheduled_task_id == schedule_id)
            .order_by(
                col(ScheduledTaskRun.created_at).desc(),
                col(ScheduledTaskRun.id).desc(),
            )
            .offset(offset)
            .limit(limit)
        )
    ).all()
    return PersonalScheduleRunList(
        items=[ScheduledTaskRunRead.model_validate(r) for r in runs], total=total
    )
