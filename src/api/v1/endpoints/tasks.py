import re
import uuid
from dataclasses import dataclass
from datetime import UTC, date, datetime
from typing import Any

import structlog
from fastapi import APIRouter, Depends, HTTPException, UploadFile, status
from fleetmule_core.exceptions import ValidationError as DomainValidationError
from fleetmule_core.integrations.s3.s3_service import get_s3_service
from fleetmule_core.models.carrier import Alert
from fleetmule_core.models.dispute import Dispute, Lawyer
from fleetmule_core.models.document import normalize_entity_type
from fleetmule_core.models.driver import Driver
from fleetmule_core.models.subtask import Subtask
from fleetmule_core.models.task import (
    Task,
    TaskCreatedSource,
    TaskPriority,
    TaskStatus,
)
from fleetmule_core.models.task_attachment import TaskAttachment
from fleetmule_core.models.user import User
from fleetmule_core.models.user_carrier_role import UserCarrierRole
from fleetmule_core.rbac.carrier_role_service import has_carrier_permission
from fleetmule_core.services import audit_service, notification_service
from fleetmule_core.services.task_autoclose_service import (
    OPEN_STATUSES,
    overdue_open_predicate,
)
from sqlalchemy import case, func, or_
from sqlalchemy.orm import selectinload
from sqlmodel import select

from src.api.agent_action import NO_SIDE_EFFECT, agent_action, agent_brief
from src.api.deps import (
    AsyncSessionDep,
    ClientDep,
    CurrentUser,
    SubtaskDep,
    TaskAttachmentDep,
    TaskDep,
)
from src.api.v1.pagination import FleetPage, SortParams, apply_sorting, paginate
from src.deps.rbac import require_carrier_permission
from src.schemas.document import _ALLOWED_CONTENT_TYPES
from src.schemas.task import (
    AuditLogRead,
    FormerAssigneeRead,
    SubtaskCreate,
    SubtaskRead,
    SubtaskReorderRequest,
    SubtaskUpdate,
    TaskAttachmentPresignRequest,
    TaskAttachmentRead,
    TaskAttachmentRecordRequest,
    TaskBulkStatusRequest,
    TaskBulkStatusResponse,
    TaskCreateRequest,
    TaskDetailRead,
    TaskRead,
    TaskUpdate,
)
from src.utils.filenames import (
    is_inline_unsafe,
    resolve_content_type,
    sanitize_filename,
    storage_headers,
)
from src.utils.person_name import user_display_name
from src.utils.uploads import read_upload

logger = structlog.get_logger(__name__)

router = APIRouter()


async def _inject_subtask_counts(db: AsyncSessionDep, task: Task) -> None:
    """Set subtask_count and subtask_completed_count on a task for serialization."""
    count_stmt = select(
        func.count().label("total"),
        func.sum(case((Subtask.is_completed == True, 1), else_=0)).label(  # noqa: E712
            "completed"
        ),
    ).where(Subtask.task_id == task.id)
    result = await db.exec(count_stmt)
    row = result.one()
    object.__setattr__(task, "subtask_count", row.total or 0)
    object.__setattr__(task, "subtask_completed_count", row.completed or 0)


LINKED_DISPUTE = "dispute"
# A candidate is linked as a driver — candidates are drivers in a hiring stage.
LINKED_DRIVER = "driver"
# A compliance alert: the task, and the Inbox message it came from, join the
# alert's history (ENG-628).
LINKED_ALERT = "alert"

#: Linked types whose row must belong to the task's carrier, with the noun a
#: refusal names.
_OWNED_LINKS: dict[str, tuple[type, str]] = {
    LINKED_DISPUTE: (Dispute, "Dispute"),
    LINKED_ALERT: (Alert, "Alert"),
}


async def _link_owned(
    db: AsyncSessionDep,
    client_id: int,
    linked_entity_type: str | None,
    linked_entity_id: int | None,
) -> bool:
    """Whether a link to a carrier-owned type names a row of *client_id*.

    True for types this module does not check and for an empty link.
    """
    owned = _OWNED_LINKS.get(linked_entity_type or "")
    if owned is None or linked_entity_id is None:
        return True
    model, _noun = owned
    result = await db.exec(
        select(model.id).where(
            model.id == linked_entity_id,
            model.client_id == client_id,
        )
    )
    return result.first() is not None


async def _assert_link_owned(
    db: AsyncSessionDep,
    client_id: int,
    linked_entity_type: str | None,
    linked_entity_id: int | None,
) -> None:
    """Reject a link that points at another carrier's dispute or alert.

    ``linked_entity_*`` is polymorphic and unconstrained by a foreign key, so
    without this check a caller could store any carrier's id on their own
    task. Reads are already tenant-scoped, so this only stops the bad
    reference from being persisted in the first place.
    """
    if not await _link_owned(db, client_id, linked_entity_type, linked_entity_id):
        _model, noun = _OWNED_LINKS[linked_entity_type or ""]
        raise HTTPException(
            status_code=status.HTTP_422_UNPROCESSABLE_CONTENT,
            detail=f"{noun} not found for this carrier",
        )


async def _inject_dispute_summaries(
    db: AsyncSessionDep, client_id: int, tasks: list[Task]
) -> None:
    """Stamp read-only dispute fields onto tasks linked to a dispute.

    Date and lawyer come from the Dispute (+ Lawyer) row — the task only
    stores ``linked_entity_type`` / ``linked_entity_id``. Scoped by
    ``client_id`` so a foreign dispute id cannot leak onto this carrier.
    """
    dispute_ids = [
        t.linked_entity_id
        for t in tasks
        if t.linked_entity_type == LINKED_DISPUTE and t.linked_entity_id is not None
    ]
    if not dispute_ids:
        return

    result = await db.execute(
        select(Dispute, Lawyer.name)
        .select_from(Dispute)
        .outerjoin(Lawyer, Dispute.lawyer_id == Lawyer.id)
        .where(
            Dispute.client_id == client_id,
            Dispute.id.in_(dispute_ids),
        )
    )
    by_id: dict[int, tuple[Dispute, str | None]] = {}
    for dispute, lawyer_name in result.all():
        if dispute.id is None:
            continue
        by_id[dispute.id] = (dispute, lawyer_name)

    for task in tasks:
        if task.linked_entity_type != LINKED_DISPUTE or task.linked_entity_id is None:
            continue
        pair = by_id.get(task.linked_entity_id)
        if pair is None:
            continue
        dispute, lawyer_name = pair
        object.__setattr__(task, "dispute_status", dispute.status)
        object.__setattr__(task, "dispute_opened_at", dispute.opened_at)
        object.__setattr__(task, "dispute_due_date", dispute.due_date)
        object.__setattr__(task, "dispute_lawyer_name", lawyer_name)


async def _inject_linked_entity_labels(
    db: AsyncSessionDep, client_id: int, tasks: list[Task]
) -> None:
    """Stamp a human name for whatever each task is linked to.

    Without this the UI can only render "Driver #121", which names a database
    row rather than a person — the id is meaningless to a recruiter and is not
    what they would search for.

    Batched by type: one query for every driver across the whole page, one for
    every dispute, one for every alert, rather than a lookup per task. A
    candidate is linked as a driver (candidates are drivers in a hiring stage),
    so driver links resolve against ``drivers`` whatever the status.

    Every query is scoped by ``client_id`` for the same reason
    ``_inject_dispute_summaries`` is: a task carrying a foreign id must not be
    able to pull another carrier's driver name onto this response.
    """
    driver_ids = {
        t.linked_entity_id
        for t in tasks
        if t.linked_entity_type == LINKED_DRIVER and t.linked_entity_id is not None
    }
    dispute_ids = {
        t.linked_entity_id
        for t in tasks
        if t.linked_entity_type == LINKED_DISPUTE and t.linked_entity_id is not None
    }

    driver_names: dict[int, str] = {}
    if driver_ids:
        rows = await db.execute(
            select(Driver.id, Driver.first_name, Driver.last_name).where(
                Driver.client_id == client_id,
                Driver.id.in_(driver_ids),
            )
        )
        for did, first, last in rows.all():
            if did is None:
                continue
            name = f"{first or ''} {last or ''}".strip()
            if name:
                driver_names[did] = name

    alert_ids = {
        t.linked_entity_id
        for t in tasks
        if t.linked_entity_type == LINKED_ALERT and t.linked_entity_id is not None
    }
    alert_labels: dict[int, str] = {}
    if alert_ids:
        rows = await db.execute(
            select(Alert.id, Alert.title).where(
                Alert.client_id == client_id,
                Alert.id.in_(alert_ids),
            )
        )
        alert_labels = {aid: title for aid, title in rows.all() if aid and title}

    dispute_labels: dict[int, str] = {}
    if dispute_ids:
        rows = await db.execute(
            select(Dispute.id, Dispute.violation_code).where(
                Dispute.client_id == client_id,
                Dispute.id.in_(dispute_ids),
            )
        )
        for did, code in rows.all():
            if did is not None and code:
                dispute_labels[did] = code

    for task in tasks:
        if task.linked_entity_id is None:
            continue
        if task.linked_entity_type == LINKED_DRIVER:
            label = driver_names.get(task.linked_entity_id)
        elif task.linked_entity_type == LINKED_DISPUTE:
            label = dispute_labels.get(task.linked_entity_id)
        elif task.linked_entity_type == LINKED_ALERT:
            label = alert_labels.get(task.linked_entity_id)
        else:
            label = None
        if label:
            object.__setattr__(task, "linked_entity_label", label)


async def _enrich_task_read(db: AsyncSessionDep, task: Task) -> None:
    """Populate the non-column fields a single-task response serializes."""
    await _inject_subtask_counts(db, task)
    await _inject_dispute_summaries(db, task.client_id, [task])
    await _inject_linked_entity_labels(db, task.client_id, [task])


@dataclass(frozen=True)
class _ReplyApply:
    """An email-reply follow-up task's completion, still to be applied to what it
    verifies. Plain values, read while the task was loaded, so applying it never
    reads an ORM instance a rollback may have expired."""

    task_id: int
    linked_entity_type: str | None
    linked_entity_id: int


@dataclass(frozen=True)
class _Completed:
    """What completing a task leaves its caller to do once it has committed."""

    reply: _ReplyApply | None


async def _apply_reply_task_completion(
    db: AsyncSessionDep, reply: _ReplyApply | None, actor_id: int | None
) -> bool:
    """Apply an inbound-email follow-up task's completion to what it verifies.

    Both PEV employer replies and insurance-agent replies spawn a task linked
    via ``linked_entity_type``. Completing that task means the recruiter
    accepted the emailed answer:

    * ``pev_request`` — the linked PevRequest is marked completed
      (email-verified);
    * ``insurance_notification`` — the reply's verdict is recorded as the
      candidate's insurance response (a no-op when Molly's read was unclear).

    Run only after the completion is committed: the core helpers commit, so
    run earlier they would commit the caller's transaction partway through, and
    a failure would roll the completion back with them.

    Best-effort. A failure is logged and the session rolled back so it stays
    usable; returns True then, because the rollback expired every loaded
    instance and the caller must reload what it reads next.
    """
    if reply is None:
        return False
    try:
        if reply.linked_entity_type == "pev_request":
            from fleetmule_core.services.pev_service import pev_service

            await pev_service.complete_via_email_reply(
                db, pev_request_id=reply.linked_entity_id, actor_id=actor_id
            )
        elif reply.linked_entity_type == "insurance_notification":
            from fleetmule_core.services import insurance_notification_service

            await insurance_notification_service.record_response_from_reply(
                db,
                insurance_notification_id=reply.linked_entity_id,
                actor_id=actor_id,
            )
    except Exception:
        logger.exception(
            "reply_task_completion_apply_failed",
            task_id=reply.task_id,
            linked_entity_type=reply.linked_entity_type,
            linked_entity_id=reply.linked_entity_id,
        )
        await db.rollback()
        return True
    return False


async def _complete_task(
    db: AsyncSessionDep,
    task: Task,
    current_user: CurrentUser,
) -> _Completed | None:
    """Move *task* to done with everything completing a task does.

    The one way a task becomes done — PUT ``status=done``, ``/complete``, the
    bulk status action and the last subtask being ticked all come here — so
    their side effects cannot drift apart: completion stamp, open subtasks
    ticked, the team told, and an email-reply task applied to what it verifies.

    Returns None and changes nothing when the task is already done, read
    under a row lock so two requests racing to complete it (a double click)
    cannot both pass. A repeat must not move ``completed_at`` or notify the
    team a second time. The caller writes its own audit entry and commits,
    then passes the result's ``reply`` to ``_apply_reply_task_completion``.
    """
    locked = await db.exec(
        select(Task.status).where(Task.id == task.id).with_for_update()
    )
    if locked.one() == TaskStatus.done:
        return None

    now = datetime.now(UTC)
    task.status = TaskStatus.done
    task.completed_at = now
    task.completed_by = current_user.id

    # Auto-close all remaining subtasks (Linear-style)
    sub_result = await db.exec(
        select(Subtask).where(
            Subtask.task_id == task.id,
            Subtask.is_completed == False,  # noqa: E712
        )
    )
    for subtask in sub_result.all():
        subtask.is_completed = True
        subtask.completed_at = now
        subtask.completed_by = current_user.id
        db.add(subtask)
    db.add(task)
    await db.flush()

    # Wrapped: notification is a side effect and must not abort the completion.
    try:
        completer_name = user_display_name(current_user)
        await notification_service.notify_task_completed(
            client_id=task.client_id,
            task_id=task.id,
            task_title=task.title[:255],
            completed_by_name=completer_name,
            db=db,
        )
    except Exception:
        logger.exception("task_completed_notification_failed", task_id=task.id)
    reply = (
        _ReplyApply(task.id, task.linked_entity_type, task.linked_entity_id)
        if task.linked_entity_id
        else None
    )
    return _Completed(reply=reply)


def _visible_to(user_id: int, dialect_name: str) -> Any:
    """Which tasks a member without ``tasks.delete`` may see.

    Ones they created, are assigned to, or hold a subtask of — a subtask's
    assignee is told "assigned you a task" and must be able to open it. The
    one rule for the list, single-task routes and bulk status alike.
    """
    return or_(
        Task.created_by == user_id,
        Task.assignee_match(user_id, dialect_name),
        select(Subtask.id)
        .where(
            Subtask.task_id == Task.id,
            Subtask.client_id == Task.client_id,
            Subtask.assignee_id == user_id,
        )
        .exists(),
    )


async def _ensure_task_visible(
    db: AsyncSessionDep,
    task: Task,
    current_user: CurrentUser,
    client_id: int,
) -> None:
    """Raise 404 unless the caller is a task admin or the task is visible to them."""
    is_task_admin = await has_carrier_permission(
        db, current_user, client_id, "tasks.delete"
    )
    if is_task_admin:
        return
    visible = await db.exec(
        select(Task.id).where(
            Task.id == task.id,
            _visible_to(current_user.id, db.get_bind().dialect.name),
        )
    )
    if visible.first() is None:
        raise HTTPException(
            status_code=status.HTTP_404_NOT_FOUND, detail="Task not found"
        )


@router.get(
    "/",
    response_model=FleetPage[TaskRead],
    dependencies=[Depends(require_carrier_permission("tasks.view"))],
    operation_id="list_tasks",
    openapi_extra=agent_brief(
        "Lists the carrier's tasks, newest first, with subtask counts. Non-admins see only tasks they created, are assigned to or hold a subtask of. One task: get_task.",
        params={
            "status_filter": "Only tasks in this status: todo, in_progress, done or removed.",
            "priority": "Only tasks of this priority: low, normal, high or urgent.",
            "assignee_id": "Only tasks this user is assigned to; a user id from list_carrier_users.",
            "module": "Only tasks of this area, e.g. 'general' (manual tasks), 'hiring' or 'compliance'.",
            "linked_entity_type": "Only tasks linked to this kind of record: driver, candidate, dispute, alert, pev_request or insurance_notification. Pair with linked_entity_id.",
            "linked_entity_id": "Only tasks linked to this record id; use with linked_entity_type.",
            "overdue": "true returns only open tasks (todo or in_progress) whose due_date has passed.",
            "today": "The caller's local date, YYYY-MM-DD, that overdue compares due dates against; default today's UTC date.",
            "size": "Page size, 1-100 (default 50).",
        },
    ),
)
async def list_tasks(
    db: AsyncSessionDep,
    current_user: CurrentUser,
    client: ClientDep,
    sort: SortParams = Depends(),
    status_filter: TaskStatus | None = None,
    priority: TaskPriority | None = None,
    assignee_id: int | None = None,
    module: str | None = None,
    linked_entity_type: str | None = None,
    linked_entity_id: int | None = None,
    overdue: bool | None = None,
    today: date | None = None,
) -> Any:
    """List tasks for this client with optional filters.

    ``overdue=true`` returns only the derived "Overdue" group — open tasks
    (todo/in_progress) whose ``due_date`` has passed. There is no ``expired``
    status; overdue is computed from the due date on read.

    A due date is a calendar day the user picked, so "passed" means before
    *their* today: the board sends its local date as ``today``, the date it
    labels due dates against. Without one, today's UTC date stands in. Any
    real local date is within a day of it; one further off is refused.
    """
    utc_today = datetime.now(UTC).date()
    if today is not None and abs((today - utc_today).days) > 1:
        raise HTTPException(
            status_code=status.HTTP_422_UNPROCESSABLE_CONTENT,
            detail="today must be within a day of the current UTC date",
        )
    dialect_name = db.get_bind().dialect.name
    stmt = select(Task).where(Task.client_id == client.id)

    # Admin users (carrier_owner/carrier_admin) see all tasks;
    # regular users only the ones _visible_to them.
    is_task_admin = await has_carrier_permission(
        db, current_user, client.id, "tasks.delete"
    )
    if not is_task_admin:
        stmt = stmt.where(_visible_to(current_user.id, dialect_name))

    if status_filter is not None:
        stmt = stmt.where(Task.status == status_filter)
    if priority is not None:
        stmt = stmt.where(Task.priority == priority)
    if assignee_id is not None:
        # Filter to tasks where this user is among the assignees.
        stmt = stmt.where(Task.assignee_match(assignee_id, dialect_name))
    if module is not None:
        stmt = stmt.where(Task.module == module)
    if linked_entity_type is not None:
        stmt = stmt.where(
            Task.linked_entity_type == normalize_entity_type(linked_entity_type)
        )
    if linked_entity_id is not None:
        stmt = stmt.where(Task.linked_entity_id == linked_entity_id)
    if overdue:
        # Derived "Overdue" group: open tasks whose due_date has passed.
        stmt = stmt.where(overdue_open_predicate(today or utc_today))

    stmt = apply_sorting(
        stmt,
        sort,
        allowed_columns={
            "created_at": Task.created_at,
            "title": Task.title,
            "priority": Task.priority,
            "status": Task.status,
            "due_date": Task.due_date,
        },
        default_column=Task.created_at,
    )
    result = await paginate(db, stmt)

    # Inject subtask counts for each task in the page
    if result.items:
        task_ids = [t.id for t in result.items]
        count_stmt = (
            select(
                Subtask.task_id,
                func.count().label("total"),
                func.sum(
                    case((Subtask.is_completed == True, 1), else_=0)  # noqa: E712
                ).label("completed"),
            )
            .where(Subtask.task_id.in_(task_ids))
            .group_by(Subtask.task_id)
        )
        count_result = await db.exec(count_stmt)
        counts_map = {
            row.task_id: (row.total, row.completed or 0) for row in count_result.all()
        }
        for item in result.items:
            total, completed = counts_map.get(item.id, (0, 0))
            object.__setattr__(item, "subtask_count", total)
            object.__setattr__(item, "subtask_completed_count", completed)
        await _inject_dispute_summaries(db, client.id, result.items)
        await _inject_linked_entity_labels(db, client.id, result.items)

    return result


@router.post(
    "/",
    response_model=TaskRead,
    status_code=status.HTTP_201_CREATED,
    dependencies=[Depends(require_carrier_permission("tasks.create"))],
    operation_id="create_task",
    openapi_extra=agent_action(
        "create_task",
        brief="Creates a task on the carrier's task board. Each assignee except you gets an in-app notification. Subtasks are create_subtask; edit later with update_task.",
        params={
            "title": "Short task title, up to 500 characters.",
            "description": "Longer details of what needs doing, free text.",
            "priority": "low, normal (default), high or urgent.",
            "status": "Starting status: todo (default), in_progress, done or removed. Use todo unless the work is already under way.",
            "assignee_ids": "User ids of the carrier members who own the task (several allowed); ids come from list_carrier_users. Omit for unassigned.",
            "due_date": "Due date as ISO YYYY-MM-DD (no time).",
            "module": "Area the task belongs to, up to 50 characters: 'general' (default), 'hiring', 'compliance', ...",
            "linked_entity_type": "Kind of record the task is about: driver, candidate (a candidate id is a driver id), dispute, alert (a compliance alert id), pev_request or insurance_notification. Pair with linked_entity_id.",
            "linked_entity_id": "Id of the record named by linked_entity_type (driver or candidate id, dispute id, ...).",
            "notes": "Working notes kept apart from the description, free text.",
        },
    ),
)
async def create_task(
    db: AsyncSessionDep,
    current_user: CurrentUser,
    client: ClientDep,
    task_in: TaskCreateRequest,
) -> Any:
    """Create a new task under this client."""
    try:
        await _assert_link_owned(
            db, client.id, task_in.linked_entity_type, task_in.linked_entity_id
        )
        task = Task(
            client_id=client.id,
            created_by=current_user.id,
            **task_in.model_dump(),
        )
        # If created directly as done, set completion metadata
        if task.status == TaskStatus.done:
            task.completed_at = datetime.now(UTC)
            task.completed_by = current_user.id
        await task.save(db)

        await audit_service.record(
            db,
            actor=current_user,
            action="task.created",
            target_type="task",
            target_id=task.id,
            client_id=task.client_id,
            metadata={
                "title": task.title,
                "priority": task.priority.value,
                "status": task.status.value,
                "module": task.module,
            },
        )

        # Notify each assignee (except the creator self-assigning).
        # Wrapped in try/except: notification is a side-effect and must not abort task creation.
        assigner_name = user_display_name(current_user)
        for assignee_id in task.assignee_ids:
            if assignee_id == current_user.id:
                continue
            try:
                await notification_service.notify_task_assigned(
                    client_id=client.id,
                    task_id=task.id,
                    task_title=task.title[:255],
                    assignee_id=assignee_id,
                    assigner_name=assigner_name or current_user.email,
                    db=db,
                )
            except Exception:
                logger.exception(
                    "notify_task_assigned_failed",
                    task_id=task.id,
                    assignee_id=assignee_id,
                )

        await db.commit()

        await _enrich_task_read(db, task)
        return task
    except HTTPException:
        raise
    except DomainValidationError as exc:
        raise HTTPException(
            status_code=status.HTTP_400_BAD_REQUEST, detail=str(exc)
        ) from exc
    except Exception as exc:
        logger.exception(
            "create_task_failed",
            client_id=client.id,
            user_id=current_user.id,
            error=str(exc),
        )
        raise HTTPException(
            status_code=status.HTTP_500_INTERNAL_SERVER_ERROR,
            detail="Failed to create task",
        ) from exc


# Declared before ``/{task_id}``, which would otherwise take the path and 422.
@router.get(
    "/former-assignees",
    response_model=list[FormerAssigneeRead],
    dependencies=[Depends(require_carrier_permission("tasks.view"))],
    operation_id="list_task_former_assignees",
    openapi_extra=agent_brief(
        "Lists people still assigned open tasks here who are no longer active members, so their work can be found (list_tasks assignee_id) and reassigned.",
    ),
)
async def list_task_former_assignees(
    db: AsyncSessionDep,
    current_user: CurrentUser,
    client: ClientDep,
) -> Any:
    """Users still assigned open tasks here who are no longer active members.

    Removing a member leaves their id in ``assignee_ids``, and the member list
    the board's assignee filter is built from no longer names them, so their
    work could not be found to reassign. Scoped to the tasks the caller sees.
    """
    stmt = select(Task.assignee_ids).where(
        Task.client_id == client.id, Task.status.in_(OPEN_STATUSES)
    )
    if not await has_carrier_permission(db, current_user, client.id, "tasks.delete"):
        stmt = stmt.where(_visible_to(current_user.id, db.get_bind().dialect.name))
    assigned = {uid for ids in (await db.exec(stmt)).all() for uid in ids or []}
    if not assigned:
        return []
    members = await db.exec(
        select(UserCarrierRole.user_id)
        .join(User, User.id == UserCarrierRole.user_id)
        .where(
            UserCarrierRole.carrier_id == client.id,
            UserCarrierRole.user_id.in_(assigned),
            User.is_active == True,  # noqa: E712
        )
    )
    former = assigned - set(members.all())
    if not former:
        return []
    users = await db.exec(select(User).where(User.id.in_(former)))
    found = {u.id: u for u in users.all()}
    return [
        FormerAssigneeRead(
            id=uid,
            name=(
                f"{found[uid].first_name} {found[uid].last_name or ''}".strip()
                or found[uid].email
            )
            if uid in found
            else None,
        )
        for uid in sorted(former)
    ]


@router.get(
    "/{task_id}",
    response_model=TaskDetailRead,
    dependencies=[Depends(require_carrier_permission("tasks.view"))],
    operation_id="get_task",
    openapi_extra=agent_brief(
        "Returns one task with its attachments, subtasks and linked-record details. Edit history is get_task_history; the board is list_tasks.",
        params={"task_id": "Id of the task; find it with list_tasks."},
    ),
)
async def get_task(
    db: AsyncSessionDep,
    current_user: CurrentUser,
    client: ClientDep,
    task: TaskDep,
) -> Any:
    """Get task detail with attachments."""
    # Non-admins see only the tasks _visible_to them.
    await _ensure_task_visible(db, task, current_user, client.id)

    stmt = (
        select(Task)
        .where(Task.id == task.id)
        .options(selectinload(Task.attachments), selectinload(Task.subtasks))
    )
    result = await db.exec(stmt)
    task_detail = result.one()
    # Set subtask counts
    subtasks = task_detail.subtasks if task_detail.subtasks else []
    object.__setattr__(task_detail, "subtask_count", len(subtasks))
    object.__setattr__(
        task_detail,
        "subtask_completed_count",
        sum(1 for s in subtasks if s.is_completed),
    )
    await _inject_dispute_summaries(db, client.id, [task_detail])
    await _inject_linked_entity_labels(db, client.id, [task_detail])
    return task_detail


@router.put(
    "/{task_id}",
    response_model=TaskRead,
    dependencies=[Depends(require_carrier_permission("tasks.edit"))],
    operation_id="update_task",
    openapi_extra=agent_action(
        "update_task",
        brief="Edits a task; only fields sent change. New assignees are notified. status=done ticks all subtasks and notifies the team. Reassigning: creator or admin only.",
        params={
            "task_id": "Id of the task; find it with list_tasks.",
            "title": "New title, up to 500 characters.",
            "description": "New description; replaces the old text.",
            "priority": "New priority: low, normal, high or urgent.",
            "status": "New status: todo, in_progress, done or removed. done records who completed it and when; any other status clears that.",
            "assignee_ids": "Full replacement list of assignee user ids (from list_carrier_users), not an addition. Only users newly added are notified.",
            "due_date": "New due date as ISO YYYY-MM-DD.",
            "module": "New area, up to 50 characters, e.g. 'general', 'hiring', 'compliance'.",
            "linked_entity_type": "Kind of record the task is about: driver, candidate (a candidate id is a driver id), dispute, alert (a compliance alert id), pev_request or insurance_notification. Pair with linked_entity_id.",
            "linked_entity_id": "Id of the record named by linked_entity_type (driver or candidate id, dispute id, ...).",
            "notes": "New working notes; replaces the old text.",
        },
    ),
)
async def update_task(
    db: AsyncSessionDep,
    current_user: CurrentUser,
    client: ClientDep,
    task_in: TaskUpdate,
    task: TaskDep,
) -> Any:
    """Update a task."""
    update_data = task_in.model_dump(exclude_unset=True)

    # Only when the caller touches the link — validating on every edit would
    # block unrelated changes to rows that predate this check.
    if "linked_entity_type" in update_data or "linked_entity_id" in update_data:
        await _assert_link_owned(
            db,
            client.id,
            update_data.get("linked_entity_type", task.linked_entity_type),
            update_data.get("linked_entity_id", task.linked_entity_id),
        )

    is_creator = task.created_by == current_user.id
    is_task_admin = await has_carrier_permission(
        db, current_user, client.id, "tasks.delete"
    )
    # Refuse a change to the assignee set, not the field's presence: an edit
    # form resends the stored list with every save, and order is not meaning.
    if (
        not is_creator
        and not is_task_admin
        and "assignee_ids" in update_data
        and set(update_data["assignee_ids"] or []) != set(task.assignee_ids or [])
    ):
        raise HTTPException(
            status_code=status.HTTP_403_FORBIDDEN,
            detail="Only the task creator can reassign this task",
        )

    # Capture the prior assignee set so we can notify only newly-added users.
    prior_assignee_ids = set(task.assignee_ids or [])

    # Build changes diff BEFORE applying updates
    def _json_safe(v: Any) -> Any:
        """Convert a value to a JSON-serializable form for audit metadata."""
        if v is None:
            return None
        if hasattr(v, "value"):  # enum
            return v.value
        if hasattr(v, "isoformat"):  # date / datetime
            return v.isoformat()
        return v

    changes: dict[str, Any] = {}
    for field, new_value in update_data.items():
        old_value = getattr(task, field)
        old_safe = _json_safe(old_value)
        new_safe = _json_safe(new_value)
        if str(old_safe) != str(new_safe):
            changes[field] = {"before": old_safe, "after": new_safe}

    new_status = update_data.get("status")
    completing = new_status == TaskStatus.done and task.status != TaskStatus.done
    for field, value in update_data.items():
        if completing and field == "status":
            continue  # _complete_task makes this transition
        setattr(task, field, value)
    if new_status is not None and new_status != TaskStatus.done:
        task.completed_at = None
        task.completed_by = None

    completed = await _complete_task(db, task, current_user) if completing else None
    if completing and completed is None:
        # Another request completed it first; this one made no transition.
        changes.pop("status", None)

    await task.save(db)

    if changes:
        await audit_service.record(
            db,
            actor=current_user,
            action="task.updated",
            target_type="task",
            target_id=task.id,
            client_id=task.client_id,
            metadata={"changes": changes},
        )

    # Notify users newly added to the assignee list (excluding self-assignment).
    # Wrapped in try/except: notification is a side-effect and must not abort task update.
    if "assignee_ids" in changes:
        newly_assigned = set(task.assignee_ids or []) - prior_assignee_ids
        assigner_name = user_display_name(current_user)
        for assignee_id in newly_assigned:
            if assignee_id == current_user.id:
                continue
            try:
                await notification_service.notify_task_assigned(
                    client_id=client.id,
                    task_id=task.id,
                    task_title=task.title[:255],
                    assignee_id=assignee_id,
                    assigner_name=assigner_name or current_user.email,
                    db=db,
                )
            except Exception:
                logger.exception(
                    "notify_task_assigned_failed",
                    task_id=task.id,
                    assignee_id=assignee_id,
                )

    if changes:
        await db.commit()

    if completed and await _apply_reply_task_completion(
        db, completed.reply, current_user.id
    ):
        await db.refresh(task)

    await _enrich_task_read(db, task)
    return task


@router.delete(
    "/{task_id}",
    status_code=status.HTTP_204_NO_CONTENT,
    dependencies=[Depends(require_carrier_permission("tasks.edit"))],
    operation_id="delete_task",
    openapi_extra=agent_action(
        "delete_record",
        brief="PERMANENTLY deletes a task and its subtasks (creator or task admin only). Finishing a task is complete_task. No undo.",
        params={"task_id": "Id of the task; list_tasks."},
    ),
)
async def delete_task(
    db: AsyncSessionDep,
    current_user: CurrentUser,
    client: ClientDep,
    task: TaskDep,
) -> None:
    """Delete a task."""
    try:
        is_task_admin = await has_carrier_permission(
            db, current_user, client.id, "tasks.delete"
        )
        if task.created_by != current_user.id and not is_task_admin:
            raise HTTPException(
                status_code=status.HTTP_403_FORBIDDEN,
                detail="Only the task creator can delete this task",
            )
        title = task.title
        task_id = task.id
        metadata: dict = {"title": title}
        # The row goes, and inbox analysis re-reads a conversation's recent
        # messages on every pass: the key and conversation recorded here are
        # what stop it raising the task somebody just deleted again.
        if task.created_source == TaskCreatedSource.ai_agent:
            metadata["ai_dedup_key"] = task.ai_dedup_key
            metadata["source_conversation_id"] = task.source_conversation_id
        await audit_service.record(
            db,
            actor=current_user,
            action="task.deleted",
            target_type="task",
            target_id=task_id,
            client_id=task.client_id,
            metadata=metadata,
        )
        # Use db.delete + single commit to keep audit + delete atomic
        # (CRUDMixin.delete commits internally, which would split the transaction)
        await db.delete(task)
        await db.commit()
    except HTTPException:
        raise
    except DomainValidationError as exc:
        raise HTTPException(
            status_code=status.HTTP_400_BAD_REQUEST, detail=str(exc)
        ) from exc
    except Exception as exc:
        logger.exception(
            "delete_task_failed",
            client_id=client.id,
            user_id=current_user.id,
            error=str(exc),
        )
        raise HTTPException(
            status_code=status.HTTP_500_INTERNAL_SERVER_ERROR,
            detail="Failed to delete task",
        ) from exc


@router.post(
    "/{task_id}/complete",
    response_model=TaskRead,
    dependencies=[Depends(require_carrier_permission("tasks.edit"))],
    operation_id="complete_task",
    openapi_extra=agent_action(
        "close_task",
        brief="Marks a task done, ticks its open subtasks, notifies the carrier team. A PEV/insurance reply task also accepts the emailed answer. Reopen: update_task.",
        params={"task_id": "Id of the task; find it with list_tasks."},
    ),
)
async def complete_task(
    db: AsyncSessionDep,
    current_user: CurrentUser,
    task: TaskDep,
) -> Any:
    """Mark a task as complete.

    Idempotent: completing a task that is already done returns it unchanged,
    with no new completion stamp, audit entry or notification.
    """
    try:
        completed = await _complete_task(db, task, current_user)
        if completed:
            await task.save(db)
            await audit_service.record(
                db,
                actor=current_user,
                action="task.completed",
                target_type="task",
                target_id=task.id,
                client_id=task.client_id,
            )
            await db.commit()
            if await _apply_reply_task_completion(db, completed.reply, current_user.id):
                await db.refresh(task)

        await _enrich_task_read(db, task)
        return task
    except HTTPException:
        raise
    except DomainValidationError as exc:
        raise HTTPException(
            status_code=status.HTTP_400_BAD_REQUEST, detail=str(exc)
        ) from exc
    except Exception as exc:
        logger.exception(
            "complete_task_failed",
            client_id=task.client_id,
            user_id=current_user.id,
            error=str(exc),
        )
        raise HTTPException(
            status_code=status.HTTP_500_INTERNAL_SERVER_ERROR,
            detail="Failed to complete task",
        ) from exc


@router.post(
    "/bulk-status",
    response_model=TaskBulkStatusResponse,
    dependencies=[Depends(require_carrier_permission("tasks.edit"))],
    operation_id="bulk_update_task_status",
    openapi_extra=agent_action(
        "update_task",
        brief="Moves up to 200 tasks to one status; unseen or unknown ids are skipped and returned. done completes each as complete_task does. One task: update_task.",
        params={
            "task_ids": "Ids of the tasks to move, 1 to 200; find them with list_tasks.",
            "status": "Status for all of them: todo, in_progress, done or removed.",
        },
    ),
)
async def bulk_update_task_status(
    db: AsyncSessionDep,
    current_user: CurrentUser,
    client: ClientDep,
    body: TaskBulkStatusRequest,
) -> Any:
    """Move several tasks to a single status in one call.

    Primary use: recover the derived "Overdue" group (open tasks whose due date
    passed) back to ``todo`` or close them as ``done`` from the board's bulk
    action bar. Tasks the caller cannot see (see ``_visible_to``) or that don't
    exist are skipped rather than failing the batch.
    """
    is_task_admin = await has_carrier_permission(
        db, current_user, client.id, "tasks.delete"
    )

    task_ids = list(dict.fromkeys(body.task_ids))

    stmt = select(Task).where(Task.id.in_(task_ids), Task.client_id == client.id)
    if not is_task_admin:
        stmt = stmt.where(_visible_to(current_user.id, db.get_bind().dialect.name))
    result = await db.exec(stmt)
    tasks_by_id = {t.id: t for t in result.all()}

    updated_ids: list[int] = []
    skipped_ids: list[int] = []
    replies: list[_ReplyApply] = []

    for task_id in task_ids:
        task = tasks_by_id.get(task_id)
        if task is None:  # unknown, another carrier's, or not visible
            skipped_ids.append(task_id)
            continue
        if task.status == body.status:
            # No-op transition — count as updated so the client refreshes cleanly.
            updated_ids.append(task_id)
            continue

        old_status = task.status
        if body.status == TaskStatus.done:
            completed = await _complete_task(db, task, current_user)
            if completed is None:
                # Completed by someone else since it was read.
                updated_ids.append(task_id)
                continue
            if completed.reply is not None:
                replies.append(completed.reply)
        else:
            task.status = body.status
            task.completed_at = None
            task.completed_by = None

        db.add(task)
        await audit_service.record(
            db,
            actor=current_user,
            action="task.updated",
            target_type="task",
            target_id=task.id,
            client_id=task.client_id,
            metadata={
                "changes": {
                    "status": {
                        "before": old_status.value,
                        "after": body.status.value,
                    }
                },
                "bulk": True,
            },
        )
        updated_ids.append(task_id)

    # Not one commit for the batch: ``audit_service.record`` above commits each
    # task as it goes, so each row lock ends with its own iteration. The email
    # replies behind any reply tasks it completed run last, once every
    # completion they act on is committed.
    await db.commit()
    for reply in replies:
        await _apply_reply_task_completion(db, reply, current_user.id)

    return TaskBulkStatusResponse(updated_ids=updated_ids, skipped_ids=skipped_ids)


# ---------------------------------------------------------------------------
# Attachments
# ---------------------------------------------------------------------------


@router.post(
    "/{task_id}/attachments/upload",
    response_model=TaskAttachmentRead,
    status_code=status.HTTP_201_CREATED,
    dependencies=[Depends(require_carrier_permission("tasks.edit"))],
    operation_id="upload_task_attachment",
    openapi_extra=agent_action(
        "file_document",
        brief="Uploads a file (max 25 MB; PDF, image, Office, text or csv) onto a task. Remove it with delete_task_attachment, which keeps the stored file.",
        params={
            "task_id": "Id of the task; find it with list_tasks.",
            "file": "The file to attach, as a multipart upload.",
        },
    ),
)
async def upload_task_attachment(
    db: AsyncSessionDep,
    current_user: CurrentUser,
    client: ClientDep,
    task: TaskDep,
    file: UploadFile,
) -> Any:
    """Upload a file attachment to a task (server-side, max 25MB)."""
    await _ensure_task_visible(db, task, current_user, client.id)
    content = await read_upload(
        file, max_bytes=25 * 1024 * 1024, too_large_detail="File too large (max 25MB)"
    )

    # Type the upload from its bytes rather than the client's header, the same
    # way dispute documents do.  Trusting the header let an .html attachment in
    # under a ``text/plain`` label — inert, but recorded under a MIME that
    # lied about what the object held.  Markup has no place on a task
    # attachment (see ``_ALLOWED_CONTENT_TYPES``), so it is rejected outright.
    content_type = resolve_content_type(
        content, file.content_type or "application/octet-stream", file.filename
    )
    if content_type not in _ALLOWED_CONTENT_TYPES:
        raise HTTPException(
            status_code=status.HTTP_400_BAD_REQUEST,
            detail="Unsupported file type",
        )

    safe_name = sanitize_filename(file.filename or "attachment")
    uid = uuid.uuid4().hex[:12]
    s3_key = f"clients/{client.id}/tasks/{task.id}/attachments/{uid}/{safe_name}"

    # A no-op for the allowed types, kept so the "inert at rest" rule holds
    # here too if the allowlist ever grows a renderable type.
    storage_type, storage_disposition = storage_headers(content_type)

    s3 = get_s3_service()
    success = s3.upload_file(
        content, s3_key, storage_type, content_disposition=storage_disposition
    )
    if not success:
        logger.error(
            "task_attachment_upload_failed",
            task_id=task.id,
            s3_key=s3_key,
            size_bytes=len(content),
        )
        raise HTTPException(
            status_code=status.HTTP_502_BAD_GATEWAY,
            detail="Failed to upload file to storage",
        )

    attachment = TaskAttachment(
        task_id=task.id,
        client_id=client.id,
        s3_key=s3_key,
        filename=safe_name,
        mime_type=content_type,
        size_bytes=len(content),
        uploaded_by_id=current_user.id,
    )
    await attachment.save(db)

    await audit_service.record(
        db,
        actor=current_user,
        action="task.attachment_added",
        target_type="task",
        target_id=task.id,
        client_id=task.client_id,
        metadata={
            "filename": safe_name,
            "mime_type": content_type,
            "size_bytes": len(content),
        },
    )
    await db.commit()

    return attachment


# NO_SIDE_EFFECT on purpose: this only signs a URL. Nothing is attached until
# ``record_task_attachment`` records it, and that route is governed as
# ``file_document``.
@router.post(
    "/{task_id}/attachments/presign",
    dependencies=[Depends(require_carrier_permission("tasks.edit"))],
    operation_id="presign_task_attachment",
    openapi_extra=agent_action(
        NO_SIDE_EFFECT,
        brief="Returns a one-time storage URL for a browser upload to a task; attaches nothing until record_task_attachment. Sends no message. Agents: upload_task_attachment.",
        params={
            "task_id": "Id of the task; find it with list_tasks.",
            "filename": "Name of the file to upload, with extension.",
            "content_type": "MIME type of the file, e.g. 'application/pdf' or 'image/jpeg'; only PDF, images, Office files, text/plain, csv and octet-stream are accepted.",
        },
    ),
)
async def presign_task_attachment(
    db: AsyncSessionDep,
    current_user: CurrentUser,
    client: ClientDep,
    task: TaskDep,
    body: TaskAttachmentPresignRequest,
) -> Any:
    """Generate a presigned S3 URL for browser-direct upload."""
    await _ensure_task_visible(db, task, current_user, client.id)
    if body.content_type not in _ALLOWED_CONTENT_TYPES:
        raise HTTPException(
            status_code=status.HTTP_400_BAD_REQUEST,
            detail="Unsupported file type",
        )

    safe_name = sanitize_filename(body.filename)
    uid = uuid.uuid4().hex[:12]
    s3_key = f"clients/{client.id}/tasks/{task.id}/attachments/{uid}/{safe_name}"

    s3 = get_s3_service()
    result = s3.generate_presigned_url(s3_key, body.content_type)
    if not result:
        logger.error(
            "task_attachment_presign_failed",
            task_id=task.id,
            s3_key=s3_key,
        )
        raise HTTPException(
            status_code=status.HTTP_502_BAD_GATEWAY,
            detail="Failed to generate presigned URL",
        )

    # generate_presigned_url returns dict with "url" and "fields" keys
    return {
        "upload_url": result["url"],
        "fields": result["fields"],
        "key": s3_key,
        "filename": safe_name,
    }


@router.post(
    "/{task_id}/attachments",
    response_model=TaskAttachmentRead,
    status_code=status.HTTP_201_CREATED,
    dependencies=[Depends(require_carrier_permission("tasks.edit"))],
    operation_id="record_task_attachment",
    openapi_extra=agent_action(
        "file_document",
        brief="Registers a file already uploaded through presign_task_attachment as an attachment on the task. Remove it with delete_task_attachment (record only).",
        params={
            "task_id": "Id of the task; find it with list_tasks.",
            "s3_key": "The 'key' returned by presign_task_attachment; must be under this task's attachment path.",
            "filename": "File name shown on the task, with extension.",
            "mime_type": "MIME type of the uploaded file, as sent to presign_task_attachment.",
            "size_bytes": "Size of the uploaded file in bytes.",
        },
    ),
)
async def record_task_attachment(
    db: AsyncSessionDep,
    current_user: CurrentUser,
    client: ClientDep,
    task: TaskDep,
    body: TaskAttachmentRecordRequest,
) -> Any:
    """Record an attachment after a presigned upload completes."""
    await _ensure_task_visible(db, task, current_user, client.id)
    expected_prefix = f"clients/{client.id}/tasks/{task.id}/attachments/"
    if not body.s3_key.startswith(expected_prefix):
        raise HTTPException(
            status_code=status.HTTP_400_BAD_REQUEST,
            detail="Invalid s3_key — must match the presigned upload path",
        )

    # Sanitize the key to prevent path-traversal (e.g. "../../secret.pdf").
    # Expected format: {prefix}{uid}/{filename} — extract uid + filename,
    # sanitize the filename, and rebuild a canonical key.
    raw_key_suffix = body.s3_key[len(expected_prefix) :]
    parts = raw_key_suffix.split("/", 1)
    if len(parts) != 2 or not parts[0] or not parts[1]:
        raise HTTPException(
            status_code=status.HTTP_400_BAD_REQUEST,
            detail="Invalid s3_key format — expected {prefix}{uid}/{filename}",
        )
    uid_segment = parts[0]
    # uid must be a hex string (generated by uuid4().hex[:12]) — reject
    # traversal tokens like ".." or any non-hex characters.
    if not re.fullmatch(r"[a-f0-9]{8,32}", uid_segment):
        raise HTTPException(
            status_code=status.HTTP_400_BAD_REQUEST,
            detail="Invalid s3_key format — uid segment is not valid",
        )
    raw_filename = parts[1]
    safe_key_name = sanitize_filename(raw_filename)
    canonical_s3_key = f"{expected_prefix}{uid_segment}/{safe_key_name}"

    if body.mime_type not in _ALLOWED_CONTENT_TYPES:
        raise HTTPException(
            status_code=status.HTTP_400_BAD_REQUEST,
            detail="Unsupported file type",
        )

    safe_name = sanitize_filename(body.filename)

    attachment = TaskAttachment(
        task_id=task.id,
        client_id=client.id,
        s3_key=canonical_s3_key,
        filename=safe_name,
        mime_type=body.mime_type,
        size_bytes=body.size_bytes,
        uploaded_by_id=current_user.id,
    )
    await attachment.save(db)

    await audit_service.record(
        db,
        actor=current_user,
        action="task.attachment_added",
        target_type="task",
        target_id=task.id,
        client_id=task.client_id,
        metadata={
            "filename": safe_name,
            "mime_type": body.mime_type,
            "size_bytes": body.size_bytes,
        },
    )
    await db.commit()

    return attachment


@router.get(
    "/{task_id}/attachments/{attachment_id}/download",
    dependencies=[Depends(require_carrier_permission("tasks.view"))],
    operation_id="download_task_attachment",
    openapi_extra=agent_brief(
        "Returns a temporary download link for one task attachment; nothing is changed or sent. Attachment ids are on get_task.",
        params={
            "task_id": "Id of the task; find it with list_tasks.",
            "attachment_id": "Id of the attachment; listed on get_task.",
            "disposition": "'attachment' (default) downloads the file; 'inline' previews it in a browser where the type is safe.",
        },
    ),
)
async def download_task_attachment(
    db: AsyncSessionDep,
    current_user: CurrentUser,
    client: ClientDep,
    task: TaskDep,
    attachment: TaskAttachmentDep,
    disposition: str = "attachment",
) -> Any:
    """Get a presigned download URL for a task attachment."""
    await _ensure_task_visible(db, task, current_user, client.id)

    # The upload allowlist keeps markup out, but attachments predating it (or
    # written by another path) must not be previewable either.
    if is_inline_unsafe(attachment.mime_type):
        disposition = "attachment"

    s3 = get_s3_service()
    url = s3.get_presigned_download_url(
        attachment.s3_key,
        filename=attachment.filename,
        content_type=attachment.mime_type,
        disposition=disposition,
    )
    if url is None:
        logger.error(
            "task_attachment_download_url_failed",
            attachment_id=attachment.id,
            s3_key=attachment.s3_key,
        )
        raise HTTPException(
            status_code=status.HTTP_502_BAD_GATEWAY,
            detail="Failed to generate download URL",
        )
    return {"url": url}


@router.delete(
    "/{task_id}/attachments/{attachment_id}",
    status_code=status.HTTP_204_NO_CONTENT,
    dependencies=[Depends(require_carrier_permission("tasks.edit"))],
    operation_id="delete_task_attachment",
    openapi_extra=agent_action(
        "delete_record",
        brief="Removes an attachment from a task (record only; the stored file is kept). No undo through chat.",
        params={
            "task_id": "Id of the task; list_tasks.",
            "attachment_id": "Id of the attachment on that task.",
        },
    ),
)
async def delete_task_attachment(
    db: AsyncSessionDep,
    current_user: CurrentUser,
    client: ClientDep,
    task: TaskDep,
    attachment: TaskAttachmentDep,
) -> None:
    """Delete a task attachment (DB record only; S3 object retained)."""
    await _ensure_task_visible(db, task, current_user, client.id)
    filename = attachment.filename
    await audit_service.record(
        db,
        actor=current_user,
        action="task.attachment_removed",
        target_type="task",
        target_id=task.id,
        client_id=task.client_id,
        metadata={"filename": filename},
    )
    # Use db.delete + single commit to keep audit + delete atomic
    # (CRUDMixin.delete commits internally, which would split the transaction)
    await db.delete(attachment)
    await db.commit()


# ---------------------------------------------------------------------------
# Subtasks
# ---------------------------------------------------------------------------


async def _check_auto_close_parent(
    db: AsyncSessionDep,
    task: Task,
    current_user: CurrentUser,
) -> None:
    """If all subtasks are completed, auto-complete the parent task (Linear-style)."""
    stmt = select(Subtask).where(Subtask.task_id == task.id)
    result = await db.exec(stmt)
    subtasks = result.all()
    if not subtasks:
        return
    all_done = all(s.is_completed for s in subtasks)
    if not all_done or task.status == TaskStatus.done:
        return
    completed = await _complete_task(db, task, current_user)
    if completed is None:
        return
    await task.save(db)
    await audit_service.record(
        db,
        actor=current_user,
        action="task.auto_completed",
        target_type="task",
        target_id=task.id,
        client_id=task.client_id,
        metadata={"reason": "all_subtasks_completed"},
    )
    if await _apply_reply_task_completion(db, completed.reply, current_user.id):
        await db.refresh(task)


async def _notify_subtask_assignee(
    db: AsyncSessionDep,
    *,
    task: Task,
    subtask: Subtask,
    current_user: CurrentUser,
) -> None:
    """Notify a subtask's assignee that this checklist item is now theirs.

    Reuses the ``task_assigned`` event so it lands in the same inbox and obeys
    the same per-user preference as a whole-task assignment; the notification
    links to the parent task, which is where the subtask is actually opened.
    Self-assignment is skipped, and — like the task-level notifications above —
    a delivery failure must not abort the edit that triggered it.
    """
    assignee_id = subtask.assignee_id
    if assignee_id is None or assignee_id == current_user.id:
        return

    assigner_name = user_display_name(current_user)
    # Both titles allow 500 chars but land in a VARCHAR(255) ``entity_name``,
    # so cap the composed label before it reaches the insert.
    label = f"{subtask.title} ({task.title})"[:255]
    try:
        await notification_service.notify_task_assigned(
            client_id=task.client_id,
            task_id=task.id,
            task_title=label,
            assignee_id=assignee_id,
            assigner_name=assigner_name,
            db=db,
        )
    except Exception:
        logger.exception(
            "notify_subtask_assigned_failed",
            task_id=task.id,
            subtask_id=subtask.id,
            assignee_id=assignee_id,
        )


@router.get(
    "/{task_id}/subtasks",
    response_model=list[SubtaskRead],
    dependencies=[Depends(require_carrier_permission("tasks.view"))],
    operation_id="list_subtasks",
    openapi_extra=agent_brief(
        "Lists a task's subtasks (checklist items) in display order, with who completed each. Fuller task view: get_task.",
        params={"task_id": "Id of the task; find it with list_tasks."},
    ),
)
async def list_subtasks(
    db: AsyncSessionDep,
    current_user: CurrentUser,
    client: ClientDep,
    task: TaskDep,
) -> Any:
    """List subtasks for a task, ordered by sort_order."""
    await _ensure_task_visible(db, task, current_user, client.id)
    stmt = (
        select(Subtask)
        .where(Subtask.task_id == task.id)
        .order_by(Subtask.sort_order.asc(), Subtask.id.asc())
    )
    result = await db.exec(stmt)
    return result.all()


@router.post(
    "/{task_id}/subtasks",
    response_model=SubtaskRead,
    status_code=status.HTTP_201_CREATED,
    dependencies=[Depends(require_carrier_permission("tasks.edit"))],
    operation_id="create_subtask",
    openapi_extra=agent_action(
        "update_task",
        brief="Adds a checklist item to a task; reopens the task if it was done and notifies the subtask's assignee. Not a new task: create_task.",
        params={
            "task_id": "Id of the task; find it with list_tasks.",
            "title": "Subtask text, 1-500 characters.",
            "assignee_id": "User id of the one person responsible, from list_carrier_users. They are notified; omit for unassigned.",
        },
    ),
)
async def create_subtask(
    db: AsyncSessionDep,
    current_user: CurrentUser,
    client: ClientDep,
    task: TaskDep,
    body: SubtaskCreate,
) -> Any:
    """Create a new subtask under a task."""
    try:
        await _ensure_task_visible(db, task, current_user, client.id)

        # Auto-assign sort_order = max + 1
        max_stmt = select(func.max(Subtask.sort_order)).where(
            Subtask.task_id == task.id
        )
        max_result = await db.exec(max_stmt)
        max_order = max_result.one()
        next_order = (max_order or 0) + 1

        subtask = Subtask(
            task_id=task.id,
            client_id=client.id,
            title=body.title,
            assignee_id=body.assignee_id,
            sort_order=next_order,
            created_by=current_user.id,
        )
        await subtask.save(db)

        # If parent task is done, reopen it (Linear-style)
        if task.status == TaskStatus.done:
            task.status = TaskStatus.in_progress
            task.completed_at = None
            task.completed_by = None
            await task.save(db)
            await audit_service.record(
                db,
                actor=current_user,
                action="task.reopened",
                target_type="task",
                target_id=task.id,
                client_id=task.client_id,
                metadata={"reason": "subtask_added"},
            )

        await audit_service.record(
            db,
            actor=current_user,
            action="subtask.created",
            target_type="task",
            target_id=task.id,
            client_id=task.client_id,
            metadata={"subtask_id": subtask.id, "subtask_title": subtask.title},
        )

        await _notify_subtask_assignee(
            db, task=task, subtask=subtask, current_user=current_user
        )

        await db.commit()

        return subtask
    except HTTPException:
        raise
    except DomainValidationError as exc:
        raise HTTPException(
            status_code=status.HTTP_400_BAD_REQUEST, detail=str(exc)
        ) from exc
    except Exception as exc:
        logger.exception(
            "create_subtask_failed",
            client_id=client.id,
            user_id=current_user.id,
            error=str(exc),
        )
        raise HTTPException(
            status_code=status.HTTP_500_INTERNAL_SERVER_ERROR,
            detail="Failed to create subtask",
        ) from exc


@router.put(
    "/{task_id}/subtasks/{subtask_id}",
    response_model=SubtaskRead,
    dependencies=[Depends(require_carrier_permission("tasks.edit"))],
    operation_id="update_subtask",
    openapi_extra=agent_action(
        "update_task",
        brief="Edits a subtask's title, assignee or done flag. The last one ticked completes the parent task; unticking reopens it. New assignee notified. See toggle_subtask.",
        params={
            "task_id": "Id of the parent task; find it with list_tasks.",
            "subtask_id": "Id of the subtask; find it with list_subtasks.",
            "title": "New subtask text, up to 500 characters.",
            "is_completed": "true marks it done, false reopens it.",
            "assignee_id": "User id of the new owner, from list_carrier_users; they are notified. Omit to leave unchanged.",
        },
    ),
)
async def update_subtask(
    db: AsyncSessionDep,
    current_user: CurrentUser,
    client: ClientDep,
    task: TaskDep,
    subtask: SubtaskDep,
    body: SubtaskUpdate,
) -> Any:
    """Update a subtask."""
    await _ensure_task_visible(db, task, current_user, client.id)
    update_data = body.model_dump(exclude_unset=True)

    old_completed = subtask.is_completed
    prior_assignee_id = subtask.assignee_id

    for field, value in update_data.items():
        setattr(subtask, field, value)

    # Handle completion state changes
    if "is_completed" in update_data:
        if subtask.is_completed and not old_completed:
            subtask.completed_at = datetime.now(UTC)
            subtask.completed_by = current_user.id
        elif not subtask.is_completed and old_completed:
            subtask.completed_at = None
            subtask.completed_by = None

    await subtask.save(db)

    await audit_service.record(
        db,
        actor=current_user,
        action="subtask.updated",
        target_type="task",
        target_id=task.id,
        client_id=task.client_id,
        metadata={
            "subtask_id": subtask.id,
            "changes": update_data,
        },
    )

    if subtask.assignee_id != prior_assignee_id:
        await _notify_subtask_assignee(
            db, task=task, subtask=subtask, current_user=current_user
        )

    # Check if all subtasks done → auto-close parent
    if subtask.is_completed and not old_completed:
        await _check_auto_close_parent(db, task, current_user)
        # Refresh subtask after parent auto-close (same reason as in toggle_subtask).
        await db.refresh(subtask)

    # If subtask unchecked and parent was auto-completed, reopen parent
    if not subtask.is_completed and old_completed and task.status == TaskStatus.done:
        task.status = TaskStatus.in_progress
        task.completed_at = None
        task.completed_by = None
        await task.save(db)
        await audit_service.record(
            db,
            actor=current_user,
            action="task.reopened",
            target_type="task",
            target_id=task.id,
            client_id=task.client_id,
            metadata={"reason": "subtask_unchecked"},
        )
        await db.refresh(subtask)

    await db.commit()
    return subtask


@router.patch(
    "/{task_id}/subtasks/{subtask_id}/toggle",
    response_model=SubtaskRead,
    dependencies=[Depends(require_carrier_permission("tasks.edit"))],
    operation_id="toggle_subtask",
    openapi_extra=agent_action(
        "update_task",
        brief="Flips one subtask between done and open. The last one done completes the parent task; reopening one reopens it. To set an exact state use update_subtask.",
        params={
            "task_id": "Id of the parent task; find it with list_tasks.",
            "subtask_id": "Id of the subtask; find it with list_subtasks.",
        },
    ),
)
async def toggle_subtask(
    db: AsyncSessionDep,
    current_user: CurrentUser,
    client: ClientDep,
    task: TaskDep,
    subtask: SubtaskDep,
) -> Any:
    """Toggle subtask completion."""
    await _ensure_task_visible(db, task, current_user, client.id)

    was_completed = subtask.is_completed
    subtask.is_completed = not subtask.is_completed

    if subtask.is_completed:
        subtask.completed_at = datetime.now(UTC)
        subtask.completed_by = current_user.id
    else:
        subtask.completed_at = None
        subtask.completed_by = None

    await subtask.save(db)

    action = "subtask.completed" if subtask.is_completed else "subtask.reopened"
    await audit_service.record(
        db,
        actor=current_user,
        action=action,
        target_type="task",
        target_id=task.id,
        client_id=task.client_id,
        metadata={"subtask_id": subtask.id, "subtask_title": subtask.title},
    )

    # Check if all subtasks done → auto-close parent
    if subtask.is_completed and not was_completed:
        await _check_auto_close_parent(db, task, current_user)
        # Refresh subtask after parent auto-close to avoid MissingGreenlet
        # errors during response serialization: _check_auto_close_parent calls
        # task.save(db) which commits and refreshes task, potentially expiring
        # the subtask object in the session identity map.
        await db.refresh(subtask)

    # If subtask unchecked and parent was auto-completed, reopen parent
    if not subtask.is_completed and was_completed and task.status == TaskStatus.done:
        task.status = TaskStatus.in_progress
        task.completed_at = None
        task.completed_by = None
        await task.save(db)
        await audit_service.record(
            db,
            actor=current_user,
            action="task.reopened",
            target_type="task",
            target_id=task.id,
            client_id=task.client_id,
            metadata={"reason": "subtask_unchecked"},
        )
        await db.refresh(subtask)

    await db.commit()
    return subtask


@router.delete(
    "/{task_id}/subtasks/{subtask_id}",
    status_code=status.HTTP_204_NO_CONTENT,
    dependencies=[Depends(require_carrier_permission("tasks.edit"))],
    operation_id="delete_subtask",
    openapi_extra=agent_action(
        "delete_record",
        brief="PERMANENTLY deletes one subtask from a task. No undo.",
        params={
            "task_id": "Id of the parent task; list_tasks.",
            "subtask_id": "Id of the subtask; list_subtasks.",
        },
    ),
)
async def delete_subtask(
    db: AsyncSessionDep,
    current_user: CurrentUser,
    client: ClientDep,
    task: TaskDep,
    subtask: SubtaskDep,
) -> None:
    """Delete a subtask."""
    await _ensure_task_visible(db, task, current_user, client.id)
    await audit_service.record(
        db,
        actor=current_user,
        action="subtask.deleted",
        target_type="task",
        target_id=task.id,
        client_id=task.client_id,
        metadata={"subtask_id": subtask.id, "subtask_title": subtask.title},
    )
    await db.delete(subtask)
    await db.commit()


@router.post(
    "/{task_id}/subtasks/reorder",
    response_model=list[SubtaskRead],
    dependencies=[Depends(require_carrier_permission("tasks.edit"))],
    operation_id="reorder_subtasks",
    openapi_extra=agent_action(
        "update_task",
        brief="Sets the display order of a task's subtasks. Must list every subtask id exactly once; changes nothing else and sends nothing.",
        params={
            "task_id": "Id of the parent task; find it with list_tasks.",
            "subtask_ids": "Every subtask id of this task, once each, in the new top-to-bottom order; ids from list_subtasks.",
        },
    ),
)
async def reorder_subtasks(
    db: AsyncSessionDep,
    current_user: CurrentUser,
    client: ClientDep,
    task: TaskDep,
    body: SubtaskReorderRequest,
) -> Any:
    """Reorder subtasks for a task."""
    await _ensure_task_visible(db, task, current_user, client.id)

    # Fetch all subtasks for this task
    stmt = select(Subtask).where(Subtask.task_id == task.id)
    result = await db.exec(stmt)
    subtasks = {s.id: s for s in result.all()}

    # Validate: no duplicate IDs
    if len(body.subtask_ids) != len(set(body.subtask_ids)):
        raise HTTPException(
            status_code=status.HTTP_400_BAD_REQUEST,
            detail="Duplicate subtask IDs in reorder list",
        )

    # Validate: all provided IDs must belong to this task
    for sid in body.subtask_ids:
        if sid not in subtasks:
            raise HTTPException(
                status_code=status.HTTP_400_BAD_REQUEST,
                detail=f"Subtask {sid} not found in this task",
            )

    # Validate: must include all subtask IDs (complete permutation)
    if set(body.subtask_ids) != set(subtasks.keys()):
        raise HTTPException(
            status_code=status.HTTP_400_BAD_REQUEST,
            detail="Must include all subtask IDs for this task",
        )

    # Apply new order
    for idx, sid in enumerate(body.subtask_ids):
        subtasks[sid].sort_order = idx
        db.add(subtasks[sid])

    await db.commit()

    # Return updated list in new order
    return sorted(subtasks.values(), key=lambda s: s.sort_order)


# ---------------------------------------------------------------------------
# History
# ---------------------------------------------------------------------------


@router.get(
    "/{task_id}/history",
    response_model=list[AuditLogRead],
    dependencies=[Depends(require_carrier_permission("tasks.view"))],
    operation_id="get_task_history",
    openapi_extra=agent_brief(
        "Returns the audit trail of one task: creation, edits with before/after values, completion, subtasks and attachments, with who and when.",
        params={"task_id": "Id of the task; find it with list_tasks."},
    ),
)
async def get_task_history(
    db: AsyncSessionDep,
    current_user: CurrentUser,
    client: ClientDep,
    task: TaskDep,
) -> Any:
    """Get audit trail for a task."""
    await _ensure_task_visible(db, task, current_user, client.id)
    return await audit_service.list_for_target(db, "task", task.id)
