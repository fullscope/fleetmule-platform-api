"""What Molly did or asked to do, and the decisions on it — read tagged, write untagged.

**Two routers, and the split is the security boundary.** ``read_router`` holds
the listing and the detail, and ``api.py`` tags it ``agent:tasks`` so Molly can
say what is waiting on a person and what became of something she asked for.
``write_router`` holds approve, reject, undo and feedback and carries no tag:
the agent acts as the signed-in user, so an agent that could reach approve
would turn every proposal into an action it took on its own. Put new writes on
``write_router``.

Deciding follows ``fleetmule_core.services.agent_actions.service``: the
decider must hold the permission the held request's route enforces, and either
``agent.approve`` or — for an interactive proposal — be the person who asked.
A request whose route enforces no permission is decided only by an
``agent.approve`` holder. Approving is idempotent and a lapsed proposal answers
410. An approval is carried out by the ``execute_agent_action`` task, which
replays the held request as the approver.
"""

from datetime import UTC, datetime
from typing import Annotated, Any

from fastapi import APIRouter, Depends, HTTPException, Path, Query, Request, status
from fleetmule_core.models.agent_action import (
    AgentAction,
    AgentActionStatus,
    AgentSourceKind,
)
from fleetmule_core.models.carrier import Carrier
from fleetmule_core.models.user import User
from fleetmule_core.services.agent_actions import service
from sqlmodel import select
from sqlmodel.ext.asyncio.session import AsyncSession

from src.api.agent_action import APPROVAL_SURFACES_IN_CORE, agent_brief
from src.api.deps import AsyncSessionDep, ClientDep, CurrentUser
from src.api.errors import MAX_RECORD_ID
from src.deps.rbac import require_carrier_permission
from src.events.types import AgentEventType
from src.schemas.agent_actions import (
    AgentActionDecision,
    AgentActionFeedbackCreate,
    AgentActionListItem,
    AgentActionPage,
    AgentActionRead,
    AgentApprovalCount,
    AgentApprovalItem,
    AgentApprovalPage,
)
from src.services.agent_actions.executors import executor_for
from src.services.agent_actions.realtime import publish_from_app
from src.workers.tasks.agent_actions import enqueue_execution

#: Reads. Tagged ``agent:tasks`` in ``api.py`` — must stay side-effect free.
read_router = APIRouter()

#: Decisions. Deliberately untagged so no agent can reach these as tools.
write_router = APIRouter()

#: The caller's own approvals count, under ``/users``. Untagged.
me_router = APIRouter()

_VIEW = Depends(require_carrier_permission("agent.view"))

#: How a record's type is spelled: a snake_case name, as the policy middleware
#: records one from a route's ``*_id`` path parameter. Anything else names no
#: record, and a NUL in it would fail the listing on PostgreSQL with a 500.
ENTITY_TYPE_PATTERN = r"^[a-z][a-z0-9_]*$"

#: An agent action's id in a path, refused where no row can have it: an id past
#: ``MAX_RECORD_ID``, bound as a parameter, would fail the request with a 500
#: where the caller needs to hear the id is wrong. Path ids are also bounded
#: app-wide (``src/api/errors.py``); the ``entity_id`` query parameters are not,
#: so they carry the same bound themselves.
ActionId = Annotated[int, Path(ge=1, le=MAX_RECORD_ID)]


def _past_its_deadline(action: AgentAction) -> bool:
    """Whether *action*'s deadline has passed, the sweep having recorded it or not.

    The rule the service refuses a decision on — approve answers 410 — which
    holds from the deadline itself, while the row can still say ``proposed``.
    fleetmule-core keeps it in the private ``_is_past_expiry``
    (``services/agent_actions/service.py``), so it is restated here.
    """
    expires_at = action.expires_at
    if expires_at is None:
        return False
    if expires_at.tzinfo is None:
        expires_at = expires_at.replace(tzinfo=UTC)
    return expires_at <= datetime.now(UTC)


async def action_affordances(
    db: AsyncSession, action: AgentAction, user: User
) -> dict[str, bool]:
    """What *user* may do about *action* now, by the rules its write routes enforce.

    The activity feed asks this too, so a button there cannot offer what the
    route behind it refuses.
    """
    decidable = action.status is AgentActionStatus.proposed and not (
        _past_its_deadline(action)
    )
    undoable = executor_for(action).can_undo(action)
    # The decide rule is asked only of a proposal; the undo rule is asked once
    # and serves both undo and feedback. They differ: the person who asked may
    # confirm their own chat proposal, never undo it.
    reviewer = await service.can_undo(db, action, user)
    return {
        "can_decide": decidable and await service.can_decide(db, action, user),
        "can_undo": undoable and reviewer,
        # Feedback is held to the undo rule but needs no reversal to exist.
        "can_give_feedback": reviewer,
    }


async def _locked(db: AsyncSession, carrier_id: int, action_id: int) -> AgentAction:
    try:
        return await service.get_action(
            db, carrier_id=carrier_id, action_id=action_id, for_update=True
        )
    except service.AgentActionNotFound as exc:
        raise HTTPException(
            status_code=status.HTTP_404_NOT_FOUND, detail="Agent action not found"
        ) from exc


async def _read(db: AsyncSession, action: AgentAction, user: User) -> AgentActionRead:
    return AgentActionRead.from_model(
        action, **await action_affordances(db, action, user)
    )


@read_router.get(
    "",
    response_model=AgentActionPage,
    dependencies=[_VIEW],
    operation_id="list_agent_actions",
    openapi_extra=agent_brief(
        "Lists what Molly did or proposed for this carrier, newest first. status=proposed waits for a person and has NOT run. Approving/undoing is done in the web app.",
        params={
            "status": "Only actions in this state: proposed (waiting for a person), approved, executing, executed, rejected, expired, failed, undone or shadowed (recorded, never run).",
            "source_kind": "Only actions from this source: chat, cron_agent, background_agent, event_agent, autopilot or digest.",
            "entity_type": "Only actions on this kind of record, lowercase, e.g. 'driver'. Use with entity_id.",
            "entity_id": "Only actions on this record id (with entity_type).",
            "limit": "Page size, 1-200 (default 50).",
            "offset": "Number of rows to skip, for paging (default 0).",
        },
    ),
)
async def list_agent_actions(
    db: AsyncSessionDep,
    current_user: CurrentUser,
    client: ClientDep,
    status_filter: AgentActionStatus | None = Query(None, alias="status"),
    source_kind: AgentSourceKind | None = Query(None),
    entity_type: str | None = Query(None, max_length=50, pattern=ENTITY_TYPE_PATTERN),
    entity_id: int | None = Query(None, ge=1, le=MAX_RECORD_ID),
    limit: int = Query(50, ge=1, le=200),
    offset: int = Query(0, ge=0),
) -> Any:
    """Actions Molly took or asked to take for this carrier, newest first.

    ``status=proposed`` is what is waiting for a person to decide; nothing in
    that state has happened. Narrow by ``source_kind`` or by one record with
    ``entity_type`` and ``entity_id``. Paginated with ``limit``/``offset``, and
    ``has_more`` says whether another page exists.
    """
    rows = (
        await db.exec(
            service.listing_statement(
                carrier_id=client.id,
                status=status_filter,
                source_kind=source_kind,
                entity_type=entity_type,
                entity_id=entity_id,
            )
            .offset(offset)
            .limit(limit + 1)
        )
    ).all()
    items = [
        AgentActionListItem.from_model(
            row, **await action_affordances(db, row, current_user)
        )
        for row in rows[:limit]
    ]
    return AgentActionPage(
        items=items, limit=limit, offset=offset, has_more=len(rows) > limit
    )


@read_router.get(
    "/{action_id}",
    response_model=AgentActionRead,
    dependencies=[_VIEW],
    operation_id="get_agent_action",
    openapi_extra=agent_brief(
        "One Molly action in full: the request it holds, who decided it, the outcome and what the caller may do. Deciding or undoing is done by a person in the web app.",
        params={
            "action_id": "Id of the action; find it with list_agent_actions.",
        },
    ),
)
async def get_agent_action(
    action_id: ActionId,
    db: AsyncSessionDep,
    current_user: CurrentUser,
    client: ClientDep,
) -> Any:
    """One action in full: the request it holds, the decision, and the outcome."""
    try:
        action = await service.get_action(db, carrier_id=client.id, action_id=action_id)
    except service.AgentActionNotFound as exc:
        raise HTTPException(
            status_code=status.HTTP_404_NOT_FOUND, detail="Agent action not found"
        ) from exc
    return await _read(db, action, current_user)


async def _decide(
    db: AsyncSession,
    *,
    carrier_id: int,
    action_id: int,
    user: User,
    body: AgentActionDecision | None,
    approve: bool,
    app: Any,
) -> AgentActionRead:
    action = await _locked(db, carrier_id, action_id)
    note = body.note if body is not None else None
    try:
        if approve:
            action = await service.approve(db, action=action, approver=user, note=note)
        else:
            action = await service.reject(db, action=action, rejector=user, note=note)
    except service.AgentActionDecisionForbidden as exc:
        raise HTTPException(
            status_code=status.HTTP_403_FORBIDDEN, detail=str(exc)
        ) from exc
    except service.AgentActionExpired as exc:
        # The service recorded the lapse before refusing, and a browser still
        # showing the proposal should hear that it is gone.
        await publish_from_app(
            app,
            AgentEventType.ACTION_DECIDED,
            carrier_id=carrier_id,
            action_id=action_id,
            status=AgentActionStatus.expired.value,
        )
        raise HTTPException(status_code=status.HTTP_410_GONE, detail=str(exc)) from exc
    if action.status is AgentActionStatus.approved:
        # Also on a repeated approval that nothing has run yet: only one run
        # can claim the action, so a second enqueue cannot run it twice.
        enqueue_execution(action.id)
    await publish_from_app(
        app,
        AgentEventType.ACTION_DECIDED,
        carrier_id=carrier_id,
        action_id=action.id,
        status=action.status.value,
    )
    return await _read(db, action, user)


@write_router.post(
    "/{action_id}/approve",
    response_model=AgentActionRead,
    operation_id="approve_agent_action",
)
async def approve_agent_action(
    action_id: ActionId,
    request: Request,
    db: AsyncSessionDep,
    current_user: CurrentUser,
    client: ClientDep,
    body: AgentActionDecision | None = None,
) -> Any:
    """Approve what Molly asked to do. It runs as you, with your permissions.

    Approving an action that was already decided returns it as it stands. A
    proposal that lapsed before anyone decided it answers 410 and runs nothing.
    """
    return await _decide(
        db,
        carrier_id=client.id,
        action_id=action_id,
        user=current_user,
        body=body,
        approve=True,
        app=request.app,
    )


@write_router.post(
    "/{action_id}/reject",
    response_model=AgentActionRead,
    operation_id="reject_agent_action",
)
async def reject_agent_action(
    action_id: ActionId,
    request: Request,
    db: AsyncSessionDep,
    current_user: CurrentUser,
    client: ClientDep,
    body: AgentActionDecision | None = None,
) -> Any:
    """Turn down what Molly asked to do. Nothing runs, and the request is discarded."""
    return await _decide(
        db,
        carrier_id=client.id,
        action_id=action_id,
        user=current_user,
        body=body,
        approve=False,
        app=request.app,
    )


@write_router.post(
    "/{action_id}/undo",
    response_model=AgentActionRead,
    operation_id="undo_agent_action",
)
async def undo_agent_action(
    action_id: ActionId,
    request: Request,
    db: AsyncSessionDep,
    current_user: CurrentUser,
    client: ClientDep,
) -> Any:
    """Take back an action Molly carried out, where it can be taken back.

    409 when it cannot: its kind has no reversal, or the record it made has
    moved on (a task somebody completed, a claim somebody is working).
    """
    action = await _locked(db, client.id, action_id)
    if action.status is AgentActionStatus.undone:
        return await _read(db, action, current_user)
    # Checked before the reversal runs; ``mark_undone`` would refuse only after.
    if not await service.can_undo(db, action, current_user):
        raise HTTPException(
            status_code=status.HTTP_403_FORBIDDEN,
            detail="You do not have permission to undo this action.",
        )
    executor = executor_for(action)
    if not executor.can_undo(action):
        raise HTTPException(
            status_code=status.HTTP_409_CONFLICT,
            detail="This action cannot be undone.",
        )
    reversal = await executor.undo(db, action)
    if not reversal.reversed:
        await db.rollback()
        raise HTTPException(
            status_code=status.HTTP_409_CONFLICT,
            detail={"reason": reversal.reason, "details": reversal.details},
        )
    action = await service.mark_undone(
        db,
        action=action,
        user=current_user,
        undo={"reason": reversal.reason, "details": reversal.details},
    )
    await publish_from_app(
        request.app,
        AgentEventType.ACTION_UNDONE,
        carrier_id=client.id,
        action_id=action.id,
        status=action.status.value,
    )
    return await _read(db, action, current_user)


@write_router.post(
    "/{action_id}/feedback",
    response_model=AgentActionRead,
    dependencies=[_VIEW],
    operation_id="record_agent_action_feedback",
)
async def record_agent_action_feedback(
    action_id: ActionId,
    body: AgentActionFeedbackCreate,
    db: AsyncSessionDep,
    current_user: CurrentUser,
    client: ClientDep,
) -> Any:
    """Say whether Molly got this one right. The latest verdict replaces any other."""
    action = await _locked(db, client.id, action_id)
    try:
        action = await service.record_feedback(
            db,
            action=action,
            user=current_user,
            feedback=body.feedback,
            note=body.note,
        )
    except service.AgentActionDecisionForbidden as exc:
        raise HTTPException(
            status_code=status.HTTP_403_FORBIDDEN, detail=str(exc)
        ) from exc
    return await _read(db, action, current_user)


@me_router.get(
    "/me/agent-approvals/count",
    response_model=AgentApprovalCount,
    operation_id="count_my_agent_approvals",
)
async def count_my_agent_approvals(
    db: AsyncSessionDep, current_user: CurrentUser
) -> Any:
    """How many live proposals, on any of your carriers, you could decide now."""
    return AgentApprovalCount(
        count=await service.count_awaiting_decision(db, current_user)
    )


# Reads through ``service.list_awaiting_decision``, which arrives with the core
# release after the actions: not mounted at a pin that predates it.
if APPROVAL_SURFACES_IN_CORE:

    @me_router.get(
        "/me/agent-approvals",
        response_model=AgentApprovalPage,
        operation_id="list_my_agent_approvals",
    )
    async def list_my_agent_approvals(
        db: AsyncSessionDep,
        current_user: CurrentUser,
        limit: int = Query(25, ge=1, le=100),
        offset: int = Query(0, ge=0),
    ) -> Any:
        """What Molly is waiting on you to decide, on any of your carriers, newest first.

        The same proposals ``/me/agent-approvals/count`` counts. Paginated with
        ``limit``/``offset``, and ``has_more`` says whether another page exists.
        """
        rows = await service.list_awaiting_decision(
            db, current_user, limit=limit + 1, offset=offset
        )
        page = rows[:limit]
        carrier_ids = {row.client_id for row in page}
        names: dict[int, str] = {}
        if carrier_ids:
            names = dict(
                (
                    await db.exec(
                        select(Carrier.id, Carrier.name).where(
                            Carrier.id.in_(carrier_ids)
                        )
                    )
                ).all()
            )
        items = [
            AgentApprovalItem(
                **AgentActionListItem.fields_from(
                    row, **await action_affordances(db, row, current_user)
                ),
                carrier_name=names.get(row.client_id),
            )
            for row in page
        ]
        return AgentApprovalPage(
            items=items, limit=limit, offset=offset, has_more=len(rows) > limit
        )
