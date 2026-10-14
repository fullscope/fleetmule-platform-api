"""What Molly did for a carrier, from every record of it — reads only, tagged.

``read_router`` is tagged ``agent:tasks`` in ``api.py``, beside the agent-action
listing, so Molly can say what she has done and what is waiting on a person.
Nothing here changes anything. Deciding, undoing and rating an item go through
``agent_actions.write_router`` and pausing her through
``agent_policy.write_router``, both untagged, so a write added to this router
would be the one door to them an agent could reach.

What counts as one item, and where it stands, is
``fleetmule_core.services.agent_activity_service``'s. This module adds what the
person reading may do about each item.
"""

from datetime import UTC, datetime
from typing import Any

# Imported as a dotted path rather than ``from fleetmule_core.services import``:
# at a core pin without the feed, this form raises ModuleNotFoundError, which
# is what tests/unit/test_src_imports_at_the_pin.py accepts; the other raises
# ImportError.
import fleetmule_core.services.agent_activity_service as activity
from fastapi import APIRouter, Depends, HTTPException, Query, status
from fleetmule_core.models.user import User
from fleetmule_core.services.agent_activity_service import ActivityEntry
from sqlmodel.ext.asyncio.session import AsyncSession

from src.api.agent_action import agent_brief
from src.api.deps import AsyncSessionDep, ClientDep, CurrentUser
from src.api.v1.endpoints.agent_actions import (
    ENTITY_TYPE_PATTERN,
    MAX_RECORD_ID,
    action_affordances,
)
from src.deps.rbac import has_carrier_permission, require_carrier_permission
from src.schemas.agent_activity import (
    AgentActivityEntity,
    AgentActivityHidden,
    AgentActivityItem,
    AgentActivityPage,
    AgentActivitySummary,
)

#: Reads. Tagged ``agent:tasks`` in ``api.py`` — must stay side-effect free.
read_router = APIRouter()

_VIEW = Depends(require_carrier_permission("agent.view"))

#: The deepest offset served. The feed is sorted in the database across four
#: tables, so a page far down pays for sorting everything above it.
_MAX_OFFSET = 5000


def _require_pair(entity_type: str | None, entity_id: int | None) -> None:
    if (entity_type is None) != (entity_id is None):
        raise HTTPException(
            status_code=status.HTTP_422_UNPROCESSABLE_ENTITY,
            detail="entity_type and entity_id must be given together.",
        )


def _in_utc(since: datetime) -> datetime:
    """*since* as an instant in UTC, a bare one read as UTC.

    An offset can carry a valid datetime out of range once it is in UTC —
    ``0001-01-01T00:00:00+05:00`` — where PostgreSQL's driver would fail the
    query with a 500, so it is refused as a 422 instead. Each route calls this
    itself: a validator attached to the parameter's type was not applied to the
    summary's required ``since``.
    """
    if since.tzinfo is None:
        return since.replace(tzinfo=UTC)
    try:
        return since.astimezone(UTC)
    except OverflowError as exc:
        raise HTTPException(
            status_code=status.HTTP_422_UNPROCESSABLE_ENTITY,
            detail="since is out of range once read in UTC.",
        ) from exc


#: Which of the feed a reader may see, as core's ``reader_visibility`` rules it
#: where the installed core has one — the digest reads the same rule. A core
#: that carries the feed and predates that function gets the copy in
#: :func:`_visibility`, which can go once the pin carries it.
_reader_visibility = getattr(activity, "reader_visibility", None)


async def _visibility(
    db: AsyncSession, user: User, carrier_id: int
) -> activity.Visibility:
    """What of the feed *user* may see: nothing their own routes would hide.

    The task routes need ``tasks.view``, and show a member without
    ``tasks.delete`` only the tasks they created, are assigned to or hold a
    subtask of; the triage log needs ``autopilot.view``, and the automation
    routes ``automations.view``.
    """

    async def may(key: str) -> bool:
        return await has_carrier_permission(db, user, carrier_id, key)

    if _reader_visibility is not None:
        return await _reader_visibility(user.id, may)
    return activity.Visibility(
        tasks=await may("tasks.view"),
        tasks_of=None if await may("tasks.delete") else user.id,
        triage=await may("autopilot.view"),
        runs=await may("automations.view"),
    )


def _hidden(visibility: activity.Visibility) -> list[AgentActivityHidden]:
    """What *visibility* keeps from the reader, named, so that an empty page or a
    zero count is not read as Molly having done nothing."""
    hidden = []
    if not visibility.tasks:
        hidden.append(AgentActivityHidden.tasks)
    elif visibility.tasks_of is not None:
        hidden.append(AgentActivityHidden.others_tasks)
    if not visibility.triage:
        hidden.append(AgentActivityHidden.inbox_triage)
    if not visibility.runs:
        hidden.append(AgentActivityHidden.automation_runs)
    return hidden


async def _item(
    db: AsyncSession, entry: ActivityEntry, user: User
) -> AgentActivityItem:
    action = entry.action
    # Only an agent action has these; on any other kind the feed says nothing.
    allowed: dict[str, bool | None] = {
        "can_decide": None,
        "can_undo": None,
        "can_give_feedback": None,
    }
    if action is not None:
        allowed = await action_affordances(db, action, user)
    return AgentActivityItem(
        kind=entry.kind.value,
        id=entry.id,
        at=entry.at,
        state=entry.state.value,
        status=entry.status,
        summary=entry.summary,
        entity=(
            AgentActivityEntity(type=entry.entity_type, id=entry.entity_id)
            if entry.entity_type is not None and entry.entity_id is not None
            else None
        ),
        action_id=action.id if action is not None else None,
        can_undo=allowed["can_undo"],
        can_decide=allowed["can_decide"],
        can_give_feedback=allowed["can_give_feedback"],
        feedback=(
            action.feedback.value
            if action is not None and action.feedback is not None
            else None
        ),
    )


@read_router.get(
    "",
    response_model=AgentActivityPage,
    dependencies=[_VIEW],
    operation_id="list_agent_activity",
    openapi_extra=agent_brief(
        "Feed of what Molly did for this carrier (governed actions, inbox triage, tasks she opened, automation runs), newest first. Wider than list_agent_actions.",
        params={
            "since": "Only items from this time on, ISO 8601 date-time, e.g. '2026-10-01T00:00:00Z'. No zone means UTC.",
            "entity_type": "Only items about this kind of record, lowercase, e.g. 'driver'. Give it together with entity_id.",
            "entity_id": "Only items about this record id. Give it together with entity_type.",
            "limit": "Page size, 1-100 (default 50).",
            "offset": "Number of items to skip, for paging (default 0, max 5000).",
        },
    ),
)
async def list_agent_activity(
    db: AsyncSessionDep,
    current_user: CurrentUser,
    client: ClientDep,
    since: datetime | None = Query(None),
    entity_type: str | None = Query(None, max_length=50, pattern=ENTITY_TYPE_PATTERN),
    entity_id: int | None = Query(None, ge=1, le=MAX_RECORD_ID),
    limit: int = Query(50, ge=1, le=100),
    offset: int = Query(0, ge=0, le=_MAX_OFFSET),
) -> Any:
    """What Molly did for this carrier, newest first: her governed actions,
    inbox triage, tasks opened as hers and automation runs — not a person's
    work, API writes the policy did not govern, or what the caller's own routes
    hide, which ``hidden`` names. ``shadow`` was not carried out. Narrow with
    ``since``, or to one person with ``entity_type=driver`` and ``entity_id``.
    ``has_more`` marks another page.
    """
    _require_pair(entity_type, entity_id)
    since = _in_utc(since) if since is not None else None
    visibility = await _visibility(db, current_user, client.id)
    page = await activity.list_activity(
        db,
        client.id,
        visibility=visibility,
        since=since,
        entity_type=entity_type,
        entity_id=entity_id,
        limit=limit,
        offset=offset,
    )
    return AgentActivityPage(
        items=[await _item(db, entry, current_user) for entry in page.entries],
        limit=limit,
        offset=offset,
        has_more=page.has_more,
        hidden=_hidden(visibility),
    )


@read_router.get(
    "/summary",
    response_model=AgentActivitySummary,
    dependencies=[_VIEW],
    operation_id="summarize_agent_activity",
    openapi_extra=agent_brief(
        "Counts what Molly did or tried since a time, by state (the same items list_agent_activity returns). Totals only, no rows.",
        params={
            "since": "Start of the window, ISO 8601 date-time, e.g. '2026-10-01T00:00:00Z'. No zone means UTC. Required.",
        },
    ),
)
async def summarize_agent_activity(
    db: AsyncSessionDep,
    current_user: CurrentUser,
    client: ClientDep,
    since: datetime = Query(...),
) -> Any:
    """How many things Molly did or tried for this carrier since ``since``, by
    state: the same items ``list_agent_activity`` returns the caller for that
    window, with the same ``hidden``."""
    since = _in_utc(since)
    visibility = await _visibility(db, current_user, client.id)
    counts = await activity.count_activity(
        db, client.id, visibility=visibility, since=since
    )
    return AgentActivitySummary(
        since=since,
        hidden=_hidden(visibility),
        **{state.value: count for state, count in counts.items()},
    )
