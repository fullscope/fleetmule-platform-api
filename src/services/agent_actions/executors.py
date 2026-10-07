"""Carrying out an approved agent action, and taking one back.

``EXECUTORS`` maps every ``AgentActionType`` to what runs it. Every action is
recorded as the REST request that asked for it, so every type runs the same
way — :class:`RestReplay` re-sends that request into this app, in-process, as
the person it runs for — and types differ only in whether they can be undone.

**Replay, not a second implementation.** The request goes back through the app
over ``httpx.ASGITransport`` with a short-lived token for the approver (or, for
an action quiet hours deferred, the user it was sent as). The route checks
their permissions and runs its own audit and notification paths, exactly as if
they had sent it themselves, so an approval can never do something the person
approving could not.

**Undo reuses the autopilot's reversals.** ``services/autopilot/undo.py``
already takes back a task or a claim Molly created. An executed action whose
type the taxonomy maps onto one of those, and whose response named the record
it made, is reversed by the same code. The autopilot's other reversals need
more than a record id and its triage executors need the inbound message a
proposal made over REST does not have, so nothing else is registered: those
types report that they cannot be undone rather than pretend to.
"""

from __future__ import annotations

from dataclasses import dataclass, field
from datetime import timedelta
from typing import Any

import httpx
import structlog
from fleetmule_core.models.agent_action import (
    AgentAction,
    AgentActionStatus,
    AgentActionType,
)
from fleetmule_core.models.autopilot import AutopilotActionType
from fleetmule_core.models.user import User
from fleetmule_core.services.agent_actions import service
from fleetmule_core.services.agent_policy.taxonomy import AUTOPILOT_ACTION_MAP
from sqlmodel.ext.asyncio.session import AsyncSession

from src.core import sessions
from src.core.security import create_access_token
from src.services.autopilot.undo import reverse

logger = structlog.get_logger(__name__)

__all__ = [
    "EXECUTORS",
    "ExecutionOutcome",
    "RestReplay",
    "Reversal",
    "executor_for",
    "run_action",
]

#: Long enough for one replayed request. The token is minted for a single call
#: and never leaves this process.
_TOKEN_TTL = timedelta(minutes=5)

#: Where an in-process request is addressed. Nothing resolves it: the transport
#: hands the request straight to the app.
_INTERNAL_BASE_URL = "http://agent-actions.internal"

#: Under the Celery soft limit, so a slow route fails here with a result rather
#: than being killed with none.
_REPLAY_TIMEOUT_SECONDS = 200.0


@dataclass(frozen=True)
class ExecutionOutcome:
    succeeded: bool
    result: dict[str, Any] | None
    error: str | None = None


@dataclass(frozen=True)
class Reversal:
    """What undoing an action did, or why it could not."""

    reversed: bool
    reason: str
    details: list[str] = field(default_factory=list)


@dataclass(frozen=True)
class RestReplay:
    """Runs an action by re-sending the request it was proposed as.

    ``reverses_as`` is the autopilot action whose reversal takes this one back,
    and ``resource_key`` the payload field that reversal reads the created
    record's id from. Both ``None`` for an action nothing here can undo.
    """

    reverses_as: AutopilotActionType | None = None
    resource_key: str | None = None

    async def execute(
        self, db: AsyncSession, action: AgentAction, actor: User
    ) -> ExecutionOutcome:
        held = await service.load_request_body(db, action)
        payload = action.payload or {}
        method, path = payload.get("method"), payload.get("path")
        if held is None or not method or not path:
            return ExecutionOutcome(
                False, None, "The request to carry out is no longer held."
            )
        # Imported here: the app imports the routes, which import this module.
        from src.main import app  # noqa: PLC0415

        query = payload.get("query") or ""
        headers = {
            "Authorization": (
                "Bearer "
                + create_access_token(
                    actor.id,
                    token_version=sessions.token_version(actor),
                    expires_delta=_TOKEN_TTL,
                )
            )
        }
        if held.content_type:
            headers["Content-Type"] = held.content_type
        async with httpx.AsyncClient(
            transport=httpx.ASGITransport(app=app),
            base_url=_INTERNAL_BASE_URL,
            timeout=_REPLAY_TIMEOUT_SECONDS,
        ) as client:
            response = await client.request(
                method,
                f"{path}?{query}" if query else path,
                content=held.body,
                headers=headers,
            )
        succeeded = response.is_success
        return ExecutionOutcome(
            succeeded=succeeded,
            result=service.bounded_result(response.status_code, response.content),
            error=None if succeeded else f"HTTP {response.status_code}",
        )

    def can_undo(self, action: AgentAction) -> bool:
        """Would :meth:`undo` attempt a reversal, rather than refuse outright?"""
        return (
            self.reverses_as is not None
            and action.status is AgentActionStatus.executed
            and isinstance((action.result or {}).get("resource_id"), int)
        )

    async def undo(self, db: AsyncSession, action: AgentAction) -> Reversal:
        if not self.can_undo(action):
            return Reversal(
                False, "cannot_be_undone", ["This action cannot be undone here."]
            )
        outcome = await reverse(
            db,
            carrier_id=action.client_id,
            action_type=self.reverses_as,
            payload={self.resource_key: action.result["resource_id"]},
        )
        return Reversal(outcome.reversed_, outcome.reason, list(outcome.details))


#: The reversals in ``undo.py`` that need nothing but the id of the record the
#: action created, and the field each reads it from.
_REVERSIBLE_BY_RECORD_ID: dict[AutopilotActionType, str] = {
    AutopilotActionType.create_task: "task_id",
    AutopilotActionType.create_claim: "claim_id",
}

EXECUTORS: dict[AgentActionType, RestReplay] = {
    member: RestReplay() for member in AgentActionType
}
for _autopilot_type, _resource_key in _REVERSIBLE_BY_RECORD_ID.items():
    EXECUTORS[AUTOPILOT_ACTION_MAP[_autopilot_type]] = RestReplay(
        reverses_as=_autopilot_type, resource_key=_resource_key
    )


def executor_for(action: AgentAction) -> RestReplay:
    return EXECUTORS[action.action_type]


async def run_action(db: AsyncSession, action_id: int) -> AgentAction | None:
    """Claim one approved action, carry it out, and record the outcome.

    ``None`` when there was nothing to run: a redelivered task, an action no
    longer approved, or one quiet hours still hold.
    """
    action = await service.claim_for_execution(db, action_id=action_id)
    if action is None:
        return None
    actor_id = action.decided_by_user_id or action.acting_user_id
    actor = await db.get(User, actor_id) if actor_id is not None else None
    if actor is None or not actor.is_active:
        return await service.record_outcome(
            db,
            action=action,
            succeeded=False,
            result=None,
            error="There is no active user left to carry this out as.",
        )
    try:
        outcome = await executor_for(action).execute(db, action, actor)
    except Exception as exc:
        logger.exception("agent_action_execution_raised", action_id=action.id)
        # Raised after the request may have reached the route: unknown, not
        # undone.
        outcome = ExecutionOutcome(
            False,
            None,
            f"{type(exc).__name__} before the outcome was known; it may or may "
            "not have taken effect.",
        )
    return await service.record_outcome(
        db,
        action=action,
        succeeded=outcome.succeeded,
        result=outcome.result,
        error=outcome.error,
    )
