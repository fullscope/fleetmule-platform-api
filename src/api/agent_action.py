"""Which governed action each agent-reachable write is, declared on its route.

Every route an agent can call carries an ``agent:*`` tag, and every such route
that changes something declares here which action it is::

    @router.post(..., operation_id="run_mvr", openapi_extra=agent_action("order_mvr"))

``src/middleware/agent_policy.py`` reads the declaration to decide a
bot-authenticated request, and ``scripts/generate_agent_tool_manifest.py``
refuses to build while an agent-tagged write lacks one — so a write is
classified the day it is tagged, not the day somebody remembers.

The value is an ``AgentActionType`` value spelled as a string, because this
repo's ``fleetmule-core`` pin can predate that enum;
``tests/unit/test_agent_action_declarations.py`` checks every declared value
against it whenever it is installed.

:data:`NO_SIDE_EFFECT` is for a mutating verb that changes nothing: a lookup
sent as a POST, a preview, a presigned URL, a model reading a file the caller
sent. It is a claim about the handler, so it is only for one that writes
nothing and sends nothing. Anything else takes a real type, and ``other`` —
always held for approval — when none fits.
"""

from __future__ import annotations

import importlib.util
from typing import TYPE_CHECKING

from fleetmule_core.settings import get_settings as get_core_settings

if TYPE_CHECKING:
    from fleetmule_core.services.agent_policy.service import ResolvedAgentPolicy
    from sqlalchemy.ext.asyncio import AsyncSession

__all__ = [
    "AGENT_ACTIONS_IN_CORE",
    "AGENT_ACTIVITY_IN_CORE",
    "AGENT_DIGEST_IN_CORE",
    "APPROVAL_SURFACES_IN_CORE",
    "AGENT_ACTION_KEY",
    "NO_SIDE_EFFECT",
    "agent_action",
    "declared_action",
    "governed_carriers",
    "paused_policy",
    "pause_in_force",
    "policy_in_force",
]

#: Whether the installed ``fleetmule-core`` carries the gate these declarations
#: feed. It arrives with a core release this repo's pin can predate; until the
#: pin moves, the middleware, the approval routes and their beat jobs are not
#: mounted, and every agent write behaves as it did before. The declarations
#: are plain strings and stay valid either way.
#:
#: ``find_spec`` rather than ``try: import``, so a genuine mistake in this repo's
#: own imports raises instead of silently unmounting the gate.
AGENT_ACTIONS_IN_CORE = (
    importlib.util.find_spec("fleetmule_core.services.agent_actions") is not None
)

#: Whether it also carries what the approval surfaces use: the agent events, the
#: Telegram decision buttons and the approvals listing, a core release after the
#: actions. Until then nothing publishes, the listing is not mounted, and a
#: proposal notification — which that release introduces — never arrives.
APPROVAL_SURFACES_IN_CORE = (
    AGENT_ACTIONS_IN_CORE
    and importlib.util.find_spec("fleetmule_core.services.agent_actions.events")
    is not None
)

#: Whether it also carries the activity feed — what Molly did, read from every
#: table her work is written to — which ships no earlier than the approval
#: surfaces. Until then ``/agent-activity`` is not mounted.
AGENT_ACTIVITY_IN_CORE = (
    APPROVAL_SURFACES_IN_CORE
    and importlib.util.find_spec("fleetmule_core.services.agent_activity_service")
    is not None
)

#: Whether it also carries Molly's per-user digest, which ships no earlier than
#: the feed it reports from. Until then the digest routes are not mounted and its
#: hourly beat is not scheduled.
AGENT_DIGEST_IN_CORE = (
    AGENT_ACTIVITY_IN_CORE
    and importlib.util.find_spec("fleetmule_core.services.agent_digest") is not None
)

#: The OpenAPI operation extension carrying the declaration.
AGENT_ACTION_KEY = "x-agent-action"

#: Declared by a mutating route that has no side effect to govern.
NO_SIDE_EFFECT = "none"


def agent_action(action_type: str) -> dict[str, str]:
    """The ``openapi_extra`` declaring which governed action a route is."""
    return {AGENT_ACTION_KEY: action_type}


def declared_action(openapi_extra: dict | None) -> str | None:
    """The action a route declares, or ``None`` when it declares none."""
    value = (openapi_extra or {}).get(AGENT_ACTION_KEY)
    return value if isinstance(value, str) and value else None


def governed_carriers() -> frozenset[int]:
    """The carriers agent actions are switched on for in this deploy.

    Empty unless the gate is mounted and fleetmule-core's
    ``APP_AGENT_ACTIONS_ENABLED`` is on; then the allowlist. The policy
    middleware and :func:`policy_in_force` both ask this, so what the API
    reports as in force is what the middleware enforces.
    """
    if not AGENT_ACTIONS_IN_CORE:
        return frozenset()
    settings = get_core_settings()
    if not settings.AGENT_ACTIONS_ENABLED:
        return frozenset()
    return frozenset(settings.AGENT_ACTIONS_CARRIER_ALLOWLIST)


def policy_in_force(carrier_id: int, enabled: bool) -> bool:
    """Whether a carrier's autonomy policy decides what Molly does right now.

    It does only where agent actions are switched on for the carrier and the
    policy itself is enabled; anywhere else it is recorded and reported, and
    changes nothing she does.
    """
    return enabled and carrier_id in governed_carriers()


def pause_in_force(carrier_id: int, paused: bool) -> bool:
    """Whether a pause holds Molly back for a carrier right now.

    Wherever agent actions are switched on for it, whether or not the policy is
    enabled: fm-core's ``decide()`` asks about the pause before it asks whether
    the policy is on, so a paused carrier's governed writes are refused either
    way, and a run started regardless could change nothing.
    """
    return paused and carrier_id in governed_carriers()


async def paused_policy(
    db: AsyncSession, carrier_id: int
) -> ResolvedAgentPolicy | None:
    """The carrier's policy when a pause holds Molly back, or ``None``.

    See :func:`pause_in_force`. Its settings half comes first, so a carrier
    agent actions are not switched on for is answered without a query.
    """
    if carrier_id not in governed_carriers():
        return None
    from fleetmule_core.services.agent_policy.service import (  # noqa: PLC0415
        resolve_policy,
    )

    policy = await resolve_policy(db, carrier_id)
    return policy if pause_in_force(carrier_id, policy.paused) else None
