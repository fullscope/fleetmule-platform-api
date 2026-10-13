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

The same ``openapi_extra`` carries what a model is told about the operation,
beside the action (CA-01, CA-02)::

    @router.post(
        ...,
        operation_id="archive_widget",
        openapi_extra=agent_action(
            "other",
            brief="Archives (soft-deletes) a widget; restore_widget undoes it.",
            params={"reason": "Why the unit is being retired, e.g. 'sold'."},
            server_owned={"status": {"values": ["archived"], "reason": "..."}},
        ),
    )

* ``brief`` — one line (at most :data:`BRIEF_MAX_CHARS`) the manifest ships as
  the operation's capability line. A read with no confusable sibling can be a
  bare name; a write states what it changes, whether it messages someone or
  costs money, whether it can be undone and what it is NOT for. A read declares
  one with :func:`agent_brief`.
* ``params`` — a description for any parameter or body field, for when the
  schema it comes from (often ``fleetmule-core``'s) cannot carry one.
* ``server_owned`` — body fields an agent may not send. The manifest does not
  offer them and :class:`~src.middleware.agent_input.AgentInputMiddleware`
  answers 422, naming the field and why, to an agent-originated call (one that
  carries the bot key) that sends one anyway. A person using the web app is
  unaffected.
"""

from __future__ import annotations

import importlib.util
from collections.abc import Mapping
from typing import TYPE_CHECKING, Any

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
    "AGENT_BRIEF_KEY",
    "AGENT_PARAMS_KEY",
    "AGENT_SERVER_OWNED_KEY",
    "BRIEF_MAX_CHARS",
    "NO_SIDE_EFFECT",
    "agent_action",
    "agent_brief",
    "declared_action",
    "declared_brief",
    "declared_params",
    "declared_server_owned",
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

#: The one-line capability statement the manifest ships as ``brief``.
AGENT_BRIEF_KEY = "x-agent-brief"

#: Parameter descriptions the route supplies itself: ``{name: description}``.
AGENT_PARAMS_KEY = "x-agent-params"

#: Body fields an agent may not send: ``{name: {"reason": ..., "values": [...]}}``.
AGENT_SERVER_OWNED_KEY = "x-agent-server-owned"

#: Longest brief the manifest accepts. The list of every brief sits in a model's
#: cacheable prefix, so each character is paid for on every turn.
BRIEF_MAX_CHARS = 160

#: Declared by a mutating route that has no side effect to govern.
NO_SIDE_EFFECT = "none"


def agent_action(
    action_type: str,
    *,
    brief: str | None = None,
    params: Mapping[str, str] | None = None,
    server_owned: Mapping[str, str | Mapping[str, Any]] | None = None,
) -> dict[str, Any]:
    """The ``openapi_extra`` declaring which governed action a route is.

    See the module docstring for ``brief``, ``params`` and ``server_owned``.
    """
    return {
        AGENT_ACTION_KEY: action_type,
        **_agent_surface(brief=brief, params=params, server_owned=server_owned),
    }


def agent_brief(
    brief: str,
    *,
    params: Mapping[str, str] | None = None,
    server_owned: Mapping[str, str | Mapping[str, Any]] | None = None,
) -> dict[str, Any]:
    """The ``openapi_extra`` of an agent-tagged route that declares no action.

    A read changes nothing, so it has no governed action; it still says what it
    is for. A write uses :func:`agent_action`, which takes the same keywords.
    """
    return _agent_surface(brief=brief, params=params, server_owned=server_owned)


def _agent_surface(
    *,
    brief: str | None,
    params: Mapping[str, str] | None,
    server_owned: Mapping[str, str | Mapping[str, Any]] | None,
) -> dict[str, Any]:
    """What a route tells the model about itself, validated at import.

    A malformed declaration raises here, when the route module loads, rather
    than shipping a manifest that quietly lacks the line it was meant to carry.
    Whether a brief is *present* and short enough is the generator's check, so
    the work can be done domain by domain; whether it is a string at all is not.
    """
    extra: dict[str, Any] = {}
    if brief is not None:
        if not isinstance(brief, str) or not brief.strip():
            raise ValueError("an agent brief must be a non-empty string")
        extra[AGENT_BRIEF_KEY] = " ".join(brief.split())
    if params:
        extra[AGENT_PARAMS_KEY] = {
            _name(name): _text(name, text) for name, text in params.items()
        }
    if server_owned:
        extra[AGENT_SERVER_OWNED_KEY] = {
            _name(name): _owned(name, spec) for name, spec in server_owned.items()
        }
    return extra


def _name(name: object) -> str:
    if not isinstance(name, str) or not name:
        raise ValueError(f"agent parameter names are non-empty strings, got {name!r}")
    return name


def _text(name: str, text: object) -> str:
    if not isinstance(text, str) or not text.strip():
        raise ValueError(f"the description of {name!r} must be a non-empty string")
    return " ".join(text.split())


def _owned(name: str, spec: str | Mapping[str, Any]) -> dict[str, Any]:
    """Normalise a ``server_owned`` entry to ``{"reason": ..., "values"?: [...]}``.

    A bare string forbids the field outright; a mapping with ``values`` forbids
    only those values of an enum-typed field (``status`` may be set, but not to
    ``terminated``).
    """
    if isinstance(spec, str):
        spec = {"reason": spec}
    reason = spec.get("reason")
    if not isinstance(reason, str) or not reason.strip():
        raise ValueError(
            f"server_owned[{name!r}] needs a reason: it is the sentence the "
            "agent reads when the call is refused"
        )
    owned: dict[str, Any] = {"reason": " ".join(reason.split())}
    values = spec.get("values")
    if values is not None:
        listed = list(values)
        if not listed or not all(isinstance(v, str) and v for v in listed):
            raise ValueError(
                f"server_owned[{name!r}]['values'] must list at least one string"
            )
        owned["values"] = listed
    return owned


def declared_action(openapi_extra: dict | None) -> str | None:
    """The action a route declares, or ``None`` when it declares none."""
    value = (openapi_extra or {}).get(AGENT_ACTION_KEY)
    return value if isinstance(value, str) and value else None


def declared_brief(openapi_extra: dict | None) -> str | None:
    """The brief a route declares, or ``None``."""
    value = (openapi_extra or {}).get(AGENT_BRIEF_KEY)
    return value if isinstance(value, str) and value else None


def declared_params(openapi_extra: dict | None) -> dict[str, str]:
    """The parameter descriptions a route supplies itself."""
    value = (openapi_extra or {}).get(AGENT_PARAMS_KEY)
    return dict(value) if isinstance(value, dict) else {}


def declared_server_owned(openapi_extra: dict | None) -> dict[str, dict[str, Any]]:
    """The body fields a route refuses from an agent, with why."""
    value = (openapi_extra or {}).get(AGENT_SERVER_OWNED_KEY)
    return dict(value) if isinstance(value, dict) else {}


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
