"""The per-carrier agent autonomy policy — read tagged, write untagged.

**Two routers, and the split is the entire security boundary.** ``read_router``
holds the single GET and is the one ``api.py`` tags ``agent:settings``, so Molly
can *explain* her own limits when a carrier asks what she is allowed to do.
``write_router`` holds everything that changes them and carries no ``agent:*``
tag, which is what keeps it off the MCP tool surface.

That is not belt-and-braces, it is the only mechanism there is. The agent acts
*as the signed-in user*, so nothing in RBAC distinguishes "the owner clicked
this" from "Molly called this on the owner's behalf" — whether a route carries
an ``agent:*`` tag is the whole of the difference. A state-changing route added
to ``read_router`` hands Molly the ability to raise her own autonomy level,
resume herself after somebody pressed stop, and clear her own action cap. Put
new writes on ``write_router``.

The same reasoning is why ``ClientSettingsUpdate`` refuses an ``agent`` key
outright: the settings PATCH *is* tagged, so a policy reachable through it
would be a policy the governed agent can rewrite.

``agent.manage`` gates every write; ``agent.view`` gates the read and is held
by every role that already holds ``autopilot.view`` — seeing what Molly is
allowed to do is not deciding it.
"""

from datetime import UTC, datetime
from typing import Any

import structlog
from fastapi import APIRouter, Depends, HTTPException, status
from fleetmule_core.models.agent_policy import DEFAULT_ENABLED, CarrierAgentPolicy
from fleetmule_core.services import agent_identity_service, audit_service
from fleetmule_core.services.agent_policy.service import resolve_policy
from sqlalchemy.exc import IntegrityError
from sqlmodel import select

from src.api.agent_action import agent_brief
from src.api.deps import AsyncSessionDep, ClientDep, CurrentUser
from src.deps.rbac import require_carrier_permission
from src.schemas.agent_policy import (
    AgentPolicyPause,
    AgentPolicyRead,
    AgentPolicyUpdate,
)

logger = structlog.get_logger(__name__)

#: Reads. Tagged ``agent:settings`` in ``api.py`` — must stay side-effect free.
read_router = APIRouter()

#: Writes. Deliberately untagged so no agent can reach these as tools.
write_router = APIRouter()

#: Fields that need shaping before they reach a JSONB column, as against the
#: scalars that map straight across.
_STRUCTURED_FIELDS = frozenset({"autonomy", "action_overrides", "quiet_hours"})

_VIEW = Depends(require_carrier_permission("agent.view"))
_MANAGE = Depends(require_carrier_permission("agent.manage"))


async def _find_row(db, carrier_id: int) -> CarrierAgentPolicy | None:
    """The stored policy row for *carrier_id*, or ``None``. Never creates one."""
    result = await db.exec(
        select(CarrierAgentPolicy).where(CarrierAgentPolicy.carrier_id == carrier_id)
    )
    return result.first()


async def _get_or_create_row(db, carrier_id: int) -> CarrierAgentPolicy:
    """The stored row for *carrier_id*, created with the shipped defaults.

    Only writers call this. Reads go through ``resolve_policy``, which answers
    from the defaults without materialising anything — a carrier whose policy
    has only ever been *read* must not end up with a row, because the absence
    of one is what ``is_default`` reports and what a later change to the
    shipped defaults would still reach.

    Race-safe: ``carrier_id`` is unique, so two first saves for one carrier —
    two admins at once, or a pause landing beside a PUT — both see no row and
    both insert. The loser's ``IntegrityError`` is bounded by a savepoint and
    the row that exists is returned instead. A collision with nothing behind
    it is re-raised: that means the constraint is gone, not that somebody won.
    """
    row = await _find_row(db, carrier_id)
    if row is not None:
        return row

    candidate = CarrierAgentPolicy(carrier_id=carrier_id)
    # Flush first so the savepoint holds only this insert — a pending failure
    # of the caller's would otherwise be reported as a collision.
    await db.flush()
    try:
        async with db.begin_nested():
            db.add(candidate)
            await db.flush()
    except IntegrityError:
        winner = await _find_row(db, carrier_id)
        if winner is None:
            raise
        logger.info("agent_policy_row_create_lost_race", carrier_id=carrier_id)
        return winner
    return candidate


# ──────────────────────────────────────────────
# Read
# ──────────────────────────────────────────────


@read_router.get(
    "",
    response_model=AgentPolicyRead,
    dependencies=[_VIEW],
    operation_id="get_agent_policy",
    openapi_extra=agent_brief(
        "Carrier-wide setting, read-only: Molly's autonomy policy for this carrier (levels, shadow mode, caps, pause). She cannot change it; an owner or admin does.",
    ),
)
async def get_agent_policy(
    db: AsyncSessionDep,
    current_user: CurrentUser,
    client: ClientDep,
) -> Any:
    """Read-only: Molly's autonomy policy for this carrier. Its levels, shadow
    mode and caps apply only when ``in_force`` is true, and a pause whenever
    ``agent_actions_on`` is; otherwise they are recorded, not applied. Use
    ``effective_autonomy``, not ``autonomy``. Molly cannot change any of it —
    that needs someone who manages her settings, usually the owner or an admin;
    say so rather than offering to.

    ``capped`` names any capability a legacy switch holds lower than
    configured. ``is_default`` true means no policy has ever been saved and
    everything shown is the shipped configuration.
    """
    resolved = await resolve_policy(db, client.id)
    return AgentPolicyRead.from_resolved(resolved)


# ──────────────────────────────────────────────
# Write
# ──────────────────────────────────────────────


@write_router.put(
    "",
    response_model=AgentPolicyRead,
    dependencies=[_MANAGE],
    operation_id="update_agent_policy",
)
async def update_agent_policy(
    body: AgentPolicyUpdate,
    db: AsyncSessionDep,
    current_user: CurrentUser,
    client: ClientDep,
) -> Any:
    """Change this carrier's autonomy policy. Only supplied fields are changed.

    A save naming ``enabled`` grants Molly her ``molly_agent`` carrier role
    when it is true and revokes it when false, in the same transaction as the
    column — on every such save, not only when the value flips, so a
    membership changed out of band is put back in line by the next save that
    states it. A policy that says she is enabled while she holds no membership
    (or the reverse) is a state nobody can reason about. Her ``users`` row
    survives a disable: every audit entry she has written points at it. When
    the platform cannot provide her identity the answer is a 409, and nothing
    has changed.
    """
    # ``model_fields_set`` rather than ``model_dump(exclude_unset=True)``:
    # dumping flattens ``quiet_hours`` into a plain dict, so the branch below
    # would call ``model_dump()`` on something that no longer has it. Reading
    # the attributes off *body* keeps every value the type the schema
    # validated, and keeps "was it supplied" a separate question from "what is
    # it" — which is the distinction a partial update turns on.
    supplied = set(body.model_fields_set)
    if not supplied:
        raise HTTPException(
            status_code=status.HTTP_422_UNPROCESSABLE_ENTITY,
            detail="No policy fields supplied.",
        )

    # Identity first, policy second. Granting or revoking Molly's membership
    # can be refused — the role never seeded, or a person's account holding her
    # address — and doing it before the row is touched means a refusal leaves
    # nothing changed or flushed behind it: no half-saved policy, and no
    # rollback, which would expire every object the request is holding.
    existing = await _find_row(db, client.id)
    was_enabled = existing.enabled if existing is not None else DEFAULT_ENABLED

    membership_change: str | None = None
    if "enabled" in supplied:
        # Both calls are idempotent, so reconciling on a save that does not flip
        # the value costs a lookup. The audit field still records only a flip.
        try:
            if body.enabled:
                await agent_identity_service.ensure_molly_membership(db, client.id)
            else:
                await agent_identity_service.remove_molly_membership(db, client.id)
            if body.enabled != was_enabled:
                membership_change = "granted" if body.enabled else "revoked"
        except agent_identity_service.MollyIdentityUnavailable as exc:
            # Generic detail on purpose: core's message names a platform user
            # id, and the caller is a carrier admin with no business seeing
            # another tenant's account. The specifics go to the log.
            logger.error(
                "agent_policy_molly_identity_unavailable",
                carrier_id=client.id,
                user_id=current_user.id,
                reason=str(exc),
            )
            raise HTTPException(
                status_code=status.HTTP_409_CONFLICT,
                detail=(
                    "Molly's service identity is not available on this platform, "
                    "so this change cannot be made yet. Contact support."
                ),
            ) from exc

    row = existing if existing is not None else await _get_or_create_row(db, client.id)

    if "autonomy" in supplied:
        value = body.autonomy
        row.autonomy = (
            {}
            if value is None
            else {c.value: level.value for c, level in value.items()}
        )
    if "action_overrides" in supplied:
        value = body.action_overrides
        row.action_overrides = (
            {} if value is None else {a.value: o.value for a, o in value.items()}
        )
    if "quiet_hours" in supplied:
        row.quiet_hours = (
            {} if body.quiet_hours is None else body.quiet_hours.model_dump()
        )

    # Everything else is a scalar that maps straight across. Derived rather
    # than listed, so a scalar added to the schema needs no second edit here —
    # and a *structured* one added without extending ``_STRUCTURED_FIELDS``
    # fails loudly at commit rather than storing a Pydantic model in JSONB.
    for field in sorted(supplied - _STRUCTURED_FIELDS):
        setattr(row, field, getattr(body, field))

    await db.commit()

    await audit_service.record(
        db,
        actor=current_user,
        action="agent_policy.updated",
        target_type="carrier",
        target_id=client.id,
        client_id=client.id,
        metadata={
            "fields": sorted(supplied),
            "membership": membership_change,
        },
    )
    logger.info(
        "agent_policy_updated",
        carrier_id=client.id,
        user_id=current_user.id,
        fields=sorted(supplied),
        membership=membership_change,
    )
    return AgentPolicyRead.from_resolved(await resolve_policy(db, client.id))


@write_router.post(
    "/pause",
    response_model=AgentPolicyRead,
    dependencies=[_MANAGE],
    operation_id="pause_agent_policy",
)
async def pause_agent_policy(
    db: AsyncSessionDep,
    current_user: CurrentUser,
    client: ClientDep,
    body: AgentPolicyPause = AgentPolicyPause(),
) -> Any:
    """Pause Molly for this carrier, keeping the policy intact.

    Wherever agent actions are switched on for this carrier
    (``agent_actions_on``) — even while the policy is disabled, since
    ``decide()`` asks about the pause first — a pause refuses every write the
    gate governs (``policy_paused``); her scheduled AI Agent automations
    (``cron_agent``) wait, neither run nor skipped, and one run by hand is
    closed without starting; the triggers that would wake her for an event are
    skipped; and a background job she was handed does not start — until she is
    resumed. Elsewhere the pause is recorded and reported and holds nothing.
    Anything a person approves, before the pause or during it, still runs, and
    so does a change held for quiet hours. Inbox Autopilot, the deterministic
    event handlers and every other scheduled automation — the daily brief and
    proactive follow-ups among them — are not governed by it. Pausing leaves
    her carrier role as it is, so resuming needs no second step, and where the
    policy is enabled an automation never falls back to running as its author.

    Distinct from ``enabled = false``: the configuration and her carrier
    membership both survive, so resuming is one click rather than a settings
    page somebody has to reconstruct. Idempotent — pausing an already-paused
    carrier keeps the original ``paused_at`` and reason, since that is when it
    actually happened and what the person resuming needs to read.
    """
    row = await _get_or_create_row(db, client.id)
    already_paused = row.is_paused
    if not already_paused:
        row.paused_at = datetime.now(UTC)
        row.paused_by_user_id = current_user.id
        row.pause_reason = body.reason
        await db.commit()
        await audit_service.record(
            db,
            actor=current_user,
            action="agent_policy.paused",
            target_type="carrier",
            target_id=client.id,
            client_id=client.id,
            metadata={"reason": body.reason},
        )
    logger.info(
        "agent_policy_paused",
        carrier_id=client.id,
        user_id=current_user.id,
        already_paused=already_paused,
    )
    return AgentPolicyRead.from_resolved(await resolve_policy(db, client.id))


@write_router.post(
    "/resume",
    response_model=AgentPolicyRead,
    dependencies=[_MANAGE],
    operation_id="resume_agent_policy",
)
async def resume_agent_policy(
    db: AsyncSessionDep,
    current_user: CurrentUser,
    client: ClientDep,
) -> Any:
    """Lift the pause. The policy is whatever it was before it went down.

    Untagged, like every other write here, and this is the one that most has to
    be: a resume route on the agent surface would let Molly undo the stop
    button somebody pressed because of something she did.
    """
    # A plain lookup, not ``_get_or_create_row``: resuming a carrier that has
    # no policy is a no-op, and materialising a row for it would flip
    # ``is_default`` to "configured" on a carrier nobody has configured — the
    # same reason the GET never creates one.
    row = await _find_row(db, client.id)
    was_paused = row is not None and row.is_paused
    if was_paused:
        row.paused_at = None
        row.paused_by_user_id = None
        row.pause_reason = None
        await db.commit()
        await audit_service.record(
            db,
            actor=current_user,
            action="agent_policy.resumed",
            target_type="carrier",
            target_id=client.id,
            client_id=client.id,
        )
    logger.info(
        "agent_policy_resumed",
        carrier_id=client.id,
        user_id=current_user.id,
        was_paused=was_paused,
    )
    return AgentPolicyRead.from_resolved(await resolve_policy(db, client.id))
