"""Request/response schemas for the per-carrier agent autonomy policy.

Everything a carrier can say about how much Molly may do on its behalf arrives
through :class:`AgentPolicyUpdate`, and this module is where it is **normalised
at the door**: a capability, level, action or override outside the core enums is
a 422 here rather than a value the resolver silently drops three layers down.
That asymmetry is deliberate — ``agent_policy.service`` drops an unreadable
entry because the column is hand-editable and one bad key must not fail every
decision for a carrier, and a ``deny`` quietly dropped is a gate that stops
firing. The schema is what stops one being stored in a droppable form.

Quiet hours get the same treatment. ``{"start": "22:00", "end": "07:00",
"timezone": "America/Chicago"}`` is validated field by field, because the
resolver's fallback for a malformed block is *no quiet hours at all* — the
right failure at read time, and the wrong thing to let somebody save.
"""

from __future__ import annotations

from zoneinfo import ZoneInfo, ZoneInfoNotFoundError

from fleetmule_core.models.agent_action import AgentActionType
from fleetmule_core.models.agent_policy import (
    AgentActionOverride,
    AgentAutonomyLevel,
    AgentCapability,
)
from fleetmule_core.services.agent_policy.service import ResolvedAgentPolicy
from fleetmule_core.services.agent_policy.taxonomy import (
    CAPABILITY_FOR_ACTION,
    is_tier_b,
)
from pydantic import BaseModel, ConfigDict, Field, field_validator, model_validator

from src.api.agent_action import governed_carriers, policy_in_force

_HHMM_HELP = "expected 24-hour HH:MM, e.g. '22:00'"

#: Capabilities holding an action that may ever run unattended. Every action in
#: the others is Tier B and waits for a person at any level, so a surface that
#: offers ``autonomous`` for one offers a setting that changes nothing. Derived
#: from the taxonomy rather than listed, so a new action moves it.
_AUTONOMOUS_CAPABILITIES: tuple[str, ...] = tuple(
    sorted(
        {
            capability.value
            for action, capability in CAPABILITY_FOR_ACTION.items()
            if not is_tier_b(action)
        }
    )
)

#: Fields where an explicit ``null`` is a value: it clears the map or the
#: window, or lifts the daily credit ceiling. Every other field is NOT NULL.
_NULL_IS_A_VALUE = frozenset(
    {"autonomy", "action_overrides", "quiet_hours", "daily_credit_cap"}
)


class QuietHours(BaseModel):
    """A window during which nothing runs unattended.

    Inside it a Tier-A automatic action is **queued, never dropped** — quiet
    hours are about not waking anybody, not about skipping the work.
    """

    model_config = ConfigDict(extra="forbid")

    start: str = Field(description="Local start of the quiet window, HH:MM.")
    end: str = Field(description="Local end of the quiet window, HH:MM.")
    timezone: str = Field(
        default="UTC",
        description="IANA timezone the window is expressed in, e.g. America/Chicago.",
    )

    @field_validator("start", "end")
    @classmethod
    def _valid_time(cls, v: str) -> str:
        parts = v.split(":")
        if len(parts) != 2 or not all(p.isdigit() for p in parts):
            raise ValueError(f"invalid time {v!r} — {_HHMM_HELP}")
        hour, minute = int(parts[0]), int(parts[1])
        if not (0 <= hour <= 23 and 0 <= minute <= 59):
            raise ValueError(f"invalid time {v!r} — {_HHMM_HELP}")
        return f"{hour:02d}:{minute:02d}"

    @field_validator("timezone")
    @classmethod
    def _valid_timezone(cls, v: str) -> str:
        try:
            ZoneInfo(v)
        except (ZoneInfoNotFoundError, ValueError) as exc:
            raise ValueError(f"unknown timezone {v!r}") from exc
        return v

    @model_validator(mode="after")
    def _not_zero_length(self) -> QuietHours:
        # A window whose ends match is what an unfinished edit looks like, and
        # the resolver reads it as "no quiet hours" — so saving it would look
        # like it took effect and do nothing.
        if self.start == self.end:
            raise ValueError(
                "quiet hours start and end are the same; for no quiet hours "
                "send null instead"
            )
        return self


class AgentPolicyRead(BaseModel):
    """What Molly may do for this carrier.

    ``effective_autonomy`` is the level that applies; ``autonomy`` is what was
    configured, and ``capped`` names each capability held lower than configured
    and the switch holding it. ``autonomy_lowered`` names each capability the
    trust loop lowered after repeat corrections — with when and how many — and
    that is still on the rung it left; one the carrier has since raised again is
    not in it. It cannot tell that rung apart from the same level set by hand:
    raise a lowered capability and then set it back to approval yourself and it
    reads as lowered, with the loop's original date. Nothing records who last
    wrote ``autonomy``, so a surface attributing a level to Molly has to carry
    that caveat until something does. ``is_default`` is true when no policy has ever
    been saved, so every value is the shipped one. ``in_force`` is true only
    where the policy decides what Molly does. ``agent_actions_on`` is true where
    a pause would hold her back, even while the policy is disabled.
    """

    # OpenAPI publishes the docstring above with the tagged GET, so it is
    # written for whoever reads the response. For whoever edits this model: a
    # surface that renders ``is_default`` like a saved policy tells somebody
    # they chose values they never set, and a form sends ``autonomy`` back,
    # never ``effective_autonomy`` — saving the capped levels would bake the cap
    # into the row.
    enabled: bool
    shadow_mode: bool
    paused: bool
    pause_reason: str | None = None
    autonomy: dict[str, str]
    effective_autonomy: dict[str, str]
    capped: dict[str, str]
    action_overrides: dict[str, str]
    quiet_hours: dict
    daily_action_cap: int
    daily_credit_cap: int | None = None
    approval_ttl_days: int
    demote_after_overrides: int
    demote_window_days: int
    #: ``{capability: {"at": ISO 8601, "corrections": n}}`` for the demotions
    #: that still stand. Empty on a core that predates the trust loop, where no
    #: level moves by itself.
    autonomy_lowered: dict = Field(default_factory=dict)
    is_default: bool

    #: Whether any of this decides what Molly does right now: agent actions are
    #: switched on for this carrier and the policy is enabled. False means it is
    #: recorded and reported only — see ``src/api/agent_action.py``.
    in_force: bool

    #: Whether agent actions are switched on for this carrier. Where they are, a
    #: pause holds her back whether or not the policy is enabled, because
    #: fm-core's ``decide()`` asks about the pause first — so a surface can say
    #: what pausing would do before anyone presses it.
    agent_actions_on: bool

    #: Capabilities where ``autonomous`` can let an action run unattended. In
    #: every other capability each action waits for a person at any level.
    autonomous_capabilities: list[str]

    @classmethod
    def from_resolved(cls, resolved: ResolvedAgentPolicy) -> AgentPolicyRead:
        return cls(
            enabled=resolved.enabled,
            shadow_mode=resolved.shadow_mode,
            paused=resolved.paused,
            pause_reason=resolved.pause_reason,
            autonomy={c.value: level.value for c, level in resolved.autonomy.items()},
            effective_autonomy={
                c.value: level.value for c, level in resolved.effective_autonomy.items()
            },
            capped={c.value: cap.value for c, cap in resolved.capped.items()},
            action_overrides={
                a.value: o.value for a, o in resolved.action_overrides.items()
            },
            quiet_hours=dict(resolved.quiet_hours),
            daily_action_cap=resolved.daily_action_cap,
            daily_credit_cap=resolved.daily_credit_cap,
            approval_ttl_days=resolved.approval_ttl_days,
            demote_after_overrides=resolved.demote_after_overrides,
            demote_window_days=resolved.demote_window_days,
            # getattr: the pinned core may predate the trust loop. Keys are
            # capabilities there and strings here, like every other map above.
            autonomy_lowered={
                capability.value: dict(entry)
                for capability, entry in (
                    getattr(resolved, "autonomy_lowered", None) or {}
                ).items()
            },
            is_default=resolved.is_default,
            in_force=policy_in_force(resolved.carrier_id, resolved.enabled),
            agent_actions_on=resolved.carrier_id in governed_carriers(),
            autonomous_capabilities=list(_AUTONOMOUS_CAPABILITIES),
        )


class AgentPolicyUpdate(BaseModel):
    """Partial update — only the fields supplied are changed.

    Named ``PUT``, but the semantics are a merge, like the carrier settings
    PATCH. Sending ``autonomy`` replaces the whole map rather than merging into it: a
    per-capability merge cannot express "remove this override and fall back to
    the default", and a form sends back the complete map it loaded.

    ``null`` clears ``autonomy``, ``action_overrides`` and ``quiet_hours`` and
    lifts ``daily_credit_cap``; on any other field it is a 422, because those
    columns are NOT NULL and omitting the field already means "unchanged".

    ``pause_reason`` is not here. Pausing is its own endpoint, because it is a
    different act from editing policy and the two should not be able to arrive
    in one request that half-applies.
    """

    # ``ignore`` at the top level, unlike the nested shapes: a form sends back
    # the whole policy it loaded, and the read model carries fields this one
    # does not accept (``paused``, ``effective_autonomy``, ``is_default``, …).
    # Forbidding them would make that form unsaveable. The strictness that
    # matters is kept where it is — an unknown capability, level, action or
    # override inside a map is still a 422.
    model_config = ConfigDict(extra="ignore")

    enabled: bool | None = None
    shadow_mode: bool | None = None
    autonomy: dict[AgentCapability, AgentAutonomyLevel] | None = None
    action_overrides: dict[AgentActionType, AgentActionOverride] | None = None
    #: ``null`` or ``{}`` clears the window. The read model reports "no quiet
    #: hours" as ``{}``, so both spellings are accepted — see the validator.
    quiet_hours: QuietHours | None = None

    daily_action_cap: int | None = Field(default=None, ge=0, le=10_000)
    daily_credit_cap: int | None = Field(default=None, ge=0)
    approval_ttl_days: int | None = Field(default=None, ge=1, le=90)
    demote_after_overrides: int | None = Field(default=None, ge=1, le=100)
    demote_window_days: int | None = Field(default=None, ge=1, le=365)

    @field_validator("quiet_hours", mode="before")
    @classmethod
    def _empty_window_means_none(cls, v):
        # The read model reports "no quiet hours" as ``{}``; this schema's
        # spelling for it is ``null``. Accepting both is what lets a form send
        # back what it was given — otherwise ``{}`` fails ``QuietHours`` for
        # missing ``start``/``end`` and the whole save is refused.
        return None if v == {} else v

    @model_validator(mode="after")
    def _null_only_where_it_is_a_value(self) -> AgentPolicyUpdate:
        # An omitted field reads as ``None`` too, so the types have to allow
        # it and ``model_fields_set`` is what tells the two apart. Let through,
        # ``{"enabled": null}`` would reach a NOT NULL column and fail at
        # commit as a 500.
        nulled = sorted(
            name
            for name in self.model_fields_set - _NULL_IS_A_VALUE
            if getattr(self, name) is None
        )
        if nulled:
            raise ValueError(
                f"{', '.join(nulled)} cannot be null; omit a field to leave it "
                "unchanged"
            )
        return self


class AgentPolicyPause(BaseModel):
    """The kill switch. The reason is what the person resuming has to read."""

    model_config = ConfigDict(extra="forbid")

    reason: str | None = Field(default=None, max_length=500)
