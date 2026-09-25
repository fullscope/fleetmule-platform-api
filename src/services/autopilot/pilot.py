"""Who Autopilot may read, and what it may do once it has read them.

Three switches have to agree before Molly reads a single inbound message, and
they exist because they answer to three different people:

``APP_AUTOPILOT_ENABLED``
    The platform. Off means the feature does not exist in this environment.

``APP_AUTOPILOT_CARRIER_ALLOWLIST``
    Ops. The rollout precondition is that Autopilot is enabled *per carrier*
    and never platform-wide, because reading is billed: classification is a
    model round-trip and a metered usage row for every inbound message. With
    no per-carrier gate, the platform switch going on is the whole estate
    going on.

``CarrierAutopilotConfig.enabled``
    The carrier. Their own settings page, their own decision.

The allowlist is the one that is not redundant. Without it the carrier column
is the only per-carrier gate, and that column is a toggle on a page the carrier
controls — so "which carriers are we paying to read" would be answered by
whoever happened to click it, rather than by the people running the pilot. A
pilot is a list of carriers.

**Shadow mode** is the second half, and it is the default. A carrier being read
is not a carrier being acted on: ``APP_AUTOPILOT_LIVE_CARRIERS`` names the ones
allowed to act, and every other allowlisted carrier classifies, records what
Molly *would* have done, and stops. That is what makes precision measurable
before anything acts — her reading against the human's, on real traffic.

Both lists are empty-means-nobody, which is what "shadow-first" means when
somebody is editing a task definition at speed: being named once buys a read,
and acting has to be asked for separately, so a carrier added to the pilot and
forgotten in the second list stays in shadow. A mistake costs a measurement,
never an action on a carrier's account.

Both are deploy-time lists rather than carrier columns because they are pilot
scaffolding with an end date. The permanent answer to "what may Molly do here"
is the autonomy ladder.

Triage is not the only path through here. ``claim_sla``'s deadline sweep is a
proactive outbound send on a timer, otherwise gated only by the carrier's own
two switches, so it carries the allowlist too — in both shapes this module
offers: :func:`pilot_carrier_ids` for its SQL, because a budget-capped query
has to exclude non-pilot carriers before it counts rows, and :func:`in_pilot`
for the per-row guard behind it. It ignores the *live* list on purpose; the
reasoning is beside that sweep, where somebody reading it will be.
"""

from __future__ import annotations

from dataclasses import replace

from fleetmule_core.services.autopilot import config_service
from fleetmule_core.services.autopilot.config_service import AutopilotPolicy
from fleetmule_core.services.autopilot.pattern_service import Disposition
from sqlmodel.ext.asyncio.session import AsyncSession

from src.settings import settings

__all__ = [
    "SKIP_NOT_ALLOWLISTED",
    "SKIP_NOT_ENABLED_FOR_CARRIER",
    "SKIP_PLATFORM_DISABLED",
    "in_pilot",
    "is_shadow",
    "pilot_carrier_ids",
    "resolve_for_read",
    "shadowed",
    "why_not_read",
]

#: Reasons a message is not read, recorded on ``TriageResult.skipped_reason``.
#: Distinct strings on purpose: "we are not paying to read this carrier" and
#: "this carrier has not asked for the feature" look identical in a log that
#: collapses them, and they are acted on by different people.
#:
#: The third repeats ``resolve_disposition``'s own literal for the same
#: condition, deliberately — one fact observed at two points should read the
#: same in a log, and the alternative is a second spelling of "the carrier has
#: it switched off" that nobody would think to grep for.
SKIP_PLATFORM_DISABLED = "autopilot_disabled_platform"
SKIP_NOT_ALLOWLISTED = "autopilot_carrier_not_allowlisted"
SKIP_NOT_ENABLED_FOR_CARRIER = "autopilot_disabled_for_carrier"


def pilot_carrier_ids() -> frozenset[int]:
    """The allowlist itself, for a caller that must filter in SQL.

    :func:`in_pilot` is the question; this is the set, and it exists because a
    budget-capped query has to exclude non-pilot carriers *before* it counts
    rows, which a per-row boolean cannot express. Both read the same setting,
    so a caller can use whichever shape it needs without a second definition of
    "in the pilot" appearing somewhere.

    Frozen because the live object is a field on a cached settings singleton: a
    caller that appended to what this handed back would widen the pilot for the
    whole process, silently and until the next deploy. Copying a handful of
    ints per call is not a cost worth leaving that open for.
    """
    return frozenset(settings.AUTOPILOT_CARRIER_ALLOWLIST)


def in_pilot(carrier_id: int) -> bool:
    """Has ops put this carrier in the pilot?

    The narrowest of the three read gates and the only one that is a fact about
    the deploy rather than about the carrier or the platform, which is why it
    is also the one a second path reaches for: ``claim_sla`` asks it before
    escalating a claim deadline.

    Reads the setting rather than :func:`pilot_carrier_ids` — a membership test
    needs no copy, and this one runs per inbound message.
    """
    return carrier_id in settings.AUTOPILOT_CARRIER_ALLOWLIST


def why_not_read(carrier_id: int, policy: AutopilotPolicy) -> str | None:
    """Why this carrier must not be classified, or ``None`` to go ahead.

    Called *before* ``classify_message``, which is the only placement that
    matters: that call is the cost, so a gate downstream of it stops the action
    and still pays for the read.

    An empty allowlist means **no carrier**. That is what makes the setting
    fail closed — an environment that never sets it spends nothing however many
    carriers switch their own toggle on — and it is the opposite of the usual
    "empty means unrestricted" reading, which here would turn the rollout
    precondition into a no-op the first time somebody forgot the variable.

    Refusing the *read* rather than only the action has one cost worth naming.
    A manual action is recorded against a classification, so a carrier nobody
    is reading has an empty triage queue and no rows for its operators to
    record against: its ladder starts from zero on the day it opts in, rather
    than arriving with a history built from what the humans did while nobody
    was acting. ``config_service`` describes the other arrangement; that is a
    statement about what it does not itself prevent, and this is what actually
    reaches it. The rollout precondition takes that trade knowingly — the
    alternative is a platform switch nobody can flip without billing for every
    carrier who ever clicked the toggle.
    """
    skip = _refused_for_free(carrier_id)
    if skip is not None:
        return skip
    if not policy.enabled:
        return SKIP_NOT_ENABLED_FOR_CARRIER
    return None


async def resolve_for_read(
    db: AsyncSession, carrier_id: int
) -> tuple[str | None, AutopilotPolicy | None]:
    """:func:`why_not_read`, paying for the carrier's config only when it must.

    That function needs the resolved policy for its last check, and a caller
    that resolves first pays a SELECT on every call — including each one the
    platform switch or the allowlist would have refused for nothing. This asks
    the free gates first, and resolves only for a carrier already past them.

    Returns ``(skip, policy)``. ``policy`` is ``None`` exactly when a free gate
    refused; otherwise it is the policy the answer was reached with, and the
    one a caller that goes ahead acts under.
    """
    skip = _refused_for_free(carrier_id)
    if skip is not None:
        return skip, None
    policy = await config_service.resolve(db, carrier_id)
    return why_not_read(carrier_id, policy), policy


def _refused_for_free(carrier_id: int) -> str | None:
    """The read gates that cost nothing to ask, in the order they are asked."""
    if not settings.AUTOPILOT_ENABLED:
        return SKIP_PLATFORM_DISABLED
    if not in_pilot(carrier_id):
        return SKIP_NOT_ALLOWLISTED
    return None


def is_shadow(carrier_id: int) -> bool:
    """Is this carrier read but never acted on?

    True unless ops has named the carrier in ``APP_AUTOPILOT_LIVE_CARRIERS``,
    so shadow is what a carrier gets by default once it is being read at all.

    Only ever consulted after :func:`why_not_read` has allowed the read, so the
    answer for a carrier outside the pilot is moot — nothing reads it to begin
    with.
    """
    return carrier_id not in settings.AUTOPILOT_LIVE_CARRIERS


def shadowed(disposition: Disposition) -> Disposition:
    """Collapse an acting disposition to ``suggest``.

    ``suggest`` rather than ``manual`` because the two are not the same claim:
    ``manual`` says Molly had nothing to offer, and during shadow she usually
    does — that difference is the measurement. ``Disposition.acts`` is False for
    ``suggest``, so every executor downstream is unreachable without any of them
    needing to know a pilot is running.

    The reason is rewritten too. Leaving the original would put "rule_active" on
    a run that did nothing, which is the log saying something that did not
    happen. Callers read the *original* reason off the disposition before
    calling this, because that is the half worth recording.

    Total on purpose, though today's callers only reach it with an acting
    disposition — they test ``acts`` themselves to decide whether there is an
    intent worth recording, which is a different question from this one. A
    future caller that skips that test still gets a ``manual`` back unchanged
    rather than a ``suggest`` claiming an offer nobody made.
    """
    if not disposition.acts:
        return disposition
    return replace(
        disposition, mode="suggest", reason=f"shadow_mode:{disposition.reason}"
    )
