"""SLA monitoring — the safety net under every tracked claim deadline.

Intake escalation only fires for a notice that *arrives* close to its deadline.
The commoner and more dangerous case is a claim that arrived with three weeks on
the clock, got a task, and then went quiet — nobody replied, the task slipped,
and the deadline is now two days out. Nothing in the message flow will notice
that, because no message arrives. This sweep does.

Run from Celery beat. Each pass:

1. Finds every open claim whose response deadline falls inside the carrier's
   escalation window (including ones already past it — an overdue claim still
   deserves a shout, and stopping at the deadline would make the alert vanish
   exactly when it matters most), on carriers that have both autopilot switches
   on. That last filter is in the SQL, not the loop: a sweep is budget-capped,
   and both switches default off, so a post-query skip would spend the whole
   budget on carriers that can never escalate.
2. Skips claims that have moved since the last alert. "Moved" means a timeline
   event, or the response task being completed — a claim somebody is visibly
   working does not need a klaxon.
3. Honours the per-carrier repeat interval so a claim sitting at 47 hours does
   not alert on every pass.

Policy is resolved per carrier, once, and reused for that carrier's claims.
"""

from __future__ import annotations

from dataclasses import dataclass
from datetime import UTC, datetime, timedelta

import structlog
from fleetmule_core.models.autopilot import CarrierAutopilotConfig
from fleetmule_core.models.incident import (
    ClaimEvent,
    Incident,
    IncidentClaim,
    IncidentStatus,
)
from fleetmule_core.models.task import Task, TaskStatus
from fleetmule_core.services.autopilot import config_service
from fleetmule_core.services.autopilot.config_service import AutopilotPolicy
from sqlmodel import col, desc, select
from sqlmodel.ext.asyncio.session import AsyncSession

from src.services.autopilot.escalation import escalate_claim_deadline

logger = structlog.get_logger(__name__)

__all__ = ["SlaSweepResult", "sweep_claim_deadlines"]

#: Ceiling on claims examined per pass, so one carrier with a large backlog
#: cannot starve the others or run the beat task past its time limit.
MAX_CLAIMS_PER_SWEEP = 500

#: How far past a deadline a claim keeps being escalated. After this the claim
#: is badly overdue and repeating an alert adds nothing a human has not already
#: been told several times.
_OVERDUE_GRACE_DAYS = 7

#: Claim stages that mean the matter is finished; their deadlines are moot.
_TERMINAL_STAGES = ("closed", "resolution")


@dataclass
class SlaSweepResult:
    examined: int = 0
    escalated: int = 0
    skipped_recent_activity: int = 0
    skipped_recent_alert: int = 0


async def sweep_claim_deadlines(db: AsyncSession) -> SlaSweepResult:
    """Escalate every open claim that is drifting toward its deadline.

    Commits nothing — the calling Celery task owns the transaction.
    """
    result = SlaSweepResult()
    now = datetime.now(UTC)

    # The widest window any carrier could configure bounds the candidate query;
    # each carrier's own window is applied after its policy is resolved.
    horizon = now + timedelta(hours=720)
    floor = now - timedelta(days=_OVERDUE_GRACE_DAYS)

    # The carrier-policy join is part of the *query*, not a post-filter. Both
    # switches default off, so at launch all but a handful of candidate rows
    # belong to carriers that can never escalate — filtering them in Python
    # spends the whole ``MAX_CLAIMS_PER_SWEEP`` budget on those rows before
    # reaching an escalatable claim, counts them in ``examined``, and fires
    # ``claim_sla_sweep_truncated`` about work that was never eligible. An
    # inner join means a carrier with no config row is excluded too, which is
    # correct: no row resolves to both switches off.
    rows = await db.exec(
        select(IncidentClaim, Incident)
        .join(Incident, Incident.id == IncidentClaim.incident_id)
        .join(
            CarrierAutopilotConfig,
            CarrierAutopilotConfig.carrier_id == Incident.client_id,
        )
        .where(
            col(CarrierAutopilotConfig.enabled).is_(True),
            col(CarrierAutopilotConfig.claim_autopilot_enabled).is_(True),
            Incident.status == IncidentStatus.open,
            IncidentClaim.response_deadline.is_not(None),
            IncidentClaim.response_deadline <= horizon,
            IncidentClaim.response_deadline >= floor,
            # ``NOT IN`` is NULL-propagating, so this would silently drop every
            # stageless claim — but ``incident_claims.stage`` is NOT NULL with a
            # server default of ``intake``, in the model and in the migration,
            # so there are none. Make the column nullable and this needs an
            # ``IS NULL`` arm; ``TestSlaSweep`` pins that assumption.
            col(IncidentClaim.stage).notin_(_TERMINAL_STAGES),
        )
        .order_by(IncidentClaim.response_deadline)
        .limit(MAX_CLAIMS_PER_SWEEP + 1)
    )
    candidates = list(rows.all())
    if len(candidates) > MAX_CLAIMS_PER_SWEEP:
        # Say so rather than truncating silently — a sweep that quietly skips
        # claims reads as "everything is covered" when it is not.
        logger.warning(
            "claim_sla_sweep_truncated",
            examined=MAX_CLAIMS_PER_SWEEP,
            dropped=len(candidates) - MAX_CLAIMS_PER_SWEEP,
        )
        candidates = candidates[:MAX_CLAIMS_PER_SWEEP]

    policies: dict[int, AutopilotPolicy] = {}
    for claim, incident in candidates:
        result.examined += 1
        carrier_id = incident.client_id

        policy = policies.get(carrier_id)
        if policy is None:
            policy = await config_service.resolve(db, carrier_id)
            policies[carrier_id] = policy
        if not policy.enabled or not policy.claim_autopilot_enabled:
            # Unreachable via the join above; kept so a future caller that
            # widens the query cannot escalate on a carrier that is switched off.
            continue

        deadline = _aware(claim.response_deadline)
        if deadline is None:
            continue
        hours_left = (deadline - now).total_seconds() / 3600
        if hours_left > policy.escalation_window_hours:
            continue

        last_alert = _aware(claim.sla_last_escalated_at)
        if last_alert is not None and (now - last_alert) < timedelta(
            hours=policy.sla_reminder_hours
        ):
            result.skipped_recent_alert += 1
            continue

        if await _has_moved_since(db, claim, since=last_alert):
            result.skipped_recent_activity += 1
            continue

        await escalate_claim_deadline(
            db,
            carrier_id=carrier_id,
            claim=claim,
            deadline=deadline,
            hours_left=hours_left,
            reason="sla_sweep",
            policy=policy,
        )
        claim.sla_last_escalated_at = now
        db.add(claim)
        await db.flush()
        result.escalated += 1

    logger.info(
        "claim_sla_sweep_completed",
        examined=result.examined,
        escalated=result.escalated,
        skipped_recent_activity=result.skipped_recent_activity,
        skipped_recent_alert=result.skipped_recent_alert,
    )
    return result


async def _has_moved_since(
    db: AsyncSession, claim: IncidentClaim, *, since: datetime | None
) -> bool:
    """Has anything happened on this claim since the last alert?

    Two signals, both cheap:

    * A timeline event newer than the last alert — somebody logged a call, filed
      a document, or advanced the stage.
    * The claim's response task being closed — the work is done even if nobody
      wrote it on the timeline.

    With no prior alert there is nothing to compare against, so this returns
    False and the first escalation goes out. That is intended: the first alert
    for a claim inside its window should not be suppressed by activity that
    predates it.
    """
    if since is None:
        return False

    event_result = await db.exec(
        select(ClaimEvent)
        .where(
            ClaimEvent.claim_id == claim.id,
            ClaimEvent.occurred_at > since,
        )
        .order_by(desc(ClaimEvent.occurred_at))
        .limit(1)
    )
    if event_result.first() is not None:
        return True

    task_result = await db.exec(
        select(Task)
        .where(
            Task.ai_dedup_key == f"claim-response-{claim.id}",
            Task.status == TaskStatus.done,
        )
        .limit(1)
    )
    return task_result.first() is not None


def _aware(value: datetime | None) -> datetime | None:
    if value is None:
        return None
    return value if value.tzinfo is not None else value.replace(tzinfo=UTC)
