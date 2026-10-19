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
   exactly when it matters most), on carriers that are in the pilot and have
   both autopilot switches on. Those filters are in the SQL, not the loop: a
   sweep is budget-capped, and all three default to off/empty, so a post-query
   skip would spend the whole budget on carriers that can never escalate.

   The allowlist belongs here for the same reason it gates triage, though not
   the same one triage has: this alert is a plain claim-deadline reminder and
   says nothing about Molly. What it is, is a proactive outbound send on a
   timer whose only other gates are two switches on a page the carrier
   controls — so without the allowlist, flipping ``APP_AUTOPILOT_ENABLED`` on
   for the pilot would start alerting every carrier who happens to have turned
   claim autopilot on. The allowlist is what makes that switch safe to flip.

   ``APP_AUTOPILOT_LIVE_CARRIERS`` deliberately does *not* gate this, and that
   is a decision rather than an oversight. Shadow governs what Molly does with
   an inbound message, and this deadline is the carrier's own either way —
   whoever opened the claim, the date on it is real. Suppressing the alert
   would let it pass in silence, which is the failure this whole module exists
   to prevent.
2. Skips claims that have moved since the last alert. "Moved" means a timeline
   event, or the response task being completed — a claim somebody is visibly
   working does not need a klaxon.
3. Honours the per-carrier repeat interval so a claim sitting at 47 hours does
   not alert on every pass.

Policy is resolved per carrier, once, and reused for that carrier's claims.

Before any of that, the sweep makes sure every open claim with a deadline has
its response task (``ensure_response_tasks``): a claim's deadline is a task,
not an alert, and the overdue task list shows it from there. That pass is not
gated on the pilot or the carrier's switches, on purpose. It sends nothing
outside the carrier — the task goes onto the carrier's own list, and its
assignee is told the way anyone is told of a task assigned to them — and the
date is the carrier's own, as above. It
only ever *creates*: a claim whose task was completed or deleted is left alone,
and an open task's due date is moved where the deadline is written (the claim
autopilot), never here, so somebody who rescheduled it keeps their date.
"""

from __future__ import annotations

from dataclasses import dataclass
from datetime import UTC, datetime, timedelta

import sqlalchemy as sa
import structlog
from fleetmule_core.models.audit_log import AuditLog
from fleetmule_core.models.autopilot import CarrierAutopilotConfig
from fleetmule_core.models.incident import (
    ClaimEvent,
    Incident,
    IncidentClaim,
    IncidentStatus,
)
from fleetmule_core.models.task import Task, TaskStatus
from fleetmule_core.services import agent_task_service
from fleetmule_core.services.assignee_resolver import Capability, resolve_assignee
from fleetmule_core.services.autopilot import config_service
from fleetmule_core.services.autopilot.config_service import AutopilotPolicy
from sqlmodel import col, desc, select
from sqlmodel.ext.asyncio.session import AsyncSession

from src.services.autopilot import pilot
from src.services.autopilot.claim_autopilot import (
    RESPONSE_TASK_KEY_PREFIX,
    response_task_deadline_note,
    response_task_due,
    response_task_key,
    response_task_priority,
    response_task_title,
)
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
    tasks_created: int = 0


async def sweep_claim_deadlines(db: AsyncSession) -> SlaSweepResult:
    """Escalate every open claim that is drifting toward its deadline.

    Commits nothing — the calling Celery task owns the transaction.
    """
    result = SlaSweepResult()
    now = datetime.now(UTC)
    result.tasks_created = await ensure_response_tasks(db, now=now)

    # The widest window any carrier could configure bounds the candidate query;
    # each carrier's own window is applied after its policy is resolved.
    horizon = now + timedelta(hours=720)
    floor = now - timedelta(days=_OVERDUE_GRACE_DAYS)

    # The pilot allowlist and the carrier-policy join are part of the *query*,
    # not a post-filter. All three default to off or empty, so at launch all
    # but a handful of candidate rows belong to carriers that can never
    # escalate — filtering them in Python spends the whole
    # ``MAX_CLAIMS_PER_SWEEP`` budget on those rows before reaching an
    # escalatable claim, counts them in ``examined``, and fires
    # ``claim_sla_sweep_truncated`` about work that was never eligible. An
    # inner join means a carrier with no config row is excluded too, which is
    # correct: no row resolves to both switches off. Why the allowlist belongs
    # here at all is at the top of this module.
    rows = await db.exec(
        select(IncidentClaim, Incident)
        .join(Incident, Incident.id == IncidentClaim.incident_id)
        .join(
            CarrierAutopilotConfig,
            CarrierAutopilotConfig.carrier_id == Incident.client_id,
        )
        .where(
            col(Incident.client_id).in_(pilot.pilot_carrier_ids()),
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
        if not pilot.in_pilot(carrier_id):
            # Same belt-and-braces, for the gate whose whole job is to be the
            # one nobody can widen past. Asked through ``pilot`` so there is one
            # definition of "in the pilot" — the SQL above asks the same
            # module for the set, because a budget-capped query has to exclude
            # these rows before it counts them, which a boolean cannot express.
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
        tasks_created=result.tasks_created,
    )
    return result


async def ensure_response_tasks(db: AsyncSession, *, now: datetime) -> int:
    """Create the response task of every open claim with a deadline that never
    had one. Returns how many it created.

    Every carrier, whatever its autopilot switches — see the module docstring.
    A claim whose task exists in any state, or was deleted (the delete route
    keeps the key on its ``task.deleted`` audit entry), is skipped: finishing
    or deleting that task was a person's decision about it.
    """
    floor = now - timedelta(days=_OVERDUE_GRACE_DAYS)
    # A claim whose task exists in any state is excluded in the SQL, not after
    # it: nearly every claim with a deadline has its task, and counted against
    # the cap they would fill it on every pass and starve the ones without.
    has_task = (
        select(Task.id)
        .where(
            Task.client_id == Incident.client_id,
            Task.ai_dedup_key
            == sa.literal(f"{RESPONSE_TASK_KEY_PREFIX}-")
            + sa.cast(IncidentClaim.id, sa.String),
        )
        .exists()
    )
    rows = await db.exec(
        select(IncidentClaim, Incident)
        .join(Incident, Incident.id == IncidentClaim.incident_id)
        .where(
            Incident.status == IncidentStatus.open,
            IncidentClaim.response_deadline.is_not(None),
            IncidentClaim.response_deadline >= floor,
            # NOT NULL with a default; see the same filter in the sweep above.
            col(IncidentClaim.stage).notin_(_TERMINAL_STAGES),
            ~has_task,
        )
        .order_by(IncidentClaim.response_deadline)
        .limit(MAX_CLAIMS_PER_SWEEP + 1)
    )
    candidates = list(rows.all())
    if len(candidates) > MAX_CLAIMS_PER_SWEEP:
        logger.warning(
            "claim_response_task_sweep_truncated",
            examined=MAX_CLAIMS_PER_SWEEP,
            dropped=len(candidates) - MAX_CLAIMS_PER_SWEEP,
        )
        candidates = candidates[:MAX_CLAIMS_PER_SWEEP]
    if not candidates:
        return 0

    # A deleted task leaves no row, only its key on the audit entry.
    keys = [response_task_key(claim.id) for claim, _ in candidates]
    deleted_key = AuditLog.metadata_["ai_dedup_key"].as_string()
    deleted_keys = await db.exec(
        select(AuditLog.client_id, deleted_key).where(
            AuditLog.action == "task.deleted",
            col(AuditLog.client_id).in_({i.client_id for _, i in candidates}),
            deleted_key.in_(keys),
        )
    )
    handled = {(c, k) for c, k in deleted_keys.all()}

    created = 0
    policies: dict[int, AutopilotPolicy] = {}
    for claim, incident in candidates:
        carrier_id = incident.client_id
        key = response_task_key(claim.id)
        if (carrier_id, key) in handled:
            continue
        deadline = _aware(claim.response_deadline)
        if deadline is None:
            continue
        policy = policies.get(carrier_id)
        if policy is None:
            policy = await config_service.resolve(db, carrier_id)
            policies[carrier_id] = policy
        assignment = await resolve_assignee(
            db,
            carrier_id=carrier_id,
            entity_type="incident",
            entity_id=incident.id,
            capability=Capability.inbox,
        )
        _, was_created = await agent_task_service.create_or_touch(
            db,
            client_id=carrier_id,
            dedup_key=key,
            title=response_task_title(claim, deadline),
            description=response_task_deadline_note(deadline, policy),
            module="claims",
            linked_entity_type="incident",
            linked_entity_id=incident.id,
            assignment=assignment,
            due_date=response_task_due(deadline, policy),
            priority=response_task_priority(deadline, policy),
            source_row=f"incident_claim:{claim.id}",
        )
        if was_created:
            created += 1
    return created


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
            Task.ai_dedup_key == response_task_key(claim.id),
            Task.status == TaskStatus.done,
        )
        .limit(1)
    )
    return task_result.first() is not None


def _aware(value: datetime | None) -> datetime | None:
    if value is None:
        return None
    return value if value.tzinfo is not None else value.replace(tzinfo=UTC)
