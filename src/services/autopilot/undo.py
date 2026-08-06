"""One-click undo — the promise that makes autopilot acceptable in compliance.

Nothing Molly does should ever feel like a black box, which in practice means
two things: every action is visible in the activity log, and every action can be
taken back. This module is the second half.

Undo is not uniform, because "reverse it" means something different per action:

* ``route`` — put the conversation back on whoever had it before. Exact.
* ``create_task`` — retire the task Molly opened. Exact.
* ``create_claim`` — delete the claim, and the incident too when Molly opened it
  and nothing else hangs off it. **Refused** once the claim has been worked: a
  claim with a human's note on it, or one advanced past intake, is somebody's
  work in progress, and silently deleting it would be a far worse outcome than
  leaving a wrong claim to be closed by hand.
* ``append_claim_event`` — remove the timeline entries this action wrote.
* ``escalate`` — **not reversible**, and says so. A notification that already
  reached somebody's phone cannot be unsent. The undo still records the
  override, which is what feeds drift detection, but it does not pretend to have
  undone anything.
* ``resolve_claim`` (prepared) — retire the confirmation task. The claim was
  never closed, so there is nothing else to reverse.

Every path records the override through ``pattern_service.record_override``,
which is what can demote a rule that keeps getting corrected — the undo button
is also the training signal.
"""

from __future__ import annotations

from dataclasses import dataclass

import structlog
from fleetmule_core.models.autopilot import (
    AutopilotActionEvent,
    AutopilotActionType,
    ClaimThreadLink,
)
from fleetmule_core.models.incident import (
    ClaimEvent,
    ClaimStage,
    Incident,
    IncidentClaim,
)
from fleetmule_core.models.task import Task, TaskStatus
from fleetmule_core.models.uc_conversation import UcConversation
from fleetmule_core.services.autopilot import config_service, pattern_service
from sqlmodel import col, select
from sqlmodel.ext.asyncio.session import AsyncSession

from src.services.autopilot.escalation import notify_rule_transition

logger = structlog.get_logger(__name__)

__all__ = ["UndoOutcome", "undo_action"]


@dataclass
class UndoOutcome:
    """What the undo managed to reverse, and what it could not."""

    reversed_: bool = False
    reason: str = ""
    details: list[str] = None  # type: ignore[assignment]
    demoted: bool = False

    def __post_init__(self) -> None:
        if self.details is None:
            self.details = []


async def undo_action(
    db: AsyncSession,
    *,
    carrier_id: int,
    event: AutopilotActionEvent,
    user_id: int | None,
) -> UndoOutcome:
    """Reverse one autopilot action and record the override.

    Returns an ``UndoOutcome`` describing what happened. The override is
    recorded even when the reversal itself is impossible or refused: a human
    saying "this was wrong" is signal about the rule regardless of whether the
    side effect can be taken back.
    """
    if event.undone_at is not None:
        return UndoOutcome(reversed_=False, reason="already_undone")

    outcome = await _reverse(db, carrier_id=carrier_id, event=event)

    policy = await config_service.resolve(db, carrier_id)
    _rule, transition = await pattern_service.record_override(
        db, event=event, user_id=user_id, policy=policy
    )
    if transition is not None:
        outcome.demoted = True
        await notify_rule_transition(db, carrier_id=carrier_id, transition=transition)

    logger.info(
        "autopilot_action_undone",
        carrier_id=carrier_id,
        event_id=event.id,
        action_type=event.action_type.value,
        reversed=outcome.reversed_,
        reason=outcome.reason,
        demoted=outcome.demoted,
    )
    return outcome


async def _reverse(
    db: AsyncSession, *, carrier_id: int, event: AutopilotActionEvent
) -> UndoOutcome:
    payload = event.result or {}
    action = event.action_type

    if action is AutopilotActionType.route:
        return await _undo_route(db, carrier_id=carrier_id, payload=payload)
    if action is AutopilotActionType.create_task:
        return await _undo_task(db, carrier_id=carrier_id, payload=payload)
    if action is AutopilotActionType.create_claim:
        return await _undo_claim(db, carrier_id=carrier_id, payload=payload)
    if action is AutopilotActionType.append_claim_event:
        return await _undo_claim_events(db, payload=payload)
    if action is AutopilotActionType.resolve_claim:
        # Prepared only — the claim was never closed.
        return await _undo_task(db, carrier_id=carrier_id, payload=payload)
    if action is AutopilotActionType.escalate:
        return UndoOutcome(
            reversed_=False,
            reason="escalation_already_delivered",
            details=["The alert has already been sent and cannot be recalled."],
        )
    return UndoOutcome(reversed_=False, reason="no_reversal_defined")


async def _undo_route(
    db: AsyncSession, *, carrier_id: int, payload: dict
) -> UndoOutcome:
    conversation_id = payload.get("conversation_id")
    if conversation_id is None:
        return UndoOutcome(reversed_=False, reason="missing_conversation")
    conversation = await UcConversation.find(db, int(conversation_id))
    if conversation is None or conversation.carrier_id != carrier_id:
        return UndoOutcome(reversed_=False, reason="conversation_not_found")

    conversation.assignee_id = payload.get("previous_assignee_id")
    db.add(conversation)
    await db.flush()
    return UndoOutcome(
        reversed_=True,
        reason="assignment_restored",
        details=[f"Conversation {conversation.id} assignment restored."],
    )


async def _undo_task(
    db: AsyncSession, *, carrier_id: int, payload: dict
) -> UndoOutcome:
    task_id = payload.get("task_id")
    if task_id is None:
        return UndoOutcome(reversed_=False, reason="missing_task")
    task = await Task.find(db, int(task_id))
    if task is None or task.client_id != carrier_id:
        return UndoOutcome(reversed_=False, reason="task_not_found")
    if task.status is TaskStatus.done:
        # Somebody did the work. Retiring a completed task would erase a real
        # record of it having happened.
        return UndoOutcome(reversed_=False, reason="task_already_completed")

    task.status = TaskStatus.removed
    db.add(task)
    await db.flush()
    return UndoOutcome(
        reversed_=True, reason="task_removed", details=[f"Task {task.id} removed."]
    )


async def _undo_claim(
    db: AsyncSession, *, carrier_id: int, payload: dict
) -> UndoOutcome:
    """Delete a claim Molly opened, unless somebody has started working it."""
    claim_id = payload.get("claim_id")
    if claim_id is None:
        return UndoOutcome(reversed_=False, reason="missing_claim")
    claim = await IncidentClaim.find(db, int(claim_id))
    if claim is None:
        return UndoOutcome(reversed_=False, reason="claim_not_found")

    incident = await Incident.find(db, claim.incident_id)
    if incident is None or incident.client_id != carrier_id:
        return UndoOutcome(reversed_=False, reason="claim_not_owned")

    if claim.stage is not ClaimStage.intake:
        return UndoOutcome(
            reversed_=False,
            reason="claim_in_progress",
            details=[
                f"Claim has advanced to '{claim.stage.value}'. Close it by hand "
                "instead — deleting a claim somebody is working would lose "
                "their work."
            ],
        )

    human_events = await db.exec(
        select(ClaimEvent)
        .where(ClaimEvent.claim_id == claim.id, ClaimEvent.actor_id.is_not(None))
        .limit(1)
    )
    if human_events.first() is not None:
        return UndoOutcome(
            reversed_=False,
            reason="claim_has_human_activity",
            details=["Somebody has already logged activity on this claim."],
        )

    details: list[str] = []

    # Retire the response task before the claim disappears from under it.
    task_rows = await db.exec(
        select(Task).where(
            Task.client_id == carrier_id,
            col(Task.ai_dedup_key).in_(
                [f"claim-response-{claim.id}", f"claim-resolution-confirm-{claim.id}"]
            ),
            col(Task.status).in_((TaskStatus.todo, TaskStatus.in_progress)),
        )
    )
    for task in task_rows.all():
        task.status = TaskStatus.removed
        db.add(task)
        details.append(f"Task {task.id} removed.")

    link_rows = await db.exec(
        select(ClaimThreadLink).where(ClaimThreadLink.claim_id == claim.id)
    )
    for link in link_rows.all():
        await db.delete(link)

    incident_id = claim.incident_id
    await db.delete(claim)
    await db.flush()
    details.append(f"Claim {claim_id} deleted.")

    # The incident goes only if Molly opened it (no human author) and it has no
    # other claims — an incident a human reported must survive its claim.
    if incident.created_by_id is None:
        siblings = await db.exec(
            select(IncidentClaim)
            .where(IncidentClaim.incident_id == incident_id)
            .limit(1)
        )
        if siblings.first() is None:
            await db.delete(incident)
            await db.flush()
            details.append(f"Incident {incident_id} deleted.")

    return UndoOutcome(reversed_=True, reason="claim_deleted", details=details)


async def _undo_claim_events(db: AsyncSession, *, payload: dict) -> UndoOutcome:
    event_ids = payload.get("claim_event_ids") or []
    removed = 0
    for raw_id in event_ids:
        claim_event = await ClaimEvent.find(db, int(raw_id))
        if claim_event is None:
            continue
        # Only Molly's own entries: actor_id is NULL and actor_name is the AI
        # label. A human note that happens to be in the payload stays.
        if claim_event.actor_id is not None:
            continue
        await db.delete(claim_event)
        removed += 1
    if removed:
        await db.flush()
        return UndoOutcome(
            reversed_=True,
            reason="claim_events_removed",
            details=[
                f"{removed} timeline entr{'y' if removed == 1 else 'ies'} removed."
            ],
        )
    return UndoOutcome(reversed_=False, reason="no_events_to_remove")
