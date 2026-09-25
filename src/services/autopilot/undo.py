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
is also the training signal. That is why an event that records something Molly
*did not* do is refused before it gets there: a shadow-mode ``suggested`` entry
has no side effect to reverse, and charging the rule for it would pause a rule
over an action nobody took.

Two rules hold across every path, because the ``result`` payload an undo reads
is not always machine-written: ``record_manual_action`` stores the request
body's ``result`` verbatim, so a caller can put any id in it.

* Only Molly's own actions are reversed. A human-recorded event describes
  something the operator did in the inbox themselves — there is no side effect
  of *ours* to take back, and its payload is client input.
* Every id in a payload is re-resolved against ``carrier_id`` before anything
  is touched, including ids reached indirectly (a claim event is scoped through
  its claim's incident).
"""

from __future__ import annotations

from dataclasses import dataclass

import structlog
from fleetmule_core.models.autopilot import (
    AutopilotActionEvent,
    AutopilotActionStatus,
    AutopilotActionType,
    AutopilotActor,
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

__all__ = ["UndoOutcome", "can_undo", "reverse", "undo_action"]

#: The statuses that mean something actually happened. Anything else — a
#: shadow-mode ``suggested`` entry, a ``failed`` one — is a record of an action
#: that was not taken, and an override recorded against it would demote a rule
#: for something it never did. Mirrors ``pattern_service._COUNTABLE_STATUSES``,
#: which is the same distinction one layer down. The client is not a third copy:
#: it reads ``ActionEventRead.undoable``, computed by :func:`can_undo`.
_ACTED_STATUSES = (
    AutopilotActionStatus.executed,
    AutopilotActionStatus.prepared,
)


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


def can_undo(event: AutopilotActionEvent) -> bool:
    """Would :func:`undo_action` act on this event, rather than refuse it?

    Served on the activity log as ``undoable``, so the button is drawn from the
    rule that answers the click instead of from a copy of it in the client. It
    says nothing about whether the side effect can be *reversed* — that is
    decided per action type, and an undo that cannot reverse still records the
    override.
    """
    return _refusal(event) is None


def _refusal(event: AutopilotActionEvent) -> UndoOutcome | None:
    """Why this event is refused before anything is reversed or recorded."""
    if event.undone_at is not None:
        return UndoOutcome(reversed_=False, reason="already_undone")

    if event.status not in _ACTED_STATUSES:
        # Nothing happened, so there is nothing to reverse — and, more
        # importantly, nothing to charge the rule for. Every path past this
        # check records an override, which is what demotes a rule that keeps
        # being corrected; letting a shadow-mode ``suggested`` entry through
        # would pause a rule over an action that was never taken. The split is
        # ``pattern_service``'s own: the statuses that count are the ones that
        # did something. The wording stays true of ``failed`` too, which
        # nothing writes today but which this guard would also catch.
        return UndoOutcome(
            reversed_=False,
            reason="nothing_was_done",
            details=["Molly did not act on this one, so there is nothing to undo."],
        )
    return None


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
    refused = _refusal(event)
    if refused is not None:
        return refused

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

    if event.performed_by is not AutopilotActor.molly:
        # A human-recorded triage decision. Its ``result`` came off the wire
        # (``ManualActionCreate.result``), so the ids in it are caller input,
        # and there is no autopilot side effect behind them to reverse. The
        # override is still recorded by the caller — retracting the decision is
        # signal about the pattern even though nothing is deleted.
        return UndoOutcome(
            reversed_=False,
            reason="not_an_autopilot_action",
            details=[
                "This entry records what a person did in the inbox, not "
                "something Molly did. Reverse it where it was done."
            ],
        )

    return await reverse(db, carrier_id=carrier_id, action_type=action, payload=payload)


async def reverse(
    db: AsyncSession,
    *,
    carrier_id: int,
    action_type: AutopilotActionType,
    payload: dict,
) -> UndoOutcome:
    """Reverse one side effect, described by the ids its ``payload`` carries.

    The half of :func:`undo_action` that knows nothing about the event: no
    override is recorded and no rule is touched. The agent-action executors
    take back what an approval created through here, so a task or a claim is
    undone by the same code whichever door made it.
    """
    action = action_type
    if action is AutopilotActionType.route:
        return await _undo_route(db, carrier_id=carrier_id, payload=payload)
    if action is AutopilotActionType.create_task:
        return await _undo_task(db, carrier_id=carrier_id, payload=payload)
    if action is AutopilotActionType.create_claim:
        return await _undo_claim(db, carrier_id=carrier_id, payload=payload)
    if action is AutopilotActionType.append_claim_event:
        return await _undo_claim_events(db, carrier_id=carrier_id, payload=payload)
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


async def _undo_claim_events(
    db: AsyncSession, *, carrier_id: int, payload: dict
) -> UndoOutcome:
    """Remove the timeline entries this action wrote, scoped to the carrier.

    A claim event carries no ``client_id`` of its own, so ownership is resolved
    through its claim's incident. Selecting the rows that way — rather than
    fetching each id and trusting it — is what stops a payload naming another
    carrier's event ids from deleting them.
    """
    event_ids: list[int] = []
    for raw_id in payload.get("claim_event_ids") or []:
        try:
            event_ids.append(int(raw_id))
        except (TypeError, ValueError):
            continue
    if not event_ids:
        return UndoOutcome(reversed_=False, reason="no_events_to_remove")

    rows = await db.exec(
        select(ClaimEvent)
        .join(IncidentClaim, IncidentClaim.id == ClaimEvent.claim_id)  # type: ignore[arg-type]
        .join(Incident, Incident.id == IncidentClaim.incident_id)  # type: ignore[arg-type]
        .where(
            col(ClaimEvent.id).in_(event_ids),
            Incident.client_id == carrier_id,
            # Only Molly's own entries: actor_id is NULL and actor_name is the
            # AI label. A human note that happens to be in the payload stays.
            col(ClaimEvent.actor_id).is_(None),
        )
    )
    removed = 0
    for claim_event in rows.all():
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
