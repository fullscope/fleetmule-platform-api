"""Out-of-band escalation for Tier B deadlines.

The Unified Inbox and the task list are pull surfaces: they work when somebody
looks. A claim response deadline cannot depend on somebody looking, so this is
the push. It deliberately reuses the existing notification fan-out
(``notify_client_users_rbac`` plus the automation dispatch chain) rather than
inventing a second delivery path — the ``claim_response_due`` event is
configured with in-app, email *and* Telegram on by default, which is what makes
it louder than an ordinary queue item without any special-case plumbing.

Two callers:

* ``claim_autopilot`` — at intake, when the notice itself arrives with a
  deadline already inside the escalation window.
* ``claim_sla`` — on the sweep, when a claim has gone quiet as its deadline
  approaches.

Both go through ``escalate_claim_deadline``, so the message an operator sees is
identical whichever path fired, and the caller stamps
``claim.sla_last_escalated_at`` afterwards to enforce the repeat interval.

``notify_claim_created`` sits one level down in urgency: it announces that a
claim now exists at all. Without it a claim opened three weeks before its
deadline is completely silent — the response task is created unassigned, and
nothing else on this path speaks until the deadline reaches the escalation
window. That is a long time for an AI-opened file to go unseen.

Every send here is best-effort — the claim is worth more than the alert — and
every one of them runs inside a SAVEPOINT to make "best-effort" true. Swallowing
the exception alone does not: a failure *inside the database* leaves the session
in ``InFailedSqlTransaction``, so the caller's very next flush raises and the
claim this alert was about is lost anyway, with a misleading error. The
savepoint discards only the notification rows and hands back a usable session.
A plain ``db.rollback()`` would be worse than either — it would throw away the
caller's uncommitted claim by hand.
"""

from __future__ import annotations

from datetime import datetime

import structlog
from fleetmule_core.models.carrier import Carrier
from fleetmule_core.models.incident import Incident, IncidentClaim
from fleetmule_core.models.notification import NotificationPriority
from fleetmule_core.models.notification_preferences import NotificationEventType
from fleetmule_core.services import notification_service
from fleetmule_core.services.autopilot.config_service import AutopilotPolicy
from sqlmodel.ext.asyncio.session import AsyncSession

logger = structlog.get_logger(__name__)

__all__ = [
    "escalate_claim_deadline",
    "notify_claim_created",
    "notify_rule_transition",
]


def _deadline_phrase(hours_left: float) -> str:
    """Human phrasing for how much time is left, including 'overdue'."""
    if hours_left < 0:
        overdue = abs(hours_left)
        if overdue >= 48:
            return f"overdue by {int(overdue // 24)} days"
        return f"overdue by {int(overdue)} hours"
    if hours_left < 1:
        return "due within the hour"
    if hours_left < 48:
        return f"due in {int(hours_left)} hours"
    return f"due in {int(hours_left // 24)} days"


async def escalate_claim_deadline(
    db: AsyncSession,
    *,
    carrier_id: int,
    claim: IncidentClaim,
    deadline,
    hours_left: float,
    reason: str,
    policy: AutopilotPolicy,
) -> int:
    """Alert the people responsible for a claim whose deadline is closing in.

    Returns how many notifications were created. Never raises: an escalation
    that fails to send must not roll back the claim work that produced it — the
    claim, its timeline entry and its task are more valuable than the alert, and
    the SLA sweep will try again on its next pass.
    """
    incident = await Incident.find(db, claim.incident_id)
    carrier = await Carrier.find(db, carrier_id)
    label = claim.claim_number or (
        incident.incident_number if incident else f"#{claim.id}"
    )
    phrase = _deadline_phrase(hours_left)

    title = f"Claim {label} response {phrase}"
    message = (
        f"The response on claim {label} is {phrase} "
        f"(deadline {deadline.date().isoformat()}). "
        "Nothing has been sent yet. Open the claim to respond or reassign it."
    )
    action_url = (
        f"/incidents/{claim.incident_id}?claim={claim.id}"
        if claim.incident_id
        else "/incidents"
    )

    try:
        async with db.begin_nested():
            notifications = await notification_service.notify_client_users_rbac(
                client_id=carrier_id,
                event_type=NotificationEventType.claim_response_due,
                title=title,
                message=message,
                db=db,
                priority=NotificationPriority.high,
                action_url=action_url,
                entity_type="incident",
                entity_id=claim.incident_id,
                entity_name=carrier.name if carrier else None,
            )
    except Exception:
        logger.warning(
            "claim_escalation_failed",
            carrier_id=carrier_id,
            claim_id=claim.id,
            reason=reason,
            exc_info=True,
        )
        return 0

    logger.info(
        "claim_escalated",
        carrier_id=carrier_id,
        claim_id=claim.id,
        claim_number=claim.claim_number,
        hours_left=int(hours_left),
        reason=reason,
        recipients=len(notifications),
        escalation_window_hours=policy.escalation_window_hours,
    )
    return len(notifications)


async def notify_claim_created(
    db: AsyncSession,
    *,
    carrier_id: int,
    claim: IncidentClaim,
    deadline: datetime | None,
    deadline_assumed: bool,
    claimant: str | None = None,
    summary: str | None = None,
) -> int:
    """Announce that Molly opened a claim from an inbound notice.

    Sent once, at intake only — a follow-up on an existing claim appends to a
    timeline somebody is already watching and does not warrant its own alert.

    The copy leads with what a claims manager has to decide: whether the file is
    real, and whether the deadline on it can be trusted. An *assumed* deadline is
    called out explicitly, because that is the one field on a Molly-opened claim
    that is a guess rather than a reading, and it is the field the whole SLA
    machinery then runs on.

    Returns how many notifications were created. Never raises: the claim, its
    timeline entry and its task are worth more than the announcement, and losing
    the alert must not roll back the work that produced it.
    """
    incident = await Incident.find(db, claim.incident_id)
    carrier = await Carrier.find(db, carrier_id)
    label = claim.claim_number or (
        incident.incident_number if incident else f"#{claim.id}"
    )

    title = f"Molly opened claim {label}"

    lines = [f"A claim notice arrived and Molly opened {label} from it."]
    if summary:
        lines.append(summary.strip())
    if claimant:
        lines.append(f"Claimant: {claimant}.")
    if deadline is not None:
        stamp = deadline.date().isoformat()
        lines.append(
            f"Response deadline: {stamp} — assumed, not stated in the notice. "
            "Confirm it before relying on it."
            if deadline_assumed
            else f"Response deadline: {stamp}, as stated in the notice."
        )
    lines.append("A response task is on the board. Review the claim and assign it.")

    action_url = (
        f"/incidents/{claim.incident_id}?claim={claim.id}"
        if claim.incident_id
        else "/incidents"
    )

    try:
        async with db.begin_nested():
            notifications = await notification_service.notify_client_users_rbac(
                client_id=carrier_id,
                event_type=NotificationEventType.claim_created,
                title=title,
                message=" ".join(lines),
                db=db,
                priority=NotificationPriority.normal,
                action_url=action_url,
                entity_type="incident",
                entity_id=claim.incident_id,
                entity_name=carrier.name if carrier else None,
            )
    except Exception:
        logger.warning(
            "claim_created_notify_failed",
            carrier_id=carrier_id,
            claim_id=claim.id,
            exc_info=True,
        )
        return 0

    logger.info(
        "claim_created_notified",
        carrier_id=carrier_id,
        claim_id=claim.id,
        claim_number=claim.claim_number,
        deadline_assumed=deadline_assumed,
        recipients=len(notifications),
    )
    return len(notifications)


async def notify_rule_transition(
    db: AsyncSession,
    *,
    carrier_id: int,
    transition,
) -> int:
    """Tell the carrier's admins that a learned rule changed stage.

    Only the transitions a human needs to act on or know about are sent — a rule
    reaching ``suggested`` (there is a decision to make), reaching ``active``
    (it is running, and revertible for the length of its grace window), and
    being demoted for drift (it stopped running and needs confirming).
    Everything else is visible in the Rule Manager without a notification.

    A drift demotion is matched on the *reason*, not on where it landed. The
    ladder sends a promoted rule back to ``suggested`` and a bootstrap pattern
    — claim intake and friends, which run off the bootstrap list rather than
    off their status — to ``paused``, because ``suggested`` would not stop one.
    Both are the same event to the person reading it, and the ``paused`` half is
    the half that matters most: it is Molly having been writing claim records
    unattended until the team overrode her twice. Matching only on
    ``suggested`` dropped that one silently.

    Best-effort, like the escalation path: a notification failure must not undo
    a ladder transition that has already been persisted.
    """
    from fleetmule_core.models.autopilot import AutopilotRuleStatus

    to_status = transition.to_status
    if transition.reason.startswith("demoted"):
        event_type = NotificationEventType.autopilot_rule_demoted
        title = "Molly paused a learned rule"
        message = (
            f"The rule for {transition.pattern_key} was overridden repeatedly "
            "and has been paused until you confirm it is still right."
        )
    elif to_status is AutopilotRuleStatus.suggested:
        event_type = NotificationEventType.autopilot_rule_suggested
        title = "Molly noticed a repeated action"
        message = (
            f"Your team has handled {transition.pattern_key} the same way "
            f"{transition.occurrence_count} times. Turn it into a rule?"
        )
    elif to_status is AutopilotRuleStatus.active:
        event_type = NotificationEventType.autopilot_rule_activated
        title = "Molly started running a learned rule"
        message = (
            f"The rule for {transition.pattern_key} is now active after "
            f"{transition.occurrence_count} repetitions. It is flagged for "
            "review and one click from being reverted."
        )
    else:
        return 0

    # Names the *transition*, not the rule. Keying on the rule alone would
    # announce a pattern once in its life, and the ladder deliberately
    # re-prompts a declined suggestion as the count climbs — three asks two
    # apart, so 5, 7, 9 on the default threshold. The count is what lets those
    # through while collapsing a redelivery of the same one: a retried Celery
    # task, or a second triage of one message. The event type rather than
    # ``to_status``, because that is what the notification says — the two agree
    # on the promotions and diverge on a demotion, which lands on ``paused``.
    # Carrier-scoped because ``uq_user_notifications_dedup`` is per recipient
    # and one user can hold a role at several carriers.
    #
    # Two identical transitions at one count still collapse — demoted, resumed
    # and demoted again before the windowed count moved. That costs one prompt
    # about a rule the Rule Manager already shows as paused, and the
    # alternative is a key carrying a timestamp, which is no key at all.
    dedup_key = (
        f"autopilot_rule:{carrier_id}:{transition.pattern_rule_id}:"
        f"{event_type.value}:{transition.occurrence_count}"
    )

    try:
        async with db.begin_nested():
            notifications = await notification_service.notify_client_users_rbac(
                client_id=carrier_id,
                event_type=event_type,
                title=title,
                message=message,
                db=db,
                priority=NotificationPriority.normal,
                action_url="/settings?tab=automations&subtab=autopilot",
                entity_type="autopilot_rule",
                entity_id=transition.pattern_rule_id,
                dedup_key=dedup_key,
            )
    except Exception:
        logger.warning(
            "autopilot_rule_transition_notify_failed",
            carrier_id=carrier_id,
            pattern_key=transition.pattern_key,
            exc_info=True,
        )
        return 0

    logger.info(
        "autopilot_rule_transition_notified",
        carrier_id=carrier_id,
        pattern_key=transition.pattern_key,
        to_status=to_status.value,
        reason=transition.reason,
        recipients=len(notifications),
    )
    return len(notifications)
