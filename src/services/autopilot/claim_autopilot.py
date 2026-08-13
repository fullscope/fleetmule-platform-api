"""Claim autopilot — the end-to-end spine for the highest-stakes workflow.

Claims are the one category where doing nothing has an unbounded cost: a
response deadline that nobody reads is not a missed task, it is a default
judgment. So this is the one workflow that runs from the first message rather
than waiting for the learning ladder to promote it (see
``taxonomy.BOOTSTRAP_PATTERNS``).

The full path, mirroring PRD §9:

1. **Intake** — a claim notice lands on any channel and the classifier tags it
   ``category=claims``.
2. **Continuity first** — before anything is created, ``claim_thread_service``
   is asked whether this message belongs to a claim we already have, matched by
   the conversation it arrived on or by the claim number it quotes. Getting this
   wrong in the "create" direction is the expensive mistake: two claims for one
   matter means two deadlines, two owners, and a timeline split in half. So the
   check runs first and a match short-circuits creation entirely.
3. **Materialize** — for a genuinely new matter: find or open an ``Incident``,
   open an ``IncidentClaim`` under it with the matter type's workflow seeded,
   log the opening ``ClaimEvent``, bind the thread, pull the source attachments
   onto the incident, and tell the carrier's claims people it exists. The claim
   is real, not a draft: opening one is reversible (see ``undo``) and a file
   somebody has to dismiss beats a deadline nobody was told about.
4. **Continue** — for a match: append a ``ClaimEvent`` to the existing timeline
   and backfill anything the new message knows that the claim did not (a claim
   number that was missing, an earlier deadline than the one on file).
5. **Task + deadline** — one response task per claim, due a configurable number
   of business days *before* the external deadline, refreshed rather than
   duplicated when the deadline moves.
6. **Escalate** — a deadline inside the carrier's escalation window does not
   wait in a queue; it pushes out-of-band through the notification fan-out.
7. **Resolution** — resolution language in a reply is *detected*, never acted
   on. Closing a claim is Tier B: Molly logs the evidence and prepares the
   confirmation task, and a human clicks.

Everything here takes an ``AsyncSession`` and flushes; the caller (the triage
service, running inside a Celery task) owns the commit.
"""

from __future__ import annotations

from dataclasses import dataclass, field
from datetime import UTC, date, datetime, timedelta
from decimal import Decimal, InvalidOperation

import structlog
from fleetmule_core.models.autopilot import (
    AutopilotActionStatus,
    AutopilotActionType,
    AutopilotActor,
    MessageCategory,
    MessageClassification,
)
from fleetmule_core.models.driver import Driver, Vehicle
from fleetmule_core.models.incident import (
    ClaimEvent,
    ClaimEventType,
    ClaimStage,
    Incident,
    IncidentAdjuster,
    IncidentClaim,
    IncidentSeverity,
    IncidentStatus,
    IncidentVehicle,
    IncidentVehicleRole,
    MatterType,
)
from fleetmule_core.models.task import Task, TaskCreatedSource, TaskPriority, TaskStatus
from fleetmule_core.models.uc_conversation import UcConversation
from fleetmule_core.models.uc_message import UcMessage
from fleetmule_core.services import claim_matter_service, incident_service
from fleetmule_core.services.autopilot import claim_thread_service, pattern_service
from fleetmule_core.services.autopilot.config_service import AutopilotPolicy
from fleetmule_core.services.autopilot.taxonomy import normalize_claim_number
from sqlmodel import col, desc, select
from sqlmodel.ext.asyncio.session import AsyncSession

from src.services.autopilot.attachments import attach_message_files_to_incident
from src.services.autopilot.escalation import (
    escalate_claim_deadline,
    notify_claim_created,
)

logger = structlog.get_logger(__name__)

__all__ = ["ClaimAutopilotResult", "process_claim_message"]

#: Display name stamped on records Molly creates, matching the convention the
#: conversation-analysis pipeline already uses for AI-created tasks.
AI_ACTOR_NAME = "Molly (AI Assistant)"

#: Stable dedup key prefix for the response task, so a claim never accumulates
#: three "respond to this claim" tasks as follow-ups arrive.
_RESPONSE_TASK_KEY_PREFIX = "claim-response"
_RESOLUTION_TASK_KEY_PREFIX = "claim-resolution-confirm"

#: When a claim notice states no deadline at all, assume this many days. A claim
#: with no tracked deadline is the exact failure the module exists to prevent,
#: so an assumed date that a human can correct beats no date. Deliberately short
#: — most claim notices allow 10-30 days, and being early is recoverable.
DEFAULT_ASSUMED_DEADLINE_DAYS = 14

#: How far apart an incident date and an existing incident's date may be while
#: still being considered the same event.
_INCIDENT_MATCH_WINDOW_DAYS = 1

#: Channel → the claim-timeline event kind that channel produces.
_CHANNEL_EVENT_TYPES: dict[str, ClaimEventType] = {
    "email": ClaimEventType.email_received,
    "phone_call": ClaimEventType.call_logged,
    "sms": ClaimEventType.internal_note,
    "telegram": ClaimEventType.internal_note,
}

_OPEN_TASK_STATUSES = (TaskStatus.todo, TaskStatus.in_progress)


@dataclass
class ClaimAutopilotResult:
    """What the run did, for the action log and the caller's event payload."""

    claim_id: int | None = None
    incident_id: int | None = None
    created_incident: bool = False
    created_claim: bool = False
    matched_by: str = "none"
    event_ids: list[int] = field(default_factory=list)
    task_id: int | None = None
    task_created: bool = False
    escalated: bool = False
    #: Recipients told the claim was opened. 0 when nothing was created, or when
    #: the fan-out found nobody holding a claims role.
    notified: int = 0
    resolution_detected: bool = False
    response_deadline: datetime | None = None
    notes: list[str] = field(default_factory=list)

    @property
    def acted(self) -> bool:
        return bool(self.event_ids or self.task_created or self.created_claim)


# ──────────────────────────────────────────────
# Entry point
# ──────────────────────────────────────────────


async def process_claim_message(
    db: AsyncSession,
    *,
    carrier_id: int,
    message: UcMessage,
    conversation: UcConversation,
    classification: MessageClassification,
    policy: AutopilotPolicy,
) -> ClaimAutopilotResult:
    """Run the claim workflow for one classified claims-category message.

    Returns a ``ClaimAutopilotResult`` describing every record touched. Records
    an ``AutopilotActionEvent`` per distinct action so the activity log shows
    what happened and the ladder counts it — even though claim actions run as
    bootstrap patterns rather than learned ones, they still accumulate history,
    which is what makes them auditable and revertible.
    """
    result = ClaimAutopilotResult()
    fields = classification.extracted_fields or {}
    claim_number = normalize_claim_number(fields.get("claim_number"))

    claim, matched_by = await claim_thread_service.resolve_claim(
        db,
        carrier_id=carrier_id,
        conversation_id=conversation.id,
        claim_number=claim_number,
    )
    result.matched_by = matched_by

    if claim is None:
        claim = await _materialize_claim(
            db,
            carrier_id=carrier_id,
            message=message,
            conversation=conversation,
            classification=classification,
            claim_number=claim_number,
            policy=policy,
            result=result,
        )
        if claim is None:
            # A claims-category message that opens nothing and matches nothing
            # (e.g. a general insurance question tagged 'claims'). Leave it in
            # the queue rather than inventing a matter for it.
            logger.info(
                "claim_autopilot_no_matter_opened",
                carrier_id=carrier_id,
                message_id=message.id,
                subtype=classification.subtype,
            )
            return result
    else:
        await _continue_claim(
            db,
            carrier_id=carrier_id,
            claim=claim,
            message=message,
            conversation=conversation,
            classification=classification,
            claim_number=claim_number,
            policy=policy,
            result=result,
        )

    result.claim_id = claim.id
    result.incident_id = claim.incident_id

    # Every path binds the thread, including a claim matched by number on a
    # conversation we had not seen before — that is what makes the *next*
    # message on this thread resolve without touching the claim number at all.
    await claim_thread_service.bind_thread(
        db,
        carrier_id=carrier_id,
        claim_id=claim.id,
        conversation_id=conversation.id,
        claim_number=claim_number or claim.claim_number,
    )

    # Deadline, task, escalation — driven by the claim's current deadline, which
    # the steps above may have just set or moved.
    deadline = _aware(claim.response_deadline)
    result.response_deadline = deadline
    if deadline is not None:
        await _ensure_response_task(
            db,
            carrier_id=carrier_id,
            claim=claim,
            conversation=conversation,
            message=message,
            classification=classification,
            deadline=deadline,
            policy=policy,
            result=result,
        )
        await _maybe_escalate(
            db,
            carrier_id=carrier_id,
            claim=claim,
            conversation=conversation,
            message=message,
            classification=classification,
            deadline=deadline,
            policy=policy,
            result=result,
        )

    logger.info(
        "claim_autopilot_processed",
        carrier_id=carrier_id,
        message_id=message.id,
        claim_id=result.claim_id,
        incident_id=result.incident_id,
        matched_by=result.matched_by,
        created_claim=result.created_claim,
        created_incident=result.created_incident,
        task_created=result.task_created,
        escalated=result.escalated,
        notified=result.notified,
        resolution_detected=result.resolution_detected,
    )
    return result


# ──────────────────────────────────────────────
# Materialize a new matter
# ──────────────────────────────────────────────


async def _materialize_claim(
    db: AsyncSession,
    *,
    carrier_id: int,
    message: UcMessage,
    conversation: UcConversation,
    classification: MessageClassification,
    claim_number: str | None,
    policy: AutopilotPolicy,
    result: ClaimAutopilotResult,
) -> IncidentClaim | None:
    """Open a real incident + claim for a notice we have not seen before.

    Returns None when the message does not warrant opening a matter — a claims
    message with no claim number, no deadline, and no amount is more likely a
    general enquiry than a notice, and opening a claim for it would leave the
    carrier with a file nobody asked for.
    """
    fields = classification.extracted_fields or {}
    if not _warrants_new_matter(classification, fields, claim_number):
        return None

    driver = await _resolve_driver(db, carrier_id, fields.get("driver_name"))
    vehicle = await _resolve_vehicle(db, carrier_id, fields.get("unit_number"))
    incident_date = _parse_date(fields.get("incident_date"))

    incident = await _find_matching_incident(
        db,
        carrier_id=carrier_id,
        incident_date=incident_date,
        driver_id=driver.id if driver else None,
        vehicle_id=vehicle.id if vehicle else None,
    )
    if incident is None:
        incident = await _create_incident(
            db,
            carrier_id=carrier_id,
            classification=classification,
            fields=fields,
            incident_date=incident_date,
            driver=driver,
            message=message,
        )
        result.created_incident = True
        if vehicle is not None:
            await _attach_vehicle(db, incident_id=incident.id, vehicle=vehicle)
    result.incident_id = incident.id

    claim = IncidentClaim(
        incident_id=incident.id,
        claim_type=_claim_type_label(classification.subtype),
        # Stored exactly as the sender wrote it, because this is what a claims
        # manager reads and quotes back. Matching never reads this column — the
        # normalized token on the thread link is the key (see
        # ``claim_thread_service``), so display and matching cannot conflict.
        claim_number=_raw_claim_number(fields),
        matter_type=_parse_matter_type(fields.get("matter_type")),
        response_deadline=_deadline_from(fields, message),
        stage=ClaimStage.intake,
        stage_changed_at=datetime.now(UTC),
    )
    _apply_amount(claim, fields.get("amount"))
    claim_matter_service.seed_workflow(claim)
    db.add(claim)
    await db.flush()
    await db.refresh(claim)

    result.created_claim = True
    result.matched_by = "created"

    await _record_adjuster(
        db, incident_id=incident.id, fields=fields, claim_number=claim_number
    )

    event = await _log_event(
        db,
        claim_id=claim.id,
        message=message,
        classification=classification,
        body=_intake_event_body(classification, fields, claim_number),
        payload={
            "source": "molly_autopilot",
            "conversation_id": conversation.id,
            "message_id": message.id,
            "channel": message.channel_type,
            "claim_number": claim_number,
            "confidence": classification.confidence,
        },
    )
    result.event_ids.append(event.id)

    attached = await attach_message_files_to_incident(
        db, incident_id=incident.id, carrier_id=carrier_id, message=message
    )
    if attached:
        result.notes.append(f"attached {attached} source file(s)")

    await _record(
        db,
        carrier_id=carrier_id,
        classification=classification,
        action_type=AutopilotActionType.create_claim,
        message=message,
        conversation=conversation,
        policy=policy,
        summary=f"Opened claim {claim_number or claim.id} from a new notice",
        payload={
            "claim_id": claim.id,
            "incident_id": incident.id,
            "created_incident": result.created_incident,
            "claim_event_ids": result.event_ids,
        },
    )

    # Announce it. Intake only — a follow-up lands on a timeline somebody is
    # already watching, and the deadline has its own, louder escalation.
    notified = await notify_claim_created(
        db,
        carrier_id=carrier_id,
        claim=claim,
        deadline=_aware(claim.response_deadline),
        deadline_assumed=_parse_deadline(fields.get("response_deadline")) is None,
        claimant=fields.get("claimant"),
        summary=_summary_of(classification),
    )
    result.notified = notified
    return claim


def _warrants_new_matter(
    classification: MessageClassification, fields: dict, claim_number: str | None
) -> bool:
    """Is this really a notice that opens a matter, or just claims chatter?

    Opening a claim is cheap to undo but not free — it puts a file on the
    Claims Manager's desk. Require either an intake-shaped subtype or one of the
    hard signals a real notice carries (a claim number, a stated deadline, or a
    demanded amount).
    """
    from fleetmule_core.services.autopilot.taxonomy import CLAIM_INTAKE_SUBTYPES

    if classification.subtype in CLAIM_INTAKE_SUBTYPES:
        return True
    return bool(claim_number or fields.get("response_deadline") or fields.get("amount"))


async def _create_incident(
    db: AsyncSession,
    *,
    carrier_id: int,
    classification: MessageClassification,
    fields: dict,
    incident_date: date | None,
    driver: Driver | None,
    message: UcMessage,
) -> Incident:
    """Open the parent incident for a claim we have no existing incident for."""
    when = (
        datetime.combine(incident_date, datetime.min.time(), tzinfo=UTC)
        if incident_date
        else _aware(message.created_at) or datetime.now(UTC)
    )
    incident = Incident(
        client_id=carrier_id,
        incident_number=await incident_service.generate_incident_number(db, carrier_id),
        incident_datetime=when,
        description=_incident_description(classification, fields),
        status=IncidentStatus.open,
        severity=_severity_from(fields),
        driver_id=driver.id if driver else None,
        created_by_id=None,  # AI-created
    )
    await incident.save(db)
    await db.flush()
    await db.refresh(incident)
    return incident


async def _find_matching_incident(
    db: AsyncSession,
    *,
    carrier_id: int,
    incident_date: date | None,
    driver_id: int | None,
    vehicle_id: int | None,
) -> Incident | None:
    """Find an open incident this claim plausibly belongs to.

    Requires a date *and* a party (driver or vehicle) to match — date alone
    would happily merge two unrelated same-day incidents, and a party alone
    would merge every claim a driver has ever had. Returns None when either
    signal is missing, which means a new incident is opened; an operator merging
    two incidents afterwards is a far smaller problem than two claims silently
    sharing one.
    """
    if incident_date is None or (driver_id is None and vehicle_id is None):
        return None

    window_start = datetime.combine(
        incident_date - timedelta(days=_INCIDENT_MATCH_WINDOW_DAYS),
        datetime.min.time(),
        tzinfo=UTC,
    )
    window_end = datetime.combine(
        incident_date + timedelta(days=_INCIDENT_MATCH_WINDOW_DAYS),
        datetime.max.time(),
        tzinfo=UTC,
    )

    stmt = (
        select(Incident)
        .where(
            Incident.client_id == carrier_id,
            Incident.status == IncidentStatus.open,
            Incident.incident_datetime >= window_start,
            Incident.incident_datetime <= window_end,
        )
        .order_by(desc(Incident.incident_datetime))
    )
    if driver_id is not None:
        stmt = stmt.where(Incident.driver_id == driver_id)
    result = await db.exec(stmt)
    candidates = list(result.all())

    if driver_id is not None and candidates:
        return candidates[0]

    if vehicle_id is not None:
        for incident in candidates:
            linked = await db.exec(
                select(IncidentVehicle).where(
                    IncidentVehicle.incident_id == incident.id,
                    IncidentVehicle.vehicle_id == vehicle_id,
                )
            )
            if linked.first() is not None:
                return incident
    return None


async def _attach_vehicle(
    db: AsyncSession, *, incident_id: int, vehicle: Vehicle
) -> None:
    """Link the unit named in the notice to the incident, as a tractor."""
    link = IncidentVehicle(
        incident_id=incident_id,
        vehicle_id=vehicle.id,
        role=IncidentVehicleRole.tractor,
    )
    db.add(link)
    await db.flush()


async def _record_adjuster(
    db: AsyncSession, *, incident_id: int, fields: dict, claim_number: str | None
) -> None:
    """Capture the adjuster the notice names, when it names one.

    Skipped silently when there is no name — an email address on its own is not
    enough to create a contact record worth showing to a claims manager.
    """
    name = (fields.get("adjuster_name") or "").strip()
    if not name:
        return
    adjuster = IncidentAdjuster(
        incident_id=incident_id,
        name=name[:200],
        company=(fields.get("insurer") or None),
        email=(fields.get("adjuster_email") or None),
        phone=(fields.get("adjuster_phone") or None),
        claim_number=claim_number,
        notes="Captured automatically from the claim notice.",
        created_by_id=None,
    )
    db.add(adjuster)
    await db.flush()


# ──────────────────────────────────────────────
# Continue an existing matter
# ──────────────────────────────────────────────


async def _continue_claim(
    db: AsyncSession,
    *,
    carrier_id: int,
    claim: IncidentClaim,
    message: UcMessage,
    conversation: UcConversation,
    classification: MessageClassification,
    claim_number: str | None,
    policy: AutopilotPolicy,
    result: ClaimAutopilotResult,
) -> None:
    """Append a follow-up to a claim we already have, and backfill what it knows."""
    fields = classification.extracted_fields or {}
    changes = _backfill_claim(claim, fields, claim_number)
    if changes:
        db.add(claim)
        await db.flush()

    event = await _log_event(
        db,
        claim_id=claim.id,
        message=message,
        classification=classification,
        body=_summary_of(classification),
        payload={
            "source": "molly_autopilot",
            "conversation_id": conversation.id,
            "message_id": message.id,
            "channel": message.channel_type,
            "matched_by": result.matched_by,
            "updated_fields": changes,
            "confidence": classification.confidence,
        },
    )
    result.event_ids.append(event.id)

    await _record(
        db,
        carrier_id=carrier_id,
        classification=classification,
        action_type=AutopilotActionType.append_claim_event,
        message=message,
        conversation=conversation,
        policy=policy,
        summary=f"Logged a follow-up on claim {claim.claim_number or claim.id}",
        payload={
            "claim_id": claim.id,
            "claim_event_ids": [event.id],
            "updated_fields": changes,
            "matched_by": result.matched_by,
        },
    )

    if fields.get("is_resolution"):
        await _prepare_resolution(
            db,
            carrier_id=carrier_id,
            claim=claim,
            conversation=conversation,
            message=message,
            classification=classification,
            fields=fields,
            policy=policy,
            result=result,
        )


def _backfill_claim(
    claim: IncidentClaim, fields: dict, claim_number: str | None
) -> list[str]:
    """Fill in what the follow-up knows and the claim does not.

    Deliberately one-directional for most fields — a later message *adds* a
    missing claim number or matter type but never overwrites one already on
    file, because the operator may have corrected it by hand. The deadline is
    the exception: an *earlier* deadline always wins, since acting on the later
    of two stated dates is how a deadline gets missed.
    """
    changed: list[str] = []

    if claim_number and not claim.claim_number:
        # Display form, matching the intake path.
        claim.claim_number = _raw_claim_number(fields) or claim_number
        changed.append("claim_number")

    if claim.matter_type is None:
        matter = _parse_matter_type(fields.get("matter_type"))
        if matter is not None:
            claim.matter_type = matter
            changed.append("matter_type")

    new_deadline = _parse_deadline(fields.get("response_deadline"))
    if new_deadline is not None:
        current = _aware(claim.response_deadline)
        if current is None or new_deadline < current:
            claim.response_deadline = new_deadline
            # A newly-tightened deadline deserves a fresh escalation decision.
            claim.sla_last_escalated_at = None
            changed.append("response_deadline")

    if claim.settlement_amount is None:
        amount = _to_decimal(fields.get("amount"))
        if amount is not None and fields.get("is_resolution"):
            claim.settlement_amount = amount
            changed.append("settlement_amount")

    return changed


async def _prepare_resolution(
    db: AsyncSession,
    *,
    carrier_id: int,
    claim: IncidentClaim,
    conversation: UcConversation,
    message: UcMessage,
    classification: MessageClassification,
    fields: dict,
    policy: AutopilotPolicy,
    result: ClaimAutopilotResult,
) -> None:
    """Detected resolution language — prepare the close, never perform it.

    Closing a claim is Tier B: it is not reversible in any meaningful sense
    (the file stops being worked, the deadline stops being tracked), and a model
    misreading "we are closing our file pending your response" as a settlement
    would do real damage. So Molly does everything up to the click: it logs the
    evidence on the timeline and puts a confirmation task in front of a human
    with the claim's own stage plan untouched.
    """
    result.resolution_detected = True
    summary = (fields.get("resolution_summary") or "").strip() or _summary_of(
        classification
    )

    event = await _log_event(
        db,
        claim_id=claim.id,
        message=message,
        classification=classification,
        event_type=ClaimEventType.internal_note,
        body=(
            "Molly detected resolution language on this claim and has NOT "
            f"closed it — confirmation required.\n\n{summary}"
        ),
        payload={
            "source": "molly_autopilot",
            "resolution_detected": True,
            "requires_human_confirmation": True,
            "message_id": message.id,
        },
    )
    result.event_ids.append(event.id)

    task, _created = await _upsert_task(
        db,
        carrier_id=carrier_id,
        claim=claim,
        conversation=conversation,
        message=message,
        dedup_key=f"{_RESOLUTION_TASK_KEY_PREFIX}-{claim.id}",
        title=f"Confirm resolution of claim {claim.claim_number or claim.id}",
        description=(
            "A reply on this claim reads as a resolution. Molly did not close "
            f"the claim — review and confirm.\n\n{summary}"
        ),
        due_date=date.today() + timedelta(days=2),
        priority=TaskPriority.high,
    )

    await _record(
        db,
        carrier_id=carrier_id,
        classification=classification,
        action_type=AutopilotActionType.resolve_claim,
        message=message,
        conversation=conversation,
        # Tier B: prepared, not executed. The ladder counts it, the claim is
        # untouched, and the activity log shows a pending human step.
        policy=policy,
        status=AutopilotActionStatus.prepared,
        summary=f"Prepared resolution of claim {claim.claim_number or claim.id}",
        payload={
            "claim_id": claim.id,
            "task_id": task.id,
            "claim_event_ids": [event.id],
            "awaiting": "human_confirmation",
        },
    )


# ──────────────────────────────────────────────
# Response task & escalation
# ──────────────────────────────────────────────


async def _ensure_response_task(
    db: AsyncSession,
    *,
    carrier_id: int,
    claim: IncidentClaim,
    conversation: UcConversation,
    message: UcMessage,
    classification: MessageClassification,
    deadline: datetime,
    policy: AutopilotPolicy,
    result: ClaimAutopilotResult,
) -> None:
    """One response task per claim, due before the external deadline.

    Re-run safe: keyed on the claim, so a follow-up message updates the existing
    task's due date instead of stacking a second "respond to this claim" on the
    same desk.
    """
    due = _subtract_business_days(deadline.date(), policy.claim_deadline_buffer_days)
    # Never schedule the internal deadline in the past — a notice that arrives
    # with two days left should be due today, not last week.
    due = max(due, date.today())

    task, created = await _upsert_task(
        db,
        carrier_id=carrier_id,
        claim=claim,
        conversation=conversation,
        message=message,
        dedup_key=f"{_RESPONSE_TASK_KEY_PREFIX}-{claim.id}",
        title=(
            f"Respond to claim {claim.claim_number or f'#{claim.id}'} by "
            f"{deadline.date().isoformat()}"
        ),
        description=(
            f"{_summary_of(classification)}\n\n"
            f"External response deadline: {deadline.date().isoformat()}. "
            f"This task is due {policy.claim_deadline_buffer_days} business "
            f"day(s) earlier so there is room to prepare."
        ),
        due_date=due,
        priority=TaskPriority.urgent
        if _hours_until(deadline) <= policy.escalation_window_hours
        else TaskPriority.high,
    )
    result.task_id = task.id
    if created:
        result.task_created = True
        await _record(
            db,
            carrier_id=carrier_id,
            classification=classification,
            action_type=AutopilotActionType.create_task,
            message=message,
            conversation=conversation,
            policy=policy,
            summary=f"Created the response task for claim {claim.claim_number or claim.id}",
            payload={
                "claim_id": claim.id,
                "task_id": task.id,
                "due_date": due.isoformat(),
            },
        )


async def _maybe_escalate(
    db: AsyncSession,
    *,
    carrier_id: int,
    claim: IncidentClaim,
    conversation: UcConversation,
    message: UcMessage,
    classification: MessageClassification,
    deadline: datetime,
    policy: AutopilotPolicy,
    result: ClaimAutopilotResult,
) -> None:
    """Push an out-of-band alert when the deadline is close.

    A task in a list is not a safeguard for something that can end the company,
    so a claim whose deadline falls inside the escalation window leaves the
    queue entirely and goes to the responsible people through the notification
    fan-out (in-app + email + Telegram by default for this event).
    """
    hours_left = _hours_until(deadline)
    if hours_left > policy.escalation_window_hours:
        return

    last = _aware(claim.sla_last_escalated_at)
    if last is not None and (datetime.now(UTC) - last) < timedelta(
        hours=policy.sla_reminder_hours
    ):
        return

    sent = await escalate_claim_deadline(
        db,
        carrier_id=carrier_id,
        claim=claim,
        deadline=deadline,
        hours_left=hours_left,
        reason="claim_notice_deadline_near",
        policy=policy,
    )
    claim.sla_last_escalated_at = datetime.now(UTC)
    db.add(claim)
    await db.flush()
    result.escalated = True

    await _record(
        db,
        carrier_id=carrier_id,
        classification=classification,
        action_type=AutopilotActionType.escalate,
        message=message,
        conversation=conversation,
        policy=policy,
        summary=(
            f"Escalated claim {claim.claim_number or claim.id} — "
            f"{int(hours_left)}h to deadline"
        ),
        payload={
            "claim_id": claim.id,
            "hours_left": int(hours_left),
            "notified": sent,
        },
    )


async def _upsert_task(
    db: AsyncSession,
    *,
    carrier_id: int,
    claim: IncidentClaim,
    conversation: UcConversation,
    message: UcMessage,
    dedup_key: str,
    title: str,
    description: str,
    due_date: date,
    priority: TaskPriority,
) -> tuple[Task, bool]:
    """Create the claim's task, or move an existing open one's due date.

    Returns ``(task, created)``. ``ai_dedup_key`` is the claim-scoped key, so
    this is idempotent across Celery retries and across every follow-up message
    on the same claim — a moved deadline updates the one task rather than
    stacking a second "respond to this claim" on the same desk.
    """
    existing_result = await db.exec(
        select(Task).where(
            Task.client_id == carrier_id,
            Task.ai_dedup_key == dedup_key,
            col(Task.status).in_(_OPEN_TASK_STATUSES),
        )
    )
    existing = existing_result.first()
    if existing is not None:
        touched = False
        if existing.due_date != due_date:
            existing.due_date = due_date
            touched = True
        if existing.priority != priority:
            existing.priority = priority
            touched = True
        if existing.title != title:
            existing.title = title
            touched = True
        if touched:
            db.add(existing)
            await db.flush()
        return existing, False

    task = Task(
        client_id=carrier_id,
        title=title[:500],
        description=description,
        priority=priority,
        status=TaskStatus.todo,
        due_date=due_date,
        module="claims",
        linked_entity_type="incident",
        linked_entity_id=claim.incident_id,
        assignee_ids=[],
        created_by=None,
        created_source=TaskCreatedSource.ai_agent,
        source_conversation_id=conversation.id,
        source_message_id=message.id,
        ai_dedup_key=dedup_key,
    )
    await task.save(db)
    await db.flush()
    await db.refresh(task)
    return task, True


# ──────────────────────────────────────────────
# Timeline & action logging
# ──────────────────────────────────────────────


async def _log_event(
    db: AsyncSession,
    *,
    claim_id: int,
    message: UcMessage,
    classification: MessageClassification,
    body: str,
    payload: dict,
    event_type: ClaimEventType | None = None,
) -> ClaimEvent:
    """Append one entry to the claim's activity timeline."""
    resolved_type = event_type or _CHANNEL_EVENT_TYPES.get(
        (message.channel_type or "").lower(), ClaimEventType.internal_note
    )
    event = ClaimEvent(
        claim_id=claim_id,
        event_type=resolved_type,
        occurred_at=_aware(message.created_at) or datetime.now(UTC),
        actor_id=None,
        actor_name=AI_ACTOR_NAME,
        body=body,
        payload=payload,
    )
    db.add(event)
    await db.flush()
    await db.refresh(event)
    return event


async def _record(
    db: AsyncSession,
    *,
    carrier_id: int,
    classification: MessageClassification,
    action_type: AutopilotActionType,
    message: UcMessage,
    conversation: UcConversation,
    summary: str,
    payload: dict,
    policy: AutopilotPolicy,
    status: AutopilotActionStatus = AutopilotActionStatus.executed,
) -> None:
    """Write the autopilot action event for one step of the claim workflow.

    Claim actions run as bootstrap patterns rather than promoted rules, so
    ``ran_from_rule`` is False — but they still feed the ladder, which is what
    makes them show up in the Rule Manager with a real occurrence count and what
    lets a repeatedly-overridden claim behaviour be paused like any other.
    """
    await pattern_service.record_action(
        db,
        carrier_id=carrier_id,
        category=MessageCategory.claims,
        subtype=classification.subtype,
        action_type=action_type,
        destination="none",
        performed_by=AutopilotActor.molly,
        policy=policy,
        status=status,
        message_id=message.id,
        conversation_id=conversation.id,
        classification_id=classification.id,
        result=payload,
        summary=summary[:500],
    )


# ──────────────────────────────────────────────
# Parsing & resolution helpers
# ──────────────────────────────────────────────


def _aware(value: datetime | None) -> datetime | None:
    """Attach UTC to a naive datetime; SQLite round-trips drop the tzinfo."""
    if value is None:
        return None
    return value if value.tzinfo is not None else value.replace(tzinfo=UTC)


def _hours_until(moment: datetime) -> float:
    return (moment - datetime.now(UTC)).total_seconds() / 3600


def _parse_date(value) -> date | None:
    """Coerce an extracted value into a date. Never raises."""
    if isinstance(value, date) and not isinstance(value, datetime):
        return value
    if isinstance(value, datetime):
        return value.date()
    if not value:
        return None
    try:
        return date.fromisoformat(str(value)[:10])
    except ValueError:
        return None


def _parse_deadline(value) -> datetime | None:
    """An extracted deadline as an end-of-day UTC datetime.

    End of day, not midnight: a deadline stated as a date means the whole of
    that day is available, and treating it as 00:00 would make every deadline
    escalate a day early.
    """
    parsed = _parse_date(value)
    if parsed is None:
        return None
    return datetime.combine(parsed, datetime.max.time(), tzinfo=UTC)


def _deadline_from(fields: dict, message: UcMessage) -> datetime:
    """The claim's response deadline, assuming one when the notice states none.

    A tracked-but-assumed deadline that a human can correct is strictly better
    than an untracked one — the whole failure mode this module exists to
    prevent is a deadline that lives only in an inbox.
    """
    stated = _parse_deadline(fields.get("response_deadline"))
    if stated is not None:
        return stated
    base = (_aware(message.created_at) or datetime.now(UTC)).date()
    return datetime.combine(
        base + timedelta(days=DEFAULT_ASSUMED_DEADLINE_DAYS),
        datetime.max.time(),
        tzinfo=UTC,
    )


def _to_decimal(value) -> Decimal | None:
    if value in (None, ""):
        return None
    try:
        return Decimal(str(value))
    except (InvalidOperation, ValueError, TypeError):
        return None


def _apply_amount(claim: IncidentClaim, value) -> None:
    """Record a demanded amount as the claim's coverage-limit reference point."""
    amount = _to_decimal(value)
    if amount is not None:
        claim.coverage_limit = amount


def _parse_matter_type(value) -> MatterType | None:
    if not value:
        return None
    try:
        return MatterType(str(value).strip().lower())
    except ValueError:
        return None


def _severity_from(fields: dict) -> IncidentSeverity:
    """Seed the incident's severity from what the notice implies.

    Only the signals a claim notice actually carries: a large demand, or an
    injury-shaped matter type. Everything else opens at ``moderate`` — a claim
    exists, so ``minor`` would understate it, and a human sets the real value.
    """
    matter = _parse_matter_type(fields.get("matter_type"))
    if matter in (MatterType.driver_injury, MatterType.criminal_charges):
        return IncidentSeverity.major
    amount = _to_decimal(fields.get("amount"))
    if amount is not None and amount >= Decimal("100000"):
        return IncidentSeverity.major
    return IncidentSeverity.moderate


def _raw_claim_number(fields: dict) -> str | None:
    """The claim number as written, trimmed to the column width.

    The normalized form is what the thread link matches on; this is what the
    claims manager sees, so it keeps the insurer's own formatting.
    """
    raw = (fields.get("claim_number") or "").strip()
    return raw[:100] or None


def _claim_type_label(subtype: str) -> str:
    return (subtype or "claim").replace("-", " ").title()[:200]


def _summary_of(classification: MessageClassification) -> str:
    fields = classification.extracted_fields or {}
    return (fields.get("summary") or classification.reasoning or "").strip() or (
        "Claim correspondence received."
    )


def _incident_description(classification: MessageClassification, fields: dict) -> str:
    parts = [_summary_of(classification)]
    claimant = fields.get("claimant")
    if claimant:
        parts.append(f"Claimant: {claimant}.")
    parts.append("Opened automatically by Molly from an inbound claim notice.")
    return " ".join(parts)


def _intake_event_body(
    classification: MessageClassification, fields: dict, claim_number: str | None
) -> str:
    lines = ["Claim notice received.", _summary_of(classification)]
    if claim_number:
        lines.append(f"Claim number: {claim_number}")
    if fields.get("claimant"):
        lines.append(f"Claimant: {fields['claimant']}")
    if fields.get("response_deadline"):
        lines.append(f"Stated response deadline: {fields['response_deadline']}")
    else:
        lines.append(
            "No response deadline stated — a provisional one was applied and "
            "should be confirmed."
        )
    if fields.get("amount"):
        lines.append(f"Amount: {fields['amount']}")
    return "\n".join(lines)


def _subtract_business_days(start: date, days: int) -> date:
    """Move *days* business days earlier from *start*, skipping weekends.

    Business days rather than calendar days because a three-day buffer that
    lands on a Sunday buys nobody anything. Holidays are not modelled — the
    buffer is a cushion, not a legal calculation.
    """
    if days <= 0:
        return start
    current = start
    remaining = days
    while remaining > 0:
        current -= timedelta(days=1)
        if current.weekday() < 5:
            remaining -= 1
    return current


async def _resolve_driver(
    db: AsyncSession, carrier_id: int, name: str | None
) -> Driver | None:
    """Match an extracted driver name to a roster driver, or give up.

    Exact-ish first+last match only, and an ambiguous match resolves to None.
    Linking a claim to the wrong driver puts an incident on an innocent
    person's record, so "no link" is always the better failure.
    """
    cleaned = (name or "").strip()
    if not cleaned:
        return None
    parts = cleaned.split()
    if len(parts) < 2:
        return None
    first, last = parts[0], parts[-1]
    result = await db.exec(
        select(Driver)
        .where(Driver.client_id == carrier_id)
        .where(Driver.first_name.ilike(first))
        .where(Driver.last_name.ilike(last))
        .limit(2)
    )
    matches = list(result.all())
    if len(matches) == 1:
        return matches[0]
    if len(matches) > 1:
        logger.info(
            "claim_autopilot_driver_ambiguous",
            carrier_id=carrier_id,
            name=cleaned,
        )
    return None


async def _resolve_vehicle(
    db: AsyncSession, carrier_id: int, unit_number: str | None
) -> Vehicle | None:
    """Match an extracted unit number to a fleet vehicle (exact, unambiguous)."""
    cleaned = (unit_number or "").strip()
    if not cleaned:
        return None
    result = await db.exec(
        select(Vehicle)
        .where(Vehicle.client_id == carrier_id)
        .where(Vehicle.unit_number.ilike(cleaned))
        .limit(2)
    )
    matches = list(result.all())
    return matches[0] if len(matches) == 1 else None
