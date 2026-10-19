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
    MessageClassification,
)
from fleetmule_core.models.driver import Driver, Vehicle
from fleetmule_core.models.incident import (
    ClaimEvent,
    ClaimEventType,
    ClaimLiability,
    ClaimStage,
    Incident,
    IncidentAdjuster,
    IncidentClaim,
    IncidentSeverity,
    IncidentStatus,
    IncidentVehicle,
    IncidentVehicleRole,
    MatterType,
    VehicleCondition,
)
from fleetmule_core.models.task import Task, TaskPriority, TaskStatus
from fleetmule_core.models.uc_conversation import UcConversation
from fleetmule_core.models.uc_message import UcMessage
from fleetmule_core.services import (
    agent_task_service,
    claim_matter_service,
    incident_service,
)
from fleetmule_core.services.assignee_resolver import Capability, resolve_assignee
from fleetmule_core.services.autopilot import claim_thread_service, pattern_service
from fleetmule_core.services.autopilot.config_service import AutopilotPolicy
from fleetmule_core.services.autopilot.taxonomy import normalize_claim_number
from sqlalchemy import func
from sqlmodel import col, desc, select
from sqlmodel.ext.asyncio.session import AsyncSession

from src.services import incident_activity
from src.services.autopilot import incident_details
from src.services.autopilot.attachments import attach_message_files_to_incident
from src.services.autopilot.escalation import (
    escalate_claim_deadline,
    notify_claim_created,
)

logger = structlog.get_logger(__name__)

__all__ = ["ClaimAutopilotResult", "process_claim_message"]

#: Display name stamped on records Molly creates, matching the convention the
#: conversation-analysis pipeline already uses for AI-created tasks. Sourced
#: from ``incident_activity`` so the autopilot's ``claim_events`` and the
#: incident's attribution columns can never spell Molly's name two ways.
AI_ACTOR_NAME = incident_activity.AI_ACTOR_NAME

#: Stable dedup key prefix for the response task, so a claim never accumulates
#: three "respond to this claim" tasks as follow-ups arrive.
#: Prefix of the claim response task's ``ai_dedup_key``; see ``response_task_key``.
RESPONSE_TASK_KEY_PREFIX = "claim-response"
_RESOLUTION_TASK_KEY_PREFIX = "claim-resolution-confirm"

#: When a claim notice states no deadline at all, assume this many days. A claim
#: with no tracked deadline is the exact failure the module exists to prevent,
#: so an assumed date that a human can correct beats no date. Deliberately short
#: — most claim notices allow 10-30 days, and being early is recoverable.
DEFAULT_ASSUMED_DEADLINE_DAYS = 14

#: How far apart an incident date and an existing incident's date may be while
#: still being considered the same event.
_INCIDENT_MATCH_WINDOW_DAYS = 1

#: Channel → the claim-timeline event kind that channel produces. ``sms`` and
#: ``telegram`` land on ``internal_note`` because ``ClaimEventType`` has no
#: member for a chat message; what tells the reader where it came from is the
#: body, which names the channel (see ``_channel_label``), and the ``channel``
#: key on the event payload.
_CHANNEL_EVENT_TYPES: dict[str, ClaimEventType] = {
    "email": ClaimEventType.email_received,
    "phone_call": ClaimEventType.call_logged,
    "sms": ClaimEventType.internal_note,
    "telegram": ClaimEventType.internal_note,
}

#: How each channel is named in a timeline entry a human reads.
_CHANNEL_LABELS: dict[str, str] = {
    "email": "email",
    "phone_call": "phone call",
    "sms": "text message",
    "telegram": "Telegram message",
}

#: How far back to look for a timeline entry this message already produced. A
#: claim with more than this many events has been worked for months; a repeat
#: delivery of a message from that far back is not a case worth paying for on
#: every intake.
_EVENT_DEDUP_SCAN = 100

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
    #: Incident columns a follow-up filled in that were blank before — the
    #: location of a crash we only had a date for, the cargo nobody had named.
    incident_fields_updated: list[str] = field(default_factory=list)
    #: Source files pulled onto the incident by this run.
    attachments_added: int = 0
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

    # Who and what the message says the loss involved. Resolved once here, then
    # used for both halves of the decision below — matching an existing matter
    # and, failing that, opening one.
    subject = await _resolve_subject(db, carrier_id, fields)
    incident: Incident | None = None

    if claim is None:
        # Nothing quoted a claim number and this conversation is bound to
        # nothing, but the same event may already be on file from another
        # channel — the driver's accident report yesterday, the adjuster's
        # email today. Match on the incident's own identity before creating.
        claim, incident = await _match_by_identity(
            db,
            carrier_id=carrier_id,
            subject=subject,
            claim_number=claim_number,
            matter_type=_parse_matter_type(fields.get("matter_type")),
        )
        if claim is not None:
            result.matched_by = "incident_identity"
            logger.info(
                "claim_autopilot_matched_by_identity",
                carrier_id=carrier_id,
                message_id=message.id,
                claim_id=claim.id,
                driver_id=subject.driver.id if subject.driver else None,
                vehicle_id=subject.vehicle.id if subject.vehicle else None,
                incident_date=(
                    subject.incident_date.isoformat() if subject.incident_date else None
                ),
            )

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
            subject=subject,
            incident=incident,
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
# Who and what the loss involved
# ──────────────────────────────────────────────


@dataclass
class _MatterSubject:
    """The parties and date a message says the loss involved.

    Two kinds of identity, and the difference matters. ``driver``/``vehicle``
    are *resolved* — they point at real rows, so they can be matched against
    existing incidents. ``driver_name``/``unit_number``/``claimant`` are only
    *stated* — the message names someone the roster does not have (a former
    driver, an owner-operator, the other party's insured). Stated identity is
    enough to open a matter; only resolved identity is trusted to merge into
    one.
    """

    driver: Driver | None
    vehicle: Vehicle | None
    incident_date: date | None
    driver_name: str | None
    unit_number: str | None
    claimant: str | None
    co_driver: Driver | None = None
    trailer: Vehicle | None = None

    @property
    def has_resolved_party(self) -> bool:
        return self.driver is not None or self.vehicle is not None

    @property
    def names_a_subject(self) -> bool:
        return bool(self.driver_name or self.unit_number or self.claimant)


async def _resolve_subject(
    db: AsyncSession, carrier_id: int, fields: dict
) -> _MatterSubject:
    """Read the loss's parties and date out of the extracted fields."""
    driver_name = (fields.get("driver_name") or "").strip() or None
    unit_number = (fields.get("unit_number") or "").strip() or None
    return _MatterSubject(
        driver=await _resolve_driver(db, carrier_id, driver_name),
        vehicle=await _resolve_vehicle(db, carrier_id, unit_number),
        incident_date=_incident_date_from(fields),
        driver_name=driver_name,
        unit_number=unit_number,
        claimant=(fields.get("claimant") or "").strip() or None,
        co_driver=await _resolve_driver(db, carrier_id, fields.get("co_driver_name")),
        trailer=await _resolve_vehicle(db, carrier_id, fields.get("trailer_number")),
    )


def _incident_date_from(fields: dict) -> date | None:
    """The date of the loss, under whichever key the category uses for it.

    The claims schema calls it ``incident_date``; the safety schema, which is
    what an accident report is extracted against, has no such key and carries
    the date of loss in ``inspection_date``. Reading only the first would leave
    every accident report dateless — and a matter with no date can never be
    matched to the insurer's email about the same crash.
    """
    for key in ("incident_date", "inspection_date", "date_of_loss"):
        parsed = _parse_date(fields.get(key))
        if parsed is not None:
            return parsed
    return None


async def _match_by_identity(
    db: AsyncSession,
    *,
    carrier_id: int,
    subject: _MatterSubject,
    claim_number: str | None,
    matter_type: MatterType | None,
) -> tuple[IncidentClaim | None, Incident | None]:
    """Find the open matter this message belongs to, by who and when.

    The fallback for everything ``claim_thread_service`` cannot see: a message
    that quotes no claim number, on a conversation bound to nothing. One crash
    generates a driver's report, an insurer's acknowledgement and an attorney's
    letter, often on three different threads, and without this each opens its
    own claim.

    Two things stop it merging matters that only *look* alike:

    - A message that quotes a claim number we could not find is a claim we do
      not have. One collision legitimately carries an auto-liability claim and
      a cargo claim, each with its own number, and folding the second into the
      first would lose a deadline.
    - A stated matter type that disagrees with the candidate's does the same
      job when neither side has a number yet.

    Both fall through to creation *on the matched incident*, so a second matter
    still shares one event rather than opening a duplicate.

    The incident bar itself is ``_find_matching_incident``'s — a date *and* a
    party must both line up. The incident is returned alongside the claim
    because an incident that matched but carries no open claim is exactly where
    a new claim should hang.
    """
    incident = await _find_matching_incident(
        db,
        carrier_id=carrier_id,
        incident_date=subject.incident_date,
        driver_id=subject.driver.id if subject.driver else None,
        vehicle_id=subject.vehicle.id if subject.vehicle else None,
    )
    if incident is None:
        return None, None
    if claim_number:
        return None, incident

    candidate = await _open_claim_on(db, incident.id)
    if candidate is None:
        return None, incident
    if (
        matter_type is not None
        and candidate.matter_type is not None
        and candidate.matter_type != matter_type
    ):
        return None, incident
    return candidate, incident


async def _open_claim_on(db: AsyncSession, incident_id: int) -> IncidentClaim | None:
    """The newest still-open claim on an incident, if it has one."""
    result = await db.exec(
        select(IncidentClaim)
        .where(
            IncidentClaim.incident_id == incident_id,
            col(IncidentClaim.stage) != ClaimStage.closed,
        )
        .order_by(desc(IncidentClaim.created_at), desc(IncidentClaim.id))
        .limit(1)
    )
    return result.first()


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
    subject: _MatterSubject,
    incident: Incident | None = None,
) -> IncidentClaim | None:
    """Open a real incident + claim for a notice we have not seen before.

    Returns None when the message does not warrant opening a matter — claims
    chatter that names nobody, no date, no number and no amount is a general
    enquiry, and opening a claim for it would leave the carrier with a file
    nobody asked for.

    ``incident`` is passed in when identity matching already found the event but
    it carried no open claim — the new claim is hung on that incident instead of
    a second one being opened for the same crash.
    """
    fields = classification.extracted_fields or {}
    if not _warrants_new_matter(classification, fields, claim_number, subject):
        return None

    driver = subject.driver
    vehicle = subject.vehicle
    incident_date = subject.incident_date

    if incident is None:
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
            subject=subject,
            message=message,
        )
        result.created_incident = True
        await _attach_assets(
            db, incident_id=incident.id, subject=subject, fields=fields
        )
        await _record_other_participant(db, incident_id=incident.id, fields=fields)
    else:
        # The event is already on file from another channel, but this message
        # may be the one that describes the scene — the driver's own report
        # arriving after the insurer's acknowledgement is the usual shape.
        await _absorb_details(db, incident=incident, fields=fields, result=result)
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
        liability=_parse_liability(fields.get("liability")) or ClaimLiability.unknown,
    )
    _apply_amount(claim, fields.get("amount"))
    claim_matter_service.seed_workflow(claim)
    db.add(claim)
    await db.flush()
    await db.refresh(claim)

    result.created_claim = True
    result.matched_by = "created"

    # Also stamps ``updated_by_*`` → Molly, so a matter hung on an incident a
    # human opened still shows Molly as the last actor on the list page.
    await incident_activity.touch(
        db,
        incident=incident,
        actor=None,
        action="incident.claim_added",
        claim_id=claim.id,
        label=claim.claim_number or claim.claim_type,
        metadata={"message_id": message.id, "matched_by": result.matched_by},
        commit=False,
    )

    await _record_adjuster(
        db, incident_id=incident.id, fields=fields, claim_number=claim_number
    )

    event = await _log_event(
        db,
        claim_id=claim.id,
        message=message,
        classification=classification,
        body=_intake_event_body(classification, fields, claim_number, message),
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

    await _attach_source_files(
        db,
        carrier_id=carrier_id,
        incident_id=incident.id,
        message=message,
        result=result,
    )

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
    classification: MessageClassification,
    fields: dict,
    claim_number: str | None,
    subject: _MatterSubject,
) -> bool:
    """Is this really a notice that opens a matter, or just claims chatter?

    Opening a claim is cheap to undo but not free — it puts a file on the
    Claims Manager's desk. Three ways to clear the bar:

    1. An intake-shaped subtype (``new-claim-notice``, ``accident-report``, …).
    2. A hard signal a real notice carries — a claim number, a stated deadline,
       a demanded amount.
    3. A named subject and a date. This is the one that catches the message an
       attorney or adjuster actually sends about a matter we have never seen:
       "the Valenti claim is in discovery" quotes no number and states no
       deadline, but it names a claimant, a driver and a date of loss. Left
       out, that message produced nothing at all — no claim, no incident, no
       task — and the matter stayed invisible until someone happened to read
       the inbox.

    Note this reads *stated* identity, not resolved: a claim about a driver who
    left last year, or the other party's insured, is still a real claim. Merging
    into an existing matter is the decision that demands resolved identity (see
    ``_match_by_identity``), because that one can corrupt a file rather than
    just add one.
    """
    from fleetmule_core.services.autopilot.taxonomy import CLAIM_INTAKE_SUBTYPES

    if classification.subtype in CLAIM_INTAKE_SUBTYPES:
        return True
    if claim_number or fields.get("response_deadline") or fields.get("amount"):
        return True
    return subject.names_a_subject and subject.incident_date is not None


async def _create_incident(
    db: AsyncSession,
    *,
    carrier_id: int,
    classification: MessageClassification,
    fields: dict,
    subject: _MatterSubject,
    message: UcMessage,
) -> Incident:
    """Open the parent incident for a claim we have no existing incident for."""
    when, timezone = incident_details.resolve_incident_moment(
        fields,
        incident_date=subject.incident_date,
        fallback=_aware(message.created_at) or datetime.now(UTC),
    )
    incident = Incident(
        client_id=carrier_id,
        incident_number=await incident_service.generate_incident_number(db, carrier_id),
        incident_datetime=when,
        timezone=timezone,
        description=_incident_description(classification, fields),
        status=IncidentStatus.open,
        severity=_severity_from(fields),
        driver_id=subject.driver.id if subject.driver else None,
        co_driver_id=subject.co_driver.id if subject.co_driver else None,
    )
    # Everything the message says about the scene — where, what was aboard,
    # who was hurt. On a fresh incident every column is blank, so this fills
    # all of them; the same call on an existing incident fills only the gaps.
    incident_details.apply_incident_details(incident, fields)
    incident_activity.stamp_created(incident, None)  # actor=None → Molly
    # add + flush, never ``.save()``: ``CRUDMixin.save`` commits, and this whole
    # workflow is one transaction the caller closes. A commit here outlives a
    # failure in any later step, and since the Celery task retries on every
    # exception, the retry opens a *second* incident for the same notice — the
    # duplicate-matter outcome the matching logic above exists to prevent.
    db.add(incident)
    await db.flush()
    await db.refresh(incident)
    # commit=False: the autopilot writes the incident, its claim, the adjuster
    # and the intake event inside one transaction. Committing the audit row
    # here would leave that work half-applied if a later step raised.
    await incident_activity.record(
        db,
        incident=incident,
        actor=None,
        action="incident.created",
        label=incident.incident_number,
        metadata={
            "message_id": message.id,
            "classification_id": classification.id,
            "reason": "Opened automatically from an inbound claim notice.",
        },
        commit=False,
    )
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


async def _attach_assets(
    db: AsyncSession, *, incident_id: int, subject: _MatterSubject, fields: dict
) -> None:
    """Link our own equipment to the incident, with whatever damage was stated.

    The tractor and the trailer are separate rows because they are separately
    owned and separately damaged — an owner-operator's tractor walking away
    from a wreck that totalled the carrier's trailer is an ordinary outcome,
    and one row could not say it.
    """
    if subject.vehicle is not None:
        await _attach_vehicle(
            db,
            incident_id=incident_id,
            vehicle=subject.vehicle,
            role=IncidentVehicleRole.tractor,
            condition=incident_details.vehicle_condition(
                fields.get("tractor_condition")
            ),
        )
    if subject.trailer is not None:
        await _attach_vehicle(
            db,
            incident_id=incident_id,
            vehicle=subject.trailer,
            role=IncidentVehicleRole.trailer,
            condition=incident_details.vehicle_condition(
                fields.get("trailer_condition")
            ),
        )


async def _attach_vehicle(
    db: AsyncSession,
    *,
    incident_id: int,
    vehicle: Vehicle,
    role: IncidentVehicleRole = IncidentVehicleRole.tractor,
    condition: VehicleCondition | None = None,
) -> None:
    """Link one of our units to the incident in the role it played."""
    link = IncidentVehicle(
        incident_id=incident_id,
        vehicle_id=vehicle.id,
        role=role,
        condition=condition,
    )
    db.add(link)
    await db.flush()


async def _record_other_participant(
    db: AsyncSession, *, incident_id: int, fields: dict
) -> None:
    """Capture the third party the message describes, when it describes one."""
    participant = incident_details.other_participant_from(
        fields, incident_id=incident_id
    )
    if participant is None:
        return
    db.add(participant)
    await db.flush()


async def _absorb_details(
    db: AsyncSession,
    *,
    incident: Incident,
    fields: dict,
    result: ClaimAutopilotResult,
) -> None:
    """Fill in what this message knows about the loss and the incident does not.

    Runs on every path that lands on an incident somebody else opened — a
    matched event at intake, and every follow-up afterwards. One crash is
    described by the driver, the police report and the adjuster in that order,
    and each of the three carries facts the ones before it did not.
    """
    changed = incident_details.apply_incident_details(incident, fields)
    # Severity is the exception to fill-blanks: "the other driver was taken to
    # hospital" arriving on day two really does change how bad this is, and a
    # major incident sitting at moderate is one nobody prioritises.
    #
    # Only a reading backed by evidence may move it, though. ``_severity_from``
    # floors at ``moderate`` for any claim at all, and letting that floor apply
    # here would bump every incident a human deliberately marked ``minor`` on
    # the next routine email — a change with no fact behind it.
    candidate = _severity_from(fields)
    if (
        candidate is not IncidentSeverity.moderate
        and incident_details.escalate_severity(incident, candidate)
    ):
        changed.append("severity")
    if not changed:
        return
    db.add(incident)
    await db.flush()
    result.incident_fields_updated.extend(changed)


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
    if await _message_on_timeline(db, claim_id=claim.id, message_id=message.id):
        # This message has been here before — a re-triage of the call whose
        # transcript arrived after it rang, or a redelivered ingest event. Its
        # entry, its task and its backfill are already on the claim, and doing
        # them again would double the timeline for one piece of correspondence.
        logger.info(
            "claim_autopilot_message_already_logged",
            carrier_id=carrier_id,
            claim_id=claim.id,
            message_id=message.id,
        )
        result.notes.append("message already on the timeline")
        return

    fields = classification.extracted_fields or {}
    changes = _backfill_claim(claim, fields, claim_number)
    if changes:
        db.add(claim)
        await db.flush()

    # The follow-up itself lands on the claim timeline below, which the
    # activity tab already merges in; what that timeline cannot carry is the
    # parent incident's "last touched by", so stamp it here.
    incident = await Incident.find(db, claim.incident_id)
    if incident is not None:
        # A follow-up routinely knows things the first notice did not — the
        # driver's report naming the cargo the adjuster's email never
        # mentioned. Absorb before stamping, so one flush carries both.
        await _absorb_details(db, incident=incident, fields=fields, result=result)
        incident_activity.stamp_updated(incident, None)
        db.add(incident)
        await db.flush()

        # The police report on the fifth email is the same evidence as the
        # photo on the first, and it was being dropped: attachments were only
        # ever pulled at intake, so every file that arrived after the claim
        # opened stayed in the inbox.
        await _attach_source_files(
            db,
            carrier_id=carrier_id,
            incident_id=incident.id,
            message=message,
            result=result,
        )

    event = await _log_event(
        db,
        claim_id=claim.id,
        message=message,
        classification=classification,
        body=_followup_event_body(classification, message, result),
        payload={
            "source": "molly_autopilot",
            "conversation_id": conversation.id,
            "message_id": message.id,
            "channel": message.channel_type,
            "matched_by": result.matched_by,
            "updated_fields": changes,
            "incident_fields_updated": result.incident_fields_updated,
            "attachments_added": result.attachments_added,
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


async def _attach_source_files(
    db: AsyncSession,
    *,
    carrier_id: int,
    incident_id: int,
    message: UcMessage,
    result: ClaimAutopilotResult,
) -> None:
    """Pull this message's files onto the incident and note how many landed."""
    attached = await attach_message_files_to_incident(
        db, incident_id=incident_id, carrier_id=carrier_id, message=message
    )
    if not attached:
        return
    result.attachments_added += attached
    result.notes.append(f"attached {attached} source file(s)")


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

    if claim.coverage_limit is None:
        amount = _to_decimal(fields.get("amount"))
        if amount is not None and not fields.get("is_resolution"):
            claim.coverage_limit = amount
            changed.append("coverage_limit")

    if claim.settlement_amount is None:
        amount = _to_decimal(fields.get("amount"))
        if amount is not None and fields.get("is_resolution"):
            claim.settlement_amount = amount
            changed.append("settlement_amount")

    if claim.liability is ClaimLiability.unknown:
        # Only ever moves off ``unknown``: a later message reading "we dispute
        # liability" is a party's position, not a finding, and must not
        # overwrite the call an adjuster or an operator already made.
        liability = _parse_liability(fields.get("liability"))
        if liability is not None:
            claim.liability = liability
            changed.append("liability")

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


def response_task_key(claim_id: int) -> str:
    """The claim's response task's ``ai_dedup_key`` — one per claim."""
    return f"{RESPONSE_TASK_KEY_PREFIX}-{claim_id}"


def response_task_due(deadline: datetime, policy: AutopilotPolicy) -> date:
    """The response task's due date: the carrier's buffer before *deadline*.

    Never in the past — a notice that arrives with two days left should be due
    today, not last week.
    """
    due = _subtract_business_days(deadline.date(), policy.claim_deadline_buffer_days)
    return max(due, date.today())


def response_task_title(claim: IncidentClaim, deadline: datetime) -> str:
    return (
        f"Respond to claim {claim.claim_number or f'#{claim.id}'} by "
        f"{deadline.date().isoformat()}"
    )


def response_task_deadline_note(deadline: datetime, policy: AutopilotPolicy) -> str:
    return (
        f"External response deadline: {deadline.date().isoformat()}. "
        f"This task is due {policy.claim_deadline_buffer_days} business "
        f"day(s) earlier so there is room to prepare."
    )


def response_task_priority(deadline: datetime, policy: AutopilotPolicy) -> TaskPriority:
    return (
        TaskPriority.urgent
        if _hours_until(deadline) <= policy.escalation_window_hours
        else TaskPriority.high
    )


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
    due = response_task_due(deadline, policy)

    task, created = await _upsert_task(
        db,
        carrier_id=carrier_id,
        claim=claim,
        conversation=conversation,
        message=message,
        dedup_key=response_task_key(claim.id),
        title=response_task_title(claim, deadline),
        description=(
            f"{_summary_of(classification)}\n\n"
            f"{response_task_deadline_note(deadline, policy)}"
        ),
        due_date=due,
        priority=response_task_priority(deadline, policy),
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

    assignment = await resolve_assignee(
        db,
        carrier_id=carrier_id,
        entity_type="incident",
        entity_id=claim.incident_id,
        capability=Capability.inbox,
    )
    # No commit here — see ``_create_incident``. ``create_or_touch`` only
    # flushes, and the dedup key makes a retry idempotent while the retry can
    # still see the earlier row's transaction.
    task, created = await agent_task_service.create_or_touch(
        db,
        client_id=carrier_id,
        dedup_key=dedup_key,
        title=title,
        description=description,
        module="claims",
        linked_entity_type="incident",
        linked_entity_id=claim.incident_id,
        assignment=assignment,
        due_date=due_date,
        priority=priority,
        source_row=f"uc_message:{message.id}",
    )
    if not created:
        return task, False
    task.source_conversation_id = conversation.id
    task.source_message_id = message.id
    db.add(task)
    await db.flush()
    await db.refresh(task)
    return task, True


# ──────────────────────────────────────────────
# Timeline & action logging
# ──────────────────────────────────────────────


def _event_type_for(message: UcMessage) -> ClaimEventType:
    """The timeline event kind this message's channel produces."""
    return _CHANNEL_EVENT_TYPES.get(
        (message.channel_type or "").lower(), ClaimEventType.internal_note
    )


def _channel_label(message: UcMessage) -> str:
    """How to name this message's channel in prose."""
    return _CHANNEL_LABELS.get((message.channel_type or "").lower(), "message")


async def _message_on_timeline(
    db: AsyncSession, *, claim_id: int, message_id: int
) -> bool:
    """Has this message already produced an entry on this claim's timeline?

    Triage is scheduled from message events, and a message can raise more than
    one of those — a call is persisted when it rings and updated again when its
    transcript lands. The listener stops the common cases, but the timeline is
    where a duplicate would actually show, so the claim path checks for itself:
    one source message, one entry.
    """
    result = await db.exec(
        select(ClaimEvent)
        .where(ClaimEvent.claim_id == claim_id)
        .order_by(desc(ClaimEvent.id))
        .limit(_EVENT_DEDUP_SCAN)
    )
    return any(
        (event.payload or {}).get("message_id") == message_id for event in result
    )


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
    resolved_type = event_type or _event_type_for(message)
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
    ``ran_from_rule`` is False. That is what keeps them *out* of the ladder's
    occurrence count: a pattern whose count Molly can raise by herself is a
    pattern that promotes itself, and the claim spine would otherwise reach
    ``active`` — and so out of reach of the carrier's claim switch — without
    anybody clicking anything. What they do still feed is the pattern row, its
    ``execution_count`` ("Molly has run this N times" in the Rule Manager), and
    the override history, which is what lets a repeatedly-overridden claim
    behaviour be paused like any other.

    Recorded under the message's *own* category, which is what keeps that true
    for the accident reports that reach this module classified ``safety``: the
    triage service resolves their disposition under ``safety``, so recording
    them under ``claims`` would file every one against a pattern key nothing
    ever reads — a run count nobody sees and an override that can never pause
    anything.
    """
    await pattern_service.record_action(
        db,
        carrier_id=carrier_id,
        category=classification.category,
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


def _parse_liability(value) -> ClaimLiability | None:
    """A stated fault position, or None. ``unknown`` is treated as unstated."""
    if not value:
        return None
    try:
        parsed = ClaimLiability(str(value).strip().lower().replace(" ", "_"))
    except ValueError:
        return None
    return None if parsed is ClaimLiability.unknown else parsed


def _severity_from(fields: dict) -> IncidentSeverity:
    """Seed the incident's severity from what the notice implies.

    The reading itself lives in ``incident_details`` alongside the condition
    parsing it depends on; this only supplies the two signals that are the
    claim's rather than the loss's — the matter type and the demanded amount.
    """
    return incident_details.severity_from(
        fields,
        matter_type=_parse_matter_type(fields.get("matter_type")),
        amount=_to_decimal(fields.get("amount")),
    )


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
    """The incident's own narrative — what happened, not what the message is.

    ``incident_description`` is preferred over the classification summary
    because the two answer different questions: the summary says "a driver
    reported a collision and wants it logged", the narrative says what the
    collision was. A safety manager opening the incident wants the second.
    """
    narrative = (fields.get("incident_description") or "").strip()
    parts = [narrative or _summary_of(classification)]
    claimant = fields.get("claimant")
    if claimant:
        parts.append(f"Claimant: {claimant}.")
    parts.append("Opened automatically by Molly from an inbound claim notice.")
    return " ".join(parts)


def _followup_event_body(
    classification: MessageClassification,
    message: UcMessage,
    result: ClaimAutopilotResult,
) -> str:
    """The follow-up entry's text, naming the channel when the type cannot.

    An email lands as ``email_received`` and a call as ``call_logged``, so those
    say where they came from already. A text or a Telegram message lands as a
    generic internal note, and a claims manager reading "Adjuster confirms the
    estimate" needs to know it was a text — that is what tells them whether
    there is a written record to quote.

    What the message *added* is spelled out rather than left to the payload:
    "filled in: location, cargo type" is the line that tells a reader scanning
    the timeline that the incident record moved, and without it the only way to
    notice is to diff the Details tab against memory.
    """
    summary = _summary_of(classification)
    if _event_type_for(message) is ClaimEventType.internal_note:
        summary = f"{_channel_label(message).capitalize()} received.\n\n{summary}"
    lines = [summary]
    if result.incident_fields_updated:
        filled = ", ".join(
            name.replace("_", " ") for name in result.incident_fields_updated
        )
        lines.append(f"Filled in on the incident: {filled}.")
    if result.attachments_added:
        lines.append(f"Attached {result.attachments_added} file(s) to the incident.")
    return "\n\n".join(lines)


def _intake_event_body(
    classification: MessageClassification,
    fields: dict,
    claim_number: str | None,
    message: UcMessage,
) -> str:
    lines = [
        f"Claim notice received by {_channel_label(message)}.",
        _summary_of(classification),
    ]
    if claim_number:
        lines.append(f"Claim number: {claim_number}")
    if fields.get("claimant"):
        lines.append(f"Claimant: {fields['claimant']}")
    where = incident_details.location_line(fields)
    if where:
        lines.append(f"Location: {where}")
    cargo = incident_details.cargo_type(fields)
    if cargo:
        condition = incident_details.vehicle_condition(fields.get("cargo_condition"))
        suffix = f" ({condition.value.replace('_', ' ')})" if condition else ""
        lines.append(f"Cargo: {cargo}{suffix}")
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

    Exact first+last match only, and an ambiguous match resolves to None.
    Linking a claim to the wrong driver puts an incident on an innocent
    person's record, so "no link" is always the better failure.

    Case-insensitive *equality*, never ``ILIKE`` — the same rule, and for the
    same reason, as ``document_filing.resolve_entity``. This name was extracted
    from an inbound message by an LLM, so ``%`` and ``_`` in it are supplied by
    whoever wrote the email. Under ``ILIKE`` a driver_name of ``"% %"`` matches
    the entire roster and ``"M_____ W___"`` matches a whole family of names,
    and the two-row probe then resolves to whichever single driver happened to
    match — which is not failing closed, it is picking one at random. Worse
    than a mis-filed document: a resolved party is what ``_match_by_identity``
    hands to ``_find_matching_incident``, so a wildcard can append a claim
    notice to a different driver's incident file. Equality has no such reading.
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
        .where(func.lower(Driver.first_name) == first.lower())
        .where(func.lower(Driver.last_name) == last.lower())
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
    """Match an extracted unit number to a fleet vehicle (exact, unambiguous).

    Equality rather than ``ILIKE``, for the reason spelled out in
    ``_resolve_driver``: a unit_number of ``"%"`` is one wildcard away from
    matching a single-truck fleet, and a vehicle resolves a subject on its own
    — ``_find_matching_incident`` constrains ``driver_id`` only when a driver
    also resolved, so a vehicle-only mis-match is enough to attach a claim
    notice to somebody else's incident.
    """
    cleaned = (unit_number or "").strip()
    if not cleaned:
        return None
    result = await db.exec(
        select(Vehicle)
        .where(Vehicle.client_id == carrier_id)
        .where(func.lower(Vehicle.unit_number) == cleaned.lower())
        .limit(2)
    )
    matches = list(result.all())
    return matches[0] if len(matches) == 1 else None
