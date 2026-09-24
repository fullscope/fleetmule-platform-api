"""Surface the Inbox's own record of reaching a PEV employer on their phone.

A recruiter who rings or texts a previous employer from the platform number
already leaves a full record behind: UnifiedChat persists the call — direction,
duration, outcome, recording, transcript and, once asked for, an AI summary of
what was said — and every text in the exchange. Before this module the PEV page
knew nothing about any of it, so the recruiter had to retype the gist into a
manual note to get a log entry at all.

Nothing is copied. The PEV read path matches this contact to a request here and
reads it straight off ``uc_messages``, so an entry that appears with no summary
yet fills itself in when the summary lands, a duration corrected by a late
status callback corrects itself, and a text exchange that continues keeps
growing on the page. There is no second copy to keep in step: the Inbox message
stays the one record.

**How contact is matched.** The employer's phone is the PEV request's own
``employer_phone``, falling back to the linked ``EmploymentHistory`` row, and
the other party to a call or text is a ``UcContact``. Both sides reduce to
digits (``phone_column_matches``), so a number typed as "(347) 968-2822" on the
application meets the ``+13479682822`` the dialler stored. A match additionally
requires:

- the message to be carrier-scoped to the request's carrier — the phone alone
  is not tenant-safe, since two carriers may both have worked with the same
  employer. This is why inference alone is not enough: a conversation opened on
  the *shared platform inbox* carries no carrier, so a carrier that has not
  configured its own number would have none of its calls matched. Such a thread
  is tied to the PEV by an explicit ``PevConversationLink``, recorded when the
  recruiter starts it, and a linked thread skips both this rule and the window
  below — it is stated rather than deduced;
- it to have happened after the request existed, and (for a completed request)
  not after it was verified. One employer number can serve the PEV requests of
  two drivers who worked there, and without the window every call ever placed
  to that employer would pile onto both pages. Inside the window an overlap is
  left alone on purpose: a recruiter calling about two drivers at once really
  is calling about both.

Both directions are surfaced, for both channels. An employer ringing or texting
back on the number we used is the same conversation continued, and the entry
says which way it went.

**Calls are per message; texts are per conversation.** A call is one thing that
happened. A text answer is not — "yes he worked here", "2021 to 2023",
"rehireable" is one reply in three messages — so an exchange is surfaced, and
verified, as a single thread. That split runs all the way through: one
``PevResponse``, one verdict and one task per exchange, keyed on the
conversation rather than the message.
"""

from __future__ import annotations

from dataclasses import dataclass, field
from datetime import UTC, datetime

import sqlalchemy as sa
import structlog
from fleetmule_core.models.uc_contact import UcContact
from fleetmule_core.models.uc_message import (
    ChannelType,
    ContentType,
    UcMessage,
)
from fleetmule_core.services.pev_contact_analysis import PevContactFacts
from sqlmodel import select
from sqlmodel.ext.asyncio.session import AsyncSession

from src.services.unifiedchat_service.contact_resolver import (
    phone_column_matches,
    phone_match_digits,
)

logger = structlog.get_logger(__name__)

#: Ceiling on the rows pulled for one candidate's PEV page, per channel. A PEV
#: employer is contacted a handful of times at most; the cap only stops a
#: shared number (a staffing agency switchboard, say) from dragging a page's
#: worth of unrelated traffic into the query.
_MAX_MESSAGES = 200

#: Texts are chattier than calls, and an exchange collapses to one entry, so
#: this bounds the messages read rather than the entries produced.
_MAX_SMS_MESSAGES = 400

#: Per request, newest first. Same reasoning, applied after the window.
_MAX_CALLS_PER_REQUEST = 25

#: How much of the latest text is kept for the log entry's preview line.
_SMS_PREVIEW_CHARS = 280

#: How much of an exchange is handed to Molly. Bounded because a long-running
#: thread with a staffing agency can otherwise grow without limit; the newest
#: messages are the ones kept, since the answer is at the end.
_SMS_THREAD_MESSAGES = 40


@dataclass(frozen=True)
class PevCallScope:
    """One PEV request's claim on a phone number over a window of time."""

    pev_request_id: int
    phone: str | None
    since: datetime | None
    until: datetime | None


@dataclass
class PevCallRecord:
    """What the Inbox knows about one call, flattened for the PEV page."""

    message_id: int
    conversation_id: int
    inbox_id: int | None
    call_sid: str | None
    occurred_at: datetime
    direction: str
    status: str | None
    duration_seconds: int | None
    is_voicemail: bool
    contact_name: str | None
    phone_number: str | None
    has_recording: bool
    transcript_status: str | None
    summary_status: str | None
    summary: str | None
    key_points: list[str] = field(default_factory=list)


@dataclass
class PevSmsMessage:
    """One text in an exchange, as the log entry and Molly both read it."""

    message_id: int
    occurred_at: datetime
    direction: str  # "outbound" | "inbound"
    body: str


@dataclass
class PevSmsThreadRecord:
    """A text exchange with the employer, collapsed to one log entry.

    The unit is the conversation, not the message: an employer's answer arrives
    in pieces, and an entry per piece would read as three separate replies.
    """

    conversation_id: int
    inbox_id: int | None
    contact_name: str | None
    phone_number: str | None
    started_at: datetime
    occurred_at: datetime  # the latest message, so the timeline sorts on it
    message_count: int
    inbound_count: int
    last_direction: str
    last_preview: str
    messages: list[PevSmsMessage] = field(default_factory=list)

    def thread_text(self) -> str:
        """The exchange rendered for Molly, oldest first and clearly attributed.

        Speakers are named by role rather than by number: the verdict turns on
        telling the employer's words from the recruiter's, and a phone number
        does not say which is which.
        """
        return "\n".join(
            f"{'Recruiter' if m.direction == 'outbound' else 'Employer'}: {m.body}"
            for m in self.messages
            if m.body
        )


@dataclass
class PevContactHistory:
    """Everything the Inbox holds for one PEV request's employer number."""

    calls: list[PevCallRecord] = field(default_factory=list)
    sms_threads: list[PevSmsThreadRecord] = field(default_factory=list)


def _as_aware_utc(value: datetime) -> datetime:
    if value.tzinfo is None:
        return value.replace(tzinfo=UTC)
    return value.astimezone(UTC)


def _coerce_int(value: object) -> int | None:
    try:
        return int(value)  # type: ignore[arg-type]
    except (TypeError, ValueError):
        return None


def call_data(message: UcMessage) -> dict:
    """The ``content_attributes["data"]`` blob every call surface writes to."""
    attrs = message.content_attributes or {}
    data = attrs.get("data")
    return data if isinstance(data, dict) else {}


def transcript_status_of(data: dict) -> str | None:
    transcript = data.get("transcript")
    if not isinstance(transcript, dict):
        return None
    status = transcript.get("status")
    return status if isinstance(status, str) else None


def is_call_recording(data: dict) -> bool:
    """Whether the call has a *dial* recording, the only thing transcribable.

    Twilio parks a voicemail in ``recording_url`` and the dial recording in
    ``call_recording_url``; RingCentral puts its dial recording in
    ``recording_url``. The transcribe route reads the same distinction, so a
    voicemail must not be reported here as something with a transcript coming.
    """
    if isinstance(data.get("call_recording_url"), str):
        return True
    return isinstance(data.get("recording_url"), str) and not data.get("voicemail")


def to_call_record(message: UcMessage, contact: UcContact | None) -> PevCallRecord:
    data = call_data(message)

    direction = data.get("call_direction")
    if not isinstance(direction, str) or not direction:
        direction = "outbound" if message.message_type == "outgoing" else "inbound"

    # The employer's number is whichever end of the call is not ours.
    other_party = data.get("to") if direction == "outbound" else data.get("from")
    if not isinstance(other_party, str) or not other_party:
        other_party = contact.phone_number if contact else None

    summary = data.get("summary")
    summary = summary if isinstance(summary, dict) else {}
    summary_text = summary.get("summary")
    key_points = summary.get("key_points")

    return PevCallRecord(
        message_id=message.id,
        conversation_id=message.conversation_id,
        inbox_id=message.inbox_id,
        call_sid=message.source_id,
        occurred_at=_as_aware_utc(message.created_at),
        direction=direction,
        status=data.get("status") if isinstance(data.get("status"), str) else None,
        duration_seconds=_coerce_int(data.get("call_duration")),
        is_voicemail=data.get("voicemail") is True
        and not isinstance(data.get("call_recording_url"), str),
        contact_name=contact.name if contact else None,
        phone_number=other_party,
        has_recording=is_call_recording(data)
        or isinstance(data.get("recording_url"), str),
        transcript_status=transcript_status_of(data),
        summary_status=(
            summary.get("status") if isinstance(summary.get("status"), str) else None
        ),
        summary=summary_text.strip() if isinstance(summary_text, str) else None,
        key_points=[p for p in (key_points or []) if isinstance(p, str)],
    )


async def _load_pev_calls(
    db: AsyncSession,
    *,
    carrier_id: int,
    scopes: list[PevCallScope],
    pinned: dict[int, set[int]] | None = None,
    linked: dict[int, set[int]] | None = None,
) -> tuple[
    dict[int, list[PevCallRecord]],
    dict[int, UcContact],
    dict[int, list[PevCallScope]],
]:
    """Map each scope's PEV request id to the calls the Inbox holds for it.

    The call half of :func:`load_pev_contact_history`; see there for the
    matching rules, which both channels share.

    Three queries whatever the number of scopes: the contacts reachable on any
    of the employer numbers, that carrier's calls with those contacts, and any
    contact those calls need that the first query did not return. Scopes with
    no phone and nothing pinned are skipped — a standalone PEV request carries
    no employer number, so there is nothing to match on.

    Returns the calls plus the contact resolution it did, so the SMS loader can
    reuse it: both channels match on the same rule, and resolving twice would
    only create a way for them to disagree.

    ``pinned`` names, per request, the call messages already recorded as
    verifications. Those are included whatever the live match says. The live
    match reads the employer's phone off the application, and that field is
    editable: without pinning, correcting a typo in it would erase a verified
    call from the log while the task raised from it stayed in someone's queue.
    """
    by_request: dict[int, list[PevCallRecord]] = {s.pev_request_id: [] for s in scopes}
    pinned = pinned or {}
    linked = linked or {}
    linked_ids = {cid for ids in linked.values() for cid in ids}

    wanted = [s for s in scopes if (s.phone or "").strip()]
    conditions = [
        cond
        for cond in (
            phone_column_matches(UcContact.phone_number, s.phone) for s in wanted
        )
        if cond is not None
    ]
    pinned_ids = {mid for ids in pinned.values() for mid in ids}
    contacts: dict[int, UcContact] = {}
    requests_for_contact: dict[int, list[PevCallScope]] = {}
    if not conditions and not pinned_ids and not linked_ids:
        return by_request, contacts, requests_for_contact

    if conditions:
        contacts_result = await db.exec(
            select(UcContact).where(
                UcContact.phone_number.is_not(None),
                # Matching on digits means a nested replace() rather than an
                # index hit, so the carrier scope is what bounds the scan. A
                # guest contact is left in with ``carrier_id IS NULL``: the
                # dialler stamps the carrier on the *message*, which is
                # filtered below, and the contact it went through is not
                # always claimed by anyone.
                sa.or_(
                    UcContact.carrier_id == carrier_id,
                    UcContact.carrier_id.is_(None),
                ),
                sa.or_(*conditions),
            )
        )
        contacts = {c.id: c for c in contacts_result.all()}

        # Which requests each contact can serve, pre-resolved so the per-message
        # loop is a dict lookup rather than a phone comparison.
        digits_by_scope = {
            s.pev_request_id: phone_match_digits(s.phone) for s in wanted
        }
        for contact_id, contact in contacts.items():
            contact_digits = phone_match_digits(contact.phone_number)
            matched = [
                s for s in wanted if contact_digits & digits_by_scope[s.pev_request_id]
            ]
            if matched:
                requests_for_contact[contact_id] = matched

    if not requests_for_contact and not pinned_ids and not linked_ids:
        return by_request, contacts, requests_for_contact

    # Two branches, and the carrier filter belongs to only one of them. The
    # inferred branch (phone match, or a message already recorded as a
    # verification) must stay carrier-scoped: a phone number is not tenant-safe.
    # The linked branch must not be — a conversation opened from the PEV screen
    # on the shared platform inbox carries no carrier at all, which is the whole
    # gap the link exists to close.
    inferred = []
    if requests_for_contact:
        inferred.append(UcMessage.contact_id.in_(list(requests_for_contact)))
    if pinned_ids:
        inferred.append(UcMessage.id.in_(list(pinned_ids)))

    branches = []
    if inferred:
        branches.append(sa.and_(UcMessage.carrier_id == carrier_id, sa.or_(*inferred)))
    if linked_ids:
        branches.append(UcMessage.conversation_id.in_(list(linked_ids)))

    messages_result = await db.exec(
        select(UcMessage)
        .where(
            UcMessage.content_type == ContentType.voice_call,
            sa.or_(*branches),
        )
        .order_by(UcMessage.created_at.desc())
        .limit(_MAX_MESSAGES + len(pinned_ids) + len(linked_ids))
    )
    messages = list(messages_result.all())

    # A pinned message's contact need not have come back above — the employer's
    # phone may since have been edited, which is the case pinning exists for.
    missing_contact_ids = {
        m.contact_id
        for m in messages
        if m.contact_id is not None and m.contact_id not in contacts
    }
    if missing_contact_ids:
        extra_result = await db.exec(
            select(UcContact).where(UcContact.id.in_(list(missing_contact_ids)))
        )
        contacts.update({c.id: c for c in extra_result.all()})

    for message in messages:
        record: PevCallRecord | None = None
        claimants: list[tuple[int, bool]] = [
            (s.pev_request_id, False)
            for s in (requests_for_contact.get(message.contact_id) or [])
        ]
        claimants += [
            (request_id, True)
            for request_id, ids in pinned.items()
            if message.id in ids
        ]
        # ``True`` = bypass the window: a conversation the recruiter opened for
        # this PEV belongs to it whenever it happened.
        claimants += [
            (request_id, True)
            for request_id, ids in linked.items()
            if message.conversation_id in ids
        ]

        seen: set[int] = set()
        for request_id, is_pinned in claimants:
            if request_id in seen or request_id not in by_request:
                continue
            seen.add(request_id)
            bucket = by_request[request_id]
            if not is_pinned:
                if len(bucket) >= _MAX_CALLS_PER_REQUEST:
                    continue
                scope = next(s for s in wanted if s.pev_request_id == request_id)
                occurred_at = _as_aware_utc(message.created_at)
                if scope.since is not None and occurred_at < _as_aware_utc(scope.since):
                    continue
                if scope.until is not None and occurred_at > _as_aware_utc(scope.until):
                    continue
            if record is None:
                record = to_call_record(message, contacts.get(message.contact_id))
            bucket.append(record)

    return by_request, contacts, requests_for_contact


async def _load_pev_sms(
    db: AsyncSession,
    *,
    carrier_id: int,
    scopes: list[PevCallScope],
    contacts: dict[int, UcContact],
    requests_for_contact: dict[int, list[PevCallScope]],
    pinned: dict[int, set[int]],
    linked: dict[int, set[int]] | None = None,
) -> dict[int, list[PevSmsThreadRecord]]:
    """Group that carrier's texts with those contacts into per-request threads.

    Takes the contact resolution the call loader already did rather than
    repeating the phone query — the two channels match on exactly the same
    rule, so doing it twice would only create a way for them to disagree.

    ``pinned`` names conversations already recorded as verifications; those are
    surfaced whatever the window says, for the same reason calls are pinned.
    """
    by_request: dict[int, list[PevSmsThreadRecord]] = {
        s.pev_request_id: [] for s in scopes
    }
    linked = linked or {}
    linked_ids = {cid for ids in linked.values() for cid in ids}
    pinned_ids = {cid for ids in pinned.values() for cid in ids}
    if not requests_for_contact and not pinned_ids and not linked_ids:
        return by_request

    # Same split as the calls loader: the carrier filter guards the inferred
    # branch only. A linked conversation is stated rather than deduced, and on
    # the shared platform inbox it carries no carrier to compare.
    inferred = []
    if requests_for_contact:
        inferred.append(UcMessage.contact_id.in_(list(requests_for_contact)))
    if pinned_ids:
        inferred.append(UcMessage.conversation_id.in_(list(pinned_ids)))

    branches = []
    if inferred:
        branches.append(sa.and_(UcMessage.carrier_id == carrier_id, sa.or_(*inferred)))
    if linked_ids:
        branches.append(UcMessage.conversation_id.in_(list(linked_ids)))

    result = await db.exec(
        select(UcMessage)
        .where(
            UcMessage.channel_type == ChannelType.sms,
            sa.or_(*branches),
        )
        .order_by(UcMessage.created_at.desc())
        .limit(_MAX_SMS_MESSAGES + len(pinned_ids) + len(linked_ids))
    )
    messages = list(result.all())
    if not messages:
        return by_request

    # Oldest first from here: a thread reads forwards, and the preview wants
    # the last message rather than the first.
    messages.reverse()

    by_conversation: dict[int, list[UcMessage]] = {}
    for message in messages:
        by_conversation.setdefault(message.conversation_id, []).append(message)

    scope_by_id = {s.pev_request_id: s for s in scopes}

    for conversation_id, thread in by_conversation.items():
        contact_id = next((m.contact_id for m in thread if m.contact_id), None)
        contact = contacts.get(contact_id) if contact_id else None

        claimants: set[int] = {
            s.pev_request_id for s in (requests_for_contact.get(contact_id) or [])
        }
        pinned_claimants = {
            request_id for request_id, ids in pinned.items() if conversation_id in ids
        }
        claimants |= pinned_claimants

        record: PevSmsThreadRecord | None = None
        for request_id in claimants:
            if request_id not in by_request:
                continue
            scope = scope_by_id.get(request_id)
            if request_id not in pinned_claimants and scope is not None:
                # An exchange belongs to the request whose window it falls in,
                # judged on when it started — a thread that opened while the
                # request was live goes on reading as that request's thread.
                started = _as_aware_utc(thread[0].created_at)
                if scope.since is not None and started < _as_aware_utc(scope.since):
                    continue
                if scope.until is not None and started > _as_aware_utc(scope.until):
                    continue
            if record is None:
                record = _to_sms_thread(conversation_id, thread, contact)
            by_request[request_id].append(record)

    for records in by_request.values():
        records.sort(key=lambda r: r.occurred_at, reverse=True)
    return by_request


def _sms_body(message: UcMessage) -> str:
    return (message.content or "").strip()


def _to_sms_thread(
    conversation_id: int,
    thread: list[UcMessage],
    contact: UcContact | None,
) -> PevSmsThreadRecord:
    """Collapse one conversation's messages into a single log entry."""
    kept = [
        PevSmsMessage(
            message_id=m.id,
            occurred_at=_as_aware_utc(m.created_at),
            direction="outbound" if m.message_type == "outgoing" else "inbound",
            body=_sms_body(m),
        )
        for m in thread[-_SMS_THREAD_MESSAGES:]
    ]
    last = kept[-1] if kept else None
    preview = last.body if last else ""
    if len(preview) > _SMS_PREVIEW_CHARS:
        preview = preview[:_SMS_PREVIEW_CHARS].rstrip() + "…"

    return PevSmsThreadRecord(
        conversation_id=conversation_id,
        inbox_id=thread[-1].inbox_id,
        contact_name=contact.name if contact else None,
        phone_number=contact.phone_number if contact else None,
        started_at=_as_aware_utc(thread[0].created_at),
        occurred_at=_as_aware_utc(thread[-1].created_at),
        message_count=len(thread),
        inbound_count=sum(1 for m in kept if m.direction == "inbound"),
        last_direction=last.direction if last else "outbound",
        last_preview=preview,
        messages=kept,
    )


async def load_pev_contact_history(
    db: AsyncSession,
    *,
    carrier_id: int,
    scopes: list[PevCallScope],
    pinned_messages: dict[int, set[int]] | None = None,
    pinned_conversations: dict[int, set[int]] | None = None,
    linked_conversations: dict[int, set[int]] | None = None,
) -> dict[int, PevContactHistory]:
    """Everything the Inbox holds on each request's employer number.

    One contact resolution shared by both channels, then one query each for
    calls and texts. The two ``pinned`` maps name what has already been
    recorded as a verification — call messages and SMS conversations
    respectively — and those are surfaced whatever the live phone match says,
    so correcting a typo in an employer's number cannot erase a verified
    contact from the log while its task sits in somebody's queue.
    """
    calls, contacts, requests_for_contact = await _load_pev_calls(
        db,
        carrier_id=carrier_id,
        scopes=scopes,
        pinned=pinned_messages or {},
        linked=linked_conversations or {},
    )
    sms = await _load_pev_sms(
        db,
        carrier_id=carrier_id,
        scopes=scopes,
        contacts=contacts,
        requests_for_contact=requests_for_contact,
        pinned=pinned_conversations or {},
        linked=linked_conversations or {},
    )
    return {
        s.pev_request_id: PevContactHistory(
            calls=calls.get(s.pev_request_id, []),
            sms_threads=sms.get(s.pev_request_id, []),
        )
        for s in scopes
    }


def transcript_dialogue(data: dict) -> str:
    """What was said on the call, as the transcript pipeline stored it."""
    transcript = data.get("transcript")
    if not isinstance(transcript, dict):
        return ""
    dialogue = transcript.get("dialogue")
    return dialogue.strip() if isinstance(dialogue, str) else ""


async def handle_pev_call_transcript(db: AsyncSession, message: UcMessage) -> bool:
    """Carry a PEV call's finished transcript through to the recruiter's queue.

    Called from the transcript-ready path of both providers — the moment the
    platform first knows what was said — and does the two things that make a
    phone verification behave like an emailed one:

    1. **Buys the call an AI summary.** Summaries are otherwise on-demand, and
       that is right for the Inbox at large: the Gemini cost is only paid when
       an operator opens the Call Summary tab. A PEV call is the exception —
       its whole job on the compliance side is to be the log entry that used to
       be typed by hand, and an entry that appears only once somebody remembers
       to open a second screen has replaced nothing.
    2. **Records the verification.** The transcript is an employer's answer to
       the PEV request, so it is recorded as one: a ``PevResponse`` on the
       ``call`` channel, Molly's verdict on it, and a follow-up task whose
       completion marks the PEV verified — the same three things an emailed
       reply gets, through the same core code.

    The two are independent on purpose. The summary is for the person reading
    the log; the verdict is read from the transcript, which is what was
    actually said, so a summary that fails or is still in flight costs the
    recruiter nothing.

    Returns whether the call matched any PEV request. Never raises: the
    transcript is already stored, and a webhook must not be retried over the
    compliance bookkeeping that follows it.
    """
    data = call_data(message)
    if transcript_status_of(data) != "ready":
        return False
    if not message.source_id:
        return False

    try:
        pev_request_ids = await match_pev_requests_for_contact(db, message)
        if not pev_request_ids:
            return False
    except Exception:
        logger.exception(
            "pev_call_match_failed",
            call_sid=message.source_id,
            message_id=message.id,
        )
        return False

    await _enqueue_summary(db, message, data, pev_request_ids)
    await _record_verifications(db, message, data, pev_request_ids)
    await refresh_pev_summaries(db, pev_request_ids)
    return True


async def _enqueue_summary(
    db: AsyncSession,
    message: UcMessage,
    data: dict,
    pev_request_ids: list[int],
) -> None:
    summary = data.get("summary")
    summary = summary if isinstance(summary, dict) else {}
    if summary.get("status") in ("ready", "processing"):
        return
    try:
        from src.workers.celery_app import app as celery_app

        celery_app.send_task(
            "src.workers.tasks.uc_calls.process_call_summary",
            args=[{"CallSid": message.source_id}],
        )
    except Exception:
        logger.exception(
            "pev_call_summary_enqueue_failed",
            call_sid=message.source_id,
            message_id=message.id,
        )
        return
    logger.info(
        "pev_call_summary_enqueued",
        call_sid=message.source_id,
        message_id=message.id,
        pev_request_ids=pev_request_ids,
    )


async def _record_verifications(
    db: AsyncSession,
    message: UcMessage,
    data: dict,
    pev_request_ids: list[int],
) -> None:
    """Record the call against each PEV request it answers.

    One call can answer more than one request — the same employer, two drivers
    who both worked there — and a recruiter ringing about both really is
    verifying both. Each gets its own response row and its own task, because
    each is completed on its own.
    """
    dialogue = transcript_dialogue(data)
    if not dialogue:
        # Nothing was made out, so there is nothing to verify and no task worth
        # raising. The call still shows on the PEV log as an attempt.
        return

    from fleetmule_core.services.pev_service import pev_service

    contact = (
        await UcContact.find(db, message.contact_id) if message.contact_id else None
    )
    record = to_call_record(message, contact)

    for pev_request_id in pev_request_ids:
        try:
            await pev_service.record_call_verification(
                db,
                pev_request_id,
                uc_message_id=message.id,
                call_sid=message.source_id,
                transcript=dialogue,
                contact_name=record.contact_name,
                phone_number=record.phone_number,
                occurred_at=record.occurred_at,
            )
        except Exception:
            logger.exception(
                "pev_call_verification_failed",
                call_sid=message.source_id,
                message_id=message.id,
                pev_request_id=pev_request_id,
            )


def effective_employer_phone(pev_request, employment=None) -> str | None:
    """The number to reach this employer on.

    The PEV request's own, else the linked application's. One definition, used
    by both halves of the match and by the page's call and text actions — the
    number we dial has to be the number we match a reply against.
    """
    own = (getattr(pev_request, "employer_phone", None) or "").strip()
    if own:
        return own
    from_application = (getattr(employment, "employer_phone", None) or "").strip()
    return from_application or None


async def match_pev_requests_for_contact(
    db: AsyncSession,
    message: UcMessage,
) -> list[int]:
    """PEV request ids this call or text belongs to — the write-path match.

    Answers the same question as :func:`load_pev_contact_history` from the
    other end: one message, which requests claim it. Kept deliberately narrow —
    it returns ids and nothing else, and never raises into a webhook path.

    The join to ``EmploymentHistory`` is an OUTER one: a standalone PEV request
    has no application row behind it, and with an inner join every text to an
    employer added by hand would match nothing.
    """
    from fleetmule_core.models.driver_application import EmploymentHistory
    from fleetmule_core.models.pev import PevRequest, PevRequestStatus

    # No early return on a missing carrier or contact. An unscoped message — the
    # shared platform inbox stamps no carrier — is precisely what the explicit
    # link exists to cover, so it has to reach the link lookup below. Only the
    # *inferred* half needs those two fields.

    # A conversation the recruiter opened *from* a PEV is stated, not inferred:
    # it matches whatever the carrier column says, which is what makes the
    # shared platform inbox usable at all. Checked first and unconditionally —
    # the phone number on the application may since have been edited, and the
    # message may carry no carrier to compare.
    matched = list(await _linked_pev_request_ids(db, message.conversation_id))

    if message.contact_id is None or message.carrier_id is None:
        return matched
    contact = await UcContact.find(db, message.contact_id)
    digits = phone_match_digits(contact.phone_number if contact else None)
    if not digits:
        return matched

    result = await db.exec(
        select(PevRequest, EmploymentHistory.employer_phone)
        .outerjoin(
            EmploymentHistory,
            EmploymentHistory.id == PevRequest.employment_history_id,
        )
        .where(
            PevRequest.client_id == message.carrier_id,
            PevRequest.status != PevRequestStatus.voided,
        )
    )

    occurred_at = _as_aware_utc(message.created_at)
    seen = set(matched)
    for pev_request, application_phone in result.all():
        if pev_request.id in seen:
            continue
        phone = pev_request.employer_phone or application_phone
        if not phone or not phone_match_digits(phone) & digits:
            continue
        if occurred_at < _as_aware_utc(pev_request.created_at):
            continue
        if pev_request.completed_at is not None and occurred_at > _as_aware_utc(
            pev_request.completed_at
        ):
            continue
        matched.append(pev_request.id)
    return matched


async def _linked_pev_request_ids(
    db: AsyncSession, conversation_id: int | None
) -> set[int]:
    """PEV requests this conversation was explicitly opened for."""
    from fleetmule_core.models.pev import (
        PevConversationLink,
        PevRequest,
        PevRequestStatus,
    )

    if conversation_id is None:
        return set()
    result = await db.exec(
        select(PevConversationLink.pev_request_id)
        .join(PevRequest, PevRequest.id == PevConversationLink.pev_request_id)
        .where(
            PevConversationLink.uc_conversation_id == conversation_id,
            PevRequest.status != PevRequestStatus.voided,
        )
    )
    return set(result.all())


async def handle_pev_sms(db: AsyncSession, message: UcMessage) -> bool:
    """Carry an inbound PEV text through to the recruiter's queue.

    Called once an inbound SMS has been persisted. The exchange it belongs to
    is an employer's answer to the PEV request, so it is recorded as one — a
    ``PevResponse`` on the ``sms`` channel, Molly's verdict, and a follow-up
    task whose completion marks the PEV verified — exactly as an emailed reply
    or a call transcript is.

    Only **inbound** texts trigger this. An outbound one is the recruiter
    talking, and re-reading the exchange to discover that the employer still
    has not answered spends a model call to learn nothing.

    Returns whether the text matched any PEV request. Never raises: the message
    is already stored and delivered, and a webhook must not be retried over the
    compliance bookkeeping that follows it.
    """
    if message.message_type != "incoming":
        return False
    # No carrier check: a thread on the shared platform inbox carries none, and
    # an explicit link is what ties it to a PEV. ``match_pev_requests_for_contact``
    # applies the carrier scope to the inferred half only.
    if not _sms_body(message):
        return False

    try:
        pev_request_ids = await match_pev_requests_for_contact(db, message)
        if not pev_request_ids:
            return False
    except Exception:
        logger.exception(
            "pev_sms_match_failed",
            message_id=message.id,
            conversation_id=message.conversation_id,
        )
        return False

    try:
        await _record_sms_verifications(db, message, pev_request_ids)
    except Exception:
        logger.exception(
            "pev_sms_verification_failed",
            message_id=message.id,
            conversation_id=message.conversation_id,
            pev_request_ids=pev_request_ids,
        )
    await refresh_pev_summaries(db, pev_request_ids)
    return True


async def _record_sms_verifications(
    db: AsyncSession,
    message: UcMessage,
    pev_request_ids: list[int],
) -> None:
    """Re-read the whole exchange and record it against each request it answers.

    The thread rather than this one message: an employer's answer arrives in
    pieces, and the verdict is only right when it is formed over all of them.
    """
    from fleetmule_core.services.pev_service import pev_service

    result = await db.exec(
        select(UcMessage)
        .where(
            UcMessage.conversation_id == message.conversation_id,
            UcMessage.channel_type == ChannelType.sms,
        )
        .order_by(UcMessage.created_at.desc())
        .limit(_SMS_THREAD_MESSAGES)
    )
    thread = list(result.all())
    thread.reverse()
    if not thread:
        return

    contact = (
        await UcContact.find(db, message.contact_id) if message.contact_id else None
    )
    record = _to_sms_thread(message.conversation_id, thread, contact)
    thread_text = record.thread_text()
    if not thread_text:
        return

    for pev_request_id in pev_request_ids:
        try:
            await pev_service.record_sms_verification(
                db,
                pev_request_id,
                uc_conversation_id=message.conversation_id,
                thread_text=thread_text,
                last_message_id=message.id,
                contact_name=record.contact_name,
                phone_number=record.phone_number,
                occurred_at=record.occurred_at,
            )
        except Exception:
            logger.exception(
                "pev_sms_verification_failed",
                message_id=message.id,
                pev_request_id=pev_request_id,
            )


# ---------------------------------------------------------------------------
# The rolling summary: render this PEV's whole history, then have core read it
# ---------------------------------------------------------------------------


def _stamp(value: datetime) -> str:
    return _as_aware_utc(value).strftime("%d %b %Y %H:%M UTC")


_CALL_OUTCOMES = {
    "completed": "answered",
    "no-answer": "no answer",
    "busy": "busy",
    "failed": "failed",
    "canceled": "cancelled",
}


async def build_contact_digest(
    db: AsyncSession,
    pev_request,
    *,
    employment=None,
) -> tuple[str, PevContactFacts, bool]:
    """Render one PEV's whole contact history for the summary.

    Returns ``(history_text, facts, has_employer_content)``.

    ``history_text`` is the timeline Molly reads: oldest first, every line
    attributed to the team or the employer, because the verdict turns on telling
    those apart. ``facts`` is the countable shape of the same history, which is
    what the no-model summary is built from. ``has_employer_content`` is what
    decides between them — it is true only when the employer has actually said
    something, so a PEV nobody has answered costs no model call.
    """
    from fleetmule_core.models.pev import (
        PevAttempt,
        PevAttemptMethod,
        PevResponse,
        PevResponseChannel,
        PevScheduledSend,
        PevScheduledSendStatus,
    )

    attempts = list(
        (
            await db.exec(
                select(PevAttempt)
                .where(PevAttempt.pev_request_id == pev_request.id)
                .order_by(PevAttempt.sent_at.asc())
            )
        ).all()
    )
    responses = list(
        (
            await db.exec(
                select(PevResponse)
                .where(PevResponse.pev_request_id == pev_request.id)
                .order_by(PevResponse.received_at.asc())
            )
        ).all()
    )
    pending_schedules = len(
        (
            await db.exec(
                select(PevScheduledSend).where(
                    PevScheduledSend.pev_request_id == pev_request.id,
                    PevScheduledSend.status == PevScheduledSendStatus.pending,
                )
            )
        ).all()
    )

    phone = effective_employer_phone(pev_request, employment)
    history = await load_pev_contact_history(
        db,
        carrier_id=pev_request.client_id,
        scopes=[
            PevCallScope(
                pev_request_id=pev_request.id,
                phone=phone,
                since=pev_request.created_at,
                until=pev_request.completed_at,
            )
        ],
        pinned_messages={
            pev_request.id: {
                r.uc_message_id
                for r in responses
                if r.channel == PevResponseChannel.call and r.uc_message_id
            }
        },
        pinned_conversations={
            pev_request.id: {
                r.uc_conversation_id
                for r in responses
                if r.channel == PevResponseChannel.sms and r.uc_conversation_id
            }
        },
    )
    contact = history.get(pev_request.id) or PevContactHistory()

    facts = PevContactFacts(
        scheduled_pending=pending_schedules,
        has_email_address=bool((pev_request.employer_email or "").strip()),
        has_phone_number=bool(phone),
    )

    # (timestamp, rendered line) so every channel can be merged into one
    # chronological narrative rather than four lists a reader has to interleave.
    lines: list[tuple[datetime, str]] = []

    for attempt in attempts:
        method = getattr(attempt.method, "value", str(attempt.method))
        at = _as_aware_utc(attempt.sent_at)
        if method == PevAttemptMethod.phone_call.value:
            facts.manual_notes += 1
            note = (attempt.note or "").strip()
            lines.append(
                (at, f"[{_stamp(at)}] Team logged a call note: {note or '(no note)'}")
            )
            continue
        if attempt.success:
            facts.emails_sent += 1
            facts.last_email_sent_at = _stamp(at)
            lines.append(
                (
                    at,
                    f"[{_stamp(at)}] Team sent the verification request by email "
                    f"to {attempt.email_sent_to or 'the employer'} ({method}).",
                )
            )
        else:
            facts.emails_failed += 1
            lines.append(
                (
                    at,
                    f"[{_stamp(at)}] Team's email to "
                    f"{attempt.email_sent_to or 'the employer'} failed to send.",
                )
            )

    for record in contact.calls:
        at = record.occurred_at
        facts.calls_placed += 1
        outcome = _CALL_OUTCOMES.get(record.status or "", record.status or "unknown")
        if record.status == "completed":
            facts.calls_answered += 1
        if record.is_voicemail:
            facts.voicemails_left += 1
        facts.last_call_at = _stamp(at)
        facts.last_call_outcome = outcome
        who = (
            "Team called the employer"
            if record.direction == "outbound"
            else ("Employer called in")
        )
        duration = f", {record.duration_seconds}s" if record.duration_seconds else ""
        lines.append((at, f"[{_stamp(at)}] {who} — {outcome}{duration}."))

    for record in contact.sms_threads:
        for message in record.messages:
            if not message.body:
                continue
            if message.direction == "outbound":
                facts.texts_sent += 1
                lines.append(
                    (
                        message.occurred_at,
                        f"[{_stamp(message.occurred_at)}] Team texted: {message.body}",
                    )
                )
            else:
                lines.append(
                    (
                        message.occurred_at,
                        f"[{_stamp(message.occurred_at)}] Employer texted: {message.body}",
                    )
                )

    # What the employer actually said, which is the only thing a verdict may
    # rest on. A call's transcript and a text exchange are already rendered
    # above from the Inbox; this adds emailed replies.
    has_employer_content = False
    for response in responses:
        at = _as_aware_utc(response.received_at)
        body = (response.body_text or "").strip()
        if response.channel == PevResponseChannel.email:
            if body:
                has_employer_content = True
            sender = response.from_email or response.from_name or "the employer"
            lines.append(
                (
                    at,
                    f"[{_stamp(at)}] Employer replied by email ({sender}): "
                    f"{body or '(empty)'}",
                )
            )
        elif response.channel == PevResponseChannel.call and body:
            has_employer_content = True
            lines.append((at, f"[{_stamp(at)}] Transcript of the call:\n{body}"))
        elif response.channel == PevResponseChannel.sms and body:
            has_employer_content = True

    # An inbound text counts as the employer speaking even before the exchange
    # has been recorded as a response row.
    if any(t.inbound_count > 0 for t in contact.sms_threads):
        has_employer_content = True

    lines.sort(key=lambda pair: pair[0])
    return "\n".join(line for _, line in lines), facts, has_employer_content


async def refresh_pev_summary(
    db: AsyncSession,
    pev_request_id: int,
    *,
    force: bool = False,
) -> None:
    """Bring one PEV's rolling summary and task up to date.

    The single entry point every contact surface calls — a send, a reply, a call
    ending (answered or not), a text, a logged note. Cheap to call twice: core
    fingerprints the history it summarised and returns early when nothing moved.

    Never raises. It runs on the back of webhooks and of requests whose real
    work has already committed, and a failure to re-read a summary must not
    fail the send or the message that prompted it.
    """
    from fleetmule_core.models.driver_application import EmploymentHistory
    from fleetmule_core.models.pev import PevRequest
    from fleetmule_core.services.pev_service import pev_service

    try:
        pev_request = await PevRequest.find(db, pev_request_id)
        if pev_request is None:
            return
        employment = (
            await EmploymentHistory.find(db, pev_request.employment_history_id)
            if pev_request.employment_history_id
            else None
        )
        history_text, facts, has_employer_content = await build_contact_digest(
            db, pev_request, employment=employment
        )
        await pev_service.refresh_contact_summary(
            db,
            pev_request_id,
            history_text=history_text,
            facts=facts,
            has_employer_content=has_employer_content,
            force=force,
        )
    except Exception:
        logger.exception(
            "pev_contact_summary_refresh_failed", pev_request_id=pev_request_id
        )


async def refresh_pev_summaries(db: AsyncSession, pev_request_ids: list[int]) -> None:
    """``refresh_pev_summary`` for several requests — one call can answer many."""
    for pev_request_id in dict.fromkeys(pev_request_ids):
        await refresh_pev_summary(db, pev_request_id)


async def handle_pev_call_outcome(db: AsyncSession, message: UcMessage) -> bool:
    """Refresh the PEV summary when a call ends, however it ended.

    The transcript path cannot cover this: a call nobody answered produces no
    recording and therefore no transcript, and "called at 14:05, no answer" is
    exactly what the recruiter needs the summary to say. Called from the
    terminal-status webhook of both providers.
    """
    # Deliberately no carrier check — see ``handle_pev_sms``.
    try:
        pev_request_ids = await match_pev_requests_for_contact(db, message)
    except Exception:
        logger.exception("pev_call_outcome_match_failed", message_id=message.id)
        return False
    if not pev_request_ids:
        return False
    await refresh_pev_summaries(db, pev_request_ids)
    return True


#: Bounded so one beat cannot spend an unbounded number of queries. The digest
#: guard makes each refresh cheap, but building a digest is several reads.
_RECONCILE_LIMIT = 100


async def reconcile_stale_pev_summaries(
    db: AsyncSession,
    *,
    limit: int = _RECONCILE_LIMIT,
) -> int:
    """Refresh summaries left behind by a write that did not call the refresh.

    Two things need this. The retry and scheduled-send passes report counts
    rather than the ids they touched, so there is nothing to refresh by name
    from there. And it is a backstop: the refresh is called from every contact
    surface, and a surface added later that forgets to call it produces a stale
    summary rather than a wrong one, which this then corrects on the next beat.

    "Stale" is deliberately narrow — a live request whose newest attempt is
    newer than its summary. It cannot see a call or a text that landed with no
    attempt row, which is why this is a safety net and not the mechanism.

    Returns how many were refreshed.
    """
    from fleetmule_core.models.pev import PevAttempt, PevRequest, PevRequestStatus

    newest_attempt = (
        select(
            PevAttempt.pev_request_id.label("pev_request_id"),
            sa.func.max(PevAttempt.sent_at).label("last_sent_at"),
        )
        .group_by(PevAttempt.pev_request_id)
        .subquery()
    )

    result = await db.exec(
        select(PevRequest.id)
        .join(
            newest_attempt,
            newest_attempt.c.pev_request_id == PevRequest.id,
        )
        .where(
            PevRequest.status.in_([PevRequestStatus.pending, PevRequestStatus.sent]),
            sa.or_(
                PevRequest.contact_summary_at.is_(None),
                PevRequest.contact_summary_at < newest_attempt.c.last_sent_at,
            ),
        )
        .order_by(PevRequest.id.asc())
        .limit(limit)
    )
    pev_ids = list(result.all())
    for pev_request_id in pev_ids:
        await refresh_pev_summary(db, pev_request_id)
    if pev_ids:
        logger.info("pev_contact_summaries_reconciled", count=len(pev_ids))
    return len(pev_ids)
