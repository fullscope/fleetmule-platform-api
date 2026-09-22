"""What a compliance reminder has to say on the run it fires.

The catalog in ``fleetmule_core.constants.compliance_reminders`` says *what* a
carrier is reminded about and the arithmetic beside it says *when*. This says
what the message contains, and the two kinds of preset differ in the one way
that matters here:

* A **calendar** preset always has something to say. Its deadline is on the
  calendar whether or not the carrier holds any particular record, so the
  message is the deadline and how far off it is, and every firing sends.
* An **expiry-backed** preset has something to say only when a record is
  actually inside its window, and *nothing* is the common case. It sends
  nothing then — the same rule the daily brief follows, and for the same
  reason: a recurring message that arrives whether or not it has news is one
  people stop opening, and by the time it matters it has become background.

Everything here reads; nothing writes. The handler owns the run row and the
delivery, so a sweep that raises leaves no half-sent reminder behind.
"""

from __future__ import annotations

from datetime import UTC, datetime, timedelta
from typing import Any

from fleetmule_core.constants.compliance_reminders import CompliancePreset
from fleetmule_core.constants.required_documents import normalize_doc_type
from fleetmule_core.models.document import DocumentStatus, EntityDocument
from fleetmule_core.models.permit import VehiclePermit
from fleetmule_core.services.compliance_reminder_service import (
    reminder_dedup_key,
    reported_due_at,
)
from sqlalchemy import func
from sqlalchemy.ext.asyncio import AsyncSession
from sqlmodel import select

#: How many expiring records a message names before it stops listing them.
#:
#: The count above the list stays the true total, so a carrier with sixty
#: expiring policies is told sixty rather than ten — see the ``shown``/``total``
#: split in the output data. Truncating without saying so is the failure this
#: exists to avoid: a reader who cannot tell a partial list from a complete one
#: treats it as complete.
MAX_LISTED = 10


def _as_utc(value: datetime) -> datetime:
    """SQLite hands back naive datetimes where PostgreSQL hands back aware ones.

    These become the operands of a subtraction against ``now``, where the two
    raise rather than merely disagree.
    """
    return value.replace(tzinfo=UTC) if value.tzinfo is None else value.astimezone(UTC)


def _days_out(when: datetime, now: datetime) -> int:
    """Whole days from *now* to *when*, floored at zero.

    Counted on dates rather than on the elapsed interval: "expires in 1 day"
    should mean tomorrow, not "in 25 hours".
    """
    return max((_as_utc(when).date() - now.astimezone(UTC).date()).days, 0)


def _due_phrase(days: int) -> str:
    if days == 0:
        return "today"
    if days == 1:
        return "tomorrow"
    return f"in {days} days"


async def _expiring_documents(
    db: AsyncSession,
    *,
    client_id: int,
    document_types: tuple[str, ...],
    within_days: int,
    now: datetime,
) -> list[tuple[str, datetime]]:
    """This carrier's documents of *document_types* expiring inside the window.

    Compared as ``lower(trim(...))`` against ``normalize_doc_type`` of each
    wanted type, which is exactly how ``compliance_service`` matches this
    column — free text that several writers fill, so a certificate stored with
    different casing or padding is the same slot and has to be found by the
    same rule. A second, stricter comparison here would be a preset that
    silently watches fewer documents than its description claims.

    That pair normalises case and surrounding whitespace and *not* internal
    runs, which the Python-side normaliser does collapse. The asymmetry is the
    existing behaviour rather than a choice made here: portable SQL has no
    whitespace-collapsing function, and matching the neighbouring reader
    matters more than closing a gap on one side only — a preset that found a
    document the compliance scan does not would report cover the alerts say is
    missing.

    Rejected documents are excluded for the reason the compliance scan excludes
    them: a rejected certificate is not the carrier's cover, so its expiry date
    is not the date anybody should be reminded of.
    """
    if not document_types:
        return []

    # Not a COUNT plus a LIMIT, deliberately: the message needs both the true
    # total and the earliest few, and the row set is bounded by one carrier's
    # documents of a handful of types inside a window of at most a year — a
    # fleet's worth, not a platform's. Only two columns are selected rather
    # than whole ORM objects, and this runs on a worker rather than in a
    # request. The permit branch could not be bounded here anyway without
    # changing a service another sweep shares.
    cutoff = now + timedelta(days=within_days)
    wanted = {normalize_doc_type(t) for t in document_types}
    rows = (
        await db.exec(
            select(EntityDocument.document_type, EntityDocument.expiry_date)
            .where(
                EntityDocument.client_id == client_id,
                EntityDocument.expiry_date.is_not(None),
                EntityDocument.expiry_date <= cutoff,
                EntityDocument.expiry_date >= now,
                EntityDocument.status != DocumentStatus.rejected,
                func.lower(func.trim(EntityDocument.document_type)).in_(wanted),
            )
            .order_by(EntityDocument.expiry_date.asc())
        )
    ).all()
    return [(doc_type, expiry) for doc_type, expiry in rows]


async def _expiring_permits(
    db: AsyncSession, *, client_id: int, within_days: int
) -> list[tuple[str, datetime]]:
    """This carrier's permits approaching renewal.

    Goes through ``permit_renewal_service`` rather than querying
    ``vehicle_permits`` here, so "which permits are coming up for renewal" has
    one definition — that function already excludes the statuses a renewal does
    not apply to, and a second copy of the predicate would drift the first time
    a status is added.

    Takes no *now*, and that is why it is a separate function: the scan reads
    the wall clock itself, so this is the one branch a caller's injected
    instant does not reach. In production the two are the same instant — the
    handler passes ``datetime.now(UTC)`` — but a test that freezes time gets
    rows chosen against the real clock and rendered against the frozen one, so
    the permit tests use the real clock rather than pretending otherwise.
    """
    from src.services.permit_renewal_service import scan_upcoming_renewals

    permits: list[VehiclePermit] = await scan_upcoming_renewals(
        db, days_ahead=within_days, client_id=client_id
    )
    return [
        (str(permit.permit_type), permit.renewal_due_at)
        for permit in permits
        if permit.renewal_due_at is not None
    ]


def _skip(preset: CompliancePreset, reason: str, text: str) -> dict[str, Any]:
    """A reminder that decided not to send, and why.

    The run is still recorded — an operator asking "did the insurance reminder
    run last week" needs an answer other than silence — but nothing is
    delivered, and no dedup key is claimed. Claiming one on a skip would be the
    worse bug: nothing releases it, so the next sweep inside the same period
    would find the key taken and stay quiet on the week a policy *did* enter
    the window.
    """
    return {
        "output_text": text,
        "output_data": {"preset_id": preset.preset_id, "skipped": reason},
        "skip_delivery": True,
    }


async def build_reminder(
    db: AsyncSession,
    *,
    preset: CompliancePreset,
    client_id: int,
    lead_days: int,
    now: datetime,
) -> dict[str, Any]:
    """The handler's result for one firing of one preset.

    Returns the ``automation_runner`` contract: ``output_text``,
    ``output_data``, and either ``skip_delivery`` or a
    ``notification_dedup_key`` naming the period of the *deadline* this send is
    about, so a re-queued run for the same obligation adds no second message.

    The deadline's period rather than the send's, which are the same only while
    the lead stays inside one period: at a 30-day lead two IFTA sends fall in
    ``Q1`` for two different returns, and a dedup key is never released.
    """
    if preset.is_calendar:
        # ``lead_days`` goes through: the deadline a send is about is the one
        # paired with it at *this carrier's* lead, and asking without it would
        # answer from the preset's default for a carrier that changed it.
        return _calendar_reminder(
            preset, client_id=client_id, lead_days=lead_days, now=now
        )
    return await _expiry_reminder(
        db, preset=preset, client_id=client_id, lead_days=lead_days, now=now
    )


def _calendar_reminder(
    preset: CompliancePreset, *, client_id: int, lead_days: int, now: datetime
) -> dict[str, Any]:
    # ``reported_due_at``, not ``next_due_at``: the deadline this send was
    # *scheduled from*, which is the one paired with it in the same walk. The
    # scheduling question asked freshly from now is a different deadline
    # wherever the lead crosses a period boundary — and on a preset with no
    # lead it names next quarter, three months wrong in a message about a
    # filing date.
    due = reported_due_at(preset, now=now, lead_days=lead_days)
    if due is None:
        # Unreachable for a shipped preset — a calendar cadence always has a
        # deadline on or after today — so this is a guard rather than a branch,
        # and it skips rather than sending a message with a blank date in it.
        return _skip(
            preset, "no_due_date", f"{preset.name}: no upcoming deadline to report."
        )

    days = _days_out(due, now)
    return {
        "output_text": (
            f"{preset.name} is due {_due_phrase(days)} ({due.date().isoformat()})."
        ),
        "output_data": {
            "preset_id": preset.preset_id,
            "due_date": due.date().isoformat(),
            "days_until_due": days,
        },
        # Keyed on the *deadline*, not the send. Two sends for different
        # obligations can fall in one calendar period once a lead crosses a
        # boundary, and a dedup key is never released — so the second would be
        # swallowed for that carrier for good.
        "notification_dedup_key": reminder_dedup_key(
            preset, client_id=client_id, at=now, due=due
        ),
    }


async def _expiry_reminder(
    db: AsyncSession,
    *,
    preset: CompliancePreset,
    client_id: int,
    lead_days: int,
    now: datetime,
) -> dict[str, Any]:
    if preset.expiry_source == "permit":
        found = await _expiring_permits(db, client_id=client_id, within_days=lead_days)
    else:
        found = await _expiring_documents(
            db,
            client_id=client_id,
            document_types=preset.document_types,
            within_days=lead_days,
            now=now,
        )

    if not found:
        return _skip(
            preset,
            "nothing_expiring",
            f"{preset.name}: nothing inside the {lead_days}-day window.",
        )

    lines = [
        f"- {label} — expires {_due_phrase(_days_out(when, now))} "
        f"({_as_utc(when).date().isoformat()})"
        for label, when in found[:MAX_LISTED]
    ]
    header = (
        f"{preset.name}: {len(found)} "
        f"{'item' if len(found) == 1 else 'items'} "
        f"within {lead_days} days."
    )
    if len(found) > MAX_LISTED:
        # Said in the message rather than only in the data, because the message
        # is what a person reads and a truncated list they cannot tell apart
        # from a complete one is worse than no list.
        lines.append(f"- …and {len(found) - MAX_LISTED} more.")

    return {
        "output_text": "\n".join([header, *lines]),
        "output_data": {
            "preset_id": preset.preset_id,
            "total": len(found),
            "shown": min(len(found), MAX_LISTED),
            "window_days": lead_days,
        },
        "notification_dedup_key": reminder_dedup_key(
            preset, client_id=client_id, at=now
        ),
    }
