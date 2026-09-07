"""Actor attribution and the activity feed for incidents & case matters.

Two concerns, kept together because they are two views of the same fact —
"who did what, when":

* **Attribution** — stamping ``created_by_*`` / ``updated_by_*`` on the
  incident so the list page can render it without a join. ``updated_by_*`` is
  refreshed by mutations on the incident *and* on its children (notes,
  attachments, adjusters, case matters), because "who touched this last" is
  the question the column is actually asked.
* **Activity feed** — a normalized, newest-first merge of the two stores that
  already hold the history: the audit trail (``audit_logs``, anchored to the
  incident by this module's :func:`record`) and the case-matter timeline
  (``claim_events``, written by the claim pipeline and by Molly's autopilot).

Molly's autopilot ledger (``autopilot_action_events``) is deliberately *not* a
third source: everything it does to an incident already lands in one of the
two above, and folding it in would double-report the same action under two
different phrasings.

This module lives at ``src/services/`` rather than inside ``src/services/
autopilot/`` because both the HTTP endpoints and the autopilot write through
it — a shared helper parked inside one of its callers is a helper the other
caller has to reach into.
"""

from __future__ import annotations

from datetime import UTC, datetime
from decimal import Decimal
from enum import Enum
from typing import Any

import structlog
from fleetmule_core.models.audit_log import AuditLog
from fleetmule_core.models.incident import (
    ClaimEvent,
    ClaimEventType,
    Incident,
    IncidentActorKind,
    IncidentClaim,
)
from fleetmule_core.models.user import User
from sqlalchemy.ext.asyncio import AsyncSession
from sqlmodel import col, select

from src.schemas.incident import IncidentActivityRead

#: Display name stamped on everything Molly writes. Identical to the name the
#: claim pipeline already puts on ``claim_events.actor_name`` so the merged
#: feed reads as one voice rather than two spellings of the same actor.
AI_ACTOR_NAME = "Molly (AI Assistant)"

#: The audit trail is keyed on the incident, never on a child row — a note or
#: an attachment is an event *on* the incident, and anchoring it anywhere else
#: would scatter the incident's history across target types.
TARGET_TYPE = "incident"

#: Per-source row cap. An incident's history is bounded in practice (tens of
#: entries, low hundreds for a litigated matter), so the feed is assembled in
#: memory; the cap is a backstop, not a paging mechanism.
_SOURCE_CAP = 500


# ──────────────────────────────────────────────────────────────────
# Attribution
# ──────────────────────────────────────────────────────────────────


def actor_display_name(user: User | None) -> str:
    """Human-readable name for an actor, falling back to email then a label."""
    if user is None:
        return AI_ACTOR_NAME
    name = " ".join(p for p in (user.first_name, user.last_name) if p).strip()
    return name or (user.email or "User")


def stamp_created(incident: Incident, actor: User | None) -> None:
    """Record who opened the incident. ``None`` means Molly."""
    incident.created_by_id = actor.id if actor else None
    incident.created_by_name = actor_display_name(actor)
    incident.created_by_kind = (
        IncidentActorKind.user if actor else IncidentActorKind.molly
    )


def stamp_updated(incident: Incident, actor: User | None) -> None:
    """Record who last touched the incident. ``None`` means Molly."""
    incident.updated_by_id = actor.id if actor else None
    incident.updated_by_name = actor_display_name(actor)
    incident.updated_by_kind = (
        IncidentActorKind.user if actor else IncidentActorKind.molly
    )


# ──────────────────────────────────────────────────────────────────
# Writing
# ──────────────────────────────────────────────────────────────────


def _jsonable(value: Any) -> Any:
    """Coerce a model value into something the JSON metadata column accepts."""
    if isinstance(value, Enum):
        return value.value
    if isinstance(value, datetime):
        return value.isoformat()
    if isinstance(value, Decimal):
        return str(value)
    if isinstance(value, (list, tuple)):
        return [_jsonable(v) for v in value]
    if isinstance(value, dict):
        return {k: _jsonable(v) for k, v in value.items()}
    if value is None or isinstance(value, (str, int, float, bool)):
        return value
    return str(value)


def diff(entity: Any, payload: dict[str, Any]) -> dict[str, dict[str, Any]]:
    """Return ``{field: {"from": old, "to": new}}`` for values that changed.

    Called *before* the payload is applied, so ``entity`` still holds the old
    values. Fields whose value is unchanged are dropped — an audit entry
    listing twenty untouched fields hides the one that moved.
    """
    changes: dict[str, dict[str, Any]] = {}
    for field, new_value in payload.items():
        if not hasattr(entity, field):
            continue
        old_value = getattr(entity, field)
        if old_value == new_value:
            continue
        changes[field] = {"from": _jsonable(old_value), "to": _jsonable(new_value)}
    return changes


async def record(
    db: AsyncSession,
    *,
    incident: Incident,
    actor: User | None,
    action: str,
    changes: dict[str, Any] | None = None,
    claim_id: int | None = None,
    label: str | None = None,
    metadata: dict[str, Any] | None = None,
    commit: bool = True,
) -> AuditLog:
    """Append one entry to the incident's audit trail.

    Mirrors ``audit_service.record`` but pins ``target_type``/``target_id`` to
    the incident and carries the incident-specific payload the activity tab
    renders. ``actor=None`` means Molly.

    ``commit`` exists for the autopilot: it writes several rows inside one
    transaction, and committing the audit entry mid-flow would leave a
    half-applied incident behind if a later step failed. Request handlers
    commit their own work first and then let this commit.
    """
    kind = IncidentActorKind.user if actor else IncidentActorKind.molly
    payload: dict[str, Any] = {
        "actor_kind": kind.value,
        "source": "incident_activity",
    }
    if changes:
        payload["changes"] = changes
    if claim_id is not None:
        payload["claim_id"] = claim_id
    if label:
        payload["label"] = label
    if metadata:
        payload.update(_jsonable(metadata))

    entry = AuditLog(
        client_id=incident.client_id,
        actor_user_id=actor.id if actor else None,
        actor_name=actor_display_name(actor),
        action=action,
        target_type=TARGET_TYPE,
        target_id=str(incident.id),
        metadata_=payload,
    )
    db.add(entry)
    await db.flush()
    if commit:
        await db.commit()
    # Suppresses AuditMiddleware's generic fallback entry for this request, so
    # the trail carries this row rather than a second one attributed to an
    # email address and titled by URL shape.
    structlog.contextvars.bind_contextvars(_audit_recorded=True)
    return entry


async def touch(
    db: AsyncSession,
    *,
    incident: Incident,
    actor: User | None,
    action: str,
    changes: dict[str, Any] | None = None,
    claim_id: int | None = None,
    label: str | None = None,
    metadata: dict[str, Any] | None = None,
    commit: bool = True,
) -> None:
    """Stamp ``updated_by_*`` on the incident and log the action in one step.

    Every child-entity mutation goes through here so the two never drift — an
    activity entry with no matching "last touched by" is the bug this exists
    to prevent.
    """
    stamp_updated(incident, actor)
    db.add(incident)
    await db.flush()
    await record(
        db,
        incident=incident,
        actor=actor,
        action=action,
        changes=changes,
        claim_id=claim_id,
        label=label,
        metadata=metadata,
        commit=commit,
    )


# ──────────────────────────────────────────────────────────────────
# Reading
# ──────────────────────────────────────────────────────────────────

_ACTION_SUMMARIES: dict[str, str] = {
    "incident.created": "Opened the incident",
    "incident.updated": "Updated incident details",
    "incident.resolved": "Marked the incident resolved",
    "incident.reopened": "Reopened the incident",
    "incident.deleted": "Deleted the incident",
    "incident.note_added": "Added a note",
    "incident.note_updated": "Edited a note",
    "incident.note_deleted": "Deleted a note",
    "incident.attachment_uploaded": "Uploaded an attachment",
    "incident.attachment_updated": "Renamed an attachment",
    "incident.attachment_deleted": "Deleted an attachment",
    "incident.adjuster_added": "Added an adjuster",
    "incident.adjuster_updated": "Updated an adjuster",
    "incident.adjuster_deleted": "Removed an adjuster",
    "incident.claim_added": "Opened a case matter",
    "incident.claim_updated": "Updated a case matter",
    "incident.claim_deleted": "Deleted a case matter",
    "incident.claim_event_deleted": "Deleted a timeline entry",
    "incident.stakeholder_added": "Added a stakeholder",
    "incident.stakeholder_updated": "Updated a stakeholder",
    "incident.stakeholder_deleted": "Removed a stakeholder",
    "incident.estimate_added": "Recorded an estimate",
    "incident.estimate_updated": "Updated an estimate",
    "incident.estimate_deleted": "Removed an estimate",
    "incident.vehicles_replaced": "Updated the vehicles on the incident",
}

_CLAIM_EVENT_SUMMARIES: dict[ClaimEventType, str] = {
    ClaimEventType.call_logged: "Logged a call",
    ClaimEventType.email_sent: "Sent an email",
    ClaimEventType.email_received: "Received an email",
    ClaimEventType.document_received: "Received a document",
    ClaimEventType.document_sent: "Sent a document",
    ClaimEventType.estimate_recorded: "Recorded an estimate",
    ClaimEventType.payment_made: "Recorded a payment made",
    ClaimEventType.payment_received: "Recorded a payment received",
    ClaimEventType.stage_advanced: "Advanced the case matter",
    ClaimEventType.stage_reverted: "Moved the case matter back a step",
    ClaimEventType.liability_set: "Set liability",
    ClaimEventType.internal_note: "Added an internal note",
    ClaimEventType.followup_created: "Created a follow-up",
    ClaimEventType.followup_completed: "Completed a follow-up",
    ClaimEventType.incident_summary: "Summarized the incident",
    ClaimEventType.driver_contact: "Contacted the driver",
}


def _enum_value(value: Any) -> Any:
    return value.value if isinstance(value, Enum) else value


def _claim_label(claim: IncidentClaim) -> str:
    return claim.claim_number or claim.claim_type or f"Case matter #{claim.id}"


def _as_utc(value: datetime | None) -> datetime:
    """Normalize to an aware UTC datetime so the two sources sort together.

    SQLite hands back naive datetimes for timezone-aware columns; comparing
    those to Postgres' aware ones raises rather than mis-sorting, so the
    coercion is load-bearing in tests as well as in production.
    """
    if value is None:
        return datetime.min.replace(tzinfo=UTC)
    return value if value.tzinfo is not None else value.replace(tzinfo=UTC)


def _audit_to_activity(
    entry: AuditLog, claim_labels: dict[int, str]
) -> IncidentActivityRead:
    meta = dict(entry.metadata_ or {})
    changes = meta.pop("changes", None) or {}
    raw_kind = meta.pop("actor_kind", None)
    claim_id = meta.pop("claim_id", None)
    label = meta.pop("label", None)

    try:
        kind = IncidentActorKind(raw_kind) if raw_kind else None
    except ValueError:
        kind = None
    if kind is None:
        # Entries written by AuditMiddleware (or by any pre-existing row)
        # carry no kind; a resolved actor id is the only reliable signal left.
        kind = (
            IncidentActorKind.user if entry.actor_user_id else IncidentActorKind.system
        )

    summary = _ACTION_SUMMARIES.get(entry.action, entry.action.replace("_", " "))
    if label:
        summary = f"{summary} — {label}"

    return IncidentActivityRead(
        id=f"audit:{entry.id}",
        source="audit",
        action=entry.action,
        summary=summary,
        occurred_at=_as_utc(entry.created_at),
        actor_kind=kind,
        actor_id=entry.actor_user_id,
        actor_name=entry.actor_name,
        claim_id=claim_id,
        claim_label=claim_labels.get(claim_id) if claim_id else None,
        changes=changes if isinstance(changes, dict) else {},
        metadata_=meta,
    )


def _claim_event_to_activity(
    event: ClaimEvent, claim_labels: dict[int, str]
) -> IncidentActivityRead:
    event_type = event.event_type
    summary = _CLAIM_EVENT_SUMMARIES.get(
        event_type, str(_enum_value(event_type)).replace("_", " ").capitalize()
    )
    if event.actor_id is None and event.actor_name == AI_ACTOR_NAME:
        kind = IncidentActorKind.molly
    elif event.actor_id is not None:
        kind = IncidentActorKind.user
    else:
        kind = IncidentActorKind.system

    return IncidentActivityRead(
        id=f"claim_event:{event.id}",
        source="claim_event",
        action=f"claim.{_enum_value(event_type)}",
        summary=summary,
        occurred_at=_as_utc(event.occurred_at),
        actor_kind=kind,
        actor_id=event.actor_id,
        actor_name=event.actor_name,
        claim_id=event.claim_id,
        claim_label=claim_labels.get(event.claim_id),
        changes={},
        metadata_={
            k: v
            for k, v in {
                "body": event.body,
                **(event.payload or {}),
            }.items()
            if v is not None
        },
    )


async def list_activity(
    db: AsyncSession,
    *,
    client_id: int,
    incident_id: int,
    limit: int = 50,
    offset: int = 0,
) -> tuple[list[IncidentActivityRead], int]:
    """Return one page of the incident's merged activity feed, newest first.

    The two sources are merged in memory rather than in SQL: they share no
    columns worth a UNION, and an incident's history is small enough that
    sorting it in Python costs less than the query that would avoid it.
    ``total`` is the merged count subject to :data:`_SOURCE_CAP` per source.
    """
    claims = (
        await db.exec(
            select(IncidentClaim).where(IncidentClaim.incident_id == incident_id)
        )
    ).all()
    claim_labels = {c.id: _claim_label(c) for c in claims if c.id is not None}

    audit_rows = (
        await db.exec(
            select(AuditLog)
            .where(
                AuditLog.client_id == client_id,
                AuditLog.target_type == TARGET_TYPE,
                AuditLog.target_id == str(incident_id),
            )
            .order_by(col(AuditLog.created_at).desc())
            .limit(_SOURCE_CAP)
        )
    ).all()

    event_rows = []
    if claim_labels:
        event_rows = (
            await db.exec(
                select(ClaimEvent)
                .where(col(ClaimEvent.claim_id).in_(list(claim_labels)))
                .order_by(col(ClaimEvent.occurred_at).desc())
                .limit(_SOURCE_CAP)
            )
        ).all()

    merged = [_audit_to_activity(a, claim_labels) for a in audit_rows]
    merged += [_claim_event_to_activity(e, claim_labels) for e in event_rows]
    merged.sort(key=lambda item: item.occurred_at, reverse=True)

    return merged[offset : offset + limit], len(merged)
