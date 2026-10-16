"""One owner per inbox channel identifier, across every carrier.

Inbound mail, SMS, calls and Telegram updates are routed to an inbox by the
identifier they arrive on — the To address, the To number, the chat id. Two
inboxes holding the same identifier means a second carrier receives the
first carrier's messages, so the inbox create and update routes call
:func:`assert_identifiers_available` before saving, the email OAuth callback
refuses a newly granted mailbox through :func:`identifier_held_elsewhere`, and
the primary inbox's startup bootstrap only logs a conflict (its values are
deploy configuration). The inbound lookups resolve through
:func:`first_inbox_where`, which hands a legacy duplicate to its original
holder rather than to whichever row the database returns first.

The check is looser than the inbound match. It compares email ignoring case
and spacing, and a phone number by its digits, so a legacy row stored without
the ``+`` or the country code counts as taken. Inbound email matches the same
way (:func:`inbox_email_matches`); inbound SMS and calls match the stored
number exactly, in E.164 and then as received, so such a row is refused to a
new writer but still does not receive on the number.

There is no unique index behind this (values are stored un-normalised, and
rows written before the check may already collide), so on PostgreSQL the
check takes a transaction-scoped advisory lock: two concurrent saves of the
same number serialise on it until the first one commits.
"""

from __future__ import annotations

from dataclasses import dataclass

import sqlalchemy as sa
import structlog
from fastapi import HTTPException, status
from fleetmule_core.models.uc_inbox import UcInbox
from sqlmodel import select
from sqlmodel.ext.asyncio.session import AsyncSession

from src.services.unifiedchat_service.contact_resolver import (
    normalize_email,
    normalize_phone,
    phone_column_matches,
)

logger = structlog.get_logger(__name__)

# Arbitrary constant naming the advisory lock every identifier check takes.
_IDENTIFIER_LOCK_KEY = 0x55C1_7B0E

_TAKEN_DETAIL = {
    "email": "This email address is already connected to another inbox",
    "phone_number": "This phone number is already connected to another inbox",
    "telegram_id": "This Telegram chat is already connected to another inbox",
}


class InboxIdentifierTaken(HTTPException):
    """409 for an identifier another inbox already holds.

    The detail never names the holder: the caller may not see that carrier.
    """

    def __init__(self, field: str) -> None:
        super().__init__(
            status_code=status.HTTP_409_CONFLICT, detail=_TAKEN_DETAIL[field]
        )
        self.field = field


@dataclass(frozen=True)
class InboxIdentifiers:
    """An inbox's routing identifiers in comparable form."""

    email: str | None
    phone_number: str | None
    telegram_id: str | None


def _normalize_phone_safe(value: str | None) -> str | None:
    try:
        return normalize_phone(value)
    except Exception:  # noqa: BLE001 — a malformed number compares as itself
        return (value or "").strip() or None


_NORMALIZERS = {
    "email": normalize_email,
    "phone_number": _normalize_phone_safe,
    "telegram_id": lambda value: (value or "").strip() or None,
}


def identifiers_of(inbox: UcInbox) -> InboxIdentifiers:
    """Normalised identifiers: email lowercased, phone E.164, chat id stripped."""
    return InboxIdentifiers(
        **{
            field: normalize(getattr(inbox, field))
            for field, normalize in _NORMALIZERS.items()
        }
    )


def _match_condition(field: str, value: str):
    if field == "email":
        return sa.func.lower(sa.func.trim(UcInbox.email)) == value
    if field == "phone_number":
        # Digits, not text: a legacy row stored without the ``+`` or the
        # country code is the same number.
        condition = phone_column_matches(UcInbox.phone_number, value)
        return condition if condition is not None else UcInbox.phone_number == value
    return sa.func.trim(UcInbox.telegram_id) == value


def inbox_email_matches(address: str | None):
    """SQL condition on ``UcInbox``: its email is ``address``, compared as
    :func:`identifier_held_elsewhere` compares it."""
    normalized = normalize_email(address)
    return _match_condition("email", normalized) if normalized else sa.false()


async def identifier_held_elsewhere(
    db: AsyncSession, field: str, value: str | None, *, inbox_id: int | None
) -> bool:
    """Whether an inbox other than ``inbox_id`` holds ``value`` for ``field``.

    Takes the advisory lock (PostgreSQL), held until the caller's transaction
    ends — so the caller must commit the write it is checking for promptly.
    """
    normalized = _NORMALIZERS[field](value)
    if normalized is None:
        return False
    conn = await db.connection()
    if conn.dialect.name == "postgresql":
        await db.exec(sa.select(sa.func.pg_advisory_xact_lock(_IDENTIFIER_LOCK_KEY)))
    stmt = select(UcInbox.id).where(_match_condition(field, normalized))
    if inbox_id is not None:
        stmt = stmt.where(UcInbox.id != inbox_id)
    # The caller's pending edits to the inbox stay unflushed: a refusal must
    # leave nothing of them in the transaction.
    with db.no_autoflush:
        return (await db.exec(stmt.limit(1))).first() is not None


async def find_identifier_conflict(
    db: AsyncSession,
    inbox: UcInbox,
    *,
    before: InboxIdentifiers | None = None,
) -> str | None:
    """Return the first identifier field of ``inbox`` another inbox holds.

    Only identifiers that differ from ``before`` (the values the row was
    loaded with; ``None`` for a new inbox) are checked, so an inbox that
    already shared a value before this check existed can still be renamed or
    have the duplicate removed — the edit that fixes it must stay saveable.
    """
    current = identifiers_of(inbox)
    for field in _NORMALIZERS:
        value = getattr(current, field)
        if value is None or (before is not None and getattr(before, field) == value):
            continue
        if await identifier_held_elsewhere(db, field, value, inbox_id=inbox.id):
            return field
    return None


async def assert_identifiers_available(
    db: AsyncSession,
    inbox: UcInbox,
    *,
    before: InboxIdentifiers | None = None,
) -> None:
    """Raise :class:`InboxIdentifierTaken` (409) when another inbox holds one
    of ``inbox``'s changed identifiers. See :func:`find_identifier_conflict`.
    """
    field = await find_identifier_conflict(db, inbox, before=before)
    if field is not None:
        logger.info(
            "uc_inbox_identifier_taken",
            inbox_id=inbox.id,
            carrier_id=inbox.carrier_id,
            field=field,
        )
        raise InboxIdentifierTaken(field)


async def first_inbox_where(db: AsyncSession, *conditions) -> UcInbox | None:
    """The oldest inbox matching ``conditions``, warning when it is not alone.

    Inbound routing: the original holder of an identifier keeps receiving on
    it even if a later inbox was saved with the same value before
    :func:`assert_identifiers_available` existed.
    """
    rows = (
        await db.exec(
            select(UcInbox).where(*conditions).order_by(UcInbox.id.asc()).limit(2)
        )
    ).all()
    if len(rows) > 1:
        logger.warning(
            "uc_inbox_identifier_ambiguous",
            inbox_ids=[row.id for row in rows],
        )
    return rows[0] if rows else None
