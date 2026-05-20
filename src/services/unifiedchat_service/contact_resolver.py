"""Carrier-scoped lookup of UcContact by any of (email, phone, telegram_id).

The invariant: for a given carrier_id there is at most one contact per
(email OR phone) match. When carrier_id is None the default is guest-only
scope; pass ``global_lookup=True`` from inbound webhook paths landing on the
platform primary inbox so a carrier-claimed contact can be reused and
``resolve_record_inbox`` can route the conversation to that carrier's inbox.

Lives outside ``builders/`` because three siblings call it (the inbox builder,
the conversation-start endpoint, and the contact-create endpoint).
"""

from __future__ import annotations

import sqlalchemy as sa
from fleetmule_core.integrations.sms.base import BaseSmsService
from fleetmule_core.models.uc_contact import UcContact
from sqlmodel import select
from sqlmodel.ext.asyncio.session import AsyncSession


def normalize_phone(phone: str | None) -> str | None:
    if not phone:
        return None
    stripped = phone.strip()
    if not stripped:
        return None
    return BaseSmsService.format_phone_number(stripped)


def normalize_email(email: str | None) -> str | None:
    if not email:
        return None
    stripped = email.strip().lower()
    return stripped or None


async def find_contact_for_carrier(
    db: AsyncSession,
    *,
    carrier_id: int | None,
    email: str | None = None,
    phone_number: str | None = None,
    telegram_id: str | None = None,
    global_lookup: bool = False,
) -> UcContact | None:
    """Return one contact matching any of (email, phone_number, telegram_id),
    scoped to ``carrier_id``. When ``carrier_id`` is None the search is scoped
    to carrier-less (guest) contacts unless ``global_lookup=True``.

    ``global_lookup`` is used by inbound webhook handlers landing on the
    platform primary inbox: when a contact with the same phone/email is
    already claimed by a carrier, we want to reuse that row (and let
    ``resolve_record_inbox`` redirect the conversation to that carrier's
    inbox) instead of creating a fresh guest. The flag has no effect when
    ``carrier_id`` is set — carrier-scoped lookups stay isolated.

    Phone input is normalized to E.164 defensively so callers that forget to
    normalize still get a correct match. Email is matched case-insensitively.

    If multiple rows match (legacy duplicates predating this invariant), the
    oldest is returned so behavior is deterministic and merges stay stable.
    """
    norm_phone = normalize_phone(phone_number)
    norm_email = normalize_email(email)
    telegram = (telegram_id or "").strip() or None

    conditions = []
    if norm_email:
        conditions.append(sa.func.lower(UcContact.email) == norm_email)
    if norm_phone:
        conditions.append(UcContact.phone_number == norm_phone)
    if telegram:
        conditions.append(UcContact.telegram_id == telegram)
    if not conditions:
        return None

    stmt = select(UcContact).where(sa.or_(*conditions))
    if carrier_id is None:
        if not global_lookup:
            stmt = stmt.where(UcContact.carrier_id.is_(None))
    else:
        stmt = stmt.where(UcContact.carrier_id == carrier_id)
    stmt = stmt.order_by(UcContact.created_at.asc(), UcContact.id.asc()).limit(1)

    result = await db.exec(stmt)
    return result.first()


async def find_driver_contact_for_carrier(
    db: AsyncSession,
    *,
    carrier_id: int,
    driver_id: int,
) -> UcContact | None:
    """Return the existing contact for ``driver_id`` under ``carrier_id``,
    if any. Used by the admin create-contact path to dedupe driver assignments.
    """
    stmt = (
        select(UcContact)
        .where(
            UcContact.carrier_id == carrier_id,
            UcContact.driver_id == driver_id,
        )
        .order_by(UcContact.created_at.asc(), UcContact.id.asc())
        .limit(1)
    )
    result = await db.exec(stmt)
    return result.first()
