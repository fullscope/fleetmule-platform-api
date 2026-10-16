"""Carrier-scoped lookup of UcContact by any of (email, phone, telegram_id).

The invariant: for a given carrier_id there is at most one contact per
(email OR phone) match. When carrier_id is None the default is guest-only
scope; pass ``global_lookup=True`` from inbound webhook paths landing on the
platform primary inbox so a carrier-claimed contact can be reused and
``resolve_record_inbox`` can route the conversation to that carrier's inbox.

Lives outside ``builders/`` because its callers are spread across the package:
the inbox builder, the conversation-start and contact endpoints, chains
outreach, and the SMS send services (for the number a reply goes to).
"""

from __future__ import annotations

from collections.abc import Iterable

import sqlalchemy as sa
import structlog
from fleetmule_core.integrations.sms.base import BaseSmsService
from fleetmule_core.models.driver import Driver, DriverStatus
from fleetmule_core.models.uc_contact import UcContact
from fleetmule_core.models.uc_contact_inbox import UcContactInbox
from sqlmodel import select
from sqlmodel.ext.asyncio.session import AsyncSession

logger = structlog.get_logger(__name__)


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


# Separators an admin might type into a free-text phone field. Stripped from
# both sides before comparing, so "(347) 968-2822" and "+13479682822" meet.
_PHONE_SEPARATORS = ("+", "-", "(", ")", " ", ".", "/", "\u00a0")


def digits_only(column):
    """Portable digits-only SQL expression for a free-text phone column.

    Nested ``replace()`` rather than ``regexp_replace`` because the test suite
    runs on SQLite and only Postgres has the latter. Anything outside the
    separator set simply fails to match, which is today's behavior anyway.
    """
    expr = column
    for char in _PHONE_SEPARATORS:
        expr = sa.func.replace(expr, char, "")
    return expr


def phone_match_digits(phone: str | None) -> set[str]:
    """Digit strings that all denote the same number as ``phone``.

    ``UcContact.phone_number`` is E.164 (``+13479682822``) while ``Driver.phone``
    is whatever an admin typed — in practice usually the bare national number
    (``3479682822``). A NANP number therefore yields both forms, with and
    without its ``1`` country code, so the two representations match. A
    non-NANP number yields its digits alone: stripping a leading digit from an
    international number would match a different subscriber.
    """
    normalized = normalize_phone(phone)
    if not normalized:
        return set()
    digits = normalized.lstrip("+")
    if not digits.isdigit():
        return set()

    variants = {digits}
    if len(digits) == 11 and digits.startswith("1"):
        variants.add(digits[1:])
    elif len(digits) == 10:
        variants.add(f"1{digits}")
    return variants


def phone_column_matches(column, phone: str | None):
    """SQL condition asserting ``column`` holds the same number as ``phone``.

    Both sides reduce to digits and a NANP number matches with or without its
    country code, so an E.164 value finds a row stored as the national number
    and the reverse. Returns None when ``phone`` carries no usable digits, so
    callers can drop the phone branch rather than match everything.
    """
    normalized = normalize_phone(phone)
    digits = phone_match_digits(normalized)
    if not digits:
        return None
    return sa.or_(column == normalized, digits_only(column).in_(digits))


#: How many ``merged_into_driver_id`` hops are followed. The merge keeps the
#: chain one hop long; this only bounds a chain written some other way.
_MAX_MERGE_HOPS = 10


async def _merge_survivor(
    db: AsyncSession, driver: Driver, carrier_id: int
) -> Driver | None:
    """The record ``driver`` was merged into, followed to the end; else itself.

    None for a chain that loops, runs past :data:`_MAX_MERGE_HOPS`, leaves
    ``carrier_id``, or names a driver that no longer exists: no record there
    can be said to be this person.
    """
    seen = {driver.id}
    current = driver
    while current.merged_into_driver_id is not None:
        next_id = current.merged_into_driver_id
        if next_id in seen or len(seen) > _MAX_MERGE_HOPS:
            logger.warning(
                "driver_merge_chain_unresolved",
                driver_id=driver.id,
                chain=sorted(seen),
            )
            return None
        seen.add(next_id)
        survivor = await db.get(Driver, next_id)
        if survivor is None or survivor.client_id != carrier_id:
            return None
        current = survivor
    return current


async def find_driver_for_phone(
    db: AsyncSession,
    *,
    carrier_id: int,
    phone_number: str | None,
) -> Driver | None:
    """Return ``carrier_id``'s driver reachable at ``phone_number``, or None.

    Matches on digits so the country code cannot cause a miss: an inbound SMS
    arrives as ``+13479682822`` while the driver row holds ``3479682822``, and
    those are one person.

    A driver still on the roster outranks an archived one on the same number: a
    rehire leaves the old archived row beside the new one, and reading that pair
    as ambiguous would refuse to link the person who just texted in. When only
    archived rows match the link is still made — the person is still that
    person, and declining would turn a former driver into a stranger.

    A driver merged into another stands for the one it was merged into: the
    merge archives the duplicate with its own phone still on it, and linking
    the contact there would hang the conversation on a record nobody opens. A
    duplicate and its survivor on one number are one match.

    Returns None when more than one driver of the winning tier matches. Two
    drivers on one phone is a data question, and picking one would silently
    attribute the conversation — along with every AI summary and call action
    that reads ``contact.driver_id`` — to the wrong person.
    """
    candidates = phone_match_digits(phone_number)
    if not candidates:
        return None

    # Unbounded on purpose: a phone match returns a handful of rows at most,
    # and the roster preference has to see every one of them to apply.
    stmt = (
        select(Driver)
        .where(
            Driver.client_id == carrier_id,
            Driver.phone.is_not(None),
            digits_only(Driver.phone).in_(candidates),
        )
        .order_by(Driver.id.asc())
    )
    result = await db.exec(stmt)
    matches: list[Driver] = []
    for driver in result.all():
        survivor = await _merge_survivor(db, driver, carrier_id)
        if survivor is not None and all(m.id != survivor.id for m in matches):
            matches.append(survivor)

    on_roster = [driver for driver in matches if driver.status != DriverStatus.archived]
    preferred = on_roster or matches

    if len(preferred) != 1:
        if preferred:
            logger.warning(
                "driver_phone_match_ambiguous",
                carrier_id=carrier_id,
                driver_ids=[driver.id for driver in preferred],
            )
        return None
    return preferred[0]


async def reply_phone_for_contact(
    db: AsyncSession,
    contact: UcContact,
    inbox_ids: Iterable[int],
) -> str | None:
    """The number to text ``contact`` at, from the inboxes in ``inbox_ids``.

    Every number a contact has texted or called an inbox from is a
    ``UcContactInbox`` row, and after a merge or a phone edit there can be
    several, of which ``contact.phone_number`` is only one. While it is one of
    them, the reply goes to the one whose row was written last — the newest
    number the contact took up. A ``phone_number`` the contact has never
    texted from wins: that is an operator naming the number to use. With no
    phone on the contact, the newest number it texted from is used.

    Only ``+``-prefixed source ids are numbers: inbound SMS and calls key
    their rows on the E.164 sender, while Telegram ids are bare digits.
    """
    own = normalize_phone(contact.phone_number)
    stmt = (
        select(UcContactInbox.source_id)
        .where(
            UcContactInbox.contact_id == contact.id,
            UcContactInbox.inbox_id.in_(list(inbox_ids)),
        )
        .order_by(
            sa.func.coalesce(
                UcContactInbox.updated_at, UcContactInbox.created_at
            ).desc(),
            UcContactInbox.id.desc(),
        )
    )
    used = [
        source_id
        for source_id in (await db.exec(stmt)).all()
        if source_id and source_id.startswith("+") and phone_match_digits(source_id)
    ]
    if not used:
        return own
    if own is None:
        return used[0]
    own_digits = phone_match_digits(own)
    if any(phone_match_digits(source_id) & own_digits for source_id in used):
        return used[0]
    return own


def _identifier_conditions(
    email: str | None, phone_number: str | None, telegram_id: str | None
) -> list:
    """OR-able conditions matching a contact on any of the given identifiers."""
    norm_phone = normalize_phone(phone_number)
    norm_email = normalize_email(email)
    telegram = (telegram_id or "").strip() or None

    conditions = []
    if norm_email:
        conditions.append(sa.func.lower(UcContact.email) == norm_email)
    if norm_phone:
        # Digit comparison, not equality: rows written raw by callers that
        # skipped normalization are what made an existing contact look absent
        # and got a second one created for the same person.
        phone_condition = phone_column_matches(UcContact.phone_number, norm_phone)
        conditions.append(
            phone_condition
            if phone_condition is not None
            else UcContact.phone_number == norm_phone
        )
    if telegram:
        conditions.append(UcContact.telegram_id == telegram)
    return conditions


async def find_contacts_matching(
    db: AsyncSession,
    *,
    email: str | None = None,
    phone_number: str | None = None,
    telegram_id: str | None = None,
) -> list[UcContact]:
    """Every contact, in any carrier or none, matching any of the identifiers.

    Oldest first. Used where one inbound identifier is shared by several
    carriers' contacts and the caller has to decide between them.
    """
    conditions = _identifier_conditions(email, phone_number, telegram_id)
    if not conditions:
        return []
    result = await db.exec(
        select(UcContact)
        .where(sa.or_(*conditions))
        .order_by(UcContact.created_at.asc(), UcContact.id.asc())
    )
    return list(result.all())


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
    normalize still get a correct match, and the stored side is compared on
    digits too so a row written raw — or written with a country code the
    inbound number lacks — still matches. Email is matched case-insensitively.

    If multiple rows match (legacy duplicates predating this invariant), the
    oldest is returned so behavior is deterministic and merges stay stable.
    """
    conditions = _identifier_conditions(email, phone_number, telegram_id)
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


async def _driver_id_for_phone(
    db: AsyncSession,
    carrier_id: int | None,
    norm_phone: str | None,
) -> int | None:
    """Driver id for ``norm_phone`` under ``carrier_id``, when exactly one matches.

    Starting a thread by typing a number should reach the same person as an
    inbound message from it, so this mirrors the inbound builder's link step
    for the case where the operator did not launch from a driver profile.
    """
    if carrier_id is None or not norm_phone:
        return None
    driver = await find_driver_for_phone(
        db, carrier_id=carrier_id, phone_number=norm_phone
    )
    return driver.id if driver is not None else None


#: For each channel a conversation can be started on: the contact field the
#: send services address (the recipient), and the other identifier.
_CHANNEL_FIELDS = {
    "sms": ("phone_number", "email"),
    "email": ("email", "phone_number"),
}


def _linked_elsewhere(contact: UcContact, driver_id: int | None) -> bool:
    return (
        driver_id is not None
        and contact.driver_id is not None
        and contact.driver_id != driver_id
    )


async def find_or_create_contact(
    db: AsyncSession,
    email: str | None,
    phone_number: str | None,
    name: str | None,
    carrier_id: int | None,
    driver_id: int | None = None,
    *,
    channel: str,
) -> UcContact:
    """Find or create the contact to reach at the address entered for ``channel``.

    ``channel`` is ``"sms"`` or ``"email"``. The send services address a
    conversation's contact by its ``phone_number`` / ``email``, so the contact
    returned must hold the address entered for that channel — that address is
    the recipient. It is matched on that address first. The other identifier
    only finds a contact that has no address of its own on the channel (it is
    given the entered one); a contact found that way which already holds a
    different one is not reused, and neither is one linked to a different
    driver than ``driver_id``. A new contact is created instead, without the
    other identifier, which stays with the row that has it.

    A contact matched on the channel address but linked to a different driver
    than ``driver_id`` is returned untouched: the address is that driver's, a
    second contact on it would leave every inbound message from it ambiguous,
    and the caller refuses by comparing ``contact.driver_id``.

    When ``driver_id`` is provided (launch from a driver / candidate profile
    page), the contact is linked to that driver row and promoted out of guest
    status. The other identifier is backfilled onto a reused contact only while
    no other contact of the carrier holds it.
    """
    try:
        primary, secondary = _CHANNEL_FIELDS[channel]
    except KeyError:
        raise ValueError(f"Unknown channel {channel!r}") from None
    entered = {
        "email": normalize_email(email),
        "phone_number": normalize_phone(phone_number),
    }
    norm_name = (name or "").strip() or None

    existing: UcContact | None = None
    if entered[primary]:
        existing = await find_contact_for_carrier(
            db, carrier_id=carrier_id, **{primary: entered[primary]}
        )
        if existing is not None and _linked_elsewhere(existing, driver_id):
            logger.warning(
                "uc_contact_linked_to_other_driver",
                contact_id=existing.id,
                carrier_id=carrier_id,
                driver_id=driver_id,
                linked_driver_id=existing.driver_id,
            )
            return existing

    if existing is None and entered[secondary]:
        other = await find_contact_for_carrier(
            db, carrier_id=carrier_id, **{secondary: entered[secondary]}
        )
        if other is not None:
            if (entered[primary] and getattr(other, primary)) or _linked_elsewhere(
                other, driver_id
            ):
                logger.info(
                    "uc_contact_secondary_match_not_reused",
                    contact_id=other.id,
                    carrier_id=carrier_id,
                    channel=channel,
                )
                entered[secondary] = None
            else:
                existing = other

    if existing:
        # Backfill the channel that was missing on the existing row so a
        # subsequent inbound on that channel matches by direct lookup.
        changed = False
        if entered[primary] and not getattr(existing, primary):
            setattr(existing, primary, entered[primary])
            changed = True
        if (
            entered[secondary]
            and not getattr(existing, secondary)
            and await find_contact_for_carrier(
                db, carrier_id=carrier_id, **{secondary: entered[secondary]}
            )
            is None
        ):
            setattr(existing, secondary, entered[secondary])
            changed = True
        if norm_name and not existing.name:
            existing.name = norm_name
            changed = True
        resolved_driver_id = driver_id
        if resolved_driver_id is None and existing.driver_id is None:
            resolved_driver_id = await _driver_id_for_phone(
                db, carrier_id, existing.phone_number
            )
        if resolved_driver_id is not None and existing.driver_id is None:
            existing.driver_id = resolved_driver_id
            existing.is_guest = False
            changed = True
        if changed:
            await existing.save(db)
            logger.info(
                "uc_contact_backfilled",
                contact_id=existing.id,
                carrier_id=carrier_id,
                driver_id=existing.driver_id,
            )
        return existing

    norm_email = entered["email"]
    norm_phone = entered["phone_number"]
    if driver_id is None:
        driver_id = await _driver_id_for_phone(db, carrier_id, norm_phone)

    contact = UcContact(
        name=norm_name,
        email=norm_email,
        phone_number=norm_phone,
        is_guest=carrier_id is None and driver_id is None,
        carrier_id=carrier_id,
        driver_id=driver_id,
    )
    await contact.save(db)
    logger.info(
        "uc_contact_created",
        contact_id=contact.id,
        carrier_id=carrier_id,
        driver_id=driver_id,
        is_guest=contact.is_guest,
        has_email=bool(norm_email),
        has_phone=bool(norm_phone),
    )
    return contact
