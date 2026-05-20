"""Mirror a driver/candidate profile edit into the linked UcContact.

When an admin edits a driver (or hiring-stage candidate, which is the same
Driver row), the matching UnifiedChat contact should reflect the new name,
email, and phone so message threads and the contact list stay in sync.

Lives at the unifiedchat_service package root rather than next to either
caller because both ``endpoints/drivers.py`` and ``endpoints/candidates.py``
invoke it.
"""

from __future__ import annotations

import structlog
from fleetmule_core.models.driver import Driver
from sqlmodel.ext.asyncio.session import AsyncSession

from src.events.types import UcEventType
from src.services.unifiedchat_service.contact_resolver import (
    find_driver_contact_for_carrier,
    normalize_email,
    normalize_phone,
)

logger = structlog.get_logger(__name__)


CONTACT_RELEVANT_FIELDS = frozenset({"first_name", "last_name", "email", "phone"})


def driver_contact_fields_changed(updated_keys) -> bool:
    """True when a driver-update payload touches a contact-mirrored field."""
    return bool(CONTACT_RELEVANT_FIELDS & set(updated_keys))


async def sync_driver_to_contact(
    db: AsyncSession,
    *,
    driver: Driver,
    dispatcher=None,
) -> None:
    """Mirror the driver's name/email/phone into the linked UcContact.

    No-op when the driver has no linked contact yet — a profile edit only
    syncs an existing contact, it never creates one. Carrier-scoped via
    ``driver.client_id`` so it respects the per-carrier dedupe invariant.
    Only non-empty driver values overwrite the contact; clearing a driver
    field will not blank out the contact (admins can edit the contact
    directly for that).
    """
    if driver.client_id is None or driver.id is None:
        return

    contact = await find_driver_contact_for_carrier(
        db,
        carrier_id=driver.client_id,
        driver_id=driver.id,
    )
    if contact is None:
        return

    desired_name = (
        " ".join(p for p in (driver.first_name, driver.last_name) if p).strip() or None
    )
    desired_email = normalize_email(driver.email)
    desired_phone = normalize_phone(driver.phone)

    changed: list[str] = []
    if desired_name and contact.name != desired_name:
        contact.name = desired_name
        changed.append("name")
    if desired_email and contact.email != desired_email:
        contact.email = desired_email
        changed.append("email")
    if desired_phone and contact.phone_number != desired_phone:
        contact.phone_number = desired_phone
        changed.append("phone_number")

    if not changed:
        return

    await contact.save(db)

    logger.info(
        "driver_contact_synced",
        driver_id=driver.id,
        contact_id=contact.id,
        carrier_id=contact.carrier_id,
        fields=changed,
    )

    if dispatcher is not None:
        await dispatcher.dispatch(
            UcEventType.CONTACT_UPDATED,
            {
                "contact_id": contact.id,
                "carrier_id": contact.carrier_id,
                "event": UcEventType.CONTACT_UPDATED.value,
            },
        )
