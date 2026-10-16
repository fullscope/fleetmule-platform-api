from dataclasses import dataclass
from datetime import UTC, datetime

import sqlalchemy as sa
import structlog
from fleetmule_core.models.uc_contact import UcContact
from fleetmule_core.models.uc_contact_inbox import UcContactInbox
from fleetmule_core.models.uc_inbox import UcInbox
from sqlmodel import select
from sqlmodel.ext.asyncio.session import AsyncSession

from src.services.unifiedchat_service.contact_resolver import (
    find_contact_for_carrier,
    find_contacts_matching,
    find_driver_for_phone,
    normalize_email,
    normalize_phone,
)
from src.services.unifiedchat_service.inbox_resolver import latest_outgoing_carrier
from src.services.unifiedchat_service.ingest_locks import (
    contact_lock_key,
    uc_advisory_xact_lock,
)

logger = structlog.get_logger(__name__)


@dataclass(frozen=True)
class _SharedChoice:
    """The contact chosen for a sender several carriers know (``None``: create
    a guest)."""

    contact: UcContact | None


class ContactInboxBuilder:
    """Find or create a Contact and ContactInbox for an incoming message.

    Lookup uses the carrier-scoped resolver: a single OR'd query across
    (email, phone_number, telegram_id) within the inbox's carrier scope.
    When the inbox is the platform primary (carrier_id is None) the lookup
    falls back to a global search so a carrier-claimed contact matching the
    same phone/email is reused — ``resolve_record_inbox`` then redirects the
    conversation onto that carrier's own inbox instead of dropping a guest
    onto the primary inbox. When contacts of more than one carrier match, see
    :meth:`_choose_among_carriers`.

    A contact that ends up with a phone but no driver link is matched against
    the carrier's drivers before it is returned, so a driver who texts in is
    recognized as that driver rather than as a stranger.
    """

    def __init__(
        self,
        db: AsyncSession,
        inbox_id: int,
        source_id: str,
        carrier_id: int | None = None,
    ):
        self.db = db
        self.carrier_id = carrier_id
        self.inbox_id = inbox_id
        self.source_id = source_id

    async def find_or_create(
        self,
        name: str | None = None,
        email: str | None = None,
        phone_number: str | None = None,
        telegram_id: str | None = None,
        telegram_username: str | None = None,
        avatar_url: str | None = None,
        additional_attributes: dict | None = None,
    ) -> tuple[UcContact, UcContactInbox]:
        """Return (contact, contact_inbox), creating if necessary.

        A sender's first two messages can be ingested at once, so the lookup
        is repeated under a lock before anything is created, and the contact
        and its link commit together: committed apart, the second worker could
        find the contact by phone before its link existed and add a second
        link, or find neither and add a second contact.
        """
        norm_email = normalize_email(email)
        norm_phone = normalize_phone(phone_number)

        shared = await self._shared_choice(norm_email, norm_phone, telegram_id)
        if shared is None:
            found = await self._find_linked()
            if found:
                return found

        await uc_advisory_xact_lock(
            self.db, contact_lock_key(self.inbox_id, self.source_id)
        )
        # Again under the lock: a guest the other worker just created is one
        # of the matches now.
        shared = await self._shared_choice(norm_email, norm_phone, telegram_id)
        if shared is not None:
            # Several carriers know this sender: the pinned contact recorded
            # for the first message is not evidence of which one this reply
            # belongs to, so the choice stands alone.
            contact = shared.contact
            found = (
                await self._find_linked(contact_id=contact.id)
                if contact is not None
                else None
            )
        else:
            contact = None
            found = await self._find_linked()
        if found:
            # Nothing to insert: end the transaction so the lock is not held
            # until the caller's next commit.
            await self.db.commit()
            return found

        if shared is None:
            contact = await find_contact_for_carrier(
                self.db,
                carrier_id=self.carrier_id,
                email=norm_email,
                phone_number=norm_phone,
                telegram_id=telegram_id,
                global_lookup=self.carrier_id is None,
            )

        contact_created = contact is None
        if contact is None:
            contact = UcContact(
                carrier_id=self.carrier_id,
                name=name,
                email=norm_email,
                phone_number=norm_phone,
                telegram_id=telegram_id,
                telegram_username=telegram_username,
                avatar_url=avatar_url,
                additional_attributes=additional_attributes or {},
                is_guest=self.carrier_id is None,
            )
            self.db.add(contact)
            await self.db.flush()

        driver_linked = await self._match_driver(contact)

        contact_inbox = UcContactInbox(
            contact_id=contact.id,
            inbox_id=self.inbox_id,
            source_id=self.source_id,
        )
        # One commit for the contact, its driver link and its inbox link —
        # which also ends the transaction holding the lock.
        await contact_inbox.save(self.db)
        await self.db.refresh(contact)

        if contact_created:
            logger.info(
                "contact_created",
                contact_id=contact.id,
                is_guest=contact.is_guest,
            )
        if driver_linked:
            self._log_driver_link(contact)
        logger.info(
            "contact_inbox_created",
            contact_id=contact.id,
            inbox_id=self.inbox_id,
        )

        return contact, contact_inbox

    async def _find_linked(
        self, contact_id: int | None = None
    ) -> tuple[UcContact, UcContactInbox] | None:
        """This sender's link on this inbox — to *contact_id* when given."""
        query = select(UcContactInbox).where(
            UcContactInbox.inbox_id == self.inbox_id,
            UcContactInbox.source_id == self.source_id,
        )
        if contact_id is not None:
            query = query.where(UcContactInbox.contact_id == contact_id)
        result = await self.db.exec(query.order_by(UcContactInbox.id.asc()))
        contact_inbox = result.first()
        if contact_inbox is None:
            return None
        contact = await UcContact.find(self.db, contact_inbox.contact_id)
        if contact is None:
            return None
        await self._link_driver(contact)
        return contact, contact_inbox

    async def _shared_choice(
        self,
        norm_email: str | None,
        norm_phone: str | None,
        telegram_id: str | None,
    ) -> _SharedChoice | None:
        if self.carrier_id is not None:
            return None
        return await self._choose_among_carriers(norm_email, norm_phone, telegram_id)

    async def _choose_among_carriers(
        self,
        norm_email: str | None,
        norm_phone: str | None,
        telegram_id: str | None,
    ) -> _SharedChoice | None:
        """Pick the contact for a sender several carriers know, or ``None``.

        Only on the platform primary inbox, whose number and mailbox are
        shared by every carrier routing through it. With one carrier (or
        none) knowing the sender there is nothing to decide and ``None`` keeps
        the usual lookup. With several, the sender is replying to whichever
        conversation last wrote to them through the primary, so that carrier's
        contact is chosen; when none did, nobody is guessed and the sender
        stays a guest on the primary inbox for platform staff to triage.
        """
        matches = await find_contacts_matching(
            self.db,
            email=norm_email,
            phone_number=norm_phone,
            telegram_id=telegram_id,
        )
        carrier_ids = {c.carrier_id for c in matches if c.carrier_id is not None}
        if len(carrier_ids) < 2:
            return None

        primary = await UcInbox.find(self.db, self.inbox_id)
        channel = "email" if norm_email else "phone" if norm_phone else "telegram"
        chosen_carrier_id = (
            await latest_outgoing_carrier(
                self.db, primary_inbox=primary, channel=channel, contacts=matches
            )
            if primary is not None
            else None
        )
        logger.info(
            "uc_shared_identifier_routed",
            inbox_id=self.inbox_id,
            carrier_ids=sorted(carrier_ids),
            chosen_carrier_id=chosen_carrier_id,
        )
        # ``matches`` is oldest first, so each pick is the carrier's (or the
        # guests') original contact for this sender.
        if chosen_carrier_id is not None:
            for contact in matches:
                if contact.carrier_id == chosen_carrier_id:
                    return _SharedChoice(contact)
        guest = next((c for c in matches if c.carrier_id is None), None)
        return _SharedChoice(guest)

    async def _link_driver(self, contact: UcContact) -> None:
        """Attach the carrier's driver reachable at this contact's phone.

        An inbound message carries a phone number and nothing else, so without
        this a driver who texts in lands as an unlinked contact and every
        consumer of ``contact.driver_id`` — AI conversation analysis, call
        summary actions, the driver/candidate contact filters — silently sees
        no driver.
        """
        if await self._match_driver(contact):
            await contact.save(self.db)
            self._log_driver_link(contact)

    async def _match_driver(self, contact: UcContact) -> bool:
        """Set the driver link on ``contact`` without saving; True if it changed.

        Only ever fills a NULL link: an operator's explicit assignment is not
        second-guessed by a phone match. ``contact.carrier_id`` wins over the
        inbox's own scope so a carrier-claimed contact reached through the
        platform primary inbox resolves against its real carrier's drivers.
        """
        if contact.driver_id is not None or not contact.phone_number:
            return False
        carrier_id = (
            contact.carrier_id if contact.carrier_id is not None else self.carrier_id
        )
        if carrier_id is None:
            return False

        driver = await find_driver_for_phone(
            self.db, carrier_id=carrier_id, phone_number=contact.phone_number
        )
        if driver is None or driver.id is None:
            return False

        contact.driver_id = driver.id
        contact.is_guest = False
        return True

    def _log_driver_link(self, contact: UcContact) -> None:
        logger.info(
            "contact_driver_linked",
            contact_id=contact.id,
            driver_id=contact.driver_id,
            carrier_id=(
                contact.carrier_id
                if contact.carrier_id is not None
                else self.carrier_id
            ),
        )


async def mark_contact_inbox_used(db: AsyncSession, contact_inbox_id: int) -> None:
    """Record that the contact has just reached the inbox through this link.

    SMS replies go to the number the contact used last
    (``reply_phone_for_contact`` orders links by ``updated_at``). Called once
    the inbound message has committed, and commits at once: written earlier,
    the row lock would be held across the media upload and the message insert.
    """
    await db.execute(
        sa.update(UcContactInbox)
        .where(UcContactInbox.id == contact_inbox_id)
        .values(updated_at=datetime.now(UTC))
        .execution_options(synchronize_session=False)
    )
    await db.commit()
