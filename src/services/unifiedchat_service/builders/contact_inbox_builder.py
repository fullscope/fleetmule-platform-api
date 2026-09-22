import structlog
from fleetmule_core.models.uc_contact import UcContact
from fleetmule_core.models.uc_contact_inbox import UcContactInbox
from sqlmodel import select
from sqlmodel.ext.asyncio.session import AsyncSession

from src.services.unifiedchat_service.contact_resolver import (
    find_contact_for_carrier,
    find_driver_for_phone,
    normalize_email,
    normalize_phone,
)

logger = structlog.get_logger(__name__)


class ContactInboxBuilder:
    """Find or create a Contact and ContactInbox for an incoming message.

    Lookup uses the carrier-scoped resolver: a single OR'd query across
    (email, phone_number, telegram_id) within the inbox's carrier scope.
    When the inbox is the platform primary (carrier_id is None) the lookup
    falls back to a global search so a carrier-claimed contact matching the
    same phone/email is reused — ``resolve_record_inbox`` then redirects the
    conversation onto that carrier's own inbox instead of dropping a guest
    onto the primary inbox.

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
        """Return (contact, contact_inbox), creating if necessary."""
        # Try existing contact_inbox first
        result = await self.db.exec(
            select(UcContactInbox).where(
                UcContactInbox.inbox_id == self.inbox_id,
                UcContactInbox.source_id == self.source_id,
            )
        )
        contact_inbox = result.first()
        if contact_inbox:
            contact = await UcContact.find(self.db, contact_inbox.contact_id)
            if contact:
                await self._link_driver(contact)
                return contact, contact_inbox

        norm_email = normalize_email(email)
        norm_phone = normalize_phone(phone_number)

        contact = await find_contact_for_carrier(
            self.db,
            carrier_id=self.carrier_id,
            email=norm_email,
            phone_number=norm_phone,
            telegram_id=telegram_id,
            global_lookup=self.carrier_id is None,
        )

        if not contact:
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
            await contact.save(self.db)
            logger.info(
                "contact_created",
                contact_id=contact.id,
                is_guest=contact.is_guest,
            )

        await self._link_driver(contact)

        # Create contact_inbox link
        contact_inbox = UcContactInbox(
            contact_id=contact.id,
            inbox_id=self.inbox_id,
            source_id=self.source_id,
        )
        await contact_inbox.save(self.db)
        logger.info(
            "contact_inbox_created",
            contact_id=contact.id,
            inbox_id=self.inbox_id,
        )

        return contact, contact_inbox

    async def _link_driver(self, contact: UcContact) -> None:
        """Attach the carrier's driver reachable at this contact's phone.

        An inbound message carries a phone number and nothing else, so without
        this a driver who texts in lands as an unlinked contact and every
        consumer of ``contact.driver_id`` — AI conversation analysis, call
        summary actions, the driver/candidate contact filters — silently sees
        no driver.

        Only ever fills a NULL link: an operator's explicit assignment is not
        second-guessed by a phone match. ``contact.carrier_id`` wins over the
        inbox's own scope so a carrier-claimed contact reached through the
        platform primary inbox resolves against its real carrier's drivers.
        """
        if contact.driver_id is not None or not contact.phone_number:
            return
        carrier_id = (
            contact.carrier_id if contact.carrier_id is not None else self.carrier_id
        )
        if carrier_id is None:
            return

        driver = await find_driver_for_phone(
            self.db, carrier_id=carrier_id, phone_number=contact.phone_number
        )
        if driver is None or driver.id is None:
            return

        contact.driver_id = driver.id
        contact.is_guest = False
        await contact.save(self.db)
        logger.info(
            "contact_driver_linked",
            contact_id=contact.id,
            driver_id=driver.id,
            carrier_id=carrier_id,
        )
