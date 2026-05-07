import structlog
from fleetmule_core.models.uc_contact import UcContact
from fleetmule_core.models.uc_contact_inbox import UcContactInbox
from sqlmodel import select
from sqlmodel.ext.asyncio.session import AsyncSession

logger = structlog.get_logger(__name__)


class ContactInboxBuilder:
    """Find or create a Contact and ContactInbox for an incoming message.

    Lookup priority:
    1. Find by telegram_id (channel-specific ID)
    2. Find by email (case-insensitive)
    3. Find by phone_number
    4. Create new contact if not found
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
                return contact, contact_inbox

        # Find existing contact by telegram_id / email / phone
        contact = await self._find_existing_contact(telegram_id, email, phone_number)

        if not contact:
            contact = UcContact(
                carrier_id=self.carrier_id,
                name=name,
                email=email,
                phone_number=phone_number,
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

    async def _find_existing_contact(
        self,
        telegram_id: str | None,
        email: str | None,
        phone_number: str | None,
    ) -> UcContact | None:
        # Scope by carrier_id so the same identifier under a different carrier
        # gets its own contact. Primary inbox (carrier_id is None) keeps the
        # global match — _resolve_record_inbox relies on it to route a primary
        # inbound to the carrier that already owns the caller.
        def _scope(stmt):
            if self.carrier_id is not None:
                return stmt.where(UcContact.carrier_id == self.carrier_id)
            return stmt

        if telegram_id:
            result = await self.db.exec(
                _scope(select(UcContact).where(UcContact.telegram_id == telegram_id))
            )
            if contact := result.first():
                return contact

        if email:
            result = await self.db.exec(
                _scope(select(UcContact).where(UcContact.email == email))
            )
            if contact := result.first():
                return contact

        if phone_number:
            result = await self.db.exec(
                _scope(select(UcContact).where(UcContact.phone_number == phone_number))
            )
            if contact := result.first():
                return contact

        return None
