"""Replies on the platform's shared number when several carriers know the sender.

Carriers that route a channel through the platform primary share its number.
A reply arriving there belongs to whichever carrier last wrote to the person
through it — not to the carrier whose contact happens to be oldest, and not to
the contact pinned by the very first message. When no carrier wrote to them,
nobody is guessed: the sender stays a guest on the primary inbox.
"""

from datetime import UTC, datetime, timedelta
from unittest.mock import AsyncMock

import pytest_asyncio
import sqlalchemy as sa
from fleetmule_core.models.carrier import Carrier as Client
from fleetmule_core.models.uc_contact import UcContact
from fleetmule_core.models.uc_contact_inbox import UcContactInbox
from fleetmule_core.models.uc_conversation import UcConversation
from fleetmule_core.models.uc_inbox import UcInbox, UcInboxType
from fleetmule_core.models.uc_message import ChannelType, MessageType, UcMessage
from sqlmodel import select
from sqlmodel.ext.asyncio.session import AsyncSession

from src.events.dispatcher import UcEventDispatcher
from src.services.unifiedchat_service.inbox_resolver import resolve_record_inbox
from src.services.unifiedchat_service.sms.incoming import SmsIncomingMessageService

SENDER = "+15557770123"
_display_ids = iter(range(5000, 6000))


async def _carrier(db: AsyncSession, usdot: str) -> Client:
    carrier = Client(name=usdot, usdot_number=usdot, driver_count=0, vehicle_count=0)
    await carrier.save(db)
    return carrier


async def _inbox(
    db: AsyncSession, carrier_id: int | None, *, shares_phone: bool = True
) -> UcInbox:
    inbox = UcInbox(
        name="Inbox",
        type=UcInboxType.primary if carrier_id is None else UcInboxType.custom,
        carrier_id=carrier_id,
        phone_number="+15550001000" if carrier_id is None else None,
        additional_attributes=(
            {"channel_defaults": {"phone": {"use_system_default": True}}}
            if carrier_id is not None and shares_phone
            else {}
        ),
    )
    await inbox.save(db)
    return inbox


async def _contact(db: AsyncSession, carrier_id: int | None) -> UcContact:
    contact = UcContact(
        carrier_id=carrier_id, phone_number=SENDER, is_guest=carrier_id is None
    )
    await contact.save(db)
    return contact


async def _sent(
    db: AsyncSession,
    inbox: UcInbox,
    contact: UcContact,
    *,
    minutes_ago: int,
    channel_type: str = ChannelType.sms,
) -> UcConversation:
    conv = UcConversation(
        inbox_id=inbox.id,
        contact_id=contact.id,
        carrier_id=inbox.carrier_id,
        status="open",
        display_id=next(_display_ids),
    )
    await conv.save(db)
    msg = UcMessage(
        conversation_id=conv.id,
        inbox_id=inbox.id,
        carrier_id=inbox.carrier_id,
        content="hello",
        message_type=MessageType.outgoing,
        channel_type=channel_type,
        status="sent",
        content_attributes={},
    )
    msg.created_at = datetime.now(UTC) - timedelta(minutes=minutes_ago)
    await msg.save(db)
    return conv


async def _receive(db: AsyncSession, primary: UcInbox) -> UcMessage:
    dispatcher = AsyncMock(spec=UcEventDispatcher)
    await SmsIncomingMessageService(
        db=db, inbox=primary, dispatcher=dispatcher
    ).process({"From": SENDER, "To": primary.phone_number, "Body": "reply"})
    result = await db.exec(
        select(UcMessage)
        .where(UcMessage.message_type == MessageType.incoming)
        .order_by(UcMessage.id.desc())
    )
    return result.first()


@pytest_asyncio.fixture
async def shared(db: AsyncSession):
    primary = await _inbox(db, None)
    carrier_a = await _carrier(db, "7710001")
    carrier_b = await _carrier(db, "7710002")
    inbox_a = await _inbox(db, carrier_a.id)
    inbox_b = await _inbox(db, carrier_b.id)
    # A's contact is the older row, and the primary already pinned the
    # sender to it on an earlier message.
    contact_a = await _contact(db, carrier_a.id)
    contact_b = await _contact(db, carrier_b.id)
    await UcContactInbox(
        contact_id=contact_a.id, inbox_id=primary.id, source_id=SENDER
    ).save(db)
    return primary, (inbox_a, contact_a), (inbox_b, contact_b)


class TestSharedNumberReplies:
    async def test_reply_goes_to_the_carrier_that_wrote_last(
        self, db: AsyncSession, shared
    ):
        primary, (inbox_a, contact_a), (inbox_b, contact_b) = shared
        await _sent(db, inbox_a, contact_a, minutes_ago=30)
        conv_b = await _sent(db, inbox_b, contact_b, minutes_ago=5)

        msg = await _receive(db, primary)

        assert msg.inbox_id == inbox_b.id
        assert msg.carrier_id == inbox_b.carrier_id
        assert msg.conversation_id == conv_b.id

    async def test_nobody_wrote_so_it_stays_a_guest_on_the_primary(
        self, db: AsyncSession, shared
    ):
        primary, _, _ = shared

        msg = await _receive(db, primary)

        assert msg.inbox_id == primary.id
        assert msg.carrier_id is None
        conv = await UcConversation.find(db, msg.conversation_id)
        contact = await UcContact.find(db, conv.contact_id)
        assert contact.carrier_id is None
        assert contact.is_guest is True

    async def test_a_second_message_reuses_the_guest_and_its_link(
        self, db: AsyncSession, shared
    ):
        """The shared choice finds the guest the first message created, and
        the lookup under the ingest lock finds its link: one guest, one link."""
        primary, _, _ = shared

        first = await _receive(db, primary)
        second = await _receive(db, primary)

        assert second.conversation_id == first.conversation_id
        guests = (
            await db.exec(
                select(UcContact).where(
                    UcContact.carrier_id.is_(None), UcContact.phone_number == SENDER
                )
            )
        ).all()
        assert len(guests) == 1
        links = (
            await db.exec(
                select(UcContactInbox).where(
                    UcContactInbox.inbox_id == primary.id,
                    UcContactInbox.contact_id == guests[0].id,
                )
            )
        ).all()
        assert len(links) == 1

    async def test_a_message_sent_from_a_carriers_own_number_does_not_count(
        self, db: AsyncSession, shared
    ):
        """The person replying on the shared number is not replying to a text
        that reached them from a carrier's own Twilio number."""
        primary, (inbox_a, contact_a), (_, contact_b) = shared
        carrier_c = await _carrier(db, "7710003")
        own_number_inbox = await _inbox(db, carrier_c.id, shares_phone=False)
        contact_c = await _contact(db, carrier_c.id)
        await _sent(db, inbox_a, contact_a, minutes_ago=30)
        await _sent(db, own_number_inbox, contact_c, minutes_ago=1)

        msg = await _receive(db, primary)

        assert msg.inbox_id == inbox_a.id

    async def test_an_email_sent_last_does_not_decide_an_sms_reply(
        self, db: AsyncSession, shared
    ):
        primary, (inbox_a, contact_a), (inbox_b, contact_b) = shared
        await _sent(db, inbox_a, contact_a, minutes_ago=30)
        await _sent(
            db, inbox_b, contact_b, minutes_ago=1, channel_type=ChannelType.email
        )

        msg = await _receive(db, primary)

        assert msg.inbox_id == inbox_a.id

    async def test_one_carrier_knowing_the_sender_is_unchanged(self, db: AsyncSession):
        primary = await _inbox(db, None)
        carrier = await _carrier(db, "7710004")
        inbox = await _inbox(db, carrier.id)
        await _contact(db, carrier.id)

        msg = await _receive(db, primary)

        assert msg.inbox_id == inbox.id
        assert msg.carrier_id == carrier.id


class TestRecordInboxChoice:
    async def test_the_inbox_sharing_the_channel_wins_over_an_older_one(
        self, db: AsyncSession
    ):
        primary = await _inbox(db, None)
        carrier = await _carrier(db, "7710005")
        await _inbox(db, carrier.id, shares_phone=False)
        sharing = await _inbox(db, carrier.id)
        contact = await _contact(db, carrier.id)

        chosen = await resolve_record_inbox(db, primary, contact, "phone")

        assert chosen.id == sharing.id

    async def test_falls_back_to_the_oldest_inbox(self, db: AsyncSession):
        primary = await _inbox(db, None)
        carrier = await _carrier(db, "7710006")
        older = await _inbox(db, carrier.id, shares_phone=False)
        await _inbox(db, carrier.id, shares_phone=False)
        contact = await _contact(db, carrier.id)

        # Unordered scans come back newest-first, so only an explicit order
        # finds the oldest.
        await db.execute(sa.text("PRAGMA reverse_unordered_selects = ON"))
        try:
            chosen = await resolve_record_inbox(db, primary, contact, "email")
        finally:
            await db.execute(sa.text("PRAGMA reverse_unordered_selects = OFF"))

        assert chosen.id == older.id
