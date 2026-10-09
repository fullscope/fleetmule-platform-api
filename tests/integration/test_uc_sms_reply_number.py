"""Which number an SMS reply goes to when a contact has texted from several."""

from __future__ import annotations

from datetime import UTC, datetime, timedelta
from types import SimpleNamespace
from unittest.mock import AsyncMock, MagicMock, patch

import sqlalchemy as sa
from fleetmule_core.models.uc_contact import UcContact
from fleetmule_core.models.uc_contact_inbox import UcContactInbox
from fleetmule_core.models.uc_conversation import UcConversation
from fleetmule_core.models.uc_inbox import UcInbox
from sqlmodel.ext.asyncio.session import AsyncSession

from src.services.unifiedchat_service.builders.contact_inbox_builder import (
    ContactInboxBuilder,
)
from src.services.unifiedchat_service.contact_resolver import reply_phone_for_contact
from src.services.unifiedchat_service.ringcentral_sms.send import (
    RingCentralSendSmsService,
)
from src.services.unifiedchat_service.sms.incoming import SmsIncomingMessageService
from src.services.unifiedchat_service.sms.send import SendSmsService

FIRST = "+15555550001"
SECOND = "+15555550002"
_T0 = datetime(2026, 1, 1, tzinfo=UTC)


async def _setup(
    db: AsyncSession, *, phone: str | None, rows: list[str], inbox_phone="+15550009999"
):
    inbox = UcInbox(carrier_id=1, name="Ops", phone_number=inbox_phone)
    await inbox.save(db)
    contact = UcContact(carrier_id=1, phone_number=phone)
    await contact.save(db)
    for minutes, source_id in enumerate(rows):
        await UcContactInbox(
            contact_id=contact.id,
            inbox_id=inbox.id,
            source_id=source_id,
            created_at=_T0 + timedelta(minutes=minutes),
        ).save(db)
    conversation = UcConversation(
        carrier_id=1, inbox_id=inbox.id, contact_id=contact.id, display_id=1
    )
    await conversation.save(db)
    return inbox, contact, conversation


class TestReplyPhoneForContact:
    async def test_newest_number_the_contact_texted_from_wins(self, db: AsyncSession):
        inbox, contact, _ = await _setup(db, phone=FIRST, rows=[FIRST, SECOND])
        assert await reply_phone_for_contact(db, contact, [inbox.id]) == SECOND

    async def test_texting_again_from_an_older_number_makes_it_the_reply_number(
        self, db: AsyncSession
    ):
        # SECOND's row is newer, but the contact has just texted from FIRST.
        inbox, contact, _ = await _setup(db, phone=FIRST, rows=[FIRST, SECOND])

        await SmsIncomingMessageService(
            db=db, inbox=inbox, dispatcher=AsyncMock()
        ).process({"MessageSid": "SM1", "From": FIRST, "Body": "here"})

        assert await reply_phone_for_contact(db, contact, [inbox.id]) == FIRST

    async def test_finding_the_sender_does_not_lock_its_link(self, db: AsyncSession):
        # Looking the sender up comes before the media upload; a write to the
        # link there holds its row lock across the upload. It is marked used
        # once the message has committed instead.
        inbox, _, _ = await _setup(db, phone=FIRST, rows=[FIRST, SECOND])
        await db.commit()
        writes: list[str] = []

        def _record(conn, cursor, statement, *args):
            if statement.lstrip().upper().startswith("UPDATE UC_CONTACT_INBOXES"):
                writes.append(statement)

        engine = db.bind.sync_engine
        sa.event.listen(engine, "before_cursor_execute", _record)
        try:
            await ContactInboxBuilder(
                db=db, inbox_id=inbox.id, source_id=FIRST, carrier_id=1
            ).find_or_create(phone_number=FIRST)
            await db.flush()
        finally:
            sa.event.remove(engine, "before_cursor_execute", _record)

        assert writes == []

    async def test_a_single_number_is_the_contacts_own(self, db: AsyncSession):
        inbox, contact, _ = await _setup(db, phone=FIRST, rows=[FIRST])
        assert await reply_phone_for_contact(db, contact, [inbox.id]) == FIRST

    async def test_a_number_set_by_an_operator_and_never_texted_from_wins(
        self, db: AsyncSession
    ):
        inbox, contact, _ = await _setup(db, phone="+15555550003", rows=[FIRST])
        assert await reply_phone_for_contact(db, contact, [inbox.id]) == "+15555550003"

    async def test_no_phone_on_the_contact_uses_the_newest_number(
        self, db: AsyncSession
    ):
        inbox, contact, _ = await _setup(db, phone=None, rows=[FIRST, SECOND])
        assert await reply_phone_for_contact(db, contact, [inbox.id]) == SECOND

    async def test_rows_that_are_not_numbers_or_other_inboxes_are_ignored(
        self, db: AsyncSession
    ):
        inbox, contact, _ = await _setup(
            db, phone=FIRST, rows=[FIRST, "5555550002", "a@b.com"]
        )
        other = UcInbox(carrier_id=1, name="Other", phone_number="+15550008888")
        await other.save(db)
        await UcContactInbox(
            contact_id=contact.id,
            inbox_id=other.id,
            source_id=SECOND,
            created_at=_T0 + timedelta(hours=1),
        ).save(db)
        assert await reply_phone_for_contact(db, contact, [inbox.id]) == FIRST


def _twilio():
    service = MagicMock()
    service.send_sms = AsyncMock(return_value=SimpleNamespace(sid="SM1"))
    return service


class TestReplyRecipient:
    async def test_twilio_reply_goes_to_the_number_texted_from(self, db: AsyncSession):
        inbox, _, conversation = await _setup(db, phone=FIRST, rows=[FIRST, SECOND])
        twilio = _twilio()
        with patch(
            "src.services.unifiedchat_service.sms.send.get_twilio_service_for_inbox",
            return_value=twilio,
        ):
            await SendSmsService(
                db=db, inbox=inbox, conversation=conversation
            ).send_text(content="hi", sender_id=None)
        assert twilio.send_sms.await_args.kwargs["to_phone"] == SECOND

    async def test_ringcentral_reply_goes_to_the_number_texted_from(
        self, db: AsyncSession
    ):
        inbox, _, conversation = await _setup(db, phone=FIRST, rows=[FIRST, SECOND])
        rc = MagicMock()
        rc.from_number = "+15550009999"
        rc.send_sms = AsyncMock(return_value={"id": "1"})
        with patch(
            "src.services.unifiedchat_service.ringcentral_sms.send."
            "get_ringcentral_service_for_inbox",
            return_value=rc,
        ):
            await RingCentralSendSmsService(
                db=db, inbox=inbox, conversation=conversation
            ).send_text(content="hi", sender_id=None)
        assert rc.send_sms.await_args.kwargs["to_phone"] == SECOND

    async def test_a_given_number_overrides_the_conversations(self, db: AsyncSession):
        inbox, _, conversation = await _setup(db, phone=FIRST, rows=[FIRST, SECOND])
        twilio = _twilio()
        with patch(
            "src.services.unifiedchat_service.sms.send.get_twilio_service_for_inbox",
            return_value=twilio,
        ):
            await SendSmsService(
                db=db, inbox=inbox, conversation=conversation
            ).send_text(content="hi", sender_id=None, to_phone=FIRST)
        assert twilio.send_sms.await_args.kwargs["to_phone"] == FIRST
