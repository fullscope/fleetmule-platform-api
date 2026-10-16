"""Unit tests for ContactInboxBuilder."""

from __future__ import annotations

from unittest.mock import AsyncMock, MagicMock, patch

from fleetmule_core.models.uc_contact import UcContact
from fleetmule_core.models.uc_contact_inbox import UcContactInbox

from src.services.unifiedchat_service.builders.contact_inbox_builder import (
    ContactInboxBuilder,
)


def _no_other_carriers() -> MagicMock:
    """The primary inbox's shared-sender check: no carrier knows the sender."""
    result = MagicMock()
    result.all.return_value = []
    return result


def mock_db() -> AsyncMock:
    db = AsyncMock()
    db.exec = AsyncMock()
    return db


_LOCK = "src.services.unifiedchat_service.builders.contact_inbox_builder.uc_advisory_xact_lock"


class TestContactInboxBuilderUnderConcurrency:
    async def test_a_link_created_while_waiting_for_the_lock_ends_the_transaction(
        self,
    ):
        # The second look finds the other worker's link: nothing is inserted,
        # and the lock is released now rather than at the caller's next commit.
        db = mock_db()
        contact = MagicMock(spec=UcContact)
        contact.id = 100
        contact.driver_id = 5
        contact_inbox = MagicMock(spec=UcContactInbox)
        contact_inbox.contact_id = 100
        nothing = MagicMock()
        nothing.first.return_value = None
        linked = MagicMock()
        linked.first.return_value = contact_inbox
        db.exec.side_effect = [nothing, linked]

        with (
            patch(_LOCK, new_callable=AsyncMock) as lock,
            patch.object(UcContact, "find", return_value=contact),
        ):
            builder = ContactInboxBuilder(db=db, inbox_id=10, source_id="src1")
            c, ci = await builder.find_or_create(name="Test")

        assert (c, ci) == (contact, contact_inbox)
        lock.assert_awaited_once()
        db.commit.assert_awaited_once()


class TestContactInboxBuilderFindOrCreate:
    async def test_returns_existing_contact_inbox(self):
        db = mock_db()

        contact = MagicMock(spec=UcContact)
        contact.id = 100
        contact_inbox = MagicMock(spec=UcContactInbox)
        contact_inbox.contact_id = 100

        result_mock = MagicMock()
        result_mock.first.return_value = contact_inbox
        db.exec.return_value = result_mock

        with patch.object(UcContact, "find", return_value=contact):
            builder = ContactInboxBuilder(db=db, inbox_id=10, source_id="src1")
            c, ci = await builder.find_or_create(name="Test")

        assert c.id == 100
        assert ci.contact_id == 100

    async def test_creates_new_contact_and_inbox_when_not_found(self):
        db = mock_db()

        # contact_inbox lookup returns None
        ci_result = MagicMock()
        ci_result.first.return_value = None

        # _find_existing_contact: identifier query returns None, email query returns None
        id_result = MagicMock()
        id_result.first.return_value = None
        email_result = MagicMock()
        email_result.first.return_value = None

        db.exec.side_effect = [ci_result, ci_result, id_result, email_result]

        with patch.object(UcContact, "save", new_callable=AsyncMock):
            with patch.object(UcContactInbox, "save", new_callable=AsyncMock):
                builder = ContactInboxBuilder(
                    db=db, inbox_id=10, source_id="src1", carrier_id=5
                )
                contact, ci = await builder.find_or_create(
                    name="John", email="john@test.com", telegram_id="tg123"
                )

        assert contact.name == "John"
        assert contact.email == "john@test.com"
        assert contact.telegram_id == "tg123"
        assert contact.carrier_id == 5
        assert ci.inbox_id == 10
        assert ci.source_id == "src1"

    async def test_finds_existing_contact_by_identifier_and_creates_inbox(self):
        db = mock_db()

        existing_contact = MagicMock(spec=UcContact)
        existing_contact.id = 50

        ci_result = MagicMock()
        ci_result.first.return_value = None

        id_result = MagicMock()
        id_result.first.return_value = existing_contact

        db.exec.side_effect = [
            _no_other_carriers(),
            ci_result,
            _no_other_carriers(),
            ci_result,
            id_result,
        ]

        with patch.object(UcContactInbox, "save", new_callable=AsyncMock):
            builder = ContactInboxBuilder(db=db, inbox_id=10, source_id="src1")
            contact, ci = await builder.find_or_create(telegram_id="tg123")

        assert contact.id == 50
        assert ci.contact_id == 50

    async def test_finds_existing_contact_by_email(self):
        db = mock_db()

        existing_contact = MagicMock(spec=UcContact)
        existing_contact.id = 70

        ci_result = MagicMock()
        ci_result.first.return_value = None

        email_result = MagicMock()
        email_result.first.return_value = existing_contact

        db.exec.side_effect = [
            _no_other_carriers(),
            ci_result,
            _no_other_carriers(),
            ci_result,
            email_result,
        ]

        with patch.object(UcContactInbox, "save", new_callable=AsyncMock):
            builder = ContactInboxBuilder(db=db, inbox_id=10, source_id="src1")
            contact, ci = await builder.find_or_create(email="jane@test.com")

        assert contact.id == 70

    async def test_finds_existing_contact_by_phone_when_no_identifier_or_email(self):
        db = mock_db()

        existing_contact = MagicMock(spec=UcContact)
        existing_contact.id = 60

        ci_result = MagicMock()
        ci_result.first.return_value = None

        phone_result = MagicMock()
        phone_result.first.return_value = existing_contact

        db.exec.side_effect = [
            _no_other_carriers(),
            ci_result,
            _no_other_carriers(),
            ci_result,
            phone_result,
        ]

        with patch.object(UcContactInbox, "save", new_callable=AsyncMock):
            builder = ContactInboxBuilder(db=db, inbox_id=10, source_id="src1")
            contact, ci = await builder.find_or_create(phone_number="+1234567890")

        assert contact.id == 60

    async def test_rebinds_contact_when_contact_inbox_present_but_contact_missing(self):
        """If the contact_inbox row exists but the contact was deleted, we
        should fall through to the create path."""
        db = mock_db()

        orphan_inbox = MagicMock(spec=UcContactInbox)
        orphan_inbox.contact_id = 999

        ci_result = MagicMock()
        ci_result.first.return_value = orphan_inbox

        # After the orphan, we fall through to the identifier/email/phone path
        id_result = MagicMock()
        id_result.first.return_value = None
        email_result = MagicMock()
        email_result.first.return_value = None

        db.exec.side_effect = [
            _no_other_carriers(),
            ci_result,
            _no_other_carriers(),
            ci_result,
            id_result,
            email_result,
        ]

        with patch.object(UcContact, "find", return_value=None):
            with patch.object(UcContact, "save", new_callable=AsyncMock):
                with patch.object(UcContactInbox, "save", new_callable=AsyncMock):
                    builder = ContactInboxBuilder(db=db, inbox_id=10, source_id="src1")
                    contact, ci = await builder.find_or_create(
                        name="Ghost", email="ghost@test.com"
                    )

        assert contact.name == "Ghost"
        assert ci.source_id == "src1"
