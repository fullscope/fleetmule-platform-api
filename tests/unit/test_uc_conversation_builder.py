"""Unit tests for ConversationBuilder."""

from __future__ import annotations

from unittest.mock import AsyncMock, MagicMock, patch

from fleetmule_core.models.uc_conversation import ConversationStatus, UcConversation

from src.services.unifiedchat_service.builders.conversation_builder import (
    ConversationBuilder,
)


def make_conversation(
    id: int = 1,
    status: str = ConversationStatus.pending,
    identifier: str | None = None,
) -> MagicMock:
    conv = MagicMock(spec=UcConversation)
    conv.id = id
    conv.status = status
    conv.identifier = identifier
    return conv


def mock_db() -> AsyncMock:
    db = AsyncMock()
    db.exec = AsyncMock()
    return db


class TestConversationBuilderFindOrCreate:
    async def test_returns_existing_by_identifier(self):
        db = mock_db()
        existing = make_conversation(id=42, identifier="call_abc")

        result_mock = MagicMock()
        result_mock.first.return_value = existing
        db.exec.return_value = result_mock

        builder = ConversationBuilder(db=db, inbox_id=10, contact_id=20)
        conv, created = await builder.find_or_create(identifier="call_abc")

        assert conv.id == 42
        assert created is False

    async def test_returns_existing_with_lock_to_single(self):
        db = mock_db()
        existing = make_conversation(id=55)

        result_mock = MagicMock()
        result_mock.first.return_value = existing
        db.exec.return_value = result_mock

        builder = ConversationBuilder(
            db=db, inbox_id=10, contact_id=20, lock_to_single=True
        )
        conv, created = await builder.find_or_create()

        assert conv.id == 55
        assert created is False

    async def test_reuses_open_conversation_without_lock(self):
        db = mock_db()
        existing = make_conversation(id=77, status=ConversationStatus.open)

        result_mock = MagicMock()
        result_mock.first.return_value = existing
        db.exec.return_value = result_mock

        builder = ConversationBuilder(
            db=db, inbox_id=10, contact_id=20, lock_to_single=False
        )
        conv, created = await builder.find_or_create()

        assert conv.id == 77
        assert created is False

    async def test_creates_new_when_no_existing(self):
        db = mock_db()

        find_result = MagicMock()
        find_result.first.return_value = None

        display_result = MagicMock()
        display_result.one.return_value = 4  # next will be 5

        db.exec.side_effect = [find_result, find_result, display_result]

        with patch.object(UcConversation, "save", new_callable=AsyncMock) as mock_save:
            builder = ConversationBuilder(
                db=db, inbox_id=10, contact_id=20, carrier_id=3
            )
            conv, created = await builder.find_or_create(
                status=ConversationStatus.pending,
                additional_attributes={"source": "sms"},
            )

        assert created is True
        assert conv.inbox_id == 10
        assert conv.contact_id == 20
        assert conv.carrier_id == 3
        assert conv.display_id == 5
        assert conv.status == ConversationStatus.pending
        assert conv.additional_attributes == {"source": "sms"}
        mock_save.assert_called_once()

    async def test_new_conversation_gets_display_id_1_when_none_exist(self):
        db = mock_db()

        find_result = MagicMock()
        find_result.first.return_value = None

        display_result = MagicMock()
        display_result.one.return_value = 0  # coalesce(max, 0)

        db.exec.side_effect = [find_result, find_result, display_result]

        with patch.object(UcConversation, "save", new_callable=AsyncMock):
            builder = ConversationBuilder(db=db, inbox_id=10, contact_id=20)
            conv, created = await builder.find_or_create()

        assert conv.display_id == 1
        assert created is True

    async def test_identifier_match_takes_precedence_over_contact_reuse(self):
        """A matching identifier should be returned even when lock_to_single=True."""
        db = mock_db()
        existing = make_conversation(id=88, identifier="group_123")

        result_mock = MagicMock()
        result_mock.first.return_value = existing
        db.exec.return_value = result_mock

        builder = ConversationBuilder(
            db=db, inbox_id=10, contact_id=20, lock_to_single=True
        )
        conv, created = await builder.find_or_create(identifier="group_123")

        assert conv.id == 88
        assert created is False

    async def test_creates_empty_additional_attributes_when_none(self):
        db = mock_db()

        find_result = MagicMock()
        find_result.first.return_value = None

        display_result = MagicMock()
        display_result.one.return_value = 0

        db.exec.side_effect = [find_result, find_result, display_result]

        with patch.object(UcConversation, "save", new_callable=AsyncMock):
            builder = ConversationBuilder(db=db, inbox_id=10, contact_id=20)
            conv, _ = await builder.find_or_create()

        assert conv.additional_attributes == {}


_LOCK = "src.services.unifiedchat_service.builders.conversation_builder.uc_advisory_xact_lock"


class TestConversationBuilderUnderConcurrency:
    async def test_a_conversation_created_while_waiting_for_the_lock_is_reused(self):
        # Worker B looks, finds nothing, then waits on the lock while worker A
        # creates the conversation. B must find A's row on its second look
        # instead of creating a second conversation.
        db = mock_db()
        nothing = MagicMock()
        nothing.first.return_value = None
        created_by_other = MagicMock()
        created_by_other.first.return_value = make_conversation(id=77)
        db.exec.side_effect = [nothing, created_by_other]

        with (
            patch(_LOCK, new_callable=AsyncMock) as lock,
            patch.object(UcConversation, "save", new_callable=AsyncMock) as save,
        ):
            builder = ConversationBuilder(db=db, inbox_id=10, contact_id=20)
            conv, created = await builder.find_or_create()

        assert (conv.id, created) == (77, False)
        save.assert_not_awaited()
        assert [c.args[1] for c in lock.await_args_list] == ["uc:conv:10:contact:20"]
        # The lock is released by ending the transaction here, not left held
        # until the caller's next commit — after a provider call on send paths.
        db.commit.assert_awaited_once()

    async def test_a_conversation_found_without_the_lock_ends_no_transaction(self):
        db = mock_db()
        found = MagicMock()
        found.first.return_value = make_conversation(id=77)
        db.exec.side_effect = [found]

        with patch(_LOCK, new_callable=AsyncMock) as lock:
            builder = ConversationBuilder(db=db, inbox_id=10, contact_id=20)
            conv, created = await builder.find_or_create()

        assert (conv.id, created) == (77, False)
        lock.assert_not_awaited()
        db.commit.assert_not_awaited()

    async def test_create_takes_the_conversation_lock_then_the_display_id_lock(self):
        db = mock_db()
        nothing = MagicMock()
        nothing.first.return_value = None
        display = MagicMock()
        display.one.return_value = 4
        db.exec.side_effect = [nothing, nothing, display]

        with (
            patch(_LOCK, new_callable=AsyncMock) as lock,
            patch.object(UcConversation, "save", new_callable=AsyncMock),
        ):
            builder = ConversationBuilder(db=db, inbox_id=10, contact_id=20)
            conv, created = await builder.find_or_create(identifier="-100")

        assert created is True
        assert conv.display_id == 5
        assert [c.args[1] for c in lock.await_args_list] == [
            "uc:conv:10:id:-100",
            "uc:display_id",
        ]
