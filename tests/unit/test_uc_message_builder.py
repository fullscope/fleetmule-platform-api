"""Unit tests for MessageBuilder."""

from __future__ import annotations

from unittest.mock import AsyncMock, MagicMock, patch

from fleetmule_core.models.uc_conversation import ConversationStatus, UcConversation
from fleetmule_core.models.uc_message import (
    ChannelType,
    ContentType,
    MessageStatus,
    MessageType,
    UcMessage,
)

from src.services.unifiedchat_service.builders.message_builder import MessageBuilder


def make_conversation(status: str = ConversationStatus.pending) -> MagicMock:
    conv = MagicMock(spec=UcConversation)
    conv.status = status
    conv.save = AsyncMock()
    return conv


def mock_db() -> AsyncMock:
    db = AsyncMock()
    db.exec = AsyncMock()
    return db


class TestMessageBuilderCreate:
    async def test_create_returns_message_with_correct_fields(self):
        db = mock_db()

        with patch.object(UcMessage, "save", new_callable=AsyncMock) as mock_save:
            with patch.object(
                MessageBuilder, "_update_conversation_status", new_callable=AsyncMock
            ):
                builder = MessageBuilder(
                    db=db, conversation_id=1, inbox_id=10, carrier_id=5
                )
                msg = await builder.create(
                    content="hi",
                    content_type=ContentType.text,
                    message_type=MessageType.incoming,
                    source_id="sid123",
                    contact_id=20,
                )

        assert msg.content == "hi"
        assert msg.content_type == ContentType.text
        assert msg.message_type == MessageType.incoming
        assert msg.source_id == "sid123"
        assert msg.contact_id == 20
        assert msg.carrier_id == 5
        assert msg.conversation_id == 1
        assert msg.inbox_id == 10
        assert msg.status == MessageStatus.sent
        mock_save.assert_called_once()

    async def test_create_defaults_content_attributes_to_empty_dict(self):
        db = mock_db()
        with patch.object(UcMessage, "save", new_callable=AsyncMock):
            with patch.object(
                MessageBuilder, "_update_conversation_status", new_callable=AsyncMock
            ):
                builder = MessageBuilder(db=db, conversation_id=1, inbox_id=10)
                msg = await builder.create()
        assert msg.content_attributes == {}

    async def test_create_passes_channel_type_and_sender_metadata(self):
        db = mock_db()
        with patch.object(UcMessage, "save", new_callable=AsyncMock):
            with patch.object(
                MessageBuilder, "_update_conversation_status", new_callable=AsyncMock
            ):
                builder = MessageBuilder(db=db, conversation_id=1, inbox_id=10)
                msg = await builder.create(
                    content="hi",
                    channel_type=ChannelType.telegram,
                    sender_name="Alice",
                    sender_email="alice@test.com",
                )

        assert msg.channel_type == ChannelType.telegram
        assert msg.sender_name == "Alice"
        assert msg.sender_email == "alice@test.com"

    async def test_create_defaults_private_to_false(self):
        db = mock_db()
        with patch.object(UcMessage, "save", new_callable=AsyncMock):
            with patch.object(
                MessageBuilder, "_update_conversation_status", new_callable=AsyncMock
            ):
                builder = MessageBuilder(db=db, conversation_id=1, inbox_id=10)
                msg = await builder.create()
        assert msg.private is False

    async def test_create_respects_private_flag(self):
        db = mock_db()
        with patch.object(UcMessage, "save", new_callable=AsyncMock):
            with patch.object(
                MessageBuilder, "_update_conversation_status", new_callable=AsyncMock
            ):
                builder = MessageBuilder(db=db, conversation_id=1, inbox_id=10)
                msg = await builder.create(private=True)
        assert msg.private is True

    async def test_create_invokes_status_transition(self):
        db = mock_db()
        with patch.object(UcMessage, "save", new_callable=AsyncMock):
            with patch.object(
                MessageBuilder,
                "_update_conversation_status",
                new_callable=AsyncMock,
            ) as mock_update:
                builder = MessageBuilder(db=db, conversation_id=1, inbox_id=10)
                await builder.create(message_type=MessageType.outgoing)
        mock_update.assert_awaited_once_with(MessageType.outgoing)


class TestMessageBuilderUpdateConversationStatus:
    async def test_incoming_message_sets_conversation_to_pending(self):
        db = mock_db()
        conv = make_conversation(status=ConversationStatus.open)

        with patch.object(UcConversation, "find", return_value=conv):
            builder = MessageBuilder(db=db, conversation_id=1, inbox_id=10)
            await builder._update_conversation_status(MessageType.incoming)

        assert conv.status == ConversationStatus.pending
        conv.save.assert_called_once()

    async def test_incoming_message_on_already_pending_does_not_save(self):
        db = mock_db()
        conv = make_conversation(status=ConversationStatus.pending)

        with patch.object(UcConversation, "find", return_value=conv):
            builder = MessageBuilder(db=db, conversation_id=1, inbox_id=10)
            await builder._update_conversation_status(MessageType.incoming)

        conv.save.assert_not_called()

    async def test_outgoing_message_on_pending_sets_open(self):
        db = mock_db()
        conv = make_conversation(status=ConversationStatus.pending)

        with patch.object(UcConversation, "find", return_value=conv):
            builder = MessageBuilder(db=db, conversation_id=1, inbox_id=10)
            await builder._update_conversation_status(MessageType.outgoing)

        assert conv.status == ConversationStatus.open
        conv.save.assert_called_once()

    async def test_outgoing_message_on_open_does_not_change(self):
        db = mock_db()
        conv = make_conversation(status=ConversationStatus.open)

        with patch.object(UcConversation, "find", return_value=conv):
            builder = MessageBuilder(db=db, conversation_id=1, inbox_id=10)
            await builder._update_conversation_status(MessageType.outgoing)

        assert conv.status == ConversationStatus.open
        conv.save.assert_not_called()

    async def test_outgoing_message_on_resolved_does_not_change(self):
        db = mock_db()
        conv = make_conversation(status=ConversationStatus.resolved)

        with patch.object(UcConversation, "find", return_value=conv):
            builder = MessageBuilder(db=db, conversation_id=1, inbox_id=10)
            await builder._update_conversation_status(MessageType.outgoing)

        assert conv.status == ConversationStatus.resolved
        conv.save.assert_not_called()

    async def test_missing_conversation_does_not_error(self):
        db = mock_db()
        with patch.object(UcConversation, "find", return_value=None):
            builder = MessageBuilder(db=db, conversation_id=999, inbox_id=10)
            await builder._update_conversation_status(MessageType.incoming)

    async def test_activity_message_does_not_change_status(self):
        db = mock_db()
        conv = make_conversation(status=ConversationStatus.open)

        with patch.object(UcConversation, "find", return_value=conv):
            builder = MessageBuilder(db=db, conversation_id=1, inbox_id=10)
            await builder._update_conversation_status(MessageType.activity)

        assert conv.status == ConversationStatus.open
        conv.save.assert_not_called()
