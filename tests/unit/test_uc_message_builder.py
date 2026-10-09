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
from fleetmule_core.models.user import User
from fleetmule_core.services.agent_identity_service import MOLLY_DISPLAY_NAME

from src.services.unifiedchat_service.builders.message_builder import MessageBuilder

_BUILDER_MODULE = "src.services.unifiedchat_service.builders.message_builder"


def make_conversation(status: str = ConversationStatus.pending) -> MagicMock:
    conv = MagicMock(spec=UcConversation)
    conv.status = status
    conv.save = AsyncMock()
    return conv


def mock_db() -> AsyncMock:
    db = AsyncMock()
    db.exec = AsyncMock()
    db.add = MagicMock()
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


class TestMessageBuilderOutgoingSender:
    """An outgoing message always says who sent it (ENG-1039).

    Without a stored name the Inbox fell back to the viewer's own name, so one
    PEV request read as sent by whoever opened the thread.
    """

    async def _create(self, db: AsyncMock, **kwargs) -> UcMessage:
        with (
            patch.object(UcMessage, "save", new_callable=AsyncMock),
            patch.object(
                MessageBuilder, "_update_conversation_status", new_callable=AsyncMock
            ),
            patch(f"{_BUILDER_MODULE}.add_member", new_callable=AsyncMock),
        ):
            builder = MessageBuilder(db=db, conversation_id=1, inbox_id=10)
            return await builder.create(**kwargs)

    async def test_system_send_without_a_user_is_molly(self):
        db = mock_db()
        msg = await self._create(db, message_type=MessageType.outgoing)

        assert msg.sender_name == MOLLY_DISPLAY_NAME
        assert msg.sender_email is None
        db.get.assert_not_called()

    async def test_send_on_behalf_of_a_person_carries_their_name(self):
        db = mock_db()
        db.get = AsyncMock(
            return_value=User(
                id=7,
                email="dana@carrier.test",
                first_name="Dana",
                last_name="Reyes",
            )
        )
        msg = await self._create(db, message_type=MessageType.outgoing, sender_id=7)

        db.get.assert_awaited_once_with(User, 7)
        assert msg.sender_name == "Dana Reyes"
        assert msg.sender_email == "dana@carrier.test"

    async def test_person_without_a_name_falls_back_to_their_email(self):
        db = mock_db()
        db.get = AsyncMock(
            return_value=User(id=7, email="ops@carrier.test", first_name="")
        )
        msg = await self._create(db, message_type=MessageType.outgoing, sender_id=7)

        assert msg.sender_name == "ops@carrier.test"

    async def test_molly_service_account_is_named_as_molly(self):
        db = mock_db()
        db.get = AsyncMock(
            return_value=User(
                id=9,
                email="molly@agents.fleetmule.internal",
                first_name="",
                last_name="",
                is_service=True,
            )
        )
        msg = await self._create(db, message_type=MessageType.outgoing, sender_id=9)

        assert msg.sender_name == MOLLY_DISPLAY_NAME
        # Her internal address is not a sender anyone should see.
        assert msg.sender_email is None

    async def test_caller_supplied_sender_is_kept(self):
        db = mock_db()
        db.get = AsyncMock()
        msg = await self._create(
            db,
            message_type=MessageType.outgoing,
            sender_id=7,
            sender_name="Sam",
            sender_email="sam@carrier.test",
        )

        db.get.assert_not_called()
        assert msg.sender_name == "Sam"
        assert msg.sender_email == "sam@carrier.test"

    async def test_incoming_message_is_left_alone(self):
        db = mock_db()
        db.get = AsyncMock()
        msg = await self._create(db, message_type=MessageType.incoming)

        db.get.assert_not_called()
        assert msg.sender_name is None


class TestMessageBuilderUpdateConversationStatus:
    async def test_incoming_message_sets_conversation_to_pending(self):
        db = mock_db()
        conv = make_conversation(status=ConversationStatus.open)

        with patch.object(UcConversation, "find", return_value=conv):
            builder = MessageBuilder(db=db, conversation_id=1, inbox_id=10)
            await builder._update_conversation_status(MessageType.incoming)

        assert conv.status == ConversationStatus.pending
        # Staged for the message's own commit, not committed apart from it.
        db.add.assert_called_once_with(conv)
        conv.save.assert_not_called()

    async def test_incoming_message_on_already_pending_does_not_save(self):
        db = mock_db()
        conv = make_conversation(status=ConversationStatus.pending)

        with patch.object(UcConversation, "find", return_value=conv):
            builder = MessageBuilder(db=db, conversation_id=1, inbox_id=10)
            await builder._update_conversation_status(MessageType.incoming)

        db.add.assert_not_called()

    async def test_outgoing_message_on_pending_sets_open(self):
        db = mock_db()
        conv = make_conversation(status=ConversationStatus.pending)

        with patch.object(UcConversation, "find", return_value=conv):
            builder = MessageBuilder(db=db, conversation_id=1, inbox_id=10)
            await builder._update_conversation_status(MessageType.outgoing)

        assert conv.status == ConversationStatus.open
        db.add.assert_called_once_with(conv)
        conv.save.assert_not_called()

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
