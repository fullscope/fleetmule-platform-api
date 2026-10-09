"""Unit tests for IncomingEmailService."""

from __future__ import annotations

from unittest.mock import AsyncMock, MagicMock, patch

from fleetmule_core.models.uc_conversation import ConversationStatus, UcConversation
from fleetmule_core.models.uc_message import (
    ContentType,
    MessageStatus,
    MessageType,
    UcMessage,
)

from src.events.dispatcher import UcEventDispatcher
from src.events.types import UcEventType
from src.services.unifiedchat_service.builders.contact_inbox_builder import (
    ContactInboxBuilder,
)
from src.services.unifiedchat_service.builders.conversation_builder import (
    ConversationBuilder,
)
from src.services.unifiedchat_service.builders.message_builder import MessageBuilder
from src.services.unifiedchat_service.email.incoming import IncomingEmailService
from tests.fakes import ingest_on_mocked_session


def make_conversation(carrier_id: int | None = None) -> MagicMock:
    conv = MagicMock(spec=UcConversation)
    conv.id = 1
    conv.carrier_id = carrier_id
    conv.status = ConversationStatus.pending
    return conv


def make_message() -> MagicMock:
    msg = MagicMock(spec=UcMessage)
    msg.id = 1
    msg.content = "hello"
    msg.content_type = ContentType.text
    msg.message_type = MessageType.incoming
    msg.status = MessageStatus.sent
    return msg


def mock_db(already_ingested: bool = False) -> AsyncMock:
    """A session whose queries answer "no such row" unless told otherwise.

    ``process`` asks whether this inbox already holds the ``Message-ID`` before
    recording anything, and a bare ``AsyncMock`` answers every query with a
    truthy mock — which reads as "already ingested" and skips the message.
    """
    db = AsyncMock()
    result = MagicMock()
    stored = make_message()
    stored.content_attributes = {}
    result.first.return_value = stored if already_ingested else None
    db.exec = AsyncMock(return_value=result)
    db.add = MagicMock()  # Session.add is synchronous
    return db


def mock_dispatcher() -> AsyncMock:
    d = AsyncMock(spec=UcEventDispatcher)
    d.dispatch = AsyncMock()
    return d


def mock_inbox() -> MagicMock:
    inbox = MagicMock()
    inbox.id = 10
    inbox.lock_to_single_conversation = False
    return inbox


class TestIncomingEmailService:
    def _make_svc(self, db=None, dispatcher=None):
        return IncomingEmailService(
            db=db or mock_db(),
            inbox=mock_inbox(),
            dispatcher=dispatcher or mock_dispatcher(),
        )

    async def test_process_preserves_content_attributes(self):
        db = mock_db()
        dispatcher = mock_dispatcher()

        contact = MagicMock()
        contact.id = 100
        conv = make_conversation(carrier_id=5)
        msg = make_message()

        create_mock = AsyncMock(return_value=msg)

        svc = self._make_svc(db=db, dispatcher=dispatcher)

        with (
            patch.object(
                ContactInboxBuilder,
                "find_or_create",
                new_callable=AsyncMock,
                return_value=(contact, MagicMock()),
            ),
            patch.object(
                ConversationBuilder,
                "find_or_create",
                new_callable=AsyncMock,
                return_value=(conv, False),
            ),
            patch.object(MessageBuilder, "create", create_mock),
        ):
            await svc.process(
                {
                    "from_address": "sender@test.com",
                    "message_id": "msg_001",
                    "subject": "Test Subject",
                    "body_text": "plain text body",
                    "body_html": "<p>html body</p>",
                    "cc_addresses": ["cc@test.com"],
                    "in_reply_to": "ref_123",
                    "attachments": [{"name": "file.pdf"}],
                    "inbox_id": "am_inbox_42",
                }
            )

        call_kwargs = create_mock.call_args[1]
        attrs = call_kwargs["content_attributes"]
        assert attrs["subject"] == "Test Subject"
        assert attrs["body_html"] == "<p>html body</p>"
        assert attrs["cc"] == ["cc@test.com"]
        assert attrs["in_reply_to"] == "ref_123"
        assert attrs["attachments"] == [{"name": "file.pdf"}]
        assert attrs["agentmail_inbox_id"] == "am_inbox_42"
        assert attrs["agentmail_message_id"] == "msg_001"
        assert call_kwargs["content"] == "plain text body"
        assert call_kwargs["source_id"] == "msg_001"

    async def test_process_uses_html_body_when_no_text(self):
        db = mock_db()
        dispatcher = mock_dispatcher()

        contact = MagicMock()
        contact.id = 100
        conv = make_conversation()
        msg = make_message()

        create_mock = AsyncMock(return_value=msg)

        svc = self._make_svc(db=db, dispatcher=dispatcher)

        with (
            patch.object(
                ContactInboxBuilder,
                "find_or_create",
                new_callable=AsyncMock,
                return_value=(contact, MagicMock()),
            ),
            patch.object(
                ConversationBuilder,
                "find_or_create",
                new_callable=AsyncMock,
                return_value=(conv, False),
            ),
            patch.object(MessageBuilder, "create", create_mock),
        ):
            await svc.process(
                {
                    "from_address": "sender@test.com",
                    "message_id": "msg_002",
                    "subject": "",
                    "body_text": "",
                    "body_html": "<p>only html</p>",
                }
            )

        call_kwargs = create_mock.call_args[1]
        assert call_kwargs["content"] == "<p>only html</p>"

    async def test_process_returns_early_with_no_sender(self):
        dispatcher = mock_dispatcher()
        svc = self._make_svc(dispatcher=dispatcher)

        await svc.process({"from_address": ""})

        dispatcher.dispatch.assert_not_called()

    async def test_process_dispatches_message_and_inbox_updated_for_existing_conversation(
        self,
    ):
        """Reusing an existing conversation should not dispatch CONVERSATION_CREATED."""
        dispatcher = mock_dispatcher()
        svc = self._make_svc(dispatcher=dispatcher)

        contact = MagicMock(id=101)
        conv = make_conversation(carrier_id=5)
        msg = make_message()

        with (
            ingest_on_mocked_session(msg) as create_msg,
            patch.object(
                ContactInboxBuilder,
                "find_or_create",
                new_callable=AsyncMock,
                return_value=(contact, MagicMock()),
            ),
            patch.object(
                ConversationBuilder,
                "find_or_create",
                new_callable=AsyncMock,
                return_value=(conv, False),
            ),
            patch.object(MessageBuilder, "create", create_msg),
        ):
            await svc.process(
                {"from_address": "who@test.com", "message_id": "m1", "body_text": "hi"}
            )

        event_types = [call.args[0] for call in dispatcher.dispatch.await_args_list]
        assert UcEventType.MESSAGE_CREATED in event_types
        assert UcEventType.INBOX_UPDATED in event_types
        assert UcEventType.CONVERSATION_CREATED not in event_types

    async def test_process_dispatches_conversation_created_on_new_conversation(self):
        dispatcher = mock_dispatcher()
        svc = self._make_svc(dispatcher=dispatcher)

        contact = MagicMock(id=101)
        conv = make_conversation(carrier_id=5)
        msg = make_message()

        with (
            ingest_on_mocked_session(msg) as create_msg,
            patch.object(
                ContactInboxBuilder,
                "find_or_create",
                new_callable=AsyncMock,
                return_value=(contact, MagicMock()),
            ),
            patch.object(
                ConversationBuilder,
                "find_or_create",
                new_callable=AsyncMock,
                return_value=(conv, True),
            ),
            patch.object(MessageBuilder, "create", create_msg),
        ):
            await svc.process(
                {"from_address": "who@test.com", "message_id": "m1", "body_text": "hi"}
            )

        event_types = [call.args[0] for call in dispatcher.dispatch.await_args_list]
        assert UcEventType.CONVERSATION_CREATED in event_types

    async def test_process_without_attachments_omits_agentmail_keys(self):
        dispatcher = mock_dispatcher()
        svc = self._make_svc(dispatcher=dispatcher)

        contact = MagicMock(id=101)
        conv = make_conversation()
        msg = make_message()

        create_mock = AsyncMock(return_value=msg)

        with (
            patch.object(
                ContactInboxBuilder,
                "find_or_create",
                new_callable=AsyncMock,
                return_value=(contact, MagicMock()),
            ),
            patch.object(
                ConversationBuilder,
                "find_or_create",
                new_callable=AsyncMock,
                return_value=(conv, False),
            ),
            patch.object(MessageBuilder, "create", create_mock),
        ):
            await svc.process(
                {
                    "from_address": "who@test.com",
                    "message_id": "m1",
                    "body_text": "no attachments here",
                }
            )

        attrs = create_mock.call_args[1]["content_attributes"]
        assert "agentmail_inbox_id" not in attrs
        assert "agentmail_message_id" not in attrs
        assert "attachments" not in attrs

    async def test_a_message_id_this_inbox_already_holds_is_not_recorded_twice(self):
        """Every inbound transport can hand the same message over twice — a
        webhook redelivery, a poll resuming mid-batch, a sync watermark too
        coarse to express a position past its own last message. The conversation
        is found rather than created, so nothing else in the pipeline would
        notice a second identical entry being appended to it."""
        db = mock_db(already_ingested=True)
        dispatcher = mock_dispatcher()
        svc = self._make_svc(db=db, dispatcher=dispatcher)

        create_mock = AsyncMock(return_value=make_message())

        with (
            patch.object(
                ContactInboxBuilder,
                "find_or_create",
                new_callable=AsyncMock,
                return_value=(MagicMock(id=101), MagicMock()),
            ),
            patch.object(
                ConversationBuilder,
                "find_or_create",
                new_callable=AsyncMock,
                return_value=(make_conversation(carrier_id=5), False),
            ),
            patch.object(MessageBuilder, "create", create_mock),
        ):
            await svc.process(
                {
                    "from_address": "sender@test.com",
                    "message_id": "msg_001",
                    "body_text": "the same reply, polled again",
                }
            )

        create_mock.assert_not_awaited()
        dispatcher.dispatch.assert_not_called()
