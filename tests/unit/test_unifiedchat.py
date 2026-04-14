"""Unit tests for unified chat logic.

Covers: builders (MessageBuilder, ConversationBuilder, ContactInboxBuilder),
EventDispatcher, dedup utility, incoming message services (Twilio SMS, Email,
Telegram), voice StatusUpdateService, and Telegram content extraction.
"""

from __future__ import annotations

from unittest.mock import AsyncMock, MagicMock, patch

import pytest

from src.unifiedchat.builders.contact_inbox_builder import ContactInboxBuilder
from src.unifiedchat.builders.conversation_builder import ConversationBuilder
from src.unifiedchat.builders.message_builder import MessageBuilder
from src.unifiedchat.events.dispatcher import EventContext, EventDispatcher
from src.unifiedchat.events.types import EventType
from src.unifiedchat.models.conversation import ConversationStatus, UcConversation
from src.unifiedchat.models.message import (
    ContentType,
    MessageStatus,
    MessageType,
    UcMessage,
)
from src.unifiedchat.services.email.incoming_email_service import IncomingEmailService
from src.unifiedchat.services.telegram.incoming_message_service import (
    TelegramIncomingMessageService,
)
from src.unifiedchat.services.twilio.incoming_message_service import (
    TwilioIncomingMessageService,
)
from src.unifiedchat.services.voice.status_update_service import StatusUpdateService
from src.unifiedchat.utils.dedup import DEDUP_TTL_SECONDS, acquire_dedup_lock

# ---------------------------------------------------------------------------
# Helpers
# ---------------------------------------------------------------------------


def _make_conversation(
    id: int = 1,
    inbox_id: int = 10,
    contact_id: int = 20,
    status: str = ConversationStatus.pending,
    display_id: int = 1,
    account_id: int | None = None,
    identifier: str | None = None,
) -> MagicMock:
    conv = MagicMock(spec=UcConversation)
    conv.id = id
    conv.inbox_id = inbox_id
    conv.contact_id = contact_id
    conv.status = status
    conv.display_id = display_id
    conv.account_id = account_id
    conv.identifier = identifier
    conv.additional_attributes = {}
    conv.save = AsyncMock()
    return conv


def _make_message(
    id: int = 1,
    conversation_id: int = 1,
    inbox_id: int = 10,
    message_type: str = MessageType.incoming,
    content: str | None = "hello",
    content_type: str = ContentType.text,
    content_attributes: dict | None = None,
    source_id: str | None = None,
    status: str = MessageStatus.sent,
) -> MagicMock:
    msg = MagicMock(spec=UcMessage)
    msg.id = id
    msg.conversation_id = conversation_id
    msg.inbox_id = inbox_id
    msg.message_type = message_type
    msg.content = content
    msg.content_type = content_type
    msg.content_attributes = content_attributes or {}
    msg.source_id = source_id
    msg.status = status
    msg.account_id = None
    msg.sender_id = None
    msg.contact_id = None
    msg.private = False
    msg.save = AsyncMock()
    return msg


def _mock_db():
    """Return an AsyncMock posing as AsyncSession."""
    db = AsyncMock()
    db.exec = AsyncMock()
    return db


def _mock_dispatcher():
    d = AsyncMock(spec=EventDispatcher)
    d.dispatch = AsyncMock()
    return d


def _mock_inbox(lock_to_single: bool = False, inbox_id: int = 10):
    inbox = MagicMock()
    inbox.id = inbox_id
    inbox.lock_to_single_conversation = lock_to_single
    return inbox


# =====================================================================
# MessageBuilder
# =====================================================================


class TestMessageBuilderCreate:
    async def test_create_returns_message_with_correct_fields(self):
        db = _mock_db()

        with patch.object(UcMessage, "save", new_callable=AsyncMock) as mock_save:
            with patch.object(
                MessageBuilder, "_update_conversation_status", new_callable=AsyncMock
            ):
                builder = MessageBuilder(
                    db=db, conversation_id=1, inbox_id=10, account_id=5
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
        assert msg.account_id == 5
        assert msg.conversation_id == 1
        assert msg.inbox_id == 10
        assert msg.status == MessageStatus.sent
        mock_save.assert_called_once()

    async def test_create_defaults_content_attributes_to_empty_dict(self):
        db = _mock_db()
        with patch.object(UcMessage, "save", new_callable=AsyncMock):
            with patch.object(
                MessageBuilder, "_update_conversation_status", new_callable=AsyncMock
            ):
                builder = MessageBuilder(db=db, conversation_id=1, inbox_id=10)
                msg = await builder.create()
        assert msg.content_attributes == {}


class TestMessageBuilderUpdateConversationStatus:
    async def test_incoming_message_sets_conversation_to_pending(self):
        db = _mock_db()
        conv = _make_conversation(status=ConversationStatus.open)

        with patch.object(UcConversation, "find", return_value=conv):
            builder = MessageBuilder(db=db, conversation_id=1, inbox_id=10)
            await builder._update_conversation_status(MessageType.incoming)

        assert conv.status == ConversationStatus.pending
        conv.save.assert_called_once()

    async def test_incoming_message_on_already_pending_does_not_save(self):
        db = _mock_db()
        conv = _make_conversation(status=ConversationStatus.pending)

        with patch.object(UcConversation, "find", return_value=conv):
            builder = MessageBuilder(db=db, conversation_id=1, inbox_id=10)
            await builder._update_conversation_status(MessageType.incoming)

        conv.save.assert_not_called()

    async def test_outgoing_message_on_pending_sets_open(self):
        db = _mock_db()
        conv = _make_conversation(status=ConversationStatus.pending)

        with patch.object(UcConversation, "find", return_value=conv):
            builder = MessageBuilder(db=db, conversation_id=1, inbox_id=10)
            await builder._update_conversation_status(MessageType.outgoing)

        assert conv.status == ConversationStatus.open
        conv.save.assert_called_once()

    async def test_outgoing_message_on_open_does_not_change(self):
        db = _mock_db()
        conv = _make_conversation(status=ConversationStatus.open)

        with patch.object(UcConversation, "find", return_value=conv):
            builder = MessageBuilder(db=db, conversation_id=1, inbox_id=10)
            await builder._update_conversation_status(MessageType.outgoing)

        assert conv.status == ConversationStatus.open
        conv.save.assert_not_called()

    async def test_outgoing_message_on_resolved_does_not_change(self):
        db = _mock_db()
        conv = _make_conversation(status=ConversationStatus.resolved)

        with patch.object(UcConversation, "find", return_value=conv):
            builder = MessageBuilder(db=db, conversation_id=1, inbox_id=10)
            await builder._update_conversation_status(MessageType.outgoing)

        assert conv.status == ConversationStatus.resolved
        conv.save.assert_not_called()

    async def test_missing_conversation_does_not_error(self):
        db = _mock_db()
        with patch.object(UcConversation, "find", return_value=None):
            builder = MessageBuilder(db=db, conversation_id=999, inbox_id=10)
            await builder._update_conversation_status(MessageType.incoming)

    async def test_activity_message_does_not_change_status(self):
        db = _mock_db()
        conv = _make_conversation(status=ConversationStatus.open)

        with patch.object(UcConversation, "find", return_value=conv):
            builder = MessageBuilder(db=db, conversation_id=1, inbox_id=10)
            await builder._update_conversation_status(MessageType.activity)

        assert conv.status == ConversationStatus.open
        conv.save.assert_not_called()


# =====================================================================
# ConversationBuilder
# =====================================================================


class TestConversationBuilderFindOrCreate:
    async def test_returns_existing_by_identifier(self):
        db = _mock_db()
        existing = _make_conversation(id=42, identifier="call_abc")

        result_mock = MagicMock()
        result_mock.first.return_value = existing
        db.exec.return_value = result_mock

        builder = ConversationBuilder(db=db, inbox_id=10, contact_id=20)
        conv, created = await builder.find_or_create(identifier="call_abc")

        assert conv.id == 42
        assert created is False

    async def test_returns_existing_with_lock_to_single(self):
        db = _mock_db()
        existing = _make_conversation(id=55)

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
        db = _mock_db()
        existing = _make_conversation(id=77, status=ConversationStatus.open)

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
        db = _mock_db()

        find_result = MagicMock()
        find_result.first.return_value = None

        display_result = MagicMock()
        display_result.one.return_value = 4  # next will be 5

        db.exec.side_effect = [find_result, display_result]

        with patch.object(UcConversation, "save", new_callable=AsyncMock) as mock_save:
            builder = ConversationBuilder(
                db=db, inbox_id=10, contact_id=20, account_id=3
            )
            conv, created = await builder.find_or_create(
                status=ConversationStatus.pending,
                additional_attributes={"source": "sms"},
            )

        assert created is True
        assert conv.inbox_id == 10
        assert conv.contact_id == 20
        assert conv.account_id == 3
        assert conv.display_id == 5
        assert conv.status == ConversationStatus.pending
        assert conv.additional_attributes == {"source": "sms"}
        mock_save.assert_called_once()

    async def test_new_conversation_gets_display_id_1_when_none_exist(self):
        db = _mock_db()

        find_result = MagicMock()
        find_result.first.return_value = None

        display_result = MagicMock()
        display_result.one.return_value = 0  # coalesce(max, 0)

        db.exec.side_effect = [find_result, display_result]

        with patch.object(UcConversation, "save", new_callable=AsyncMock):
            builder = ConversationBuilder(db=db, inbox_id=10, contact_id=20)
            conv, created = await builder.find_or_create()

        assert conv.display_id == 1
        assert created is True


# =====================================================================
# ContactInboxBuilder
# =====================================================================


class TestContactInboxBuilderFindOrCreate:
    async def test_returns_existing_contact_inbox(self):
        db = _mock_db()

        from src.unifiedchat.models.contact import UcContact
        from src.unifiedchat.models.contact_inbox import UcContactInbox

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
        db = _mock_db()

        from src.unifiedchat.models.contact import UcContact
        from src.unifiedchat.models.contact_inbox import UcContactInbox

        # contact_inbox lookup returns None
        ci_result = MagicMock()
        ci_result.first.return_value = None

        # _find_existing_contact: identifier query returns None, email query returns None
        id_result = MagicMock()
        id_result.first.return_value = None
        email_result = MagicMock()
        email_result.first.return_value = None

        db.exec.side_effect = [ci_result, id_result, email_result]

        with patch.object(UcContact, "save", new_callable=AsyncMock):
            with patch.object(UcContactInbox, "save", new_callable=AsyncMock):
                builder = ContactInboxBuilder(
                    db=db, inbox_id=10, source_id="src1", account_id=5
                )
                contact, ci = await builder.find_or_create(
                    name="John", email="john@test.com", telegram_id="tg123"
                )

        assert contact.name == "John"
        assert contact.email == "john@test.com"
        assert contact.telegram_id == "tg123"
        assert contact.account_id == 5
        assert ci.inbox_id == 10
        assert ci.source_id == "src1"

    async def test_finds_existing_contact_by_identifier_and_creates_inbox(self):
        db = _mock_db()

        from src.unifiedchat.models.contact import UcContact
        from src.unifiedchat.models.contact_inbox import UcContactInbox

        existing_contact = MagicMock(spec=UcContact)
        existing_contact.id = 50

        ci_result = MagicMock()
        ci_result.first.return_value = None

        id_result = MagicMock()
        id_result.first.return_value = existing_contact

        db.exec.side_effect = [ci_result, id_result]

        with patch.object(UcContactInbox, "save", new_callable=AsyncMock):
            builder = ContactInboxBuilder(db=db, inbox_id=10, source_id="src1")
            contact, ci = await builder.find_or_create(telegram_id="tg123")

        assert contact.id == 50
        assert ci.contact_id == 50

    async def test_finds_existing_contact_by_phone_when_no_identifier_or_email(self):
        db = _mock_db()

        from src.unifiedchat.models.contact import UcContact
        from src.unifiedchat.models.contact_inbox import UcContactInbox

        existing_contact = MagicMock(spec=UcContact)
        existing_contact.id = 60

        ci_result = MagicMock()
        ci_result.first.return_value = None

        phone_result = MagicMock()
        phone_result.first.return_value = existing_contact

        db.exec.side_effect = [ci_result, phone_result]

        with patch.object(UcContactInbox, "save", new_callable=AsyncMock):
            builder = ContactInboxBuilder(db=db, inbox_id=10, source_id="src1")
            contact, ci = await builder.find_or_create(phone_number="+1234567890")

        assert contact.id == 60


# =====================================================================
# EventDispatcher
# =====================================================================


class TestEventDispatcher:
    async def test_dispatch_calls_registered_listeners(self):
        redis = AsyncMock()
        dispatcher = EventDispatcher(redis=redis, db_session_factory=MagicMock())

        listener1 = AsyncMock()
        listener2 = AsyncMock()
        dispatcher.register(EventType.MESSAGE_CREATED, listener1)
        dispatcher.register(EventType.MESSAGE_CREATED, listener2)

        payload = {"message_id": 1}
        await dispatcher.dispatch(EventType.MESSAGE_CREATED, payload)

        listener1.assert_called_once()
        listener2.assert_called_once()
        # Verify payload and context are passed
        call_args = listener1.call_args
        assert call_args[0][0] == payload
        assert isinstance(call_args[0][1], EventContext)
        assert call_args[0][1].event_type == EventType.MESSAGE_CREATED

    async def test_dispatch_isolates_listener_errors(self):
        redis = AsyncMock()
        dispatcher = EventDispatcher(redis=redis, db_session_factory=MagicMock())

        failing_listener = AsyncMock(side_effect=RuntimeError("boom"))
        surviving_listener = AsyncMock()

        dispatcher.register(EventType.MESSAGE_CREATED, failing_listener)
        dispatcher.register(EventType.MESSAGE_CREATED, surviving_listener)

        await dispatcher.dispatch(EventType.MESSAGE_CREATED, {"id": 1})

        failing_listener.assert_called_once()
        surviving_listener.assert_called_once()

    async def test_dispatch_with_no_listeners_does_not_error(self):
        redis = AsyncMock()
        dispatcher = EventDispatcher(redis=redis, db_session_factory=MagicMock())
        await dispatcher.dispatch(EventType.INBOX_UPDATED, {"inbox_id": 1})

    async def test_register_multiple_event_types(self):
        redis = AsyncMock()
        dispatcher = EventDispatcher(redis=redis, db_session_factory=MagicMock())

        listener_a = AsyncMock()
        listener_b = AsyncMock()
        dispatcher.register(EventType.MESSAGE_CREATED, listener_a)
        dispatcher.register(EventType.CONVERSATION_CREATED, listener_b)

        await dispatcher.dispatch(EventType.MESSAGE_CREATED, {})
        await dispatcher.dispatch(EventType.CONVERSATION_CREATED, {})

        listener_a.assert_called_once()
        listener_b.assert_called_once()

    async def test_context_includes_celery(self):
        redis = AsyncMock()
        celery = MagicMock()
        dispatcher = EventDispatcher(
            redis=redis, db_session_factory=MagicMock(), celery=celery
        )

        listener = AsyncMock()
        dispatcher.register(EventType.INBOX_UPDATED, listener)

        await dispatcher.dispatch(EventType.INBOX_UPDATED, {})

        ctx = listener.call_args[0][1]
        assert ctx.celery is celery
        assert ctx.redis is redis


# =====================================================================
# Dedup Utility
# =====================================================================


class TestAcquireDedupLock:
    async def test_acquires_lock_for_new_source_id(self):
        redis = AsyncMock()
        redis.set.return_value = True

        result = await acquire_dedup_lock(redis, "msg_123", "sms")

        assert result is True
        redis.set.assert_called_once_with(
            "uc:dedup:sms:msg_123", "1", nx=True, ex=DEDUP_TTL_SECONDS
        )

    async def test_returns_false_for_duplicate(self):
        redis = AsyncMock()
        redis.set.return_value = None  # Redis SET NX returns None when key exists

        result = await acquire_dedup_lock(redis, "msg_123", "sms")

        assert result is False

    async def test_key_format_includes_channel_type(self):
        redis = AsyncMock()
        redis.set.return_value = True

        await acquire_dedup_lock(redis, "abc", "telegram")

        key = redis.set.call_args[0][0]
        assert key == "uc:dedup:telegram:abc"

    async def test_ttl_is_300_seconds(self):
        assert DEDUP_TTL_SECONDS == 300


# =====================================================================
# Telegram _extract_content
# =====================================================================


class TestTelegramExtractContent:
    def _service(self):
        return TelegramIncomingMessageService(
            db=_mock_db(),
            chat_id="123",
            chat_type="private",
            chat_title=None,
            inbox=_mock_inbox(),
            dispatcher=_mock_dispatcher(),
        )

    async def test_text_message(self):
        svc = self._service()
        content, ct, _attrs = await svc._extract_content({"text": "hello world"})
        assert content == "hello world"
        assert ct == ContentType.text

    async def test_photo_with_caption(self):
        svc = self._service()
        content, ct, _attrs = await svc._extract_content({"photo": [{}], "caption": "sunset"})
        assert content == "sunset"
        assert ct == ContentType.image

    async def test_photo_without_caption(self):
        svc = self._service()
        content, ct, _attrs = await svc._extract_content({"photo": [{}]})
        assert content is None
        assert ct == ContentType.image

    async def test_document(self):
        svc = self._service()
        content, ct, _attrs = await svc._extract_content({"document": {"file_id": "x"}})
        assert content == "Document"
        assert ct == ContentType.file

    async def test_audio(self):
        svc = self._service()
        content, ct, _attrs = await svc._extract_content({"audio": {"file_id": "x"}})
        assert content == "Audio"
        assert ct == ContentType.audio

    async def test_video(self):
        svc = self._service()
        content, ct, _attrs = await svc._extract_content({"video": {"file_id": "x"}})
        assert content == "Video"
        assert ct == ContentType.video

    async def test_voice(self):
        svc = self._service()
        content, ct, _attrs = await svc._extract_content({"voice": {"file_id": "x"}})
        assert content == "Voice message"
        assert ct == ContentType.audio

    async def test_sticker(self):
        svc = self._service()
        content, ct, _attrs = await svc._extract_content({"sticker": {"emoji": "😀"}})
        assert content == "😀"
        assert ct == ContentType.sticker

    async def test_contact(self):
        svc = self._service()
        content, ct, _attrs = await svc._extract_content({"contact": {"phone_number": "+123"}})
        assert content == "+123"
        assert ct == ContentType.contact

    async def test_location(self):
        svc = self._service()
        content, ct, _attrs = await svc._extract_content(
            {"location": {"latitude": 40.7, "longitude": -74.0}}
        )
        assert content == "40.7,-74.0"
        assert ct == ContentType.location

    async def test_empty_message_defaults_to_text(self):
        svc = self._service()
        content, ct, _attrs = await svc._extract_content({})
        assert content is None
        assert ct == ContentType.text


# =====================================================================
# TwilioIncomingMessageService
# =====================================================================


class TestTwilioIncomingMessageService:
    def _make_svc(self, db=None, inbox=None, dispatcher=None):
        return TwilioIncomingMessageService(
            db=db or _mock_db(),
            channel=MagicMock(),
            inbox=inbox or _mock_inbox(inbox_id=10),
            dispatcher=dispatcher or _mock_dispatcher(),
        )

    async def test_process_creates_contact_conversation_message_and_dispatches(self):
        db = _mock_db()
        dispatcher = _mock_dispatcher()

        contact = MagicMock()
        contact.id = 100
        conv = _make_conversation(id=1, account_id=5)
        msg = _make_message(id=50)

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
                return_value=(conv, True),
            ),
            patch.object(
                MessageBuilder, "create", new_callable=AsyncMock, return_value=msg
            ),
        ):
            await svc.process(
                {
                    "From": "+15551234",
                    "MessageSid": "SM123",
                    "Body": "Hello",
                    "NumMedia": "0",
                }
            )

        assert dispatcher.dispatch.call_count == 3
        event_types = [call[0][0] for call in dispatcher.dispatch.call_args_list]
        assert EventType.MESSAGE_CREATED in event_types
        assert EventType.CONVERSATION_CREATED in event_types
        assert EventType.INBOX_UPDATED in event_types

    async def test_process_skips_conversation_created_when_existing(self):
        db = _mock_db()
        dispatcher = _mock_dispatcher()

        contact = MagicMock()
        contact.id = 100
        conv = _make_conversation(id=1, account_id=5)
        msg = _make_message(id=50)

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
            patch.object(
                MessageBuilder, "create", new_callable=AsyncMock, return_value=msg
            ),
        ):
            await svc.process(
                {
                    "From": "+15551234",
                    "MessageSid": "SM123",
                    "Body": "Hello",
                    "NumMedia": "0",
                }
            )

        assert dispatcher.dispatch.call_count == 2
        event_types = [call[0][0] for call in dispatcher.dispatch.call_args_list]
        assert EventType.CONVERSATION_CREATED not in event_types

    async def test_process_handles_media_attachments(self):
        db = _mock_db()
        dispatcher = _mock_dispatcher()

        contact = MagicMock()
        contact.id = 100
        conv = _make_conversation()
        msg = _make_message()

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
                    "From": "+15551234",
                    "MessageSid": "SM456",
                    "Body": "",
                    "NumMedia": "2",
                    "MediaUrl0": "https://example.com/img1.jpg",
                    "MediaContentType0": "image/jpeg",
                    "MediaUrl1": "https://example.com/img2.png",
                    "MediaContentType1": "image/png",
                }
            )

        call_kwargs = create_mock.call_args[1]
        assert call_kwargs["content_type"] == ContentType.image
        assert len(call_kwargs["content_attributes"]["media"]) == 2
        assert (
            call_kwargs["content_attributes"]["media"][0]["url"]
            == "https://example.com/img1.jpg"
        )

    async def test_process_returns_early_with_no_sender(self):
        dispatcher = _mock_dispatcher()
        svc = self._make_svc(dispatcher=dispatcher)

        await svc.process({"From": "", "MessageSid": "SM1", "Body": "hi"})

        dispatcher.dispatch.assert_not_called()


# =====================================================================
# IncomingEmailService
# =====================================================================


class TestIncomingEmailService:
    def _make_svc(self, db=None, dispatcher=None):
        return IncomingEmailService(
            db=db or _mock_db(),
            inbox=_mock_inbox(),
            dispatcher=dispatcher or _mock_dispatcher(),
        )

    async def test_process_preserves_content_attributes(self):
        db = _mock_db()
        dispatcher = _mock_dispatcher()

        contact = MagicMock()
        contact.id = 100
        conv = _make_conversation(account_id=5)
        msg = _make_message()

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
                }
            )

        call_kwargs = create_mock.call_args[1]
        attrs = call_kwargs["content_attributes"]
        assert attrs["subject"] == "Test Subject"
        assert attrs["body_html"] == "<p>html body</p>"
        assert attrs["cc"] == ["cc@test.com"]
        assert attrs["in_reply_to"] == "ref_123"
        assert attrs["attachments"] == [{"name": "file.pdf"}]
        assert call_kwargs["content"] == "plain text body"
        assert call_kwargs["source_id"] == "msg_001"

    async def test_process_uses_html_body_when_no_text(self):
        db = _mock_db()
        dispatcher = _mock_dispatcher()

        contact = MagicMock()
        contact.id = 100
        conv = _make_conversation()
        msg = _make_message()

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
        dispatcher = _mock_dispatcher()
        svc = self._make_svc(dispatcher=dispatcher)

        await svc.process({"from_address": ""})

        dispatcher.dispatch.assert_not_called()


# =====================================================================
# TelegramIncomingMessageService (full flow)
# =====================================================================


class TestTelegramIncomingMessageService:
    async def test_process_extracts_sender_name(self):
        db = _mock_db()
        dispatcher = _mock_dispatcher()

        contact = MagicMock()
        contact.id = 100

        find_or_create_mock = AsyncMock(return_value=(contact, MagicMock()))

        conv = _make_conversation(account_id=5)
        msg = _make_message()

        svc = TelegramIncomingMessageService(
            db=db, chat_id="12345", chat_type="private", chat_title=None, inbox=_mock_inbox(), dispatcher=dispatcher
        )

        with (
            patch.object(ContactInboxBuilder, "find_or_create", find_or_create_mock),
            patch.object(
                ConversationBuilder,
                "find_or_create",
                new_callable=AsyncMock,
                return_value=(conv, True),
            ),
            patch.object(
                MessageBuilder, "create", new_callable=AsyncMock, return_value=msg
            ),
            patch.object(svc, "_ensure_channel_telegram", new_callable=AsyncMock),
        ):
            await svc.process(
                {
                    "from": {
                        "id": 12345,
                        "first_name": "John",
                        "last_name": "Doe",
                        "username": "johndoe",
                    },
                    "text": "hello",
                    "message_id": 99,
                }
            )

        call_kwargs = find_or_create_mock.call_args[1]
        assert call_kwargs["name"] == "John Doe"
        assert call_kwargs["telegram_id"] == "12345"
        assert call_kwargs["telegram_username"] == "johndoe"

    async def test_process_returns_early_with_no_sender_id(self):
        dispatcher = _mock_dispatcher()
        svc = TelegramIncomingMessageService(
            db=_mock_db(),
            chat_id="",
            chat_type="private",
            chat_title=None,
            inbox=_mock_inbox(),
            dispatcher=dispatcher,
        )

        await svc.process({"from": {}, "text": "hi"})

        dispatcher.dispatch.assert_not_called()


# =====================================================================
# Voice StatusUpdateService
# =====================================================================


class TestStatusUpdateService:
    def _setup_msg_and_conv(self, db, msg, conv):
        """Wire db.exec to return msg, and patch UcConversation.find to return conv."""
        result_mock = MagicMock()
        result_mock.first.return_value = msg
        db.exec.return_value = result_mock

    async def test_process_sets_call_started_at_on_in_progress(self):
        db = _mock_db()
        dispatcher = _mock_dispatcher()

        msg = _make_message(
            source_id="CA123",
            content_attributes={"data": {"call_direction": "inbound"}},
        )
        conv = _make_conversation(id=1, account_id=5)
        self._setup_msg_and_conv(db, msg, conv)

        with patch.object(
            UcConversation, "find", new_callable=AsyncMock, return_value=conv
        ):
            svc = StatusUpdateService(db=db, dispatcher=dispatcher)
            await svc.process({"CallSid": "CA123", "CallStatus": "in-progress"})

        data = msg.content_attributes["data"]
        assert data["status"] == "in-progress"
        assert "call_started_at" in data
        assert isinstance(data["call_started_at"], int)

    async def test_process_sets_call_ended_at_and_duration_on_completed(self):
        db = _mock_db()
        dispatcher = _mock_dispatcher()

        started_ts = 1700000000
        msg = _make_message(
            source_id="CA123",
            content_attributes={
                "data": {"call_direction": "inbound", "call_started_at": started_ts}
            },
        )
        conv = _make_conversation(id=1, account_id=5)
        self._setup_msg_and_conv(db, msg, conv)

        with patch.object(
            UcConversation, "find", new_callable=AsyncMock, return_value=conv
        ):
            svc = StatusUpdateService(db=db, dispatcher=dispatcher)
            await svc.process({"CallSid": "CA123", "CallStatus": "completed"})

        data = msg.content_attributes["data"]
        assert data["status"] == "completed"
        assert "call_ended_at" in data
        assert data["call_duration"] == data["call_ended_at"] - started_ts

    async def test_process_no_duration_when_no_started_at(self):
        db = _mock_db()
        dispatcher = _mock_dispatcher()

        msg = _make_message(source_id="CA123", content_attributes={"data": {}})
        conv = _make_conversation(id=1, account_id=5)
        self._setup_msg_and_conv(db, msg, conv)

        with patch.object(
            UcConversation, "find", new_callable=AsyncMock, return_value=conv
        ):
            svc = StatusUpdateService(db=db, dispatcher=dispatcher)
            await svc.process({"CallSid": "CA123", "CallStatus": "no-answer"})

        data = msg.content_attributes["data"]
        assert data["status"] == "no-answer"
        assert "call_ended_at" in data
        assert "call_duration" not in data

    async def test_process_dispatches_three_events(self):
        db = _mock_db()
        dispatcher = _mock_dispatcher()

        msg = _make_message(source_id="CA123", content_attributes={"data": {}})
        conv = _make_conversation(id=1, account_id=5, inbox_id=10)
        self._setup_msg_and_conv(db, msg, conv)

        with patch.object(
            UcConversation, "find", new_callable=AsyncMock, return_value=conv
        ):
            svc = StatusUpdateService(db=db, dispatcher=dispatcher)
            await svc.process({"CallSid": "CA123", "CallStatus": "ringing"})

        assert dispatcher.dispatch.call_count == 3
        event_types = [call[0][0] for call in dispatcher.dispatch.call_args_list]
        assert EventType.CONVERSATION_UPDATED in event_types
        assert EventType.INBOX_UPDATED in event_types
        assert EventType.CALL_STATUS_UPDATED in event_types

    async def test_process_returns_early_with_no_call_sid(self):
        db = _mock_db()
        dispatcher = _mock_dispatcher()
        svc = StatusUpdateService(db=db, dispatcher=dispatcher)

        await svc.process({"CallSid": "", "CallStatus": "completed"})

        dispatcher.dispatch.assert_not_called()

    async def test_process_returns_early_when_message_not_found(self):
        db = _mock_db()
        dispatcher = _mock_dispatcher()

        result_mock = MagicMock()
        result_mock.first.return_value = None
        db.exec.return_value = result_mock

        svc = StatusUpdateService(db=db, dispatcher=dispatcher)
        await svc.process({"CallSid": "CA_UNKNOWN", "CallStatus": "completed"})

        dispatcher.dispatch.assert_not_called()

    async def test_process_returns_early_when_conversation_not_found(self):
        db = _mock_db()
        dispatcher = _mock_dispatcher()

        msg = _make_message(source_id="CA123", content_attributes={"data": {}})
        result_mock = MagicMock()
        result_mock.first.return_value = msg
        db.exec.return_value = result_mock

        with patch.object(
            UcConversation, "find", new_callable=AsyncMock, return_value=None
        ):
            svc = StatusUpdateService(db=db, dispatcher=dispatcher)
            await svc.process({"CallSid": "CA123", "CallStatus": "completed"})

        dispatcher.dispatch.assert_not_called()

    async def test_call_status_updated_payload_includes_details(self):
        db = _mock_db()
        dispatcher = _mock_dispatcher()

        msg = _make_message(
            id=7,
            source_id="CA123",
            content_attributes={
                "data": {"call_direction": "outbound", "from": "+1", "to": "+2"}
            },
        )
        conv = _make_conversation(id=3, account_id=5)
        self._setup_msg_and_conv(db, msg, conv)

        with patch.object(
            UcConversation, "find", new_callable=AsyncMock, return_value=conv
        ):
            svc = StatusUpdateService(db=db, dispatcher=dispatcher)
            await svc.process({"CallSid": "CA123", "CallStatus": "ringing"})

        # Find the CALL_STATUS_UPDATED dispatch
        for call in dispatcher.dispatch.call_args_list:
            if call[0][0] == EventType.CALL_STATUS_UPDATED:
                payload = call[0][1]
                assert payload["conversation_id"] == 3
                assert payload["message_id"] == 7
                assert payload["call_status"] == "ringing"
                assert payload["call_direction"] == "outbound"
                assert payload["call_sid"] == "CA123"
                assert payload["from"] == "+1"
                assert payload["to"] == "+2"
                break
        else:
            pytest.fail("CALL_STATUS_UPDATED event not dispatched")
