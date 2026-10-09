"""Unit tests for SmsIncomingMessageService.process flow."""

from __future__ import annotations

from unittest.mock import AsyncMock, MagicMock, patch

from fleetmule_core.models.uc_conversation import ConversationStatus, UcConversation
from fleetmule_core.models.uc_message import ChannelType, ContentType, UcMessage

from src.events.dispatcher import UcEventDispatcher
from src.events.types import UcEventType
from src.services.unifiedchat_service.builders.contact_inbox_builder import (
    ContactInboxBuilder,
)
from src.services.unifiedchat_service.builders.conversation_builder import (
    ConversationBuilder,
)
from src.services.unifiedchat_service.builders.message_builder import MessageBuilder
from src.services.unifiedchat_service.sms.incoming import SmsIncomingMessageService
from tests.fakes import ingest_on_mocked_session


def make_conversation(
    carrier_id: int | None = None,
    status: str = ConversationStatus.pending,
) -> MagicMock:
    conv = MagicMock(spec=UcConversation)
    conv.id = 1
    conv.carrier_id = carrier_id
    conv.status = status
    conv.save = AsyncMock()
    return conv


def make_message() -> MagicMock:
    msg = MagicMock(spec=UcMessage)
    msg.id = 1
    return msg


def mock_db() -> AsyncMock:
    """A session whose queries find nothing — no earlier copy of the message."""
    db = AsyncMock()
    result = MagicMock()
    result.first.return_value = None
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


def _service(db=None, dispatcher=None) -> SmsIncomingMessageService:
    return SmsIncomingMessageService(
        db=db or mock_db(),
        inbox=mock_inbox(),
        dispatcher=dispatcher or mock_dispatcher(),
    )


class TestSmsIncomingContactResolution:
    async def test_formats_from_phone_to_e164_before_contact_lookup(self):
        dispatcher = mock_dispatcher()
        svc = _service(dispatcher=dispatcher)

        contact = MagicMock(id=100, name=None)
        contact_inbox_mock = AsyncMock(return_value=(contact, MagicMock()))
        conv = make_conversation(carrier_id=5)
        msg = make_message()

        with (
            patch.object(ContactInboxBuilder, "find_or_create", contact_inbox_mock),
            patch.object(
                ConversationBuilder,
                "find_or_create",
                new_callable=AsyncMock,
                return_value=(conv, True),
            ),
            patch.object(
                MessageBuilder, "create", new_callable=AsyncMock, return_value=msg
            ),
            patch.object(svc, "_ensure_channel_phone", new_callable=AsyncMock),
        ):
            await svc.process(
                {
                    "MessageSid": "SMabc",
                    "From": "5551234567",
                    "To": "+15550000000",
                    "Body": "hello",
                }
            )

        kwargs = contact_inbox_mock.call_args[1]
        assert kwargs["phone_number"] == "+15551234567"

    async def test_returns_early_with_missing_from(self):
        dispatcher = mock_dispatcher()
        svc = _service(dispatcher=dispatcher)
        await svc.process({"MessageSid": "SMabc", "Body": "orphan"})
        dispatcher.dispatch.assert_not_called()


class TestSmsIncomingArchivedConversation:
    async def test_a_reply_into_an_archived_conversation_is_stored(self):
        dispatcher = mock_dispatcher()
        svc = _service(dispatcher=dispatcher)

        contact = MagicMock(id=100, name=None)
        conv = make_conversation(status=ConversationStatus.archived)

        with (
            ingest_on_mocked_session(make_message()) as create_msg,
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
            patch.object(svc, "_ensure_channel_phone", new_callable=AsyncMock),
        ):
            await svc.process(
                {
                    "MessageSid": "SMabc",
                    "From": "+15551234567",
                    "Body": "still there?",
                }
            )

        create_msg.assert_awaited_once()
        assert create_msg.await_args.kwargs["content"] == "still there?"
        events = [call.args[0] for call in dispatcher.dispatch.await_args_list]
        assert UcEventType.MESSAGE_CREATED in events


class TestSmsIncomingMessagePersistence:
    async def test_creates_text_message_with_expected_fields(self):
        dispatcher = mock_dispatcher()
        svc = _service(dispatcher=dispatcher)

        contact = MagicMock(id=100, name=None)
        conv = make_conversation(carrier_id=5)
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
                return_value=(conv, True),
            ),
            patch.object(MessageBuilder, "create", create_mock),
            patch.object(svc, "_ensure_channel_phone", new_callable=AsyncMock),
        ):
            await svc.process(
                {
                    "MessageSid": "SMxyz",
                    "From": "+15551234567",
                    "Body": "hey",
                }
            )

        kwargs = create_mock.call_args[1]
        assert kwargs["content"] == "hey"
        assert kwargs["content_type"] == ContentType.text
        assert kwargs["source_id"] == "SMxyz"
        assert kwargs["channel_type"] == ChannelType.sms
        assert kwargs["contact_id"] == 100

    async def test_mms_image_records_attachment_metadata(self):
        dispatcher = mock_dispatcher()
        svc = _service(dispatcher=dispatcher)

        contact = MagicMock(id=100, name=None)
        conv = make_conversation(carrier_id=5)
        msg = make_message()
        create_mock = AsyncMock(return_value=msg)

        # Twilio media is copied to S3 at ingest; stub the persistence so the
        # raw Twilio URL is replaced by S3-backed attachment metadata.
        stored_attachments = [
            {
                "attachment_id": "abc123",
                "s3_key": "clients/5/unifiedchat/inbox/1/received/abc123/mms_0.jpg",
                "content_type": "image/jpeg",
                "mime_type": "image/jpeg",
                "filename": "mms_0.jpg",
                "file_name": "mms_0.jpg",
                "size": 42,
                "file_size": 42,
            }
        ]
        persist_mock = AsyncMock(return_value=stored_attachments)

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
            patch.object(MessageBuilder, "create", create_mock),
            patch.object(svc, "_ensure_channel_phone", new_callable=AsyncMock),
            patch(
                "src.services.unifiedchat_service.sms.incoming."
                "persist_inbound_mms_media",
                persist_mock,
            ),
        ):
            await svc.process(
                {
                    "MessageSid": "SMmedia",
                    "From": "+15551234567",
                    "Body": "",
                    "NumMedia": "1",
                    "MediaUrl0": "https://api.twilio.com/media/abc.jpg",
                    "MediaContentType0": "image/jpeg",
                }
            )

        # The raw Twilio media list was handed to the S3 persister.
        persist_kwargs = persist_mock.call_args[1]
        assert persist_kwargs["media"][0]["url"].endswith("abc.jpg")
        assert persist_kwargs["media"][0]["mime_type"] == "image/jpeg"

        kwargs = create_mock.call_args[1]
        assert kwargs["content_type"] == ContentType.image
        attrs = kwargs["content_attributes"]
        assert attrs["num_media"] == 1
        assert attrs["attachments"] == stored_attachments
        assert attrs["attachments"][0]["s3_key"].endswith("mms_0.jpg")
        assert "url" not in attrs["attachments"][0]


class TestSmsIncomingEventDispatch:
    async def test_dispatches_message_and_conversation_and_inbox_events(self):
        dispatcher = mock_dispatcher()
        svc = _service(dispatcher=dispatcher)

        contact = MagicMock(id=100, name=None)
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
            patch.object(svc, "_ensure_channel_phone", new_callable=AsyncMock),
        ):
            await svc.process(
                {
                    "MessageSid": "SMxyz",
                    "From": "+15551234567",
                    "Body": "hey",
                }
            )

        events = [call.args[0] for call in dispatcher.dispatch.await_args_list]
        assert UcEventType.MESSAGE_CREATED in events
        assert UcEventType.CONVERSATION_CREATED in events
        assert UcEventType.INBOX_UPDATED in events

    async def test_skips_conversation_created_event_when_existing(self):
        dispatcher = mock_dispatcher()
        svc = _service(dispatcher=dispatcher)

        contact = MagicMock(id=100, name=None)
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
            patch.object(svc, "_ensure_channel_phone", new_callable=AsyncMock),
        ):
            await svc.process(
                {
                    "MessageSid": "SMxyz",
                    "From": "+15551234567",
                    "Body": "hey",
                }
            )

        events = [call.args[0] for call in dispatcher.dispatch.await_args_list]
        assert UcEventType.CONVERSATION_CREATED not in events
        assert UcEventType.MESSAGE_CREATED in events
