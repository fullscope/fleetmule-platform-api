"""Unit tests for TelegramIncomingMessageService.process flow."""

from __future__ import annotations

from unittest.mock import AsyncMock, MagicMock, patch

import pytest
from fleetmule_core.models.uc_channel_telegram import ChannelTelegram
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
from src.services.unifiedchat_service.telegram.incoming import (
    PreparedMessage,
    TelegramIncomingMessageService,
)
from tests.fakes import ingest_on_mocked_session


def make_conversation(
    carrier_id: int | None = None,
    status: str = ConversationStatus.pending,
    additional_attributes: dict | None = None,
) -> MagicMock:
    conv = MagicMock(spec=UcConversation)
    conv.id = 1
    conv.carrier_id = carrier_id
    conv.status = status
    conv.additional_attributes = additional_attributes or {}
    conv.telegram_chat_type = None
    conv.telegram_chat_title = None
    conv.save = AsyncMock()
    return conv


def make_message() -> MagicMock:
    msg = MagicMock(spec=UcMessage)
    msg.id = 1
    return msg


def mock_db() -> AsyncMock:
    db = AsyncMock()
    # ``db.exec(...)`` is awaited and returns a Result whose readers are sync.
    # Default every reader to "no row found" so unconfigured lookups — e.g. the
    # staff member resolution for group senders — find nothing, whichever one
    # fleetmule-core's release calls. Tests that care about a specific row
    # override ``db.exec.return_value`` or patch the lookup.
    result = MagicMock()
    result.first.return_value = None
    result.one_or_none.return_value = None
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


def _service(
    chat_id: str = "12345",
    chat_type: str = "private",
    chat_title: str | None = None,
    db=None,
    dispatcher=None,
) -> TelegramIncomingMessageService:
    return TelegramIncomingMessageService(
        db=db or mock_db(),
        chat_id=chat_id,
        chat_type=chat_type,
        chat_title=chat_title,
        inbox=mock_inbox(),
        dispatcher=dispatcher or mock_dispatcher(),
    )


class TestTelegramProcessContactResolution:
    async def test_extracts_sender_name_for_private_chat(self):
        dispatcher = mock_dispatcher()
        svc = _service(dispatcher=dispatcher)

        contact = MagicMock(id=100)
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

        kwargs = contact_inbox_mock.call_args[1]
        assert kwargs["name"] == "John Doe"
        # For private chats the telegram_id and source_id come from chat_id
        assert kwargs["telegram_id"] == "12345"
        assert kwargs["telegram_username"] == "johndoe"

    async def test_returns_early_with_no_sender_id(self):
        dispatcher = mock_dispatcher()
        svc = _service(dispatcher=dispatcher)
        await svc.process({"from": {}, "text": "hi"})
        dispatcher.dispatch.assert_not_called()

    async def test_group_chat_uses_chat_id_for_contact(self):
        """In group chats the contact is keyed by the group chat_id so all
        members' messages map to the same contact row; the individual sender
        is surfaced via sender_name and content_attributes."""
        dispatcher = mock_dispatcher()
        svc = _service(
            chat_id="group_999",
            chat_type="group",
            chat_title="Team",
            dispatcher=dispatcher,
        )

        contact = MagicMock(id=100)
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
            patch.object(svc, "_ensure_channel_telegram", new_callable=AsyncMock),
        ):
            await svc.process(
                {
                    "from": {
                        "id": 5000,
                        "first_name": "Alice",
                        "username": "alice",
                    },
                    "text": "hi team",
                    "message_id": 1,
                }
            )

        kwargs = contact_inbox_mock.call_args[1]
        assert kwargs["telegram_id"] == "group_999"


class TestTelegramProcessConversationRouting:
    async def test_group_conversation_uses_chat_id_as_identifier(self):
        dispatcher = mock_dispatcher()
        svc = _service(
            chat_id="group_999",
            chat_type="supergroup",
            chat_title="Supers",
            dispatcher=dispatcher,
        )

        contact = MagicMock(id=100)
        conv = make_conversation(carrier_id=5)
        # Mark conversation as newly created so group metadata persistence branch runs
        conv_mock = AsyncMock(return_value=(conv, True))
        msg = make_message()

        with (
            patch.object(
                ContactInboxBuilder,
                "find_or_create",
                new_callable=AsyncMock,
                return_value=(contact, MagicMock()),
            ),
            patch.object(ConversationBuilder, "find_or_create", conv_mock),
            patch.object(
                MessageBuilder, "create", new_callable=AsyncMock, return_value=msg
            ),
            patch.object(svc, "_ensure_channel_telegram", new_callable=AsyncMock),
        ):
            await svc.process(
                {
                    "from": {"id": 5000, "first_name": "Bob"},
                    "text": "hey",
                    "message_id": 2,
                }
            )

        kwargs = conv_mock.call_args[1]
        assert kwargs["identifier"] == "group_999"
        # Group metadata stored on conversation
        assert conv.telegram_chat_type == "supergroup"
        assert conv.telegram_chat_title == "Supers"
        assert conv.additional_attributes["telegram_chat_id"] == "group_999"
        conv.save.assert_awaited()

    async def test_a_message_into_an_archived_conversation_is_stored(self):
        dispatcher = mock_dispatcher()
        svc = _service(dispatcher=dispatcher)

        contact = MagicMock(id=100)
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
            patch.object(svc, "_ensure_channel_telegram", new_callable=AsyncMock),
        ):
            await svc.process(
                {
                    "from": {"id": 1, "first_name": "A"},
                    "text": "still here",
                    "message_id": 3,
                }
            )

        create_msg.assert_awaited_once()
        assert create_msg.await_args.kwargs["content"] == "still here"
        event_types = [c.args[0] for c in dispatcher.dispatch.await_args_list]
        assert UcEventType.MESSAGE_CREATED in event_types


class TestTelegramProcessMessageAttributes:
    async def test_reply_to_message_stored_in_content_attributes(self):
        dispatcher = mock_dispatcher()
        svc = _service(dispatcher=dispatcher)

        contact = MagicMock(id=100)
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
                return_value=(conv, False),
            ),
            patch.object(MessageBuilder, "create", create_mock),
            patch.object(svc, "_ensure_channel_telegram", new_callable=AsyncMock),
        ):
            await svc.process(
                {
                    "from": {"id": 1, "first_name": "A"},
                    "text": "reply body",
                    "message_id": 50,
                    "reply_to_message": {
                        "message_id": 49,
                        "from": {"first_name": "Bob", "last_name": "Smith"},
                        "text": "original",
                    },
                }
            )

        attrs = create_mock.call_args[1]["content_attributes"]
        assert attrs["reply_to_message"]["message_id"] == 49
        assert attrs["reply_to_message"]["sender_name"] == "Bob Smith"
        assert attrs["reply_to_message"]["text"] == "original"
        assert "has_photo" not in attrs["reply_to_message"]

    async def test_reply_to_photo_uses_caption_and_flags_has_photo(self):
        dispatcher = mock_dispatcher()
        svc = _service(dispatcher=dispatcher)

        contact = MagicMock(id=100)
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
                return_value=(conv, False),
            ),
            patch.object(MessageBuilder, "create", create_mock),
            patch.object(svc, "_ensure_channel_telegram", new_callable=AsyncMock),
        ):
            await svc.process(
                {
                    "from": {"id": 1, "first_name": "A"},
                    "text": "nice pic",
                    "message_id": 60,
                    "reply_to_message": {
                        "message_id": 59,
                        "from": {"first_name": "Ann"},
                        "caption": "beach",
                        "photo": [{"file_id": "p1"}],
                    },
                }
            )

        reply = create_mock.call_args[1]["content_attributes"]["reply_to_message"]
        assert reply["text"] == "beach"
        assert reply["has_photo"] is True

    async def test_reply_to_rich_message_quotes_its_text(self):
        """A reply to one of Molly's rich-message answers quotes that answer,
        not an empty box."""
        dispatcher = mock_dispatcher()
        svc = _service(dispatcher=dispatcher)

        contact = MagicMock(id=100)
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
                return_value=(conv, False),
            ),
            patch.object(MessageBuilder, "create", create_mock),
            patch.object(svc, "_ensure_channel_telegram", new_callable=AsyncMock),
        ):
            await svc.process(
                {
                    "from": {"id": 1, "first_name": "A"},
                    "text": "thanks",
                    "message_id": 70,
                    "reply_to_message": {
                        "message_id": 69,
                        "from": {"first_name": "Molly", "last_name": "Fleetmule"},
                        "rich_message": {
                            "blocks": [
                                {"type": "paragraph", "text": ["Got the Google Doc!"]}
                            ]
                        },
                    },
                }
            )

        reply = create_mock.call_args[1]["content_attributes"]["reply_to_message"]
        assert reply["sender_name"] == "Molly Fleetmule"
        assert reply["text"] == "Got the Google Doc!"

    async def test_quote_stored_in_content_attributes(self):
        dispatcher = mock_dispatcher()
        svc = _service(dispatcher=dispatcher)

        contact = MagicMock(id=100)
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
                return_value=(conv, False),
            ),
            patch.object(MessageBuilder, "create", create_mock),
            patch.object(svc, "_ensure_channel_telegram", new_callable=AsyncMock),
        ):
            await svc.process(
                {
                    "from": {"id": 1, "first_name": "A"},
                    "text": "see this",
                    "message_id": 70,
                    "quote": {
                        "text": "quoted text",
                        "position": 4,
                        "is_manual": True,
                    },
                }
            )

        attrs = create_mock.call_args[1]["content_attributes"]
        assert attrs["quote"] == {
            "text": "quoted text",
            "position": 4,
            "is_manual": True,
        }

    async def test_group_chat_stores_sender_attrs_and_sender_name(self):
        dispatcher = mock_dispatcher()
        svc = _service(
            chat_id="g1",
            chat_type="group",
            chat_title="Group",
            dispatcher=dispatcher,
        )

        contact = MagicMock(id=100)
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
                return_value=(conv, False),
            ),
            patch.object(MessageBuilder, "create", create_mock),
            patch.object(svc, "_ensure_channel_telegram", new_callable=AsyncMock),
        ):
            await svc.process(
                {
                    "from": {
                        "id": 77,
                        "first_name": "Carl",
                        "last_name": "Jones",
                        "username": "cjones",
                    },
                    "text": "yo",
                    "message_id": 80,
                }
            )

        kwargs = create_mock.call_args[1]
        assert kwargs["sender_name"] == "Carl Jones"
        assert kwargs["channel_type"] == ChannelType.telegram
        assert kwargs["content_attributes"]["sender_username"] == "cjones"
        assert kwargs["content_attributes"]["sender_telegram_id"] == "77"

    async def test_group_chat_assigns_matched_staff_sender_as_member(self):
        """A group sender linked to a staff user is added as a member."""
        db = mock_db()
        staff = MagicMock(id=42)
        svc = _service(
            chat_id="g1",
            chat_type="supergroup",
            chat_title="Group",
            db=db,
        )

        contact = MagicMock(id=100)
        conv = make_conversation(carrier_id=5)
        msg = make_message()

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
            patch.object(svc, "_ensure_channel_telegram", new_callable=AsyncMock),
            patch(
                "src.services.unifiedchat_service.telegram.incoming.add_member",
                new_callable=AsyncMock,
            ) as mock_add,
            # The lookup itself, not the query inside it: how fleetmule-core
            # reads the row is its own business and changes between releases.
            patch(
                "src.services.unifiedchat_service.telegram.incoming.user_service.find_by_telegram_id",
                new_callable=AsyncMock,
                return_value=staff,
            ) as mock_lookup,
        ):
            await svc.process(
                {
                    "from": {"id": 42, "first_name": "Carl"},
                    "text": "yo",
                    "message_id": 80,
                }
            )

        mock_lookup.assert_awaited_once_with(db, "42")
        mock_add.assert_awaited_once_with(db, conv.id, staff.id)

    async def test_group_chat_skips_member_when_sender_not_staff(self):
        """An external group sender (no linked staff user) adds no member."""
        db = mock_db()
        svc = _service(
            chat_id="g1",
            chat_type="supergroup",
            chat_title="Group",
            db=db,
        )

        contact = MagicMock(id=100)
        conv = make_conversation(carrier_id=5)
        msg = make_message()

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
            patch.object(svc, "_ensure_channel_telegram", new_callable=AsyncMock),
            patch(
                "src.services.unifiedchat_service.telegram.incoming.add_member",
                new_callable=AsyncMock,
            ) as mock_add,
            patch(
                "src.services.unifiedchat_service.telegram.incoming.user_service.find_by_telegram_id",
                new_callable=AsyncMock,
                return_value=None,
            ) as mock_lookup,
        ):
            await svc.process(
                {
                    "from": {"id": 77, "first_name": "Ext"},
                    "text": "hi",
                    "message_id": 81,
                }
            )

        mock_lookup.assert_awaited_once_with(db, "77")
        mock_add.assert_not_awaited()


class TestTelegramProcessEventDispatch:
    async def test_dispatches_message_inbox_and_conversation_created_when_new(self):
        dispatcher = mock_dispatcher()
        svc = _service(dispatcher=dispatcher)

        contact = MagicMock(id=100)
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
            patch.object(svc, "_ensure_channel_telegram", new_callable=AsyncMock),
        ):
            await svc.process(
                {
                    "from": {"id": 1, "first_name": "A"},
                    "text": "hello",
                    "message_id": 1,
                }
            )

        event_types = [c.args[0] for c in dispatcher.dispatch.await_args_list]
        assert UcEventType.MESSAGE_CREATED in event_types
        assert UcEventType.CONVERSATION_CREATED in event_types
        assert UcEventType.INBOX_UPDATED in event_types

    async def test_does_not_dispatch_conversation_created_when_reusing(self):
        dispatcher = mock_dispatcher()
        svc = _service(dispatcher=dispatcher)

        contact = MagicMock(id=100)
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
            patch.object(svc, "_ensure_channel_telegram", new_callable=AsyncMock),
        ):
            await svc.process(
                {
                    "from": {"id": 1, "first_name": "A"},
                    "text": "hi again",
                    "message_id": 2,
                }
            )

        event_types = [c.args[0] for c in dispatcher.dispatch.await_args_list]
        assert UcEventType.CONVERSATION_CREATED not in event_types


class TestTelegramProcessSkipsEmptyMessages:
    """A Telegram message with nothing to show is not stored (ENG-1035)."""

    @pytest.mark.parametrize(
        "event",
        [
            {"left_chat_member": {"id": 9, "first_name": "Stacy"}},
            {"new_chat_members": [{"id": 9, "first_name": "Stacy"}]},
            {"pinned_message": {"message_id": 5, "text": "pinned"}},
            {"new_chat_title": "Renamed group"},
            {"rich_message": {"blocks": []}},
        ],
    )
    async def test_service_event_creates_nothing(self, event):
        dispatcher = mock_dispatcher()
        svc = _service(
            chat_id="g1",
            chat_type="supergroup",
            chat_title="Group",
            dispatcher=dispatcher,
        )

        contact_mock = AsyncMock()
        conv_mock = AsyncMock()
        create_mock = AsyncMock()

        with (
            patch.object(ContactInboxBuilder, "find_or_create", contact_mock),
            patch.object(ConversationBuilder, "find_or_create", conv_mock),
            patch.object(MessageBuilder, "create", create_mock),
            patch.object(
                svc, "_ensure_channel_telegram", new_callable=AsyncMock
            ) as ensure_mock,
        ):
            await svc.process(
                {
                    "from": {"id": 9, "first_name": "Stacy"},
                    "message_id": 90,
                    **event,
                }
            )

        contact_mock.assert_not_called()
        conv_mock.assert_not_called()
        ensure_mock.assert_not_called()
        create_mock.assert_not_called()
        dispatcher.dispatch.assert_not_called()

    async def test_captionless_photo_is_still_stored(self):
        """No text, but a file to show: kept."""
        svc = _service()

        contact = MagicMock(id=100)
        conv = make_conversation(carrier_id=5)
        create_mock = AsyncMock(return_value=make_message())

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
            patch.object(svc, "_ensure_channel_telegram", new_callable=AsyncMock),
            patch.object(
                TelegramIncomingMessageService,
                "_resolve_telegram_file_path",
                new_callable=AsyncMock,
                return_value=None,
            ),
        ):
            await svc.process(
                {
                    "from": {"id": 1, "first_name": "A"},
                    "message_id": 91,
                    "photo": [{"file_id": "p1", "width": 10, "height": 10}],
                }
            )

        kwargs = create_mock.call_args[1]
        assert kwargs["content"] is None
        assert kwargs["content_type"] == ContentType.image
        assert kwargs["content_attributes"]["telegram_file_id"] == "p1"

    async def test_captionless_album_is_still_stored(self):
        svc = _service()

        contact = MagicMock(id=100)
        conv = make_conversation(carrier_id=5)
        create_mock = AsyncMock(return_value=make_message())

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
            patch.object(svc, "_ensure_channel_telegram", new_callable=AsyncMock),
        ):
            await svc.process(
                {"from": {"id": 1, "first_name": "A"}, "message_id": 92},
                prepared=PreparedMessage(
                    content=None,
                    content_type=ContentType.image,
                    content_attributes={
                        "attachments": [
                            {"telegram_file_id": "a1", "mime_type": "image/jpeg"}
                        ]
                    },
                ),
            )

        create_mock.assert_awaited_once()
        assert create_mock.call_args[1]["content_attributes"]["attachments"]


class TestTelegramEnsureChannel:
    async def test_creates_channel_when_missing(self):
        db = mock_db()
        svc = _service(db=db)

        # db.exec().first() returns None — no existing channel
        result = MagicMock()
        result.first.return_value = None
        db.exec.return_value = result

        with patch.object(ChannelTelegram, "save", new_callable=AsyncMock) as mock_save:
            await svc._ensure_channel_telegram()

        mock_save.assert_awaited_once()

    async def test_updates_channel_when_type_or_title_changed(self):
        db = mock_db()
        svc = _service(db=db, chat_id="123", chat_type="supergroup", chat_title="New")

        existing = MagicMock(spec=ChannelTelegram)
        existing.chat_type = "group"
        existing.chat_title = "Old"
        existing.save = AsyncMock()

        result = MagicMock()
        result.first.return_value = existing
        db.exec.return_value = result

        await svc._ensure_channel_telegram()

        assert existing.chat_type == "supergroup"
        assert existing.chat_title == "New"
        existing.save.assert_awaited_once()

    async def test_leaves_channel_alone_when_unchanged(self):
        db = mock_db()
        svc = _service(db=db, chat_id="123", chat_type="private", chat_title=None)

        existing = MagicMock(spec=ChannelTelegram)
        existing.chat_type = "private"
        existing.chat_title = None
        existing.save = AsyncMock()

        result = MagicMock()
        result.first.return_value = existing
        db.exec.return_value = result

        await svc._ensure_channel_telegram()

        existing.save.assert_not_called()
