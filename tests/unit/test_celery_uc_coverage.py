"""Coverage gap tests for celery_app, sms/incoming, and telegram/incoming."""

from __future__ import annotations

import logging
from unittest.mock import AsyncMock, MagicMock, patch

import httpx
import pytest
from fleetmule_core.models.uc_channel_phone import ChannelPhone
from fleetmule_core.models.uc_message import ContentType
from pydantic import SecretStr

from src.services.unifiedchat_service.sms.incoming import SmsIncomingMessageService
from src.services.unifiedchat_service.telegram.incoming import (
    TelegramIncomingMessageService,
)
from src.workers.celery_app import init_worker_logging

# ---------------------------------------------------------------------------
# celery_app – init_worker_logging
# ---------------------------------------------------------------------------


class TestInitWorkerLogging:
    def test_silences_httpx_logger(self):
        # Reset levels to a different state before testing
        logging.getLogger("httpx").setLevel(logging.DEBUG)
        logging.getLogger("httpcore").setLevel(logging.DEBUG)

        init_worker_logging()

        assert logging.getLogger("httpx").level == logging.WARNING
        assert logging.getLogger("httpcore").level == logging.WARNING

    def test_idempotent_when_called_twice(self):
        """Calling the function twice should not raise and should leave WARNING."""
        init_worker_logging()
        init_worker_logging()

        assert logging.getLogger("httpx").level == logging.WARNING
        assert logging.getLogger("httpcore").level == logging.WARNING


# ---------------------------------------------------------------------------
# Helpers shared by SMS tests
# ---------------------------------------------------------------------------


def mock_db() -> AsyncMock:
    db = AsyncMock()
    # ``db.exec(...)`` returns a Result whose ``.first()`` is sync. Default to
    # "no row found" so unconfigured lookups (e.g. the staff-member resolution
    # for Telegram group senders) don't surface mock coroutines. Tests that
    # care about a specific row override ``db.exec.return_value``.
    result = MagicMock()
    result.first.return_value = None
    db.exec = AsyncMock(return_value=result)
    return db


def mock_dispatcher() -> AsyncMock:
    from src.events.dispatcher import UcEventDispatcher

    d = AsyncMock(spec=UcEventDispatcher)
    d.dispatch = AsyncMock()
    return d


def mock_inbox(inbox_id: int = 10) -> MagicMock:
    inbox = MagicMock()
    inbox.id = inbox_id
    inbox.lock_to_single_conversation = False
    return inbox


def _sms_service(db=None, dispatcher=None, inbox=None) -> SmsIncomingMessageService:
    return SmsIncomingMessageService(
        db=db or mock_db(),
        inbox=inbox or mock_inbox(),
        dispatcher=dispatcher or mock_dispatcher(),
    )


def _telegram_service(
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


# ---------------------------------------------------------------------------
# SmsIncomingMessageService._ensure_channel_phone
# ---------------------------------------------------------------------------


class TestSmsEnsureChannelPhone:
    async def test_creates_channel_phone_when_absent(self):
        """When db.exec().first() returns None a new ChannelPhone is saved."""
        db = mock_db()
        result_mock = MagicMock()
        result_mock.first.return_value = None
        db.exec.return_value = result_mock

        svc = _sms_service(db=db)

        with patch.object(ChannelPhone, "save", new_callable=AsyncMock) as mock_save:
            await svc._ensure_channel_phone("+15551234567")

        mock_save.assert_awaited_once()

    async def test_skips_creation_when_channel_already_exists(self):
        """When db.exec().first() returns a record, no new ChannelPhone is created."""
        db = mock_db()
        existing = MagicMock(spec=ChannelPhone)
        result_mock = MagicMock()
        result_mock.first.return_value = existing
        db.exec.return_value = result_mock

        svc = _sms_service(db=db)

        with patch.object(ChannelPhone, "save", new_callable=AsyncMock) as mock_save:
            await svc._ensure_channel_phone("+15551234567")

        mock_save.assert_not_called()


# ---------------------------------------------------------------------------
# SmsIncomingMessageService._extract_content — uncovered branches
# ---------------------------------------------------------------------------


class TestSmsExtractContentEdgeCases:
    def test_invalid_num_media_falls_back_to_zero(self):
        """A non-numeric NumMedia should not raise — treat as zero."""
        svc = _sms_service()
        body, content_type, attrs = svc._extract_content(
            {"Body": "hi", "NumMedia": "not-a-number"}
        )
        assert content_type == ContentType.text
        assert attrs == {}

    def test_none_num_media_falls_back_to_zero(self):
        """NumMedia absent/None should also fall back to zero."""
        svc = _sms_service()
        body, content_type, attrs = svc._extract_content({"Body": "hello"})
        assert content_type == ContentType.text

    def test_media_url_missing_entry_is_skipped(self):
        """A media slot with no URL is silently skipped (the continue branch)."""
        svc = _sms_service()
        # NumMedia=2 but only slot 1 has a URL; slot 0 has no URL → skipped
        _, content_type, attrs = svc._extract_content(
            {
                "NumMedia": "2",
                "MediaUrl0": None,
                "MediaContentType0": "image/jpeg",
                "MediaUrl1": "https://example.com/file.jpg",
                "MediaContentType1": "image/jpeg",
            }
        )
        assert len(attrs["attachments"]) == 1
        assert attrs["attachments"][0]["url"] == "https://example.com/file.jpg"

    def test_audio_content_type_detected(self):
        svc = _sms_service()
        _, content_type, attrs = svc._extract_content(
            {
                "NumMedia": "1",
                "MediaUrl0": "https://example.com/clip.mp3",
                "MediaContentType0": "audio/mpeg",
            }
        )
        assert content_type == ContentType.audio
        assert attrs["num_media"] == 1

    def test_video_content_type_detected(self):
        svc = _sms_service()
        _, content_type, attrs = svc._extract_content(
            {
                "NumMedia": "1",
                "MediaUrl0": "https://example.com/clip.mp4",
                "MediaContentType0": "video/mp4",
            }
        )
        assert content_type == ContentType.video

    def test_unknown_mime_falls_back_to_file_content_type(self):
        svc = _sms_service()
        _, content_type, attrs = svc._extract_content(
            {
                "NumMedia": "1",
                "MediaUrl0": "https://example.com/doc.pdf",
                "MediaContentType0": "application/pdf",
            }
        )
        assert content_type == ContentType.file


# ---------------------------------------------------------------------------
# TelegramIncomingMessageService.process — media_attrs merge into group attrs
# ---------------------------------------------------------------------------


class TestTelegramProcessMediaAttrsGroup:
    async def test_group_chat_with_photo_merges_media_attrs_into_content_attributes(
        self,
    ):
        """Line 119: content_attributes.update(media_attrs) — triggered when a
        group-chat message has non-None media_attrs (e.g. a photo)."""
        from fleetmule_core.models.uc_conversation import ConversationStatus
        from fleetmule_core.models.uc_message import UcMessage

        from src.services.unifiedchat_service.builders.contact_inbox_builder import (
            ContactInboxBuilder,
        )
        from src.services.unifiedchat_service.builders.conversation_builder import (
            ConversationBuilder,
        )
        from src.services.unifiedchat_service.builders.message_builder import (
            MessageBuilder,
        )

        dispatcher = mock_dispatcher()
        svc = _telegram_service(
            chat_id="g1",
            chat_type="group",
            chat_title="TeamGroup",
            dispatcher=dispatcher,
        )

        contact = MagicMock(id=100)
        conv = MagicMock()
        conv.id = 1
        conv.carrier_id = 5
        conv.status = ConversationStatus.pending
        conv.additional_attributes = {}
        conv.save = AsyncMock()

        msg = MagicMock(spec=UcMessage)
        msg.id = 1
        create_mock = AsyncMock(return_value=msg)

        # _extract_content returns non-None media_attrs for a photo
        photo_media_attrs = {
            "telegram_file_id": "file123",
            "telegram_file_unique_id": "unique123",
            "image_width": 800,
            "image_height": 600,
        }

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
                svc,
                "_extract_content",
                new_callable=AsyncMock,
                return_value=(None, ContentType.image, photo_media_attrs),
            ),
        ):
            await svc.process(
                {
                    "from": {"id": 77, "first_name": "Alice", "username": "alice"},
                    "message_id": 5,
                }
            )

        kwargs = create_mock.call_args[1]
        # media attrs should have been merged into content_attributes
        assert kwargs["content_attributes"]["telegram_file_id"] == "file123"
        # group sender attrs should also be present
        assert kwargs["content_attributes"]["sender_telegram_id"] == "77"


# ---------------------------------------------------------------------------
# TelegramIncomingMessageService.process — forum_topic_created reply branch
# ---------------------------------------------------------------------------


class TestTelegramProcessForumTopicReply:
    async def test_reply_to_forum_topic_uses_topic_name_as_text(self):
        """Lines 135-136: when reply_to has no text/caption but has
        forum_topic_created, the reply text is set to 'Topic: <name>'."""
        from fleetmule_core.models.uc_conversation import ConversationStatus
        from fleetmule_core.models.uc_message import UcMessage

        from src.services.unifiedchat_service.builders.contact_inbox_builder import (
            ContactInboxBuilder,
        )
        from src.services.unifiedchat_service.builders.conversation_builder import (
            ConversationBuilder,
        )
        from src.services.unifiedchat_service.builders.message_builder import (
            MessageBuilder,
        )

        dispatcher = mock_dispatcher()
        svc = _telegram_service(dispatcher=dispatcher)

        contact = MagicMock(id=100)
        conv = MagicMock()
        conv.id = 1
        conv.carrier_id = 5
        conv.status = ConversationStatus.pending
        conv.additional_attributes = {}
        conv.save = AsyncMock()

        msg = MagicMock(spec=UcMessage)
        msg.id = 1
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
                    "text": "got a topic reply",
                    "message_id": 100,
                    "reply_to_message": {
                        "message_id": 99,
                        "from": {"first_name": "Admin"},
                        # no text, no caption — only forum_topic_created
                        "forum_topic_created": {"name": "General Announcements"},
                    },
                }
            )

        attrs = create_mock.call_args[1]["content_attributes"]
        assert attrs["reply_to_message"]["text"] == "Topic: General Announcements"


# ---------------------------------------------------------------------------
# TelegramIncomingMessageService._resolve_telegram_file_path
# ---------------------------------------------------------------------------


class TestTelegramResolveFilePath:
    async def test_returns_none_when_bot_token_empty(self):
        """Lines 318-320: early return when bot_token is falsy."""
        import src.services.unifiedchat_service.telegram.incoming as incoming_module

        with patch.object(
            incoming_module.uc_settings.unifiedchat.telegram,
            "bot_token",
            SecretStr(""),
        ):
            result = await TelegramIncomingMessageService._resolve_telegram_file_path(
                "any_file_id"
            )
        assert result is None

    async def test_returns_file_path_on_success(self):
        """Lines 322-328: successful HTTP response returns the file_path."""
        import src.services.unifiedchat_service.telegram.incoming as incoming_module

        mock_resp = MagicMock()
        mock_resp.status_code = 200
        mock_resp.json.return_value = {
            "ok": True,
            "result": {"file_path": "photos/file_123.jpg"},
        }

        mock_http_client = AsyncMock()
        mock_http_client.get = AsyncMock(return_value=mock_resp)
        mock_http_client.__aenter__ = AsyncMock(return_value=mock_http_client)
        mock_http_client.__aexit__ = AsyncMock(return_value=False)

        with (
            patch.object(
                incoming_module.uc_settings.unifiedchat.telegram,
                "bot_token",
                SecretStr("test-token"),
            ),
            patch("httpx.AsyncClient", return_value=mock_http_client),
        ):
            result = await TelegramIncomingMessageService._resolve_telegram_file_path(
                "file_id_abc"
            )

        assert result == "photos/file_123.jpg"

    async def test_returns_none_when_ok_is_false(self):
        """Lines 327: resp.json().get('ok') is False → file_path not returned."""
        import src.services.unifiedchat_service.telegram.incoming as incoming_module

        mock_resp = MagicMock()
        mock_resp.status_code = 200
        mock_resp.json.return_value = {"ok": False}

        mock_http_client = AsyncMock()
        mock_http_client.get = AsyncMock(return_value=mock_resp)
        mock_http_client.__aenter__ = AsyncMock(return_value=mock_http_client)
        mock_http_client.__aexit__ = AsyncMock(return_value=False)

        with (
            patch.object(
                incoming_module.uc_settings.unifiedchat.telegram,
                "bot_token",
                SecretStr("test-token"),
            ),
            patch("httpx.AsyncClient", return_value=mock_http_client),
        ):
            result = await TelegramIncomingMessageService._resolve_telegram_file_path(
                "file_id_abc"
            )

        assert result is None

    async def test_returns_none_on_httpx_exception(self):
        """Lines 329-330: exception during HTTP call logs warning and returns None."""
        import src.services.unifiedchat_service.telegram.incoming as incoming_module

        with (
            patch.object(
                incoming_module.uc_settings.unifiedchat.telegram,
                "bot_token",
                SecretStr("test-token"),
            ),
            patch(
                "httpx.AsyncClient",
                side_effect=httpx.ConnectError("connection refused"),
            ),
        ):
            result = await TelegramIncomingMessageService._resolve_telegram_file_path(
                "bad_file_id"
            )

        assert result is None

    async def test_returns_none_when_status_code_is_not_200(self):
        """Line 327: non-200 response → condition fails → returns None."""
        import src.services.unifiedchat_service.telegram.incoming as incoming_module

        mock_resp = MagicMock()
        mock_resp.status_code = 404
        mock_resp.json.return_value = {}

        mock_http_client = AsyncMock()
        mock_http_client.get = AsyncMock(return_value=mock_resp)
        mock_http_client.__aenter__ = AsyncMock(return_value=mock_http_client)
        mock_http_client.__aexit__ = AsyncMock(return_value=False)

        with (
            patch.object(
                incoming_module.uc_settings.unifiedchat.telegram,
                "bot_token",
                SecretStr("test-token"),
            ),
            patch("httpx.AsyncClient", return_value=mock_http_client),
        ):
            result = await TelegramIncomingMessageService._resolve_telegram_file_path(
                "file_id_abc"
            )

        assert result is None
