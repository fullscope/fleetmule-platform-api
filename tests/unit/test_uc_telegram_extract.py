"""Unit tests for TelegramIncomingMessageService._extract_content."""

from __future__ import annotations

from unittest.mock import AsyncMock, MagicMock, patch

from fleetmule_core.models.uc_message import ContentType

from src.events.dispatcher import UcEventDispatcher
from src.services.unifiedchat_service.telegram.incoming import (
    TelegramIncomingMessageService,
)


def _service() -> TelegramIncomingMessageService:
    db = AsyncMock()
    db.exec = AsyncMock()
    inbox = MagicMock()
    inbox.id = 10
    inbox.lock_to_single_conversation = False
    dispatcher = AsyncMock(spec=UcEventDispatcher)
    dispatcher.dispatch = AsyncMock()
    return TelegramIncomingMessageService(
        db=db,
        chat_id="123",
        chat_type="private",
        chat_title=None,
        inbox=inbox,
        dispatcher=dispatcher,
    )


class TestTelegramExtractContent:
    async def test_text_message(self):
        svc = _service()
        content, ct, attrs = await svc._extract_content({"text": "hello world"})
        assert content == "hello world"
        assert ct == ContentType.text
        assert attrs is None

    async def test_rich_message_is_stored_as_its_text(self):
        """Molly's answers arrive as Bot API rich messages with no ``text``;
        reading only ``text`` stored every one of them empty."""
        svc = _service()
        content, ct, attrs = await svc._extract_content(
            {
                "rich_message": {
                    "blocks": [
                        {"type": "paragraph", "text": ["Got the Google Doc!"]},
                        {
                            "type": "paragraph",
                            "text": [{"type": "bold", "text": "Want me to check?"}],
                        },
                    ]
                }
            }
        )
        assert content == "Got the Google Doc!\n\nWant me to check?"
        assert ct == ContentType.text
        assert attrs is None

    async def test_empty_rich_message_falls_through_to_empty_text(self):
        svc = _service()
        content, ct, attrs = await svc._extract_content(
            {"rich_message": {"blocks": []}}
        )
        assert content is None
        assert ct == ContentType.text
        assert attrs is None

    async def test_photo_with_caption_and_media_attrs(self):
        svc = _service()
        with patch.object(
            TelegramIncomingMessageService,
            "_resolve_telegram_file_path",
            new_callable=AsyncMock,
            return_value="photos/abc.jpg",
        ):
            content, ct, attrs = await svc._extract_content(
                {
                    "photo": [
                        {"file_id": "small", "width": 100, "height": 50},
                        {
                            "file_id": "big",
                            "file_unique_id": "u1",
                            "width": 800,
                            "height": 600,
                        },
                    ],
                    "caption": "sunset",
                }
            )
        assert content == "sunset"
        assert ct == ContentType.image
        # Largest (last) photo should be selected
        assert attrs["telegram_file_id"] == "big"
        assert attrs["telegram_file_unique_id"] == "u1"
        assert attrs["image_width"] == 800
        assert attrs["image_height"] == 600
        assert attrs["telegram_file_path"] == "photos/abc.jpg"

    async def test_photo_without_caption(self):
        svc = _service()
        # No file_id means _resolve_telegram_file_path is skipped
        content, ct, attrs = await svc._extract_content({"photo": [{}]})
        assert content is None
        assert ct == ContentType.image
        assert attrs["telegram_file_id"] is None
        assert "telegram_file_path" not in attrs

    async def test_photo_skips_file_path_when_resolution_fails(self):
        svc = _service()
        with patch.object(
            TelegramIncomingMessageService,
            "_resolve_telegram_file_path",
            new_callable=AsyncMock,
            return_value=None,
        ):
            _, _, attrs = await svc._extract_content(
                {"photo": [{"file_id": "x", "width": 1, "height": 1}]}
            )
        assert "telegram_file_path" not in attrs

    async def test_document_with_media_attrs(self):
        svc = _service()
        with patch.object(
            TelegramIncomingMessageService,
            "_resolve_telegram_file_path",
            new_callable=AsyncMock,
            return_value="documents/report.pdf",
        ):
            content, ct, attrs = await svc._extract_content(
                {
                    "document": {
                        "file_id": "doc1",
                        "file_unique_id": "du1",
                        "file_name": "report.pdf",
                        "file_size": 2048,
                        "mime_type": "application/pdf",
                    }
                }
            )
        assert content == "report.pdf"
        assert ct == ContentType.file
        assert attrs["telegram_file_id"] == "doc1"
        assert attrs["telegram_file_unique_id"] == "du1"
        assert attrs["file_name"] == "report.pdf"
        assert attrs["file_size"] == 2048
        assert attrs["mime_type"] == "application/pdf"
        assert attrs["telegram_file_path"] == "documents/report.pdf"

    async def test_document_without_filename_defaults_content(self):
        svc = _service()
        content, ct, _ = await svc._extract_content({"document": {"file_id": "x"}})
        assert content == "Document"
        assert ct == ContentType.file

    async def test_document_caption_overrides_filename(self):
        svc = _service()
        content, ct, _ = await svc._extract_content(
            {
                "document": {"file_id": "x", "file_name": "report.pdf"},
                "caption": "Quarterly report",
            }
        )
        assert content == "Quarterly report"
        assert ct == ContentType.file

    async def test_audio(self):
        svc = _service()
        content, ct, attrs = await svc._extract_content({"audio": {"file_id": "x"}})
        assert content == "Audio"
        assert ct == ContentType.audio
        # The file reference is the only handle anything downstream has on the
        # bytes — the attachment proxy and every pipeline that pulls a
        # message's files onto a task or a claim look the message up by it.
        assert attrs["telegram_file_id"] == "x"

    async def test_video(self):
        svc = _service()
        content, ct, attrs = await svc._extract_content(
            {"video": {"file_id": "x", "mime_type": "video/mp4", "width": 1920}}
        )
        assert content == "Video"
        assert ct == ContentType.video
        # A driver's dashcam clip of the collision is the most valuable
        # evidence a claim can carry, and it used to arrive as the word
        # "Video" with no way to reach the file.
        assert attrs["telegram_file_id"] == "x"
        assert attrs["mime_type"] == "video/mp4"
        assert attrs["image_width"] == 1920

    async def test_video_note(self):
        svc = _service()
        content, ct, attrs = await svc._extract_content(
            {"video_note": {"file_id": "n"}}
        )
        assert content == "Video message"
        assert ct == ContentType.video
        assert attrs["telegram_file_id"] == "n"

    async def test_voice(self):
        svc = _service()
        content, ct, attrs = await svc._extract_content({"voice": {"file_id": "x"}})
        assert content == "Voice message"
        assert ct == ContentType.audio
        assert attrs["telegram_file_id"] == "x"

    async def test_sticker(self):
        svc = _service()
        content, ct, _ = await svc._extract_content({"sticker": {"emoji": "😀"}})
        assert content == "😀"
        assert ct == ContentType.sticker

    async def test_sticker_without_emoji(self):
        svc = _service()
        # Non-empty dict so the `if message_data.get("sticker")` truthy check passes
        content, ct, _ = await svc._extract_content({"sticker": {"file_id": "s1"}})
        assert content == "Sticker"
        assert ct == ContentType.sticker

    async def test_contact(self):
        svc = _service()
        content, ct, _ = await svc._extract_content(
            {"contact": {"phone_number": "+123"}}
        )
        assert content == "+123"
        assert ct == ContentType.contact

    async def test_location(self):
        svc = _service()
        content, ct, _ = await svc._extract_content(
            {"location": {"latitude": 40.7, "longitude": -74.0}}
        )
        assert content == "40.7,-74.0"
        assert ct == ContentType.location

    async def test_empty_message_defaults_to_text(self):
        svc = _service()
        content, ct, attrs = await svc._extract_content({})
        assert content is None
        assert ct == ContentType.text
        assert attrs is None
