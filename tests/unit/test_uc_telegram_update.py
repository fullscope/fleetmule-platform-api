"""Unit tests for TelegramUpdateMessageService."""

from __future__ import annotations

from unittest.mock import AsyncMock, MagicMock

import pytest

from src.services.unifiedchat_service.telegram.update import (
    TelegramUpdateMessageService,
)

# ---------------------------------------------------------------------------
# Helpers
# ---------------------------------------------------------------------------

_CHAT = {"id": -100123, "type": "supergroup"}


def _build_service(db: AsyncMock | None = None) -> TelegramUpdateMessageService:
    return TelegramUpdateMessageService(db=db or AsyncMock())


def _mock_message(*, source_id: str = "12345", content: str = "old text"):
    msg = MagicMock()
    msg.id = 1
    msg.source_id = source_id
    msg.content = content
    msg.save = AsyncMock()
    return msg


# ---------------------------------------------------------------------------
# Tests
# ---------------------------------------------------------------------------


class TestTelegramUpdateMessageService:
    """Tests for TelegramUpdateMessageService.process."""

    @pytest.mark.asyncio
    async def test_ignores_missing_message_id(self):
        """Empty message_id → early return, no DB query."""
        svc = _build_service()
        await svc.process({"chat": _CHAT, "text": "new text"})
        svc.db.exec.assert_not_called()

    @pytest.mark.asyncio
    async def test_ignores_missing_text(self):
        """No text field → early return, no DB query."""
        svc = _build_service()
        await svc.process({"message_id": 123, "chat": _CHAT})
        svc.db.exec.assert_not_called()

    @pytest.mark.asyncio
    async def test_ignores_empty_message_id(self):
        """message_id='' (empty string) → early return."""
        svc = _build_service()
        await svc.process({"message_id": "", "chat": _CHAT, "text": "new text"})
        svc.db.exec.assert_not_called()

    @pytest.mark.asyncio
    async def test_ignores_missing_chat(self):
        """No chat → nothing to scope the message_id to, so no lookup at all
        rather than a guess across every chat."""
        svc = _build_service()
        await svc.process({"message_id": 123, "text": "new text"})
        svc.db.exec.assert_not_called()

    @pytest.mark.asyncio
    async def test_message_not_found_in_db(self):
        """source_id has no matching UcMessage → no save, no error."""
        db = AsyncMock()
        mock_result = MagicMock()
        mock_result.all.return_value = []
        db.exec.return_value = mock_result

        svc = _build_service(db=db)
        await svc.process({"message_id": 999, "chat": _CHAT, "text": "new text"})

        db.exec.assert_called_once()

    @pytest.mark.asyncio
    async def test_updates_content_and_saves(self):
        """Found message → content updated, save called."""
        db = AsyncMock()
        msg = _mock_message(source_id="42", content="original")
        mock_result = MagicMock()
        mock_result.all.return_value = [msg]
        db.exec.return_value = mock_result

        svc = _build_service(db=db)
        await svc.process({"message_id": 42, "chat": _CHAT, "text": "edited text"})

        assert msg.content == "edited text"
        msg.save.assert_awaited_once_with(db)

    @pytest.mark.asyncio
    async def test_every_copy_of_the_message_takes_the_edit(self):
        """A redelivered webhook can record one Telegram message twice."""
        db = AsyncMock()
        first = _mock_message(source_id="42", content="original")
        second = _mock_message(source_id="42", content="original")
        mock_result = MagicMock()
        mock_result.all.return_value = [first, second]
        db.exec.return_value = mock_result

        svc = _build_service(db=db)
        await svc.process({"message_id": 42, "chat": _CHAT, "text": "edited text"})

        assert first.content == second.content == "edited text"
        first.save.assert_awaited_once_with(db)
        second.save.assert_awaited_once_with(db)

    @pytest.mark.asyncio
    async def test_edited_rich_message_updates_content(self):
        """An edited rich message carries no ``text``; its blocks are the edit."""
        db = AsyncMock()
        msg = _mock_message(source_id="43", content="original")
        mock_result = MagicMock()
        mock_result.all.return_value = [msg]
        db.exec.return_value = mock_result

        svc = _build_service(db=db)
        await svc.process(
            {
                "message_id": 43,
                "chat": _CHAT,
                "rich_message": {
                    "blocks": [{"type": "paragraph", "text": ["edited rich"]}]
                },
            }
        )

        assert msg.content == "edited rich"
        msg.save.assert_awaited_once_with(db)

    @pytest.mark.asyncio
    async def test_message_id_converted_to_string(self):
        """message_id (int) is converted to str for UcMessage.source_id lookup."""
        db = AsyncMock()
        msg = _mock_message()
        mock_result = MagicMock()
        mock_result.all.return_value = [msg]
        db.exec.return_value = mock_result

        svc = _build_service(db=db)
        await svc.process({"message_id": 12345, "chat": _CHAT, "text": "updated"})

        # Verify the query was executed (source_id is stringified)
        db.exec.assert_called_once()
        assert msg.content == "updated"
