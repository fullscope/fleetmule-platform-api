"""Unit tests for structlog processors in src/utils/logging.py."""

from __future__ import annotations

from src.utils.logging import emoji_processor, strip_leading_icon


class TestEmojiProcessor:
    """Tests for emoji_processor() structlog processor."""

    def test_adds_icon_for_debug(self):
        result = emoji_processor(None, "debug", {"event": "test"})
        assert result["icon"] == "\U0001f50d"

    def test_adds_icon_for_info(self):
        result = emoji_processor(None, "info", {"event": "test"})
        assert result["icon"] == "ℹ️"

    def test_adds_icon_for_warning(self):
        result = emoji_processor(None, "warning", {"event": "test"})
        assert result["icon"] == "⚠️"

    def test_adds_icon_for_error(self):
        result = emoji_processor(None, "error", {"event": "test"})
        assert result["icon"] == "\U0001f6a8"

    def test_adds_icon_for_critical(self):
        result = emoji_processor(None, "critical", {"event": "test"})
        assert result["icon"] == "\U0001f480"

    def test_adds_default_icon_for_unknown_level(self):
        result = emoji_processor(None, "trace", {"event": "test"})
        assert result["icon"] == "\U0001f4dd"

    def test_preserves_existing_event_dict_keys(self):
        result = emoji_processor(None, "info", {"event": "test", "extra": "data"})
        assert result["extra"] == "data"
        assert result["event"] == "test"

    def test_returns_event_dict(self):
        """Processor returns the event_dict (required by structlog protocol)."""
        ed = {"event": "test"}
        result = emoji_processor(None, "info", ed)
        assert result is ed


class TestStripLeadingIcon:
    """Tests for strip_leading_icon() structlog processor."""

    def test_strips_leading_emoji(self):
        result = strip_leading_icon(None, None, {"event": "\U0001f6a8 server started"})
        assert result["event"] == "server started"

    def test_preserves_ascii_event(self):
        result = strip_leading_icon(None, None, {"event": "normal log message"})
        assert result["event"] == "normal log message"

    def test_preserves_empty_event(self):
        result = strip_leading_icon(None, None, {"event": ""})
        assert result["event"] == ""

    def test_preserves_none_event(self):
        result = strip_leading_icon(None, None, {"event": None})
        assert result["event"] is None

    def test_handles_missing_event_key(self):
        result = strip_leading_icon(None, None, {"other": "data"})
        assert result.get("event") is None

    def test_single_emoji_without_space(self):
        """Single emoji with no space — no split possible, keeps original."""
        result = strip_leading_icon(None, None, {"event": "\U0001f6a8"})
        # No space to split on, keeps original
        assert result["event"] == "\U0001f6a8"

    def test_returns_event_dict(self):
        ed = {"event": "test"}
        result = strip_leading_icon(None, None, ed)
        assert result is ed
