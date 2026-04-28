"""Tests for pure helper functions across API modules.

Covers untested pure functions from:
- schemas/driver_application.py: parse_flexible_date (date parsing)
- workers/tasks/uc_email.py: _extract_email, _normalize_payload (email normalization)

No database, no async, no Celery — pure function assertions only.
"""

from datetime import date

from src.schemas.driver_application import parse_flexible_date
from src.workers.tasks.uc_email import _extract_email, _normalize_payload

# ---------------------------------------------------------------------------
# parse_flexible_date
# ---------------------------------------------------------------------------


class TestParseFlexibleDate:
    """Pure date parsing from various string formats."""

    def test_none_returns_none(self):
        assert parse_flexible_date(None) is None

    def test_date_object_passthrough(self):
        d = date(2025, 6, 15)
        assert parse_flexible_date(d) is d

    def test_iso_format(self):
        assert parse_flexible_date("2025-06-15") == date(2025, 6, 15)

    def test_us_format_slash(self):
        assert parse_flexible_date("06/15/2025") == date(2025, 6, 15)

    def test_us_format_dash(self):
        assert parse_flexible_date("06-15-2025") == date(2025, 6, 15)

    def test_long_format(self):
        assert parse_flexible_date("June 15, 2025") == date(2025, 6, 15)

    def test_abbrev_month(self):
        assert parse_flexible_date("Jun 15, 2025") == date(2025, 6, 15)

    def test_empty_string_returns_none(self):
        assert parse_flexible_date("") is None

    def test_whitespace_only_returns_none(self):
        assert parse_flexible_date("   ") is None

    def test_invalid_string_returns_none(self):
        assert parse_flexible_date("not a date") is None

    def test_gibberish_returns_none(self):
        assert parse_flexible_date("xyzabc123") is None

    def test_non_string_non_date_passthrough(self):
        """Non-string, non-date values are returned as-is for Pydantic."""
        assert parse_flexible_date(42) == 42

    def test_datetime_string_extracts_date(self):
        result = parse_flexible_date("2025-06-15 14:30:00")
        assert result == date(2025, 6, 15)

    def test_european_format(self):
        # dateutil parses "15/06/2025" as June 15 (day-first when day > 12)
        result = parse_flexible_date("15/06/2025")
        assert result == date(2025, 6, 15)


# ---------------------------------------------------------------------------
# _extract_email
# ---------------------------------------------------------------------------


class TestExtractEmail:
    """Pure email extraction from 'Display Name <addr>' format."""

    def test_bare_email(self):
        assert _extract_email("user@example.com") == "user@example.com"

    def test_angle_bracket_format(self):
        assert _extract_email("John Doe <john@example.com>") == "john@example.com"

    def test_strips_whitespace(self):
        assert _extract_email("  user@example.com  ") == "user@example.com"

    def test_angle_bracket_standard_format(self):
        assert _extract_email("John <john@example.com>") == "john@example.com"

    def test_empty_string(self):
        assert _extract_email("") == ""

    def test_no_angle_brackets_with_name(self):
        # Without angle brackets, just strips whitespace
        assert _extract_email("just text") == "just text"

    def test_multiple_angle_brackets(self):
        """Only the first pair is used."""
        result = _extract_email("A <b@c.com> extra <d@e.com>")
        assert "b@c.com" in result


# ---------------------------------------------------------------------------
# _normalize_payload
# ---------------------------------------------------------------------------


class TestNormalizePayload:
    """Pure AgentMail webhook payload normalization."""

    def test_basic_flat_payload(self):
        raw = {
            "from_address": "sender@test.com",
            "to_addresses": ["receiver@test.com"],
            "subject": "Test Subject",
            "text": "Hello World",
        }
        result = _normalize_payload(raw)
        assert result["from_address"] == "sender@test.com"
        assert result["to_addresses"] == ["receiver@test.com"]
        assert result["subject"] == "Test Subject"
        assert result["body_text"] == "Hello World"

    def test_nested_message_payload(self):
        raw = {
            "event_type": "message.received",
            "message": {
                "from_": "Sender <sender@test.com>",
                "to": ["receiver@test.com"],
                "subject": "Nested",
                "text": "Body here",
            },
        }
        result = _normalize_payload(raw)
        assert result["from_address"] == "sender@test.com"
        assert result["subject"] == "Nested"

    def test_from_with_angle_brackets(self):
        raw = {
            "from_": "John Doe <john@example.com>",
            "to": ["test@example.com"],
        }
        result = _normalize_payload(raw)
        assert result["from_address"] == "john@example.com"

    def test_to_as_string(self):
        """Single to address as string instead of list."""
        raw = {"to": "single@example.com"}
        result = _normalize_payload(raw)
        assert result["to_addresses"] == ["single@example.com"]

    def test_cc_as_string(self):
        """Single CC address as string instead of list."""
        raw = {"cc": "cc@example.com"}
        result = _normalize_payload(raw)
        assert result["cc_addresses"] == ["cc@example.com"]

    def test_missing_fields_default_to_empty(self):
        result = _normalize_payload({})
        assert result["from_address"] == ""
        assert result["to_addresses"] == []
        assert result["cc_addresses"] == []
        assert result["subject"] == ""
        assert result["body_text"] == ""
        assert result["body_html"] == ""
        assert result["attachments"] == []

    def test_alternative_field_names(self):
        """Handle alternative field names from different webhook versions."""
        raw = {
            "from": "alt@example.com",
            "to_addresses": ["to@example.com"],
            "cc_addresses": ["cc@example.com"],
            "body_text": "Alt body",
            "body_html": "<p>Alt</p>",
            "mailbox_id": "mbox123",
        }
        result = _normalize_payload(raw)
        assert result["from_address"] == "alt@example.com"
        assert result["to_addresses"] == ["to@example.com"]
        assert result["inbox_id"] == "mbox123"
        assert result["body_text"] == "Alt body"

    def test_thread_and_message_ids(self):
        raw = {
            "message_id": "msg123",
            "thread_id": "thread456",
        }
        result = _normalize_payload(raw)
        assert result["message_id"] == "msg123"
        assert result["thread_id"] == "thread456"

    def test_extracts_emails_from_to_list(self):
        """Each address in to list gets email extraction."""
        raw = {
            "to": [
                "Alice <alice@example.com>",
                "bob@example.com",
            ]
        }
        result = _normalize_payload(raw)
        assert result["to_addresses"] == ["alice@example.com", "bob@example.com"]

    def test_attachments_passthrough(self):
        attachments = [{"filename": "doc.pdf", "url": "https://example.com/doc.pdf"}]
        raw = {"attachments": attachments}
        result = _normalize_payload(raw)
        assert result["attachments"] == attachments
