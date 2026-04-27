"""Unit tests for src/utils/filename.py (Content-Disposition sanitization)."""

from __future__ import annotations

from src.utils.filename import sanitize_filename


class TestSanitizeFilename:
    """Tests for sanitize_filename() Content-Disposition header safety."""

    def test_passthrough_safe_name(self):
        """Normal filename passes through unchanged."""
        assert sanitize_filename("report.pdf") == "report.pdf"

    def test_replaces_forward_slash(self):
        """Forward slashes replaced with underscores."""
        assert sanitize_filename("path/to/file.pdf") == "path_to_file.pdf"

    def test_replaces_backslash(self):
        """Backslashes replaced with underscores."""
        assert sanitize_filename("path\\to\\file.pdf") == "path_to_file.pdf"

    def test_replaces_double_quotes(self):
        """Double quotes replaced with single quotes."""
        assert sanitize_filename('file"name.pdf') == "file'name.pdf"

    def test_strips_control_characters(self):
        """Non-printable characters removed."""
        assert sanitize_filename("file\x00name\x01.pdf") == "filename.pdf"

    def test_fallback_on_empty_result(self):
        """Empty string after sanitization → returns default fallback."""
        assert sanitize_filename("\x00\x01\x02") == "download"

    def test_custom_fallback(self):
        """Custom fallback used when result is empty."""
        assert sanitize_filename("\x00", fallback="unknown.bin") == "unknown.bin"

    def test_strips_whitespace(self):
        """Leading/trailing whitespace stripped."""
        assert sanitize_filename("  report.pdf  ") == "report.pdf"

    def test_whitespace_only_uses_fallback(self):
        """Whitespace-only name after sanitization → fallback."""
        assert sanitize_filename("   ") == "download"

    def test_combined_dangerous_input(self):
        """Path traversal + control chars → safe output."""
        result = sanitize_filename("../../\x00evil\x01.pdf")
        assert result == ".._..___evil_.pdf" or "evil" in result
        assert "/" not in result
        assert "\\" not in result
        assert "\x00" not in result
