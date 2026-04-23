"""Tests for filename sanitization utility."""

import pytest

from src.utils.filenames import sanitize_filename


class TestSanitizeFilename:
    def test_strips_path_components(self):
        assert sanitize_filename("../../evil.pdf") == "evil.pdf"

    def test_strips_backslash_paths(self):
        assert sanitize_filename("C:\\Users\\hacker\\evil.pdf") == "evil.pdf"

    def test_removes_control_characters(self):
        assert sanitize_filename("file\x00name.pdf") == "file_name.pdf"

    def test_removes_problematic_characters(self):
        assert sanitize_filename('file<>:"|?*.pdf') == "file_.pdf"

    def test_normalizes_unicode(self):
        # NFKD normalization
        result = sanitize_filename("café.pdf")
        assert result.endswith(".pdf")
        assert len(result) > 4

    def test_strips_leading_dots(self):
        assert sanitize_filename(".hidden.pdf") == "hidden.pdf"

    def test_fallback_on_empty(self):
        assert sanitize_filename("") == "untitled"

    def test_custom_fallback(self):
        assert sanitize_filename("", fallback="template.docx") == "template.docx"

    def test_fallback_on_all_dots(self):
        assert sanitize_filename("...") == "untitled"

    def test_preserves_extension(self):
        assert sanitize_filename("my report.pdf") == "my_report.pdf"

    def test_collapses_underscores(self):
        assert sanitize_filename("a___b.pdf") == "a_b.pdf"

    def test_null_bytes_stripped(self):
        assert sanitize_filename("file\x00.pdf\x00") == "file_.pdf"

    def test_simple_filename_unchanged(self):
        assert sanitize_filename("report.pdf") == "report.pdf"

    def test_filename_with_spaces(self):
        assert sanitize_filename("my file name.pdf") == "my_file_name.pdf"
