"""Tests for filename sanitization utility."""

import pytest

from src.utils.filenames import (
    detect_content_type,
    sanitize_filename,
    sanitize_s3_segment,
)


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


class TestSanitizeS3Segment:
    def test_preserves_spaces(self):
        assert (
            sanitize_s3_segment("FMCSA operating authority")
            == "FMCSA operating authority"
        )

    def test_preserves_parentheses(self):
        result = sanitize_s3_segment("FMCSA operating authority (MC and USDOT)")
        assert result == "FMCSA operating authority (MC and USDOT)"

    def test_strips_path_components(self):
        assert sanitize_s3_segment("../../etc/passwd") == "passwd"

    def test_strips_backslash_paths(self):
        assert sanitize_s3_segment("C:\\Users\\hacker\\doc") == "doc"

    def test_removes_control_characters(self):
        result = sanitize_s3_segment("doc\x00type")
        assert "\x00" not in result

    def test_removes_problematic_chars(self):
        result = sanitize_s3_segment('doc<>:"|?*type')
        assert "<" not in result
        assert ">" not in result

    def test_fallback_on_empty(self):
        assert sanitize_s3_segment("") == "general"

    def test_custom_fallback(self):
        assert sanitize_s3_segment("", fallback="Other") == "Other"

    def test_fallback_on_all_dots(self):
        assert sanitize_s3_segment("...") == "general"

    def test_simple_value_unchanged(self):
        assert sanitize_s3_segment("Medical Card") == "Medical Card"

    def test_does_not_collapse_spaces_to_underscores(self):
        result = sanitize_s3_segment("Drug and Alcohol Testing")
        assert "_" not in result
        assert " " in result


class TestDetectContentType:
    def test_detects_pdf(self):
        assert detect_content_type(b"%PDF-1.4 fake content") == "application/pdf"

    def test_detects_png(self):
        assert detect_content_type(b"\x89PNG\r\n\x1a\n fake") == "image/png"

    def test_detects_jpeg(self):
        assert detect_content_type(b"\xff\xd8\xff\xe0 fake") == "image/jpeg"

    def test_detects_ole2_doc(self):
        assert detect_content_type(b"\xd0\xcf\x11\xe0 fake") == "application/msword"

    def test_detects_zip_docx(self):
        assert detect_content_type(b"PK\x03\x04 fake") == "application/zip"

    def test_returns_none_for_unknown(self):
        assert detect_content_type(b"random bytes here") is None

    def test_empty_content_returns_none(self):
        assert detect_content_type(b"") is None
