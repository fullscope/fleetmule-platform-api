"""Tests for filename sanitization utility."""

import pytest

from src.utils.filenames import (
    content_disposition_filename,
    detect_content_type,
    is_inline_unsafe,
    resolve_content_type,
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

    def test_detects_html_document(self):
        assert (
            detect_content_type(b"<!DOCTYPE html><html><body>x</body></html>")
            == "text/html"
        )

    def test_detects_html_after_leading_comment(self):
        """Browser-saved pages lead with a "saved from url" comment."""
        raw = b"<!-- saved from url=(0042)https://portal.example -->\n<html></html>"
        assert detect_content_type(raw) == "text/html"

    def test_pdf_containing_markup_is_not_html(self):
        """XMP metadata inside a PDF must not be mistaken for HTML."""
        assert (
            detect_content_type(b"%PDF-1.7 ... <html> in xmp metadata")
            == "application/pdf"
        )


class TestResolveContentType:
    def test_uses_detected_pdf_over_header(self):
        """resolve_content_type prefers magic-byte detection over header."""
        result = resolve_content_type(b"%PDF-1.7 ...", "application/octet-stream")
        assert result == "application/pdf"

    def test_falls_back_to_header_for_unknown(self):
        """resolve_content_type falls back to header when bytes unrecognized."""
        result = resolve_content_type(b"\x00\x01\x02\x03", "text/plain")
        assert result == "text/plain"

    def test_trusts_header_for_docx_zip_magic(self):
        """resolve_content_type trusts header for DOCX (ZIP container)."""
        docx_mime = (
            "application/vnd.openxmlformats-officedocument.wordprocessingml.document"
        )
        result = resolve_content_type(b"PK\x03\x04 ...", docx_mime)
        assert result == docx_mime

    def test_trusts_header_for_xlsx_zip_magic(self):
        """resolve_content_type trusts header for XLSX (ZIP container)."""
        xlsx_mime = "application/vnd.openxmlformats-officedocument.spreadsheetml.sheet"
        result = resolve_content_type(b"PK\x03\x04 ...", xlsx_mime)
        assert result == xlsx_mime

    def test_zip_detected_when_header_not_office(self):
        """resolve_content_type returns zip when header is not an Office format."""
        result = resolve_content_type(b"PK\x03\x04 ...", "application/octet-stream")
        assert result == "application/zip"

    def test_detected_jpeg_overrides_wrong_header(self):
        """resolve_content_type corrects a wrong header using magic bytes."""
        result = resolve_content_type(b"\xff\xd8\xff\xe0 ...", "text/html")
        assert result == "image/jpeg"

    def test_html_detected_despite_generic_header(self):
        """An .html upload sent as octet-stream is still typed text/html."""
        result = resolve_content_type(
            b"<html><body>MVR</body></html>", "application/octet-stream"
        )
        assert result == "text/html"

    def test_html_fragment_typed_by_extension(self):
        """A saved fragment has no ``<html>`` to sniff — the name settles it."""
        result = resolve_content_type(
            b"<table><tr><td>Speeding</td></tr></table>",
            "application/octet-stream",
            "mvr_result.html",
        )
        assert result == "text/html"

    def test_extension_does_not_override_detected_type(self):
        """A real PDF named .html stays a PDF — content wins over the name."""
        result = resolve_content_type(
            b"%PDF-1.7 ...", "application/octet-stream", "sneaky.html"
        )
        assert result == "application/pdf"

    def test_html_detected_despite_image_header(self):
        """Markup claiming to be an image is typed by its content, not its header.

        This is what keeps a disguised upload out of the inline-render path.
        """
        result = resolve_content_type(b"<html><body>x</body></html>", "image/png")
        assert result == "text/html"


class TestIsInlineUnsafe:
    def test_html_is_unsafe(self):
        assert is_inline_unsafe("text/html")

    def test_svg_is_unsafe(self):
        assert is_inline_unsafe("image/svg+xml")

    def test_missing_type_is_unsafe(self):
        assert is_inline_unsafe(None)

    def test_pdf_is_safe(self):
        assert not is_inline_unsafe("application/pdf")


class TestContentDispositionFilename:
    def test_em_dash_becomes_hyphen(self):
        assert (
            content_disposition_filename(
                "FM_Contract_\u2014_Owner-Operator_[Solo]_signed.pdf", fallback="x.pdf"
            )
            == "FM_Contract_-_Owner-Operator_[Solo]_signed.pdf"
        )

    def test_curly_quotes_and_accents_become_ascii(self):
        assert (
            content_disposition_filename(
                "Driver\u2019s Caf\u00e9 \u201cLease\u201d.pdf", fallback="x.pdf"
            )
            == "Driver's Cafe 'Lease'.pdf"
        )

    def test_result_is_ascii(self):
        name = content_disposition_filename(
            "Contrat \u2013 \u00e9t\u00e9 \u2603.pdf", fallback="x.pdf"
        )
        assert name.isascii()

    def test_drops_quotes_backslashes_and_control_chars(self):
        assert (
            content_disposition_filename('a"b\\c\r\nd.pdf', fallback="x.pdf")
            == "abcd.pdf"
        )

    def test_plain_ascii_unchanged(self):
        assert (
            content_disposition_filename("signed_contract.pdf", fallback="x.pdf")
            == "signed_contract.pdf"
        )

    @pytest.mark.parametrize("name", ["", "\u5951\u7d04.pdf", "\u2603"])
    def test_falls_back_when_nothing_ascii_survives(self, name):
        assert (
            content_disposition_filename(name, fallback="agreement-1.pdf")
            == "agreement-1.pdf"
        )
