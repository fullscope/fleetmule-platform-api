"""Unit tests for src/services/psp_service/pdf.py.

Environment note
----------------
WeasyPrint requires native GTK3/Pango/GObject system libraries (cairo, pango,
gdk-pixbuf).  These are available in Linux/Docker CI via the system packages
(e.g. ``apt-get install libpango-1.0-0 libpangocairo-1.0-0``).  On Windows
without MSYS2 they are absent, so ``build_psp_pdf`` transparently falls back to
xhtml2pdf (pure-Python), which is the renderer exercised in local dev.  Both
renderers return bytes starting with ``b"%PDF"``, so the tests below are
backend-agnostic and pass in both environments.
"""

from __future__ import annotations

import io
from datetime import date, datetime

import pytest

from src.db.models.driver import Driver
from src.services.psp_service.base import PspOrderResult
from src.services.psp_service.pdf import (
    _mask_dl,
    _mask_dob,
    build_psp_pdf,
)

# ---------------------------------------------------------------------------
# Shared fixtures
# ---------------------------------------------------------------------------


@pytest.fixture()
def sample_driver() -> Driver:
    """Minimal Driver instance with enough PSP-relevant fields populated."""
    return Driver(
        id=42,
        client_id=1,
        first_name="Maria",
        last_name="Rodriguez",
        date_of_birth=date(1985, 4, 23),
        license_number="D123456789",
        license_state="TX",
    )


@pytest.fixture()
def sample_raw() -> dict:
    """Realistic FMCSA PSP success response (status 0) for one driver."""
    return {
        "driverInformationResponse": {
            "status": 0,
            "statusDescription": "Success",
            "transKey": "FMCSA-TXN-20240417-ABCDE",
            "authCode": "AUTH-XYZ-999",
            "dotNumber": "1234567",
        },
        "driverReportSummaryResponse": {
            "numInspections": 5,
            "numCrashes": 1,
            "driverOutOfServiceRate": 12.5,
        },
        "inspectionViolationSummary": [
            {
                "violationCode": "392.2",
                "violationDesc": "Reckless Driving",
                "violationCount": 2,
                "severity": "10",
            },
            {
                "violationCode": "395.8A",
                "violationDesc": "Driver Record of Duty Status",
                "violationCount": 3,
                "severity": "7",
            },
        ],
        "crashHistory": [
            {
                "reportDate": "2022-07-14",
                "reportState": "TX",
                "fatalities": 0,
                "injuries": 1,
                "towAway": "Yes",
                "severity": "Major",
            }
        ],
    }


@pytest.fixture()
def sample_order(sample_raw: dict) -> PspOrderResult:
    """Normalised PspOrderResult matching sample_raw."""
    return PspOrderResult(
        order_id="FMCSA-TXN-20240417-ABCDE",
        status="review",
        inspection_count=5,
        violation_count=5,
        crash_count=1,
        oos_rate=12.5,
        raw=sample_raw,
    )


# ---------------------------------------------------------------------------
# Masking helpers
# ---------------------------------------------------------------------------


class TestMaskDob:
    def test_returns_year_only_with_stars(self):
        result = _mask_dob(date(1985, 4, 23))
        assert result == "**/**/1985"

    def test_none_returns_dash(self):
        assert _mask_dob(None) == "\u2014"

    def test_does_not_expose_month_or_day(self):
        result = _mask_dob(date(1990, 12, 31))
        assert "12" not in result
        assert "31" not in result
        assert "1990" in result


class TestMaskDl:
    def test_shows_only_last_four(self):
        result = _mask_dl("D123456789")
        assert result.endswith("6789")
        # Leading chars must all be asterisks
        visible_part = "6789"
        prefix = result[: len(result) - len(visible_part)]
        assert all(c == "*" for c in prefix)

    def test_none_returns_dash(self):
        assert _mask_dl(None) == "\u2014"

    def test_empty_returns_dash(self):
        assert _mask_dl("") == "\u2014"

    def test_short_dl_shows_all(self):
        # DL shorter than 4 chars: all chars visible, no masking
        result = _mask_dl("AB")
        assert result == "AB"

    def test_exactly_four_chars(self):
        result = _mask_dl("1234")
        assert result == "1234"


# ---------------------------------------------------------------------------
# build_psp_pdf
# ---------------------------------------------------------------------------


class TestBuildPspPdf:
    def test_returns_bytes(self, sample_driver, sample_raw, sample_order):
        result = build_psp_pdf(sample_driver, sample_raw, sample_order)
        assert isinstance(result, bytes)

    def test_starts_with_pdf_magic_bytes(self, sample_driver, sample_raw, sample_order):
        result = build_psp_pdf(sample_driver, sample_raw, sample_order)
        assert result[:4] == b"%PDF", f"Expected PDF magic bytes, got: {result[:8]!r}"

    def test_minimum_size(self, sample_driver, sample_raw, sample_order):
        """A real PDF with content should be well over 1 KB."""
        result = build_psp_pdf(sample_driver, sample_raw, sample_order)
        assert len(result) > 1024, f"PDF too small: {len(result)} bytes"

    def test_driver_last_name_in_pdf_text(
        self, sample_driver, sample_raw, sample_order
    ):
        """Driver last name must be extractable from page 1 text."""
        import pypdf

        pdf_bytes = build_psp_pdf(sample_driver, sample_raw, sample_order)
        reader = pypdf.PdfReader(io.BytesIO(pdf_bytes))
        page_text = reader.pages[0].extract_text() or ""
        assert "Rodriguez" in page_text, (
            f"'Rodriguez' not found in page 1 text. Excerpt: {page_text[:500]!r}"
        )

    def test_trans_key_in_pdf_text(self, sample_driver, sample_raw, sample_order):
        """FMCSA transKey must appear in the PDF (in the footer)."""
        import pypdf

        pdf_bytes = build_psp_pdf(sample_driver, sample_raw, sample_order)
        reader = pypdf.PdfReader(io.BytesIO(pdf_bytes))
        all_text = ""
        for page in reader.pages:
            all_text += page.extract_text() or ""
        assert "FMCSA-TXN-20240417-ABCDE" in all_text, (
            f"transKey not found. Text excerpt: {all_text[:800]!r}"
        )

    def test_dob_not_exposed_in_full(self, sample_driver, sample_raw, sample_order):
        """Full DOB must not appear — only the year portion."""
        import pypdf

        pdf_bytes = build_psp_pdf(sample_driver, sample_raw, sample_order)
        reader = pypdf.PdfReader(io.BytesIO(pdf_bytes))
        all_text = "".join(p.extract_text() or "" for p in reader.pages)
        # Month "04" and day "23" must not appear as an unmasked DOB pattern
        assert "04/23/1985" not in all_text
        assert "23/04/1985" not in all_text
        # Year alone is fine (it appears in the masked field)
        assert "1985" in all_text

    def test_dl_not_exposed_in_full(self, sample_driver, sample_raw, sample_order):
        """Full DL number must not appear in the PDF."""
        import pypdf

        pdf_bytes = build_psp_pdf(sample_driver, sample_raw, sample_order)
        reader = pypdf.PdfReader(io.BytesIO(pdf_bytes))
        all_text = "".join(p.extract_text() or "" for p in reader.pages)
        assert "D123456789" not in all_text

    def test_empty_crash_history_renders_gracefully(
        self, sample_driver, sample_raw, sample_order
    ):
        """When crashHistory is absent the PDF still builds and notes no crashes."""
        raw_no_crash = dict(sample_raw)
        raw_no_crash.pop("crashHistory", None)
        order_no_crash = PspOrderResult(
            order_id="TXN-NO-CRASH",
            status="clear",
            inspection_count=3,
            violation_count=2,
            crash_count=0,
            oos_rate=0.0,
            raw=raw_no_crash,
        )
        result = build_psp_pdf(sample_driver, raw_no_crash, order_no_crash)
        assert result[:4] == b"%PDF"
        assert len(result) > 1024

    def test_none_fields_render_as_dash(self, sample_raw, sample_order):
        """Driver with minimal data (None DOB, None license) must not raise."""
        sparse_driver = Driver(
            id=99,
            client_id=1,
            first_name="John",
            last_name="Doe",
            date_of_birth=None,
            license_number=None,
            license_state=None,
        )
        result = build_psp_pdf(sparse_driver, sample_raw, sample_order)
        assert result[:4] == b"%PDF"

    def test_empty_raw_dict_does_not_raise(self, sample_driver):
        """An empty raw dict (e.g. not-found response) must not crash."""
        order = PspOrderResult(
            order_id="not-found",
            status="not-found",
            raw={},
        )
        result = build_psp_pdf(sample_driver, {}, order)
        assert isinstance(result, bytes)
        assert result[:4] == b"%PDF"
