"""
Unit tests for src/services/overlay_ai_service.py.

Covers:
- MAX_AI_DETECT_PDF_BYTES constant presence and value
- _get_agent caching behaviour (same key → same instance, different key → new instance)
- detect_overlay_fields raises RuntimeError when no API key is configured
- detect_overlay_fields does NOT mutate os.environ
- GoogleProvider receives the API key directly (no env var side-effect)
"""

import os
from io import BytesIO
from unittest.mock import AsyncMock, MagicMock, patch

import pytest
from reportlab.lib.pagesizes import letter
from reportlab.pdfgen import canvas as rl_canvas

import src.services.overlay_ai_service as svc_module
from src.services.overlay_ai_service import (
    MAX_AI_DETECT_PDF_BYTES,
    DetectedOverlayConfig,
    _get_agent,
    detect_one_indexed_pages,
    detect_overlay_fields,
    dom_y_to_pdf_y,
    enrich_overlay_from_field_defs,
    extract_pdf_page_dimensions,
    extract_pdf_page_geometries,
    get_text_field_height,
    normalize_detected_overlay,
    normalize_field_coordinates,
    normalize_page_index,
    page_uses_dom_coordinates,
    pdf_y_to_dom_y,
)


def _make_blank_pdf(num_pages: int = 1) -> bytes:
    buf = BytesIO()
    c = rl_canvas.Canvas(buf, pagesize=letter)
    for _ in range(num_pages):
        c.showPage()
    c.save()
    return buf.getvalue()


class TestMaxPdfBytesConstant:
    """MAX_AI_DETECT_PDF_BYTES is exported and equals 20 MB."""

    def test_constant_is_twenty_megabytes(self) -> None:
        assert MAX_AI_DETECT_PDF_BYTES == 20 * 1024 * 1024

    def test_constant_is_importable_from_module(self) -> None:
        assert hasattr(svc_module, "MAX_AI_DETECT_PDF_BYTES")


class TestGetAgentCaching:
    """_get_agent caches by API key."""

    def setup_method(self) -> None:
        # Reset module-level cache before each test
        svc_module._cached_agent = None
        svc_module._cached_agent_api_key = None

    def test_same_key_returns_cached_instance(self) -> None:
        agent1 = _get_agent("test-api-key-abc")
        agent2 = _get_agent("test-api-key-abc")
        assert agent1 is agent2

    def test_different_key_returns_new_instance(self) -> None:
        agent1 = _get_agent("key-one")
        agent2 = _get_agent("key-two")
        assert agent1 is not agent2

    def test_agent_key_tracks_last_used_key(self) -> None:
        _get_agent("first-key")
        assert svc_module._cached_agent_api_key == "first-key"
        _get_agent("second-key")
        assert svc_module._cached_agent_api_key == "second-key"

    def teardown_method(self) -> None:
        # Leave cache clean for other tests
        svc_module._cached_agent = None
        svc_module._cached_agent_api_key = None


class TestDetectOverlayFieldsNoApiKey:
    """detect_overlay_fields raises RuntimeError when no API key available."""

    @pytest.mark.asyncio
    async def test_raises_when_no_api_key_configured(self) -> None:
        mock_settings = MagicMock()
        mock_settings.GOOGLE_API_KEY = None
        mock_settings.AGENTS_CONFIG = None

        with patch("src.settings.get_settings", return_value=mock_settings):
            with pytest.raises(RuntimeError, match="Google API key is not configured"):
                await detect_overlay_fields(pdf_bytes=b"%PDF-1.4 fake")

    @pytest.mark.asyncio
    async def test_raises_when_agents_config_missing_key(self) -> None:
        mock_settings = MagicMock()
        mock_settings.GOOGLE_API_KEY = None
        mock_settings.AGENTS_CONFIG = {"some_other_key": "value"}

        with patch("src.settings.get_settings", return_value=mock_settings):
            with pytest.raises(RuntimeError, match="Google API key is not configured"):
                await detect_overlay_fields(pdf_bytes=b"%PDF-1.4 fake")


class TestDetectOverlayFieldsNoEnvMutation:
    """detect_overlay_fields must not mutate os.environ with the API key."""

    @pytest.mark.asyncio
    async def test_does_not_set_google_api_key_env_var(self) -> None:
        """Verify GOOGLE_API_KEY is not written into the process environment."""
        # Ensure the env var is absent before the call
        original_value = os.environ.pop("GOOGLE_API_KEY", None)

        mock_settings = MagicMock()
        secret_mock = MagicMock()
        secret_mock.get_secret_value.return_value = "secret-key-12345"
        mock_settings.GOOGLE_API_KEY = secret_mock
        mock_settings.AGENTS_CONFIG = None

        _SAMPLE_RESULT = {
            "page_count": 1,
            "fields": {},
            "checkboxes": {},
            "signatures": {},
        }

        mock_agent_result = MagicMock()
        mock_agent_result.output = MagicMock(
            page_count=1,
            fields={},
            checkboxes={},
            signatures={},
        )
        mock_agent = AsyncMock()
        mock_agent.run = AsyncMock(return_value=mock_agent_result)

        try:
            with (
                patch("src.settings.get_settings", return_value=mock_settings),
                patch(
                    "src.services.overlay_ai_service._get_agent",
                    return_value=mock_agent,
                ),
            ):
                await detect_overlay_fields(pdf_bytes=b"%PDF-1.4 fake")

            # The key must NOT have been set in os.environ
            assert "GOOGLE_API_KEY" not in os.environ, (
                "detect_overlay_fields must not write GOOGLE_API_KEY to os.environ"
            )
        finally:
            # Restore original env state
            if original_value is not None:
                os.environ["GOOGLE_API_KEY"] = original_value
            else:
                os.environ.pop("GOOGLE_API_KEY", None)

    @pytest.mark.asyncio
    async def test_api_key_passed_to_get_agent_not_env(self) -> None:
        """_get_agent is called with the secret key value directly."""
        mock_settings = MagicMock()
        secret_mock = MagicMock()
        secret_mock.get_secret_value.return_value = "direct-key-xyz"
        mock_settings.GOOGLE_API_KEY = secret_mock
        mock_settings.AGENTS_CONFIG = None

        mock_agent_result = MagicMock()
        mock_agent_result.output = MagicMock(
            page_count=1,
            fields={},
            checkboxes={},
            signatures={},
        )
        mock_agent = AsyncMock()
        mock_agent.run = AsyncMock(return_value=mock_agent_result)

        with (
            patch("src.settings.get_settings", return_value=mock_settings),
            patch(
                "src.services.overlay_ai_service._get_agent", return_value=mock_agent
            ) as mock_get_agent,
        ):
            await detect_overlay_fields(pdf_bytes=b"%PDF-1.4 fake")

        mock_get_agent.assert_called_once_with("direct-key-xyz")


class TestExtractPdfPageDimensions:
    def test_reads_page_count_from_valid_pdf(self) -> None:
        pdf = _make_blank_pdf(2)
        dims = extract_pdf_page_dimensions(pdf)
        assert len(dims) == 2
        assert dims[0] == (612.0, 792.0)

    def test_invalid_pdf_falls_back_to_letter(self) -> None:
        dims = extract_pdf_page_dimensions(b"%PDF-1.4 not-a-real-pdf")
        assert dims == [(612.0, 792.0)]


class TestCoordinateConversion:
    """Y conversion matches designer canvas (line_height-based text boxes)."""

    def test_dom_y_round_trip_with_line_height(self) -> None:
        cfg = {"font_size": 10, "max_lines": 1}
        elem_h = get_text_field_height(cfg)
        assert elem_h == 14.0
        dom_y = 200.0
        pdf_y = dom_y_to_pdf_y(dom_y, 792.0, elem_h)
        assert pdf_y_to_dom_y(pdf_y, 792.0, elem_h) == dom_y

    def test_old_font_size_conversion_would_drift(self) -> None:
        """Using font_size (10) instead of line_height (14) shifts placement."""
        dom_y = 200.0
        correct_pdf_y = dom_y_to_pdf_y(dom_y, 792.0, 14.0)
        wrong_pdf_y = dom_y_to_pdf_y(dom_y, 792.0, 10.0)
        assert correct_pdf_y != wrong_pdf_y
        assert abs(correct_pdf_y - wrong_pdf_y) == 4.0


class TestPageUsesDomCoordinates:
    def test_pdf_form_fields_not_dom(self) -> None:
        ys = [639, 612, 567, 502, 385, 335, 180]
        assert page_uses_dom_coordinates(ys, 792.0) is False

    def test_low_y_signature_band_not_dom(self) -> None:
        assert page_uses_dom_coordinates([147, 152, 237], 792.0) is False
        assert page_uses_dom_coordinates([97, 137, 197], 792.0) is False
        assert page_uses_dom_coordinates([100, 140, 180], 792.0) is False

    def test_bottom_dom_cluster_detected(self) -> None:
        assert page_uses_dom_coordinates([650, 680, 710], 792.0) is True


class TestNormalizeFieldCoordinates:
    def test_pdf_coords_pass_through(self) -> None:
        x, y = normalize_field_coordinates(
            100,
            639,
            page_idx=0,
            page_w=612,
            page_h=792,
            elem_w=200,
            elem_h=14,
            use_dom_y=False,
        )
        assert x == 100
        assert y == 639

    def test_dom_coords_converted(self) -> None:
        x, y = normalize_field_coordinates(
            100,
            680,
            page_idx=0,
            page_w=612,
            page_h=792,
            elem_w=200,
            elem_h=14,
            use_dom_y=True,
        )
        assert x == 100
        assert y == dom_y_to_pdf_y(680, 792.0, 14.0)


class TestExtractPdfPageGeometries:
    def test_reads_mediabox_origin(self) -> None:
        pdf = _make_blank_pdf(1)
        geoms = extract_pdf_page_geometries(pdf)
        assert geoms[0]["origin_x"] == 0.0
        assert geoms[0]["origin_y"] == 0.0


class TestEnrichOverlayFromFieldDefs:
    def test_merges_signer_role_when_ai_omits_it(self) -> None:
        overlay = {
            "page_count": 1,
            "fields": {
                "driver_name": {
                    "page": 0,
                    "x": 100,
                    "y": 200,
                    "font_size": 10,
                    "max_width": 200,
                },
            },
            "checkboxes": {},
            "signatures": {},
        }
        fields_def = {
            "sections": [
                {
                    "fields": [
                        {
                            "id": "driver_name",
                            "label": "Driver Name",
                            "type": "text",
                            "signer_role": "driver",
                            "auto_fill": "driver.fullName",
                        },
                    ],
                },
            ],
            "signer_roles": [{"role": "driver", "label": "Driver"}],
        }
        enriched = enrich_overlay_from_field_defs(overlay, fields_def)
        assert enriched["fields"]["driver_name"]["signer_role"] == "driver"

    def test_field_hints_include_auto_fill(self) -> None:
        from src.services.overlay_ai_service import _extract_field_hints

        hints = _extract_field_hints(
            {
                "sections": [
                    {
                        "fields": [
                            {
                                "id": "motor_carrier",
                                "label": "Motor Carrier",
                                "type": "text",
                                "auto_fill": "company.name",
                            },
                        ],
                    },
                ],
            },
        )
        assert "auto_fill=company.name" in hints


class TestPageIndexNormalization:
    def test_detect_one_indexed_when_pages_start_at_one(self) -> None:
        assert detect_one_indexed_pages([1, 2], page_count=2) is True

    def test_detect_not_one_indexed_for_interior_zero_indexed_page(self) -> None:
        """page=1 alone on a 2-page doc is valid 0-indexed (second page)."""
        assert detect_one_indexed_pages([1, 1], page_count=2) is False

    def test_detect_zero_indexed_when_page_zero_present(self) -> None:
        assert detect_one_indexed_pages([0, 1], page_count=2) is False

    def test_normalize_one_indexed_to_zero_indexed(self) -> None:
        assert normalize_page_index(1, 2, one_indexed=True) == 0
        assert normalize_page_index(2, 2, one_indexed=True) == 1

    def test_missing_page_defaults_to_zero_for_single_page(self) -> None:
        assert normalize_page_index(None, 1, one_indexed=False) == 0


class TestNormalizeDetectedOverlay:
    def test_two_page_one_indexed_fields_map_to_correct_pages(self) -> None:
        detected = DetectedOverlayConfig(
            page_count=2,
            fields={
                "page_one_field": {
                    "page": 1,
                    "x": 100,
                    "y": 200,
                    "font_size": 10,
                    "max_width": 200,
                },
                "page_two_field": {
                    "page": 2,
                    "x": 150,
                    "y": 300,
                    "font_size": 10,
                    "max_width": 250,
                },
            },
            checkboxes={},
            signatures={},
        )
        page_dims = [(612.0, 792.0), (612.0, 792.0)]
        overlay, meta = normalize_detected_overlay(detected, page_dims)

        assert overlay["fields"]["page_one_field"]["page"] == 0
        assert overlay["fields"]["page_two_field"]["page"] == 1
        assert overlay["fields"]["page_one_field"]["y"] == 200
        assert overlay["fields"]["page_two_field"]["y"] == 300
        assert meta["field_summary"] == {"0": 1, "1": 1}
        assert meta["page_coordinate_spaces"]["0"] == "pdf"
        assert meta["page_coordinate_spaces"]["1"] == "pdf"

    def test_text_field_sets_line_height_and_clamps_width(self) -> None:
        detected = DetectedOverlayConfig(
            page_count=1,
            fields={
                "narrow": {
                    "page": 0,
                    "x": 500,
                    "y": 100,
                    "font_size": 10,
                    "max_width": 20,
                },
            },
            checkboxes={},
            signatures={},
        )
        overlay, _meta = normalize_detected_overlay(detected, [(612.0, 792.0)])
        field = overlay["fields"]["narrow"]
        assert field["line_height"] == 14.0
        assert field["max_width"] >= 40
        assert field["x"] + field["max_width"] <= 612 - 36

    def test_checkbox_and_signature_pass_through(self) -> None:
        detected = DetectedOverlayConfig(
            page_count=1,
            fields={},
            checkboxes={
                "agree": {"page": 0, "x": 72, "y": 385, "size": 12},
            },
            signatures={
                "sig": {"page": 0, "x": 72, "y": 100, "width": 200, "height": 50},
            },
        )
        overlay, _meta = normalize_detected_overlay(detected, [(612.0, 792.0)])

        assert overlay["checkboxes"]["agree"]["y"] == 385
        assert overlay["signatures"]["sig"]["y"] == 100

    def test_wesco_page2_upper_fields_pass_through(self) -> None:
        """PDF-native form fields are stored as-is (no anchor heuristics)."""
        detected = DetectedOverlayConfig(
            page_count=2,
            fields={
                "driver_enrollment_date": {
                    "page": 1,
                    "x": 200,
                    "y": 639,
                    "font_size": 10,
                    "max_width": 340,
                },
                "motor_carrier": {
                    "page": 1,
                    "x": 150,
                    "y": 612,
                    "font_size": 10,
                    "max_width": 390,
                },
            },
            checkboxes={},
            signatures={},
        )
        overlay, meta = normalize_detected_overlay(
            detected, [(612.0, 792.0), (612.0, 792.0)]
        )
        assert overlay["fields"]["driver_enrollment_date"]["y"] == 639
        assert overlay["fields"]["motor_carrier"]["y"] == 612
        assert overlay["fields"]["driver_enrollment_date"]["page"] == 1
        assert meta["page_coordinate_spaces"]["1"] == "pdf"

    def test_trial_oa_page0_signature_band_pass_through(self) -> None:
        """Live Gemini dump: low-y PDF coords pass through unchanged."""
        detected = DetectedOverlayConfig(
            page_count=2,
            fields={
                "date": {
                    "page": 0,
                    "x": 160,
                    "y": 97,
                    "font_size": 10,
                    "max_width": 155,
                },
                "print_name": {
                    "page": 0,
                    "x": 200,
                    "y": 197,
                    "font_size": 10,
                    "max_width": 335,
                },
            },
            checkboxes={},
            signatures={
                "driver_signature": {
                    "page": 0,
                    "x": 200,
                    "y": 137,
                    "width": 335,
                    "height": 50,
                },
            },
        )
        overlay, meta = normalize_detected_overlay(
            detected, [(612.0, 792.0), (612.0, 792.0)]
        )
        assert meta["page_coordinate_spaces"]["0"] == "pdf"
        assert overlay["fields"]["date"]["y"] == 97
        assert overlay["fields"]["print_name"]["y"] == 197
        assert overlay["signatures"]["driver_signature"]["y"] == 137

    def test_dom_cluster_still_converts_to_pdf(self) -> None:
        detected = DetectedOverlayConfig(
            page_count=1,
            fields={
                "sig_a": {
                    "page": 0,
                    "x": 100,
                    "y": 650,
                    "font_size": 10,
                    "max_width": 200,
                },
                "sig_b": {
                    "page": 0,
                    "x": 100,
                    "y": 700,
                    "font_size": 10,
                    "max_width": 200,
                },
            },
            checkboxes={},
            signatures={},
        )
        overlay, meta = normalize_detected_overlay(detected, [(612.0, 792.0)])
        assert meta["page_coordinate_spaces"]["0"] == "dom"
        assert overlay["fields"]["sig_a"]["y"] == dom_y_to_pdf_y(650, 792.0, 14.0)

    def test_zero_indexed_pages_unchanged(self) -> None:
        detected = DetectedOverlayConfig(
            page_count=2,
            fields={
                "sig_page": {
                    "page": 0,
                    "x": 100,
                    "y": 237,
                    "font_size": 10,
                    "max_width": 200,
                },
                "form_page": {
                    "page": 1,
                    "x": 150,
                    "y": 639,
                    "font_size": 10,
                    "max_width": 340,
                },
            },
            checkboxes={},
            signatures={},
        )
        overlay, meta = normalize_detected_overlay(
            detected, [(612.0, 792.0), (612.0, 792.0)]
        )
        assert overlay["fields"]["sig_page"]["page"] == 0
        assert overlay["fields"]["form_page"]["page"] == 1
        assert overlay["fields"]["sig_page"]["y"] == 237
        assert overlay["fields"]["form_page"]["y"] == 639
        assert meta["field_summary"] == {"0": 1, "1": 1}

    @pytest.mark.asyncio
    async def test_detect_overlay_fields_returns_metadata(self) -> None:
        mock_settings = MagicMock()
        secret_mock = MagicMock()
        secret_mock.get_secret_value.return_value = "test-key"
        mock_settings.GOOGLE_API_KEY = secret_mock
        mock_settings.AGENTS_CONFIG = None

        mock_agent_result = MagicMock()
        mock_agent_result.output = DetectedOverlayConfig(
            page_count=2,
            fields={
                "f1": {
                    "page": 0,
                    "x": 100,
                    "y": 578,
                    "font_size": 10,
                    "max_width": 200,
                },
            },
            checkboxes={},
            signatures={},
        )
        mock_agent = AsyncMock()
        mock_agent.run = AsyncMock(return_value=mock_agent_result)

        pdf = _make_blank_pdf(2)
        with (
            patch("src.settings.get_settings", return_value=mock_settings),
            patch(
                "src.services.overlay_ai_service._get_agent", return_value=mock_agent
            ),
        ):
            overlay, _in_tok, _out_tok, meta = await detect_overlay_fields(
                pdf_bytes=pdf
            )

        assert overlay["page_count"] == 2
        assert overlay["fields"]["f1"]["page"] == 0
        assert overlay["fields"]["f1"]["y"] == 578
        assert meta["field_summary"] == {"0": 1}
        assert len(meta["page_dimensions"]) == 2
