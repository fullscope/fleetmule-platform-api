"""
Unit tests for src/services/overlay_ai_service.py.
"""

import asyncio
import os
from io import BytesIO
from unittest.mock import AsyncMock, MagicMock, patch

import pytest
from reportlab.lib.pagesizes import letter
from reportlab.pdfgen import canvas as rl_canvas

import src.services.overlay_ai_service as svc_module
from src.services.overlay_ai_service import (
    MAX_AI_DETECT_PDF_BYTES,
    OVERLAY_AI_MODEL_SPEC,
    OVERLAY_AI_RENDER_DPI,
    DetectedCheckboxFieldPixel,
    DetectedOverlayConfig,
    DetectedSignatureFieldPixel,
    DetectedTextFieldPixel,
    OverlayAiPageLimitExceeded,
    PageRender,
    _anchor_bbox_to_underline_row,
    _get_agent,
    anthropic_vision_image_size,
    build_field_metadata_from_detected,
    detect_overlay_fields,
    draw_y_ruler_on_page_image,
    enrich_overlay_from_field_defs,
    expand_bbox_height_upward,
    extract_pdf_page_dimensions,
    extract_pdf_page_geometries,
    normalize_detected_overlay,
    normalize_page_index,
    pixel_bbox_to_pdf_bottom_left,
    render_pdf_pages_to_png,
)


def _make_blank_pdf(num_pages: int = 1) -> bytes:
    buf = BytesIO()
    c = rl_canvas.Canvas(buf, pagesize=letter)
    for _ in range(num_pages):
        c.showPage()
    c.save()
    return buf.getvalue()


def _letter_page_render(page_index: int = 0) -> PageRender:
    native_width_px = round(612 * OVERLAY_AI_RENDER_DPI / 72)
    native_height_px = round(792 * OVERLAY_AI_RENDER_DPI / 72)
    width_px, height_px = anthropic_vision_image_size(
        native_width_px,
        native_height_px,
    )
    return PageRender(
        page_index=page_index,
        image_png=b"\x89PNG\r\n\x1a\n",
        width_px=width_px,
        height_px=height_px,
        width_pt=612.0,
        height_pt=792.0,
        dpi=OVERLAY_AI_RENDER_DPI,
        native_width_px=native_width_px,
        native_height_px=native_height_px,
    )


def _letter_page_renders(num_pages: int = 1) -> list[PageRender]:
    return [_letter_page_render(i) for i in range(num_pages)]


class TestMaxPdfBytesConstant:
    def test_constant_is_twenty_megabytes(self) -> None:
        assert MAX_AI_DETECT_PDF_BYTES == 20 * 1024 * 1024


class TestGetAgentCaching:
    def setup_method(self) -> None:
        svc_module._cached_agent = None
        svc_module._cached_agent_api_key = None
        svc_module._cached_prompt_version = None
        svc_module._cached_max_output_tokens = None

    def test_same_key_returns_cached_instance(self) -> None:
        agent1 = _get_agent("test-api-key-abc")
        agent2 = _get_agent("test-api-key-abc")
        assert agent1 is agent2

    def test_different_max_tokens_rebuilds_agent(self) -> None:
        agent1 = _get_agent("test-api-key-abc", max_output_tokens=4096)
        agent2 = _get_agent("test-api-key-abc", max_output_tokens=16384)
        assert agent1 is not agent2

    def teardown_method(self) -> None:
        svc_module._cached_agent = None
        svc_module._cached_agent_api_key = None
        svc_module._cached_prompt_version = None
        svc_module._cached_max_output_tokens = None


class TestChunkAndMergeDetectedConfigs:
    def test_chunk_page_renders_splits_evenly(self) -> None:
        from src.services.overlay_ai_service import _chunk_page_renders

        renders = _letter_page_renders(25)
        batches = _chunk_page_renders(renders, 10)
        assert [len(b) for b in batches] == [10, 10, 5]
        assert [r.page_index for r in batches[0]] == list(range(10))
        assert [r.page_index for r in batches[2]] == list(range(20, 25))

    def test_merge_detected_overlay_configs_keeps_absolute_pages(self) -> None:
        from src.services.overlay_ai_service import merge_detected_overlay_configs

        batch0 = DetectedOverlayConfig(
            page_count=10,
            fields={
                "name": DetectedTextFieldPixel(
                    page=0, x=10, y=20, width=100, height=20
                ),
            },
        )
        batch1 = DetectedOverlayConfig(
            page_count=20,
            fields={
                "name": DetectedTextFieldPixel(
                    page=12, x=15, y=25, width=110, height=22
                ),
            },
            checkboxes={
                "air_compressor": DetectedCheckboxFieldPixel(
                    page=15, x=30, y=40, width=12, height=12
                ),
            },
            signatures={
                "contractor_signature": DetectedSignatureFieldPixel(
                    page=18, x=50, y=60, width=200, height=40
                ),
            },
        )
        merged = merge_detected_overlay_configs(
            [batch0, batch1],
            pdf_page_count=38,
        )
        assert merged.page_count == 38
        assert "name" in merged.fields
        assert "name_p12" in merged.fields
        assert merged.fields["name"].page == 0
        assert merged.fields["name_p12"].page == 12
        assert merged.checkboxes["air_compressor"].page == 15
        assert merged.signatures["contractor_signature"].page == 18


class TestDetectOverlayFieldsNoApiKey:
    @pytest.mark.asyncio
    async def test_raises_when_no_api_key_configured(self) -> None:
        mock_settings = MagicMock()
        mock_settings.ANTHROPIC_API_KEY = None
        mock_settings.AGENTS_CONFIG = None

        with patch("src.settings.get_settings", return_value=mock_settings):
            with pytest.raises(
                RuntimeError, match="Anthropic API key is not configured"
            ):
                await detect_overlay_fields(pdf_bytes=b"%PDF-1.4 fake")

    @pytest.mark.asyncio
    async def test_raises_when_page_count_exceeds_limit(self) -> None:
        mock_settings = MagicMock()
        secret_mock = MagicMock()
        secret_mock.get_secret_value.return_value = "test-key"
        mock_settings.ANTHROPIC_API_KEY = secret_mock
        mock_settings.AGENTS_CONFIG = None
        mock_settings.MAX_AI_DETECT_PAGES = 2
        mock_settings.AI_DETECT_PAGES_PER_BATCH = 10
        mock_settings.AI_DETECT_MAX_OUTPUT_TOKENS = 16384

        pdf = _make_blank_pdf(3)
        with patch("src.settings.get_settings", return_value=mock_settings):
            with pytest.raises(OverlayAiPageLimitExceeded) as exc_info:
                await detect_overlay_fields(pdf_bytes=pdf)

        assert exc_info.value.page_count == 3
        assert exc_info.value.max_pages == 2


class TestRenderPdfPagesToPng:
    def test_renders_letter_pdf_at_configured_dpi(self) -> None:
        pdf = _make_blank_pdf(1)
        renders = render_pdf_pages_to_png(pdf, dpi=OVERLAY_AI_RENDER_DPI)
        assert len(renders) == 1
        render = renders[0]
        assert render.width_pt == 612.0
        assert render.height_pt == 792.0
        native_width_px = round(612 * OVERLAY_AI_RENDER_DPI / 72)
        native_height_px = round(792 * OVERLAY_AI_RENDER_DPI / 72)
        assert render.native_width_px == native_width_px
        assert render.native_height_px == native_height_px
        assert (render.width_px, render.height_px) == anthropic_vision_image_size(
            native_width_px,
            native_height_px,
        )
        assert render.image_png.startswith(b"\x89PNG")

    def test_renders_multi_page_pdf(self) -> None:
        pdf = _make_blank_pdf(3)
        renders = render_pdf_pages_to_png(pdf, dpi=OVERLAY_AI_RENDER_DPI)
        assert len(renders) == 3
        for idx, render in enumerate(renders):
            assert render.page_index == idx
            assert render.width_pt == 612.0
            assert render.height_pt == 792.0
            assert render.image_png.startswith(b"\x89PNG")

    def test_uses_cropbox_dimensions_when_mediabox_is_larger(self) -> None:
        from pypdf import PdfReader, PdfWriter
        from pypdf.generic import RectangleObject

        pdf = _make_blank_pdf(1)
        reader = PdfReader(BytesIO(pdf))
        writer = PdfWriter()
        page = reader.pages[0]
        page.cropbox = RectangleObject([0, 36, 612, 756])
        writer.add_page(page)
        buf = BytesIO()
        writer.write(buf)
        cropped_pdf = buf.getvalue()

        renders = render_pdf_pages_to_png(cropped_pdf, dpi=OVERLAY_AI_RENDER_DPI)
        render = renders[0]
        assert render.width_pt == 612.0
        assert render.height_pt == 720.0
        assert render.origin_y_pt == 36.0
        native_height_px = round(720 * OVERLAY_AI_RENDER_DPI / 72)
        assert render.native_height_px == native_height_px
        assert (
            render.height_px
            == anthropic_vision_image_size(
                render.native_width_px,
                native_height_px,
            )[1]
        )

    def test_nonzero_mediabox_origin_is_not_an_extra_crop(self) -> None:
        """Lease-style pages have MediaBox == CropBox with bottom ≈ 8pt, not 0.

        pypdfium2 already rasterizes that CropBox. Treating crop.bottom as a
        render margin would shift every overlay by a constant ~8pt.
        """
        from pypdf import PdfReader, PdfWriter
        from pypdf.generic import RectangleObject

        pdf = _make_blank_pdf(1)
        reader = PdfReader(BytesIO(pdf))
        writer = PdfWriter()
        page = reader.pages[0]
        page.mediabox = RectangleObject([0, 7.92, 612, 799.92])
        page.cropbox = RectangleObject([0, 7.92, 612, 799.92])
        writer.add_page(page)
        buf = BytesIO()
        writer.write(buf)
        shifted_pdf = buf.getvalue()

        geoms = extract_pdf_page_geometries(shifted_pdf)
        assert geoms[0]["width"] == pytest.approx(612.0)
        assert geoms[0]["height"] == pytest.approx(792.0, abs=0.02)
        assert geoms[0]["origin_x"] == pytest.approx(0.0)
        assert geoms[0]["origin_y"] == pytest.approx(0.0, abs=0.02)

        render = render_pdf_pages_to_png(shifted_pdf, dpi=OVERLAY_AI_RENDER_DPI)[0]
        assert render.height_pt == pytest.approx(792.0, abs=0.02)
        assert render.origin_y_pt == pytest.approx(0.0, abs=0.02)
        assert render.native_height_px == round(
            render.height_pt * OVERLAY_AI_RENDER_DPI / 72
        )


class TestYRulerOnAiImage:
    def test_paints_red_ticks_without_changing_size(self) -> None:
        from PIL import Image

        image = Image.new("RGB", (200, 400), "white")
        marked = draw_y_ruler_on_page_image(image)
        assert marked.size == (200, 400)
        left = marked.getpixel((2, 100))
        right = marked.getpixel((197, 100))
        assert left[0] > 180 and left[1] < 80
        assert right[0] > 180 and right[1] < 80
        assert image.getpixel((2, 100)) == (255, 255, 255)

    def test_ai_png_has_ruler_native_png_does_not(self) -> None:
        from PIL import Image

        pdf = _make_blank_pdf(1)
        render = render_pdf_pages_to_png(pdf, dpi=OVERLAY_AI_RENDER_DPI)[0]
        ai = Image.open(BytesIO(render.image_png)).convert("RGB")
        native = Image.open(BytesIO(render.native_png)).convert("RGB")
        assert ai.size == (render.width_px, render.height_px)
        tick_y = 100 if render.height_px > 120 else 50
        ai_px = ai.getpixel((2, tick_y))
        native_px = native.getpixel((2, round(tick_y * native.size[1] / ai.size[1])))
        assert ai_px[0] > 180 and ai_px[1] < 80
        assert native_px[0] > 200 and native_px[1] > 200


class TestAnchorBBoxToUnderlineRow:
    def test_underline_y_sets_box_bottom(self) -> None:
        cfg = _anchor_bbox_to_underline_row(
            {"x": 10, "y": 20, "width": 80, "height": 16, "underline_y": 400},
            1232,
        )
        assert cfg["y"] == 384
        assert cfg["height"] == 16

    def test_y_ratio_used_when_underline_y_missing(self) -> None:
        cfg = _anchor_bbox_to_underline_row(
            {"x": 10, "y": 20, "width": 80, "height": 20, "y_ratio": 0.5},
            1000,
        )
        assert cfg["y"] == pytest.approx(480.0)

    def test_normalize_uses_underline_y_not_guessed_y(self) -> None:
        renders = _letter_page_renders(1)
        render = renders[0]
        detected = DetectedOverlayConfig(
            page_count=1,
            fields={
                "name": DetectedTextFieldPixel(
                    page=0,
                    x=80,
                    y=50,
                    width=200,
                    height=20,
                    underline_y=400,
                ),
            },
        )
        overlay, _meta = normalize_detected_overlay(detected, renders)
        field = overlay["fields"]["name"]
        scale_y = render.height_pt / render.height_px
        # Box bottom must sit on underline_y=400, not the guessed y=50.
        expected_pdf_y = render.height_pt - (400 * scale_y)
        assert field["y"] == pytest.approx(round(expected_pdf_y, 2), abs=0.05)


class TestAnthropicVisionImageSize:
    def test_letter_150dpi_is_resized_for_claude_limits(self) -> None:
        native_w = round(612 * 150 / 72)
        native_h = round(792 * 150 / 72)
        ai_w, ai_h = anthropic_vision_image_size(native_w, native_h)
        assert (ai_w, ai_h) == (952, 1232)
        assert ai_h < native_h

    def test_round_trip_dom_y_uses_ai_image_dimensions(self) -> None:
        native_w = round(612 * 150 / 72)
        native_h = round(792 * 150 / 72)
        ai_w, ai_h = anthropic_vision_image_size(native_w, native_h)
        y_px = int(ai_h * 0.85)
        h_px = 28
        _, pdf_y, _, height_pt = pixel_bbox_to_pdf_bottom_left(
            80,
            y_px,
            220,
            h_px,
            page_width_pt=612.0,
            page_height_pt=792.0,
            image_width_px=ai_w,
            image_height_px=ai_h,
        )
        dom_y = 792.0 - pdf_y - height_pt
        assert dom_y == pytest.approx(y_px * (792.0 / ai_h), rel=0.01)

        # Using native (unresized) dimensions produces a large upward error.
        _, pdf_y_wrong, _, height_pt_wrong = pixel_bbox_to_pdf_bottom_left(
            80,
            y_px,
            220,
            h_px,
            page_width_pt=612.0,
            page_height_pt=792.0,
            image_width_px=native_w,
            image_height_px=native_h,
        )
        dom_y_wrong = 792.0 - pdf_y_wrong - height_pt_wrong
        assert dom_y_wrong < dom_y - 100


class TestExpandBBoxHeightUpward:
    def test_keeps_bottom_edge_fixed_when_expanding(self) -> None:
        x, y, w, h = expand_bbox_height_upward(
            100,
            200,
            180,
            4,
            min_height=22,
            image_height_px=1200,
        )
        assert x == 100
        assert w == 180
        assert h == 22
        assert y == 182  # bottom 204 stays fixed: 204 - 22
        assert y + h == 204

    def test_leaves_tall_enough_boxes_unchanged(self) -> None:
        box = expand_bbox_height_upward(
            10,
            20,
            100,
            30,
            min_height=22,
            image_height_px=800,
        )
        assert box == (10, 20, 100, 30)

    def test_normalize_expands_thin_text_without_shifting_bottom(self) -> None:
        renders = _letter_page_renders(1)
        height_px = renders[0].height_px
        y_px = 400.0
        h_px = 3.0
        detected = DetectedOverlayConfig(
            page_count=1,
            fields={
                "initials": {
                    "page": 0,
                    "x": 80,
                    "y": y_px,
                    "width": 120,
                    "height": h_px,
                },
            },
        )
        overlay, _meta = normalize_detected_overlay(detected, renders)
        field = overlay["fields"]["initials"]
        scale_y = 792.0 / height_px
        expected_bottom_pt = 792.0 - ((y_px + h_px) * scale_y)
        assert field["y"] == pytest.approx(expected_bottom_pt, abs=0.05)
        assert field["bbox_height"] > h_px * scale_y


class TestPixelBBoxConversion:
    def test_top_left_pixel_maps_to_bottom_left_pdf(self) -> None:
        native_width_px = round(612 * OVERLAY_AI_RENDER_DPI / 72)
        native_height_px = round(792 * OVERLAY_AI_RENDER_DPI / 72)
        width_px, height_px = anthropic_vision_image_size(
            native_width_px,
            native_height_px,
        )
        # Top-left box at y=100px, height=42px on a full-page image
        pdf_x, pdf_y, width_pt, height_pt = pixel_bbox_to_pdf_bottom_left(
            50,
            100,
            200,
            42,
            page_width_pt=612.0,
            page_height_pt=792.0,
            image_width_px=width_px,
            image_height_px=height_px,
        )
        scale = 612.0 / width_px
        assert width_pt == pytest.approx(200 * scale)
        assert height_pt == pytest.approx(42 * scale)
        assert pdf_x == pytest.approx(50 * scale)
        assert pdf_y == pytest.approx(792.0 - (100 * scale + 42 * scale))

    def test_cropbox_page_round_trips_to_dom_y(self) -> None:
        """Y scale must use rendered (CropBox) height, not MediaBox height."""
        native_width_px = round(612 * OVERLAY_AI_RENDER_DPI / 72)
        native_height_px = round(720 * OVERLAY_AI_RENDER_DPI / 72)
        width_px, height_px = anthropic_vision_image_size(
            native_width_px,
            native_height_px,
        )
        y_px = 400
        h_px = 28

        pdf_x, pdf_y, width_pt, height_pt = pixel_bbox_to_pdf_bottom_left(
            80,
            y_px,
            200,
            h_px,
            page_width_pt=612.0,
            page_height_pt=720.0,
            image_width_px=width_px,
            image_height_px=height_px,
        )
        scale_y = 720.0 / height_px
        dom_y = 720.0 - pdf_y - height_pt
        assert dom_y == pytest.approx(y_px * scale_y)
        assert pdf_x == pytest.approx(80 * (612.0 / width_px))


class TestNormalizePageIndex:
    def test_clamps_to_valid_range(self) -> None:
        assert normalize_page_index(0, 2) == 0
        assert normalize_page_index(1, 2) == 1
        assert normalize_page_index(99, 2) == 1
        assert normalize_page_index(None, 2) == 0


class TestClampPdfRect:
    def test_finite_values_are_clamped_to_page(self) -> None:
        x, y, w, h = svc_module._clamp_pdf_rect(700, -10, 80, 20, 612.0, 792.0)
        assert x == 532.0
        assert y == 0.0
        assert w == 80.0
        assert h == 20.0

    def test_non_finite_values_fall_back(self) -> None:
        x, y, w, h = svc_module._clamp_pdf_rect(
            float("nan"), float("inf"), float("-inf"), float("nan"), 612.0, 792.0
        )
        assert x == 0.0
        assert y == 0.0
        assert w == 1.0
        assert h == 1.0


class TestNormalizeDetectedOverlay:
    def test_converts_pixel_bbox_to_pdf_overlay_config(self) -> None:
        renders = _letter_page_renders(1)
        width_px = renders[0].width_px
        height_px = renders[0].height_px

        # Place a text box near top of page in pixel space
        y_px = 120
        h_px = 28
        detected = DetectedOverlayConfig(
            page_count=1,
            fields={
                "driver_name": {
                    "page": 0,
                    "x": 80,
                    "y": y_px,
                    "width": 240,
                    "height": h_px,
                },
            },
            checkboxes={
                "accept": {
                    "page": 0,
                    "x": 80,
                    "y": 300,
                    "width": 14,
                    "height": 14,
                },
            },
            signatures={
                "driver_signature": {
                    "page": 0,
                    "x": 80,
                    "y": 500,
                    "width": 220,
                    "height": 40,
                },
            },
        )

        overlay, meta = normalize_detected_overlay(detected, renders)
        assert overlay["geometry_version"] == 2

        expected_pdf_x, expected_pdf_y, width_pt, height_pt = (
            pixel_bbox_to_pdf_bottom_left(
                80,
                y_px,
                240,
                h_px,
                page_width_pt=612.0,
                page_height_pt=792.0,
                image_width_px=width_px,
                image_height_px=height_px,
            )
        )
        field = overlay["fields"]["driver_name"]
        assert field["page"] == 0
        assert field["x"] == round(expected_pdf_x, 2)
        assert field["y"] == round(expected_pdf_y, 2)
        assert field["max_width"] == round(max(40.0, width_pt), 2)
        assert field["line_height"] == pytest.approx(
            round(height_pt / field["max_lines"], 2)
        )
        assert field["bbox_height"] == pytest.approx(round(height_pt, 2))
        assert overlay["checkboxes"]["accept"]["size"] >= 8
        assert overlay["signatures"]["driver_signature"]["width"] >= 40
        assert meta["render_dpi"] == OVERLAY_AI_RENDER_DPI
        assert meta["page_image_dimensions"][0]["width_px"] == width_px

    def test_multi_page_fields_map_to_correct_pages(self) -> None:
        renders = _letter_page_renders(2)
        detected = DetectedOverlayConfig(
            page_count=2,
            fields={
                "page0": {"page": 0, "x": 10, "y": 10, "width": 100, "height": 20},
                "page1": {"page": 1, "x": 20, "y": 30, "width": 120, "height": 22},
            },
            checkboxes={},
            signatures={},
        )
        overlay, meta = normalize_detected_overlay(detected, renders)
        assert overlay["fields"]["page0"]["page"] == 0
        assert overlay["fields"]["page1"]["page"] == 1
        assert meta["field_summary"] == {"0": 1, "1": 1}

    def test_checkbox_uses_square_pixel_bbox_for_y(self) -> None:
        renders = _letter_page_renders(1)
        render = renders[0]
        detected = DetectedOverlayConfig(
            page_count=1,
            fields={},
            checkboxes={
                "tall_chk": {
                    "page": 0,
                    "x": 80,
                    "y": 300,
                    "width": 14,
                    "height": 40,
                },
            },
            signatures={},
        )
        overlay, _meta = normalize_detected_overlay(detected, renders)
        size_px = 14
        expected_x, expected_y, _, _ = pixel_bbox_to_pdf_bottom_left(
            80,
            300,
            size_px,
            size_px,
            page_width_pt=render.width_pt,
            page_height_pt=render.height_pt,
            image_width_px=render.width_px,
            image_height_px=render.height_px,
        )
        chk = overlay["checkboxes"]["tall_chk"]
        assert chk["y"] == round(expected_y, 2)
        assert chk["x"] == round(expected_x, 2)

    def test_text_field_y_uses_exact_bbox_height_anchor(self) -> None:
        """pdf_y must anchor on the AI bbox height, not rounded line_height drift."""
        renders = _letter_page_renders(1)
        render = renders[0]
        y_px = 120
        h_px = 28
        detected = DetectedOverlayConfig(
            page_count=1,
            fields={
                "multi": {
                    "page": 0,
                    "x": 80,
                    "y": y_px,
                    "width": 200,
                    "height": h_px,
                    "max_lines": 3,
                },
            },
            checkboxes={},
            signatures={},
        )
        overlay, _meta = normalize_detected_overlay(detected, renders)
        _, expected_y, _, height_pt = pixel_bbox_to_pdf_bottom_left(
            80,
            y_px,
            200,
            h_px,
            page_width_pt=render.width_pt,
            page_height_pt=render.height_pt,
            image_width_px=render.width_px,
            image_height_px=render.height_px,
        )
        field = overlay["fields"]["multi"]
        assert field["y"] == round(expected_y, 2)
        assert field["bbox_height"] == round(height_pt, 2)
        dom_y = render.height_pt - field["y"] - field["bbox_height"]
        scale_y = render.height_pt / render.height_px
        assert dom_y == pytest.approx(y_px * scale_y, rel=0.001)


class TestEnrichOverlayFromFieldDefs:
    def test_merges_signer_role_when_ai_omits_it(self) -> None:
        overlay = {
            "page_count": 1,
            "fields": {
                "driver_name": {"page": 0, "x": 100, "y": 200, "max_width": 200}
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
                        },
                    ],
                },
            ],
        }
        enriched = enrich_overlay_from_field_defs(overlay, fields_def)
        assert enriched["fields"]["driver_name"]["signer_role"] == "driver"


class TestBuildFieldMetadataFromDetected:
    def test_merges_ai_metadata_and_hints(self) -> None:
        detected = DetectedOverlayConfig(
            page_count=1,
            fields={
                "driver_name": DetectedTextFieldPixel(
                    page=0,
                    x=10,
                    y=20,
                    width=100,
                    height=12,
                    label="Driver Name",
                    placeholder="John Smith",
                    description="Enter the driver's legal full name",
                    auto_fill="driver.fullName",
                    signer_role="driver",
                ),
            },
            signatures={
                "driver_signature": DetectedSignatureFieldPixel(
                    page=0,
                    x=10,
                    y=200,
                    width=200,
                    height=40,
                ),
            },
        )
        fields_def = {
            "signer_roles": [{"role": "driver", "label": "Driver"}],
        }
        meta = build_field_metadata_from_detected(detected, fields_def)
        assert meta["driver_name"]["auto_fill"] == "driver.fullName"
        assert meta["driver_name"]["signer_role"] == "driver"
        assert meta["driver_name"]["placeholder"] == "John Smith"
        assert meta["driver_signature"]["signer_role"] == "driver"

    def test_falls_back_to_hint_when_ai_omits_signer_role(self) -> None:
        detected = DetectedOverlayConfig(
            page_count=1,
            fields={
                "company_usdot": DetectedTextFieldPixel(
                    page=0,
                    x=10,
                    y=20,
                    width=100,
                    height=12,
                    auto_fill="company.usdot",
                ),
            },
        )
        fields_def = {
            "sections": [
                {
                    "fields": [
                        {
                            "id": "company_usdot",
                            "label": "USDOT Number",
                            "signer_role": "company_rep",
                            "auto_fill": "company.usdot",
                        },
                    ],
                },
            ],
        }
        meta = build_field_metadata_from_detected(detected, fields_def)
        assert meta["company_usdot"]["signer_role"] == "company_rep"
        assert meta["company_usdot"]["auto_fill"] == "company.usdot"

    def test_infers_auto_fill_from_label_when_ai_omits_key(self) -> None:
        detected = DetectedOverlayConfig(
            page_count=1,
            fields={
                "applicant_name": DetectedTextFieldPixel(
                    page=0,
                    x=10,
                    y=20,
                    width=100,
                    height=12,
                    label="Applicant Name",
                ),
            },
        )
        meta = build_field_metadata_from_detected(detected, None)
        assert meta["applicant_name"]["auto_fill"] == "driver.fullName"

    def test_checkbox_metadata_omits_auto_fill(self) -> None:
        detected = DetectedOverlayConfig(
            page_count=1,
            checkboxes={
                "agree_terms": DetectedCheckboxFieldPixel(
                    page=0,
                    x=10,
                    y=20,
                    width=12,
                    height=12,
                    label="I agree",
                    auto_fill="driver.fullName",
                ),
                "consent::Yes": DetectedCheckboxFieldPixel(
                    page=0,
                    x=30,
                    y=20,
                    width=12,
                    height=12,
                    auto_fill="date.today",
                ),
            },
        )
        fields_def = {
            "sections": [
                {
                    "fields": [
                        {
                            "id": "consent",
                            "type": "radio",
                            "auto_fill": "driver.email",
                        },
                    ],
                },
            ],
        }
        meta = build_field_metadata_from_detected(detected, fields_def)
        assert "auto_fill" not in meta.get("agree_terms", {})
        assert "auto_fill" not in meta.get("consent", {})


class TestDetectOverlayFieldsIntegration:
    @pytest.mark.asyncio
    async def test_sends_png_images_not_pdf_bytes(self) -> None:
        mock_settings = MagicMock()
        secret_mock = MagicMock()
        secret_mock.get_secret_value.return_value = "test-key"
        mock_settings.ANTHROPIC_API_KEY = secret_mock
        mock_settings.AGENTS_CONFIG = None
        mock_settings.MAX_AI_DETECT_PAGES = 15
        mock_settings.AI_DETECT_PAGES_PER_BATCH = 10
        mock_settings.AI_DETECT_MAX_OUTPUT_TOKENS = 16384

        renders = _letter_page_renders(1)
        captured_parts: list = []

        mock_agent_result = MagicMock()
        mock_agent_result.output = DetectedOverlayConfig(page_count=1)
        mock_agent_result.usage = MagicMock(
            return_value=MagicMock(input_tokens=10, output_tokens=5)
        )
        mock_agent = AsyncMock()
        mock_agent.run = AsyncMock(
            side_effect=lambda parts: (captured_parts.extend(parts), mock_agent_result)[
                1
            ]
        )

        pdf = _make_blank_pdf(1)
        with (
            patch("src.settings.get_settings", return_value=mock_settings),
            patch(
                "src.services.overlay_ai_service._get_agent", return_value=mock_agent
            ),
            patch(
                "src.services.overlay_ai_service.render_pdf_pages_to_png",
                return_value=renders,
            ),
        ):
            await detect_overlay_fields(pdf_bytes=pdf)

        from pydantic_ai.messages import BinaryContent

        image_parts = [p for p in captured_parts if isinstance(p, BinaryContent)]
        assert len(image_parts) == 1
        assert image_parts[0].media_type == "image/png"
        assert not any(
            isinstance(p, BinaryContent) and p.media_type == "application/pdf"
            for p in captured_parts
        )
        assert mock_agent.run.await_count == 1

    @pytest.mark.asyncio
    async def test_batches_large_pdfs_into_multiple_agent_runs(self) -> None:
        mock_settings = MagicMock()
        secret_mock = MagicMock()
        secret_mock.get_secret_value.return_value = "test-key"
        mock_settings.ANTHROPIC_API_KEY = secret_mock
        mock_settings.AGENTS_CONFIG = None
        mock_settings.MAX_AI_DETECT_PAGES = 50
        mock_settings.AI_DETECT_PAGES_PER_BATCH = 10
        mock_settings.AI_DETECT_MAX_OUTPUT_TOKENS = 16384

        renders = _letter_page_renders(25)
        call_page_indexes: list[list[int]] = []

        async def _run(parts: list) -> MagicMock:
            pages = []
            for part in parts:
                if isinstance(part, str) and part.startswith("--- Page "):
                    # "--- Page N (0-indexed) — ..."
                    pages.append(int(part.split()[2]))
            call_page_indexes.append(pages)
            batch_page = pages[0] if pages else 0
            result = MagicMock()
            result.output = DetectedOverlayConfig(
                page_count=25,
                fields={
                    f"field_{batch_page}": DetectedTextFieldPixel(
                        page=batch_page,
                        x=10,
                        y=20,
                        width=100,
                        height=20,
                    ),
                },
            )
            result.usage = MagicMock(
                return_value=MagicMock(input_tokens=100, output_tokens=50)
            )
            return result

        mock_agent = AsyncMock()
        mock_agent.run = AsyncMock(side_effect=_run)

        pdf = _make_blank_pdf(25)
        with (
            patch("src.settings.get_settings", return_value=mock_settings),
            patch(
                "src.services.overlay_ai_service._get_agent", return_value=mock_agent
            ),
            patch(
                "src.services.overlay_ai_service.render_pdf_pages_to_png",
                return_value=renders,
            ),
        ):
            overlay, in_tok, out_tok, meta = await detect_overlay_fields(pdf_bytes=pdf)

        assert mock_agent.run.await_count == 3
        assert call_page_indexes == [
            list(range(0, 10)),
            list(range(10, 20)),
            list(range(20, 25)),
        ]
        assert in_tok == 300
        assert out_tok == 150
        assert meta["batch_count"] == 3
        assert meta["pages_per_batch"] == 10
        assert overlay["page_count"] == 25
        assert len(overlay["fields"]) == 3

    @pytest.mark.asyncio
    async def test_detects_two_pages_per_batch_and_emits_progress(self) -> None:
        mock_settings = MagicMock()
        secret_mock = MagicMock()
        secret_mock.get_secret_value.return_value = "test-key"
        mock_settings.ANTHROPIC_API_KEY = secret_mock
        mock_settings.AGENTS_CONFIG = None
        mock_settings.MAX_AI_DETECT_PAGES = 50
        mock_settings.AI_DETECT_PAGES_PER_BATCH = 2
        mock_settings.AI_DETECT_MAX_OUTPUT_TOKENS = 16384

        renders = _letter_page_renders(5)
        events: list[dict] = []

        async def _on_progress(event: dict) -> None:
            events.append(event)

        async def _run(parts: list) -> MagicMock:
            pages = [
                int(part.split()[2])
                for part in parts
                if isinstance(part, str) and part.startswith("--- Page ")
            ]
            result = MagicMock()
            result.output = DetectedOverlayConfig(
                page_count=5,
                fields={
                    f"field_{page}": DetectedTextFieldPixel(
                        page=page,
                        x=10,
                        y=20,
                        width=100,
                        height=20,
                    )
                    for page in pages
                },
            )
            result.usage = MagicMock(
                return_value=MagicMock(input_tokens=10, output_tokens=5)
            )
            return result

        mock_agent = AsyncMock()
        mock_agent.run = AsyncMock(side_effect=_run)

        pdf = _make_blank_pdf(5)
        with (
            patch("src.settings.get_settings", return_value=mock_settings),
            patch(
                "src.services.overlay_ai_service._get_agent", return_value=mock_agent
            ),
            patch(
                "src.services.overlay_ai_service.render_pdf_pages_to_png",
                return_value=renders,
            ),
        ):
            overlay, _in, _out, meta = await detect_overlay_fields(
                pdf_bytes=pdf,
                on_progress=_on_progress,
            )

        assert mock_agent.run.await_count == 3
        assert meta["pages_per_batch"] == 2
        assert meta["batch_count"] == 3
        assert overlay["page_count"] == 5
        detecting = [e for e in events if e.get("page_status") == "detecting"]
        done = [e for e in events if e.get("page_status") == "done"]
        assert [e["page_indexes"] for e in detecting] == [[0, 1], [2, 3], [4]]
        assert done[-1]["field_counts"][4] == 1
        assert any(e.get("stage") == "done" for e in events)

    @pytest.mark.asyncio
    async def test_batch_timeout_fails_those_pages_and_continues(self) -> None:
        mock_settings = MagicMock()
        secret_mock = MagicMock()
        secret_mock.get_secret_value.return_value = "test-key"
        mock_settings.ANTHROPIC_API_KEY = secret_mock
        mock_settings.AGENTS_CONFIG = None
        mock_settings.MAX_AI_DETECT_PAGES = 50
        mock_settings.AI_DETECT_PAGES_PER_BATCH = 1
        mock_settings.AI_DETECT_MAX_OUTPUT_TOKENS = 16384

        renders = _letter_page_renders(2)
        events: list[dict] = []

        async def _on_progress(event: dict) -> None:
            events.append(event)

        call_count = {"n": 0}

        async def _run(_parts: list) -> MagicMock:
            call_count["n"] += 1
            if call_count["n"] == 1:
                await asyncio.sleep(1)
            result = MagicMock()
            result.output = DetectedOverlayConfig(
                page_count=2,
                fields={
                    "kept": DetectedTextFieldPixel(
                        page=1, x=10, y=20, width=100, height=20
                    ),
                },
            )
            result.usage = MagicMock(
                return_value=MagicMock(input_tokens=10, output_tokens=5)
            )
            return result

        mock_agent = AsyncMock()
        mock_agent.run = AsyncMock(side_effect=_run)

        pdf = _make_blank_pdf(2)
        with (
            patch("src.settings.get_settings", return_value=mock_settings),
            patch(
                "src.services.overlay_ai_service._get_agent", return_value=mock_agent
            ),
            patch(
                "src.services.overlay_ai_service.render_pdf_pages_to_png",
                return_value=renders,
            ),
            patch.object(svc_module, "AI_DETECT_BATCH_TIMEOUT_SECONDS", 0.05),
            patch.object(svc_module, "AI_DETECT_DEADLINE_SECONDS", 30.0),
        ):
            overlay, in_tok, out_tok, meta = await detect_overlay_fields(
                pdf_bytes=pdf,
                on_progress=_on_progress,
            )

        assert meta["timed_out_pages"] == [0]
        assert "kept" in overlay["fields"]
        assert overlay["fields"]["kept"]["page"] == 1
        assert in_tok == 10
        assert out_tok == 5
        failed = [e for e in events if e.get("page_status") == "failed"]
        assert failed
        assert failed[0]["page_indexes"] == [0]

    @pytest.mark.asyncio
    async def test_deadline_skips_remaining_pages_instead_of_killing_job(
        self,
    ) -> None:
        mock_settings = MagicMock()
        secret_mock = MagicMock()
        secret_mock.get_secret_value.return_value = "test-key"
        mock_settings.ANTHROPIC_API_KEY = secret_mock
        mock_settings.AGENTS_CONFIG = None
        mock_settings.MAX_AI_DETECT_PAGES = 15
        mock_settings.AI_DETECT_PAGES_PER_BATCH = 1
        mock_settings.AI_DETECT_MAX_OUTPUT_TOKENS = 16384

        renders = _letter_page_renders(3)
        events: list[dict] = []

        async def _on_progress(event: dict) -> None:
            events.append(event)

        mock_agent = AsyncMock()
        mock_agent.run = AsyncMock()

        pdf = _make_blank_pdf(3)
        with (
            patch("src.settings.get_settings", return_value=mock_settings),
            patch(
                "src.services.overlay_ai_service._get_agent", return_value=mock_agent
            ),
            patch(
                "src.services.overlay_ai_service.render_pdf_pages_to_png",
                return_value=renders,
            ),
            patch.object(svc_module, "AI_DETECT_DEADLINE_SECONDS", 0.0),
        ):
            overlay, in_tok, out_tok, meta = await detect_overlay_fields(
                pdf_bytes=pdf,
                on_progress=_on_progress,
            )

        mock_agent.run.assert_not_awaited()
        assert meta["skipped_pages"] == [0, 1, 2]
        assert meta["timed_out_pages"] == []
        assert overlay["fields"] == {}
        assert in_tok == 0
        assert out_tok == 0
        failed = [e for e in events if e.get("page_status") == "failed"]
        assert failed
        assert failed[0]["page_indexes"] == [0, 1, 2]

    @pytest.mark.asyncio
    async def test_detect_overlay_fields_returns_metadata(self) -> None:
        mock_settings = MagicMock()
        secret_mock = MagicMock()
        secret_mock.get_secret_value.return_value = "test-key"
        mock_settings.ANTHROPIC_API_KEY = secret_mock
        mock_settings.AGENTS_CONFIG = None
        mock_settings.MAX_AI_DETECT_PAGES = 15
        mock_settings.AI_DETECT_PAGES_PER_BATCH = 10
        mock_settings.AI_DETECT_MAX_OUTPUT_TOKENS = 16384

        renders = _letter_page_renders(2)
        mock_agent_result = MagicMock()
        mock_agent_result.output = DetectedOverlayConfig(
            page_count=2,
            fields={
                "f1": {
                    "page": 0,
                    "x": 100,
                    "y": 200,
                    "width": 180,
                    "height": 24,
                },
            },
            checkboxes={},
            signatures={},
        )
        mock_agent_result.usage = MagicMock(
            return_value=MagicMock(input_tokens=11, output_tokens=6)
        )
        mock_agent = AsyncMock()
        mock_agent.run = AsyncMock(return_value=mock_agent_result)

        pdf = _make_blank_pdf(2)
        with (
            patch("src.settings.get_settings", return_value=mock_settings),
            patch(
                "src.services.overlay_ai_service._get_agent", return_value=mock_agent
            ),
            patch(
                "src.services.overlay_ai_service.render_pdf_pages_to_png",
                return_value=renders,
            ),
        ):
            overlay, _in_tok, _out_tok, meta = await detect_overlay_fields(
                pdf_bytes=pdf
            )

        assert overlay["page_count"] == 2
        assert overlay["fields"]["f1"]["page"] == 0
        assert meta["field_summary"] == {"0": 1}
        assert len(meta["page_dimensions"]) == 2
        assert meta["page_image_dimensions"][0]["width_px"] == renders[0].width_px
        assert meta["batch_count"] == 1


class TestOverlayAiModelSpec:
    def test_overlay_ai_model_spec(self) -> None:
        assert OVERLAY_AI_MODEL_SPEC == "anthropic:claude-sonnet-4-5"


class TestExtractPdfPageDimensions:
    def test_reads_page_count_from_valid_pdf(self) -> None:
        pdf = _make_blank_pdf(2)
        dims = extract_pdf_page_dimensions(pdf)
        assert len(dims) == 2
        assert dims[0] == (612.0, 792.0)


def _hybrid_settings(
    *,
    engine: str = "extend_hybrid",
    fallback: bool = True,
    max_pages: int = 50,
    extend_max_pages: int = 50,
) -> MagicMock:
    settings = MagicMock()
    secret_mock = MagicMock()
    secret_mock.get_secret_value.return_value = "test-key"
    settings.ANTHROPIC_API_KEY = secret_mock
    settings.AGENTS_CONFIG = None
    settings.MAX_AI_DETECT_PAGES = max_pages
    settings.AI_DETECT_PAGES_PER_BATCH = 10
    settings.AI_DETECT_MAX_OUTPUT_TOKENS = 16384
    settings.ESIGN_DETECT_ENGINE = engine
    settings.ESIGN_DETECT_FALLBACK_TO_CLAUDE = fallback
    settings.EXTENDAI_MAX_DETECT_PAGES = extend_max_pages
    return settings


def _extend_geometry() -> DetectedOverlayConfig:
    """Adapter output: top-left PDF-POINT boxes, as ENG-634's adapter returns."""
    return DetectedOverlayConfig(
        page_count=1,
        fields={
            "driver_full_name_1": DetectedTextFieldPixel(
                page=0, x=72, y=144, width=200, height=18
            ),
        },
        checkboxes={
            "consent_yes": DetectedCheckboxFieldPixel(
                page=0, x=40, y=300, width=10, height=10
            ),
        },
        signatures={
            "examiner_signature_1": DetectedSignatureFieldPixel(
                page=0, x=60, y=500, width=180, height=30
            ),
        },
    )


class _FakeExtendError(Exception):
    """Stands in for ENG-634's ExtendAiError."""


def _install_fake_extend(
    monkeypatch,
    *,
    configured: bool = True,
    raises: Exception | None = None,
    run: object | None = None,
    adapter_error: Exception | None = None,
) -> dict:
    """Install stub extend_ai_client / overlay_extend_adapter modules.

    ENG-634 owns the real modules; stubbing them at the import seam exercises
    _run_extend_detect / _adapt_extend_run for real (is_configured gating,
    ExtendAiError handling, adapter tuple unpacking) rather than patching them
    away.
    """
    import sys
    import types

    calls: dict = {"detect": 0, "adapt": 0}
    fake_run = (
        run if run is not None else MagicMock(id="sgr_test", metrics={"pageCount": 1})
    )

    class FakeExtendAiClient:
        def is_configured(self) -> bool:
            return configured

        async def detect_form_from_bytes(self, pdf_bytes, filename):
            calls["detect"] += 1
            calls["filename"] = filename
            if raises is not None:
                raise raises
            return fake_run

    client_mod = types.ModuleType("src.services.extend_ai_client")
    client_mod.ExtendAiClient = FakeExtendAiClient
    client_mod.ExtendAiError = _FakeExtendError

    def fake_adapter(run_arg, page_geometries):
        calls["adapt"] += 1
        calls["page_geometries"] = page_geometries
        if adapter_error is not None:
            raise adapter_error
        return _extend_geometry(), {"text": 1, "checkbox": 1, "signature": 1}

    adapter_mod = types.ModuleType("src.services.overlay_extend_adapter")
    adapter_mod.extend_run_to_detected_overlay = fake_adapter

    monkeypatch.setitem(sys.modules, "src.services.extend_ai_client", client_mod)
    monkeypatch.setitem(sys.modules, "src.services.overlay_extend_adapter", adapter_mod)
    calls["run"] = fake_run
    return calls


def _semantic_agent(fields: list | None = None, tokens: tuple[int, int] = (40, 20)):
    from src.services.overlay_semantic_service import SemanticOverlay

    result = MagicMock()
    result.output = SemanticOverlay(fields=fields or [])
    result.usage = MagicMock(
        return_value=MagicMock(input_tokens=tokens[0], output_tokens=tokens[1])
    )
    agent = AsyncMock()
    agent.run = AsyncMock(return_value=result)
    return agent


class TestDetectOverlayFieldsHybrid:
    @pytest.mark.asyncio
    async def test_uses_extend_geometry_and_claude_semantics(self, monkeypatch) -> None:
        from src.services.overlay_semantic_service import SemanticField

        calls = _install_fake_extend(monkeypatch)
        renders = _letter_page_renders(1)
        agent = _semantic_agent(
            [
                SemanticField(
                    ref=0,
                    field_id="driver_full_name",
                    label="Driver Full Name",
                    kind="text",
                    signer_role="driver",
                    auto_fill="driver.fullName",
                    required=True,
                ),
            ]
        )

        with (
            patch("src.settings.get_settings", return_value=_hybrid_settings()),
            patch(
                "src.services.overlay_semantic_service._get_semantic_agent",
                return_value=agent,
            ),
            patch(
                "src.services.overlay_ai_service.render_pdf_pages_to_png",
                return_value=renders,
            ),
        ):
            overlay, in_tok, out_tok, meta = await detect_overlay_fields(
                pdf_bytes=_make_blank_pdf(1)
            )

        assert calls["detect"] == 1
        assert calls["adapt"] == 1
        assert meta["engine"] == "extend_hybrid"
        assert meta["extend_run_id"] == "sgr_test"
        assert meta["extend_adapter_stats"] == {
            "text": 1,
            "checkbox": 1,
            "signature": 1,
        }
        assert meta["semantic_prompt_version"] == 1
        assert "fallback_reason" not in meta
        assert (in_tok, out_tok) == (40, 20)

        # Output contract is byte-compatible with the Claude engine's.
        assert overlay["geometry_version"] == 2
        assert overlay["page_count"] == 1
        assert set(overlay) >= {
            "page_count",
            "geometry_version",
            "fields",
            "checkboxes",
            "signatures",
        }
        assert "driver_full_name" in overlay["fields"]
        assert set(overlay["fields"]["driver_full_name"]) >= {
            "page",
            "x",
            "y",
            "font_size",
            "max_width",
            "max_lines",
            "line_height",
            "bbox_height",
        }
        assert meta["field_metadata"]["driver_full_name"]["required"] is True
        assert meta["field_metadata"]["driver_full_name"]["signer_role"] == "driver"

    @pytest.mark.asyncio
    async def test_boxes_are_not_ink_snapped(self, monkeypatch) -> None:
        """Extend boxes are pixel-exact — normalize must not move them."""
        _install_fake_extend(monkeypatch)
        renders = _letter_page_renders(1)
        snap_calls: list = []

        def _explode(*args, **kwargs):
            snap_calls.append(args)
            raise AssertionError("ink snapping must not run for Extend geometry")

        with (
            patch("src.settings.get_settings", return_value=_hybrid_settings()),
            patch(
                "src.services.overlay_semantic_service._get_semantic_agent",
                return_value=_semantic_agent(),
            ),
            patch(
                "src.services.overlay_ai_service.render_pdf_pages_to_png",
                return_value=renders,
            ),
            patch(
                "src.services.overlay_ai_service._geometry_snap_detected",
                side_effect=_explode,
            ),
        ):
            overlay, _in, _out, meta = await detect_overlay_fields(
                pdf_bytes=_make_blank_pdf(1)
            )

        assert snap_calls == []
        assert meta["geometry_snap"]["skipped"] is True

        # points -> render pixels -> points is lossless, so the stored box is
        # the adapter's box unchanged.
        source = _extend_geometry().fields["driver_full_name_1"]
        stored = overlay["fields"]["driver_full_name_1"]
        assert stored["x"] == pytest.approx(source.x, abs=0.05)
        assert stored["max_width"] == pytest.approx(source.width, abs=0.05)

    @pytest.mark.asyncio
    async def test_semantic_pass_sees_pages_without_the_ruler(
        self, monkeypatch
    ) -> None:
        _install_fake_extend(monkeypatch)
        render_kwargs: dict = {}

        def _capture(pdf_bytes, **kwargs):
            render_kwargs.update(kwargs)
            return _letter_page_renders(1)

        with (
            patch("src.settings.get_settings", return_value=_hybrid_settings()),
            patch(
                "src.services.overlay_semantic_service._get_semantic_agent",
                return_value=_semantic_agent(),
            ),
            patch(
                "src.services.overlay_ai_service.render_pdf_pages_to_png",
                side_effect=_capture,
            ),
        ):
            await detect_overlay_fields(pdf_bytes=_make_blank_pdf(1))

        assert render_kwargs["draw_ruler"] is False

    @pytest.mark.asyncio
    async def test_falls_back_to_claude_on_extend_error(self, monkeypatch) -> None:
        _install_fake_extend(monkeypatch, raises=_FakeExtendError("boom"))
        renders = _letter_page_renders(1)
        claude_agent = _semantic_agent()
        claude_agent.run = AsyncMock(
            return_value=MagicMock(
                output=DetectedOverlayConfig(page_count=1),
                usage=MagicMock(
                    return_value=MagicMock(input_tokens=7, output_tokens=3)
                ),
            )
        )

        with (
            patch("src.settings.get_settings", return_value=_hybrid_settings()),
            patch(
                "src.services.overlay_ai_service._get_agent", return_value=claude_agent
            ),
            patch(
                "src.services.overlay_ai_service.render_pdf_pages_to_png",
                return_value=renders,
            ),
        ):
            _overlay, _in, _out, meta = await detect_overlay_fields(
                pdf_bytes=_make_blank_pdf(1)
            )

        assert meta["engine"] == "claude"
        assert meta["fallback_reason"] == "extend_error:_FakeExtendError"

    @pytest.mark.asyncio
    async def test_falls_back_when_extend_is_unconfigured(self, monkeypatch) -> None:
        _install_fake_extend(monkeypatch, configured=False)
        renders = _letter_page_renders(1)
        claude_agent = AsyncMock()
        claude_agent.run = AsyncMock(
            return_value=MagicMock(
                output=DetectedOverlayConfig(page_count=1),
                usage=MagicMock(
                    return_value=MagicMock(input_tokens=1, output_tokens=1)
                ),
            )
        )

        with (
            patch("src.settings.get_settings", return_value=_hybrid_settings()),
            patch(
                "src.services.overlay_ai_service._get_agent", return_value=claude_agent
            ),
            patch(
                "src.services.overlay_ai_service.render_pdf_pages_to_png",
                return_value=renders,
            ),
        ):
            _overlay, _in, _out, meta = await detect_overlay_fields(
                pdf_bytes=_make_blank_pdf(1)
            )

        assert meta["engine"] == "claude"
        assert meta["fallback_reason"] == "extend_not_configured"

    @pytest.mark.asyncio
    async def test_falls_back_when_extend_modules_are_absent(self, monkeypatch) -> None:
        """ENG-634 not deployed yet behaves exactly like an unconfigured client."""
        import sys

        monkeypatch.setitem(sys.modules, "src.services.extend_ai_client", None)
        renders = _letter_page_renders(1)
        claude_agent = AsyncMock()
        claude_agent.run = AsyncMock(
            return_value=MagicMock(
                output=DetectedOverlayConfig(page_count=1),
                usage=MagicMock(
                    return_value=MagicMock(input_tokens=1, output_tokens=1)
                ),
            )
        )

        with (
            patch("src.settings.get_settings", return_value=_hybrid_settings()),
            patch(
                "src.services.overlay_ai_service._get_agent", return_value=claude_agent
            ),
            patch(
                "src.services.overlay_ai_service.render_pdf_pages_to_png",
                return_value=renders,
            ),
        ):
            _overlay, _in, _out, meta = await detect_overlay_fields(
                pdf_bytes=_make_blank_pdf(1)
            )

        assert meta["engine"] == "claude"
        assert meta["fallback_reason"] == "extend_client_unavailable"

    @pytest.mark.asyncio
    async def test_raises_when_fallback_is_disabled(self, monkeypatch) -> None:
        _install_fake_extend(monkeypatch, raises=_FakeExtendError("boom"))

        with (
            patch(
                "src.settings.get_settings",
                return_value=_hybrid_settings(fallback=False),
            ),
            patch(
                "src.services.overlay_ai_service.render_pdf_pages_to_png",
                return_value=_letter_page_renders(1),
            ),
            pytest.raises(svc_module.ExtendGeometryUnavailable),
        ):
            await detect_overlay_fields(pdf_bytes=_make_blank_pdf(1))

    @pytest.mark.asyncio
    async def test_page_limit_is_not_swallowed_by_the_fallback(
        self, monkeypatch
    ) -> None:
        """A too-long PDF is a user error, not an engine failure."""
        _install_fake_extend(monkeypatch)

        with (
            patch(
                "src.settings.get_settings",
                return_value=_hybrid_settings(extend_max_pages=1),
            ),
            patch(
                "src.services.overlay_ai_service.render_pdf_pages_to_png",
                return_value=_letter_page_renders(3),
            ),
            pytest.raises(OverlayAiPageLimitExceeded),
        ):
            await detect_overlay_fields(pdf_bytes=_make_blank_pdf(3))

    @pytest.mark.asyncio
    async def test_publishes_extend_pages_for_usage_accounting(
        self, monkeypatch
    ) -> None:
        _install_fake_extend(monkeypatch)
        usage: dict = {}

        with (
            patch("src.settings.get_settings", return_value=_hybrid_settings()),
            patch(
                "src.services.overlay_semantic_service._get_semantic_agent",
                return_value=_semantic_agent(),
            ),
            patch(
                "src.services.overlay_ai_service.render_pdf_pages_to_png",
                return_value=_letter_page_renders(2),
            ),
        ):
            await detect_overlay_fields(pdf_bytes=_make_blank_pdf(2), usage=usage)

        assert usage["extend_pages"] == 2
        assert usage["input_tokens"] > 0
        assert usage["output_tokens"] > 0

    @pytest.mark.asyncio
    async def test_claude_engine_never_touches_extend(self, monkeypatch) -> None:
        calls = _install_fake_extend(monkeypatch)
        claude_agent = AsyncMock()
        claude_agent.run = AsyncMock(
            return_value=MagicMock(
                output=DetectedOverlayConfig(page_count=1),
                usage=MagicMock(
                    return_value=MagicMock(input_tokens=5, output_tokens=2)
                ),
            )
        )

        with (
            patch(
                "src.settings.get_settings",
                return_value=_hybrid_settings(engine="claude"),
            ),
            patch(
                "src.services.overlay_ai_service._get_agent", return_value=claude_agent
            ),
            patch(
                "src.services.overlay_ai_service.render_pdf_pages_to_png",
                return_value=_letter_page_renders(1),
            ),
        ):
            _overlay, _in, _out, meta = await detect_overlay_fields(
                pdf_bytes=_make_blank_pdf(1)
            )

        assert calls["detect"] == 0
        assert meta["engine"] == "claude"
        assert "fallback_reason" not in meta

    @pytest.mark.asyncio
    async def test_engine_kwarg_overrides_the_setting(self, monkeypatch) -> None:
        """The 3/3 A/B eval script drives both engines from one process."""
        calls = _install_fake_extend(monkeypatch)

        with (
            patch(
                "src.settings.get_settings",
                return_value=_hybrid_settings(engine="claude"),
            ),
            patch(
                "src.services.overlay_semantic_service._get_semantic_agent",
                return_value=_semantic_agent(),
            ),
            patch(
                "src.services.overlay_ai_service.render_pdf_pages_to_png",
                return_value=_letter_page_renders(1),
            ),
        ):
            _overlay, _in, _out, meta = await detect_overlay_fields(
                pdf_bytes=_make_blank_pdf(1),
                engine="extend_hybrid",
            )

        assert calls["detect"] == 1
        assert meta["engine"] == "extend_hybrid"

    @pytest.mark.asyncio
    async def test_falls_back_when_extend_finds_nothing(self, monkeypatch) -> None:
        """An empty Extend result is likelier a miss than a field-less PDF."""
        import sys
        import types

        adapter_mod = types.ModuleType("src.services.overlay_extend_adapter")
        adapter_mod.extend_run_to_detected_overlay = lambda run, geoms: (
            DetectedOverlayConfig(page_count=1),
            {},
        )
        _install_fake_extend(monkeypatch)
        monkeypatch.setitem(
            sys.modules, "src.services.overlay_extend_adapter", adapter_mod
        )

        claude_agent = AsyncMock()
        claude_agent.run = AsyncMock(
            return_value=MagicMock(
                output=DetectedOverlayConfig(page_count=1),
                usage=MagicMock(
                    return_value=MagicMock(input_tokens=1, output_tokens=1)
                ),
            )
        )

        with (
            patch("src.settings.get_settings", return_value=_hybrid_settings()),
            patch(
                "src.services.overlay_ai_service._get_agent", return_value=claude_agent
            ),
            patch(
                "src.services.overlay_ai_service.render_pdf_pages_to_png",
                return_value=_letter_page_renders(1),
            ),
        ):
            _overlay, _in, _out, meta = await detect_overlay_fields(
                pdf_bytes=_make_blank_pdf(1)
            )

        assert meta["engine"] == "claude"
        assert meta["fallback_reason"] == "extend_no_fields"

    @pytest.mark.asyncio
    async def test_falls_back_when_adapter_uses_the_wrong_pixel_space(
        self, monkeypatch
    ) -> None:
        """Boxes in PDF points (not render pixels) must not be stored as-is."""
        import sys
        import types

        def _point_space_adapter(run, geoms):
            # 612x792 points on a page rendered ~1130x1462 px: a plausible box
            # in the WRONG space would land near the top-left instead. Use an
            # obviously-oversized box to prove the guard trips.
            return (
                DetectedOverlayConfig(
                    page_count=1,
                    fields={
                        "bad": DetectedTextFieldPixel(
                            page=0, x=10, y=10, width=99999, height=20
                        )
                    },
                ),
                {},
            )

        adapter_mod = types.ModuleType("src.services.overlay_extend_adapter")
        adapter_mod.extend_run_to_detected_overlay = _point_space_adapter
        _install_fake_extend(monkeypatch)
        monkeypatch.setitem(
            sys.modules, "src.services.overlay_extend_adapter", adapter_mod
        )

        claude_agent = AsyncMock()
        claude_agent.run = AsyncMock(
            return_value=MagicMock(
                output=DetectedOverlayConfig(page_count=1),
                usage=MagicMock(
                    return_value=MagicMock(input_tokens=1, output_tokens=1)
                ),
            )
        )

        with (
            patch("src.settings.get_settings", return_value=_hybrid_settings()),
            patch(
                "src.services.overlay_ai_service._get_agent", return_value=claude_agent
            ),
            patch(
                "src.services.overlay_ai_service.render_pdf_pages_to_png",
                return_value=_letter_page_renders(1),
            ),
        ):
            _overlay, _in, _out, meta = await detect_overlay_fields(
                pdf_bytes=_make_blank_pdf(1)
            )

        assert meta["engine"] == "claude"
        assert meta["fallback_reason"] == "extend_adapter_space_mismatch"

    @pytest.mark.asyncio
    async def test_adapter_gets_the_documented_two_argument_call(
        self, monkeypatch
    ) -> None:
        """ENG-634's adapter takes (run, page_geometries) in PDF points."""
        calls = _install_fake_extend(monkeypatch)

        with (
            patch("src.settings.get_settings", return_value=_hybrid_settings()),
            patch(
                "src.services.overlay_semantic_service._get_semantic_agent",
                return_value=_semantic_agent(),
            ),
            patch(
                "src.services.overlay_ai_service.render_pdf_pages_to_png",
                return_value=_letter_page_renders(1),
            ),
        ):
            await detect_overlay_fields(pdf_bytes=_make_blank_pdf(1))

        geom = calls["page_geometries"][0]
        assert set(geom) == {"width", "height", "origin_x", "origin_y"}
        assert (geom["width"], geom["height"]) == (612.0, 792.0)

    def test_point_boxes_are_scaled_into_render_pixel_space(self) -> None:
        render = _letter_page_renders(1)[0]
        scaled = svc_module._extend_points_to_render_pixels(
            _extend_geometry(), [render]
        )

        source = _extend_geometry().fields["driver_full_name_1"]
        box = scaled.fields["driver_full_name_1"]
        assert box.x == pytest.approx(source.x * render.width_px / render.width_pt)
        assert box.y == pytest.approx(source.y * render.height_px / render.height_pt)
        # Scaled up, because the render is larger than 612x792 points.
        assert box.width > source.width
        # And it now fits the render, which is what normalize_detected_overlay
        # and the space guard require.
        assert box.x + box.width <= render.width_px
