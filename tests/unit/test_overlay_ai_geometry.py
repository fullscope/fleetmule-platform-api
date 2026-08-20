"""Tests for overlay AI ink-snapping (underline x/width correction)."""

from io import BytesIO

import pytest
from PIL import Image, ImageDraw

from src.services.overlay_ai_geometry import (
    detect_ink_marks,
    scale_pixel_bbox,
    sit_bbox_on_ink_top,
    snap_text_bbox_to_line,
)
from src.services.overlay_ai_service import (
    DetectedOverlayConfig,
    DetectedTextFieldPixel,
    PageRender,
    normalize_detected_overlay,
)


def _png_with_underline(
    *,
    width: int = 400,
    height: int = 200,
    x0: int = 80,
    x1: int = 320,
    y: int = 120,
    thickness: int = 2,
) -> bytes:
    image = Image.new("RGB", (width, height), "white")
    draw = ImageDraw.Draw(image)
    if thickness <= 2:
        draw.line([(x0, y), (x1, y)], fill="black", width=max(1, thickness))
    else:
        draw.rectangle([(x0, y), (x1, y + thickness - 1)], fill="black")
    out = BytesIO()
    image.save(out, format="PNG")
    return out.getvalue()


class TestDetectInkMarks:
    def test_finds_horizontal_underline(self) -> None:
        png = _png_with_underline()
        lines, _squares = detect_ink_marks(png)
        assert lines
        line = max(lines, key=lambda item: item.width)
        assert line.x0 <= 82
        assert line.x1 >= 318
        assert 118 <= line.y <= 122

    def test_reports_top_of_thick_underscore_band(self) -> None:
        png = _png_with_underline(y=100, thickness=6)
        lines, _ = detect_ink_marks(png)
        line = max(lines, key=lambda item: item.width)
        assert line.y == pytest.approx(100, abs=1.0)
        assert line.thickness == pytest.approx(6, abs=1.0)


class TestSnapTextBBoxToLine:
    def test_replaces_x_and_width_without_moving_y(self) -> None:
        png = _png_with_underline(x0=80, x1=320, y=120)
        lines, _ = detect_ink_marks(png)
        x, y, w, h, snapped = snap_text_bbox_to_line(
            100,
            100,
            160,
            22,
            lines,
        )
        assert snapped is True
        assert x <= 82
        assert w >= 230
        assert y == 100
        assert h == 22

    def test_sit_on_ink_top_after_expand(self) -> None:
        x, y, w, h = sit_bbox_on_ink_top(
            80, 90, 200, 40, 130.0, image_height_px=300
        )
        assert (x, w, h) == (80, 200, 40)
        assert y + h == pytest.approx(130.0)


class TestNormalizeSnapsToNativeInk:
    def test_snaps_ai_box_onto_native_underline(self) -> None:
        native_w, native_h = 400, 300
        ai_w, ai_h = 200, 150
        native_png = _png_with_underline(
            width=native_w,
            height=native_h,
            x0=80,
            x1=320,
            y=180,
        )
        render = PageRender(
            page_index=0,
            image_png=b"\x89PNG\r\n\x1a\n",
            width_px=ai_w,
            height_px=ai_h,
            width_pt=612.0,
            height_pt=459.0,
            dpi=150,
            native_width_px=native_w,
            native_height_px=native_h,
            native_png=native_png,
        )
        detected = DetectedOverlayConfig(
            page_count=1,
            fields={
                "name": DetectedTextFieldPixel(
                    page=0,
                    x=50,
                    y=80,
                    width=80,
                    height=12,
                ),
            },
        )
        overlay, meta = normalize_detected_overlay(detected, [render])
        field = overlay["fields"]["name"]
        assert meta["geometry_snap"]["fields_snapped"] == 1
        # Native 80–320px → PDF x ≈ 80/400*612 = 122.4, width ≈ 240/400*612 = 367.2
        assert field["x"] == pytest.approx(122.4, abs=2.0)
        assert field["max_width"] == pytest.approx(367.2, abs=2.0)

        lines, _ = detect_ink_marks(native_png)
        ink_top = max(lines, key=lambda item: item.width).y
        # PDF y is the bottom of the box; it must sit on the top of the underline.
        assert field["y"] == pytest.approx(
            459.0 - (ink_top / native_h) * 459.0, abs=2.0
        )

    def test_thick_underscore_sits_on_stroke_top_not_bottom(self) -> None:
        native_w, native_h = 400, 300
        ink_top = 180
        thickness = 6
        native_png = _png_with_underline(
            width=native_w,
            height=native_h,
            x0=80,
            x1=320,
            y=ink_top,
            thickness=thickness,
        )
        render = PageRender(
            page_index=0,
            image_png=b"\x89PNG\r\n\x1a\n",
            width_px=200,
            height_px=150,
            width_pt=612.0,
            height_pt=459.0,
            dpi=150,
            native_width_px=native_w,
            native_height_px=native_h,
            native_png=native_png,
        )
        detected = DetectedOverlayConfig(
            page_count=1,
            fields={
                "name": DetectedTextFieldPixel(
                    page=0,
                    x=50,
                    y=80,
                    width=80,
                    height=12,
                ),
            },
        )
        overlay, meta = normalize_detected_overlay(detected, [render])
        assert meta["geometry_snap"]["fields_snapped"] == 1
        field = overlay["fields"]["name"]
        top_pdf_y = 459.0 - (ink_top / native_h) * 459.0
        bottom_of_stroke_pdf_y = 459.0 - ((ink_top + thickness - 1) / native_h) * 459.0
        assert field["y"] == pytest.approx(top_pdf_y, abs=2.0)
        assert field["y"] != pytest.approx(bottom_of_stroke_pdf_y, abs=1.0)


class TestScalePixelBBox:
    def test_doubles_when_native_is_2x(self) -> None:
        x, y, w, h = scale_pixel_bbox(
            10,
            20,
            30,
            8,
            src_w=200,
            src_h=150,
            dst_w=400,
            dst_h=300,
        )
        assert (x, y, w, h) == (20, 40, 60, 16)
