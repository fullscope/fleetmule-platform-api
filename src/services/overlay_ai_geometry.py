"""Snap AI field boxes to printed underlines and checkbox squares.

Claude vision returns bounding boxes on a downscaled page image (~950×1230
for US Letter). Those boxes are good at *finding* fields but often miss the
true left/right ink of an underline by several pixels, which becomes a
noticeable PDF-point error after scale-up.

This module scans the higher-resolution raster (150 DPI) for dark horizontal
strokes and small squares, then replaces x/width (and checkbox size) with the
ink geometry when the AI box clearly refers to that mark. Text/signature Y is
not rewritten here: the caller expands typing height, then sits the box so its
bottom edge is the **top** of the underline (fields rest on the ink, not below
a thick underscore band).
"""

from __future__ import annotations

from dataclasses import dataclass
from io import BytesIO
from typing import Any

import structlog
from PIL import Image

logger = structlog.get_logger(__name__)

INK_MAX_GRAY = 140
# Hairlines / antialiased PDF rules are often 160–240. Local span scan uses this.
INK_ROW_MAX_GRAY = 248
MIN_ROW_CONTRAST = 6.0
MIN_DASH_COVERAGE = 0.16
# 24px at 150 DPI ≈ 11.5pt — short date / state blanks still snap.
MIN_LINE_LENGTH_PX = 24
MAX_LINE_THICKNESS_PX = 8
ROW_GAP_PX = 4
# AI boxes often sit a few points above the underline; 28px ≈ 13pt at 150 DPI.
SNAP_Y_TOLERANCE_PX = 28
MIN_OVERLAP_RATIO = 0.35
MIN_CHECKBOX_PX = 8
MAX_CHECKBOX_PX = 36
# Intermediate pixel-dict key: top of the matched underline (top-left Y).
INK_TOP_Y_KEY = "_ink_top_y"


@dataclass(frozen=True)
class InkLine:
    """Horizontal ink stroke in top-left pixel space.

    ``y`` is the **top** row of the stroke so a field bottom can sit on the
    visible underline rather than below a thick underscore band.
    """

    x0: float
    x1: float
    y: float
    thickness: float

    @property
    def width(self) -> float:
        return max(1.0, self.x1 - self.x0)


@dataclass(frozen=True)
class InkSquare:
    """Axis-aligned hollow or filled square (checkbox candidate)."""

    x: float
    y: float
    size: float


def _load_gray(png_bytes: bytes) -> Image.Image | None:
    if not png_bytes or len(png_bytes) < 24:
        return None
    try:
        image = Image.open(BytesIO(png_bytes))
        return image.convert("L")
    except Exception:
        logger.debug("overlay_ai_ink_image_unreadable", exc_info=True)
        return None


def _merge_runs(
    runs: list[tuple[int, int]],
    max_gap: int,
) -> list[tuple[int, int]]:
    if not runs:
        return []
    ordered = sorted(runs)
    merged = [ordered[0]]
    for start, end in ordered[1:]:
        prev_start, prev_end = merged[-1]
        if start - prev_end <= max_gap:
            merged[-1] = (prev_start, max(prev_end, end))
        else:
            merged.append((start, end))
    return merged


def detect_ink_marks(
    png_bytes: bytes, *, gray: Image.Image | None = None
) -> tuple[list[InkLine], list[InkSquare]]:
    """Return horizontal underlines and small squares from a page raster."""
    gray = gray if gray is not None else _load_gray(png_bytes)
    if gray is None:
        return [], []
    width, height = gray.size
    if width < 8 or height < 8:
        return [], []

    pixels = gray.tobytes()
    min_len = min(MIN_LINE_LENGTH_PX, max(16, width // 24))
    row_runs: list[list[tuple[int, int]]] = []
    for y in range(height):
        base = y * width
        runs: list[tuple[int, int]] = []
        x = 0
        while x < width:
            if pixels[base + x] <= INK_MAX_GRAY:
                start = x
                while x < width and pixels[base + x] <= INK_MAX_GRAY:
                    x += 1
                if x - start >= min_len:
                    runs.append((start, x))
            else:
                x += 1
        row_runs.append(_merge_runs(runs, ROW_GAP_PX))

    lines: list[InkLine] = []
    consumed: set[tuple[int, int, int]] = set()
    for y, runs in enumerate(row_runs):
        for start, end in runs:
            run_key = (y, start, end)
            if run_key in consumed:
                continue
            y1 = y
            cur_start, cur_end = start, end
            while y1 + 1 < height and (y1 + 1 - y) < MAX_LINE_THICKNESS_PX:
                matched = _overlapping_run(row_runs[y1 + 1], cur_start, cur_end)
                if matched is None:
                    break
                cur_start = min(cur_start, matched[0])
                cur_end = max(cur_end, matched[1])
                y1 += 1
            thickness = y1 - y + 1
            if thickness > MAX_LINE_THICKNESS_PX:
                continue
            for row in range(y, y1 + 1):
                for r0, r1 in row_runs[row]:
                    overlap = min(cur_end, r1) - max(cur_start, r0)
                    if overlap >= 0.6 * max(1, r1 - r0):
                        consumed.add((row, r0, r1))
            lines.append(
                InkLine(
                    x0=float(cur_start),
                    x1=float(cur_end),
                    y=float(y),
                    thickness=float(thickness),
                )
            )

    squares = _detect_checkbox_squares(pixels, width, height)
    return lines, squares


def find_underline_y_in_span(
    png_bytes: bytes,
    *,
    x0: float,
    x1: float,
    y0: float,
    y1: float,
    gray: Image.Image | None = None,
) -> float | None:
    """Return the printed underline row in a field's x-span.

    Used when Claude centers a box on the underline and the global run-length
    detector misses a hairline or dashed rule. Searches only this field's
    column. Prefers a uniform (or dashed) rule over darker text above it,
    and among similar hits picks the lowest row — the writing line.
    """
    gray = gray if gray is not None else _load_gray(png_bytes)
    if gray is None:
        return None
    width, height = gray.size
    pixels = gray.tobytes()
    ix0 = max(0, int(x0))
    ix1 = min(width, max(ix0 + 1, int(round(x1))))
    iy0 = max(0, int(y0))
    iy1 = min(height, max(iy0 + 1, int(round(y1))))
    span = ix1 - ix0
    band = iy1 - iy0
    if span < 8 or band < 1:
        return None

    rows: list[tuple[int, float, float, float]] = []
    for y in range(iy0, iy1):
        base = y * width
        total = 0.0
        sq = 0.0
        dark = 0
        for x in range(ix0, ix1):
            value = pixels[base + x]
            total += value
            sq += value * value
            if value <= INK_ROW_MAX_GRAY:
                dark += 1
        mean = total / span
        variance = max(0.0, sq / span - mean * mean)
        std = variance**0.5
        coverage = dark / span
        rows.append((y, mean, std, coverage))

    ordered_means = sorted(mean for _, mean, _, _ in rows)
    paper = ordered_means[len(ordered_means) // 2]

    scored: list[tuple[float, int]] = []
    for y, mean, std, coverage in rows:
        contrast = paper - mean
        dashed = MIN_DASH_COVERAGE <= coverage <= 0.75 and contrast >= 3.0
        solid = contrast >= MIN_ROW_CONTRAST and mean <= INK_ROW_MAX_GRAY
        if not (solid or dashed):
            continue
        # Text glyphs are darker but noisy; rules are uniform or regularly dashed.
        uniformity = 1.0 / (1.0 + std / 18.0)
        rel = (y - iy0) / max(1, band - 1)
        score = contrast * uniformity + coverage * 10.0 + rel * 4.0
        scored.append((score, y))

    if not scored:
        return None
    best_score = max(score for score, _ in scored)
    strong_y = [y for score, y in scored if score >= best_score * 0.7]
    return float(max(strong_y))


def _overlapping_run(
    runs: list[tuple[int, int]],
    start: int,
    end: int,
) -> tuple[int, int] | None:
    best: tuple[int, int] | None = None
    best_overlap = 0
    span = max(1, end - start)
    for r0, r1 in runs:
        overlap = min(end, r1) - max(start, r0)
        if overlap > best_overlap and overlap >= 0.7 * span:
            best_overlap = overlap
            best = (r0, r1)
    return best


def _detect_checkbox_squares(
    pixels: bytes,
    width: int,
    height: int,
) -> list[InkSquare]:
    """Find small square ink frames by pairing short horizontal strokes."""
    min_len = MIN_CHECKBOX_PX
    max_len = MAX_CHECKBOX_PX
    short_runs: list[tuple[int, int, int]] = []  # y, x0, x1
    for y in range(height):
        base = y * width
        x = 0
        while x < width:
            if pixels[base + x] <= INK_MAX_GRAY:
                start = x
                while x < width and pixels[base + x] <= INK_MAX_GRAY:
                    x += 1
                length = x - start
                if min_len <= length <= max_len:
                    short_runs.append((y, start, x))
            else:
                x += 1

    squares: list[InkSquare] = []
    used = set()
    for i, (y, x0, x1) in enumerate(short_runs):
        if i in used:
            continue
        size = x1 - x0
        # Look for a matching bottom stroke size px below.
        for j in range(i + 1, min(i + 40, len(short_runs))):
            y2, a0, a1 = short_runs[j]
            if y2 - y < min_len:
                continue
            if y2 - y > max_len + 4:
                break
            if abs((a1 - a0) - size) > 3:
                continue
            if abs(a0 - x0) > 3 or abs(a1 - x1) > 3:
                continue
            if abs((y2 - y) - size) > 4:
                continue
            used.add(i)
            used.add(j)
            squares.append(
                InkSquare(x=float(min(x0, a0)), y=float(y), size=float(size))
            )
            break
    return squares


def scale_pixel_bbox(
    x: float,
    y: float,
    width: float,
    height: float,
    *,
    src_w: int,
    src_h: int,
    dst_w: int,
    dst_h: int,
) -> tuple[float, float, float, float]:
    """Map a bbox between two pixel grids of the same page."""
    if src_w <= 0 or src_h <= 0 or dst_w <= 0 or dst_h <= 0:
        return x, y, width, height
    if src_w == dst_w and src_h == dst_h:
        return x, y, width, height
    sx = dst_w / src_w
    sy = dst_h / src_h
    return x * sx, y * sy, width * sx, height * sy


def snap_text_bbox_to_line(
    x: float,
    y: float,
    width: float,
    height: float,
    lines: list[InkLine],
) -> tuple[float, float, float, float, bool]:
    """Snap a text/signature box so x/width match the underline.

    Y and height are left unchanged. Call :func:`sit_bbox_on_ink_top` after
    expanding typing height so the bottom edge rests on the ink.
    """
    snapped, _ink_top = _snap_text_to_line(x, y, width, height, lines)
    nx, ny, nw, nh, ok = snapped
    return nx, ny, nw, nh, ok


def _snap_text_to_line(
    x: float,
    y: float,
    width: float,
    height: float,
    lines: list[InkLine],
) -> tuple[tuple[float, float, float, float, bool], float | None]:
    line = _best_line(x, y, width, height, lines)
    if line is None:
        return (x, y, width, height, False), None
    return (line.x0, y, line.width, height, True), line.y


def sit_bbox_on_ink_top(
    x: float,
    y: float,
    width: float,
    height: float,
    ink_top_y: float | None,
    *,
    image_height_px: int,
) -> tuple[float, float, float, float]:
    """Move a (possibly expanded) box so its bottom edge sits on ``ink_top_y``."""
    if ink_top_y is None or height <= 0:
        return x, y, width, height
    new_y = float(ink_top_y) - height
    if new_y < 0:
        new_y = 0.0
    if new_y + height > image_height_px:
        new_y = max(0.0, float(image_height_px) - height)
    return x, new_y, width, height


def snap_checkbox_bbox_to_square(
    x: float,
    y: float,
    width: float,
    height: float,
    squares: list[InkSquare],
) -> tuple[float, float, float, float, bool]:
    """Snap a checkbox box to the nearest ink square."""
    cx = x + width / 2
    cy = y + height / 2
    best: InkSquare | None = None
    best_dist = SNAP_Y_TOLERANCE_PX * 2
    for square in squares:
        scx = square.x + square.size / 2
        scy = square.y + square.size / 2
        dist = abs(scx - cx) + abs(scy - cy)
        if dist < best_dist:
            best = square
            best_dist = dist
    if best is None:
        return x, y, width, height, False
    return best.x, best.y, best.size, best.size, True


def _best_line(
    x: float,
    y: float,
    width: float,
    height: float,
    lines: list[InkLine],
) -> InkLine | None:
    right = x + width
    bottom = y + height
    best: InkLine | None = None
    best_score = float("-inf")
    for line in lines:
        line_top = line.y
        line_bottom = line.y + max(1.0, line.thickness) - 1.0
        if line_bottom < y - SNAP_Y_TOLERANCE_PX:
            continue
        if line_top > bottom + SNAP_Y_TOLERANCE_PX:
            continue
        overlap = min(right, line.x1) - max(x, line.x0)
        min_need = min(width, line.width) * MIN_OVERLAP_RATIO
        if overlap < min_need:
            continue
        # Sit on the top of the stroke — nearest to the AI box bottom.
        if line_top <= bottom <= line_bottom:
            dy = 0.0
        else:
            dy = min(abs(line_top - bottom), abs(line_bottom - bottom))
        # Prefer a similarly wide underline over a page-width rule.
        width_mismatch = abs(line.width - width)
        score = overlap - dy * 8.0 - width_mismatch * 0.4
        if score > best_score:
            best_score = score
            best = line
    return best


def _apply_text_line_snap(
    cfg: dict[str, Any],
    lines: list[InkLine],
    stats: dict[str, Any],
    section: str,
    *,
    png_bytes: bytes,
    gray: Image.Image | None = None,
) -> dict[str, Any]:
    x, y, w, h = (
        float(cfg["x"]),
        float(cfg["y"]),
        float(cfg["width"]),
        float(cfg["height"]),
    )
    (nx, ny, nw, nh, ok), ink_top = _snap_text_to_line(x, y, w, h, lines)
    if ok:
        stats[f"{section}_snapped"] = int(stats.get(f"{section}_snapped") or 0) + 1
        stats["max_dx"] = max(float(stats["max_dx"]), abs(nx - x))
    else:
        nx, ny, nw, nh = x, y, w, h

    # Local scan only when the global detector missed (hairline / dashed).
    # Do not override a matched InkLine.y with a darker text row in the span.
    if ink_top is None:
        local_top = find_underline_y_in_span(
            png_bytes,
            x0=nx,
            x1=nx + nw,
            y0=ny - 2,
            y1=ny + nh + 8,
            gray=gray,
        )
        if local_top is not None:
            ink_top = local_top
            stats[f"{section}_snapped"] = int(stats.get(f"{section}_snapped") or 0) + 1

    # Claude typically draws the box *around* the underline. If no ink row
    # was found, sit on the box midline so the printed rule becomes the bottom.
    if ink_top is None and h > 0:
        ink_top = y + h / 2.0
        stats["y_center_fallback"] = int(stats.get("y_center_fallback") or 0) + 1
        stats[f"{section}_snapped"] = int(stats.get(f"{section}_snapped") or 0) + 1
        logger.info(
            "overlay_ai_y_center_fallback",
            section=section,
            x=round(x, 1),
            y=round(y, 1),
            height=round(h, 1),
            ink_top=round(ink_top, 1),
        )

    out = {**cfg, "x": nx, "y": ny, "width": nw, "height": nh}
    if ink_top is not None:
        out[INK_TOP_Y_KEY] = ink_top
        stats["max_dy"] = max(float(stats["max_dy"]), abs(ink_top - (y + h)))
    return out


def snap_page_fields(
    *,
    fields: dict[str, dict[str, Any]],
    checkboxes: dict[str, dict[str, Any]],
    signatures: dict[str, dict[str, Any]],
    png_bytes: bytes,
    image_width_px: int,
    image_height_px: int,
) -> tuple[
    dict[str, dict[str, Any]],
    dict[str, dict[str, Any]],
    dict[str, dict[str, Any]],
    dict[str, Any],
]:
    """Snap pixel-space field dicts in place copies; return stats."""
    gray = _load_gray(png_bytes)
    lines, squares = (
        detect_ink_marks(png_bytes, gray=gray) if gray is not None else ([], [])
    )
    stats = {
        "applied": bool(lines or squares),
        "reason": "ink_raster" if (lines or squares) else "no_ink_marks",
        "rules_found": len(lines),
        "boxes_found": len(squares),
        "fields_snapped": 0,
        "fields_total": len(fields),
        "signatures_snapped": 0,
        "signatures_total": len(signatures),
        "checkboxes_snapped": 0,
        "checkboxes_total": len(checkboxes),
        "max_dx": 0.0,
        "max_dy": 0.0,
        "y_center_fallback": 0,
    }

    def track(dx: float, dy: float) -> None:
        stats["max_dx"] = max(float(stats["max_dx"]), abs(dx))
        stats["max_dy"] = max(float(stats["max_dy"]), abs(dy))

    snapped_fields: dict[str, dict[str, Any]] = {}
    for field_id, cfg in fields.items():
        snapped_fields[field_id] = _apply_text_line_snap(
            cfg, lines, stats, "fields", png_bytes=png_bytes, gray=gray
        )

    snapped_sigs: dict[str, dict[str, Any]] = {}
    for field_id, cfg in signatures.items():
        snapped_sigs[field_id] = _apply_text_line_snap(
            cfg, lines, stats, "signatures", png_bytes=png_bytes, gray=gray
        )

    snapped_chk: dict[str, dict[str, Any]] = {}
    for field_id, cfg in checkboxes.items():
        x, y, w, h = (
            float(cfg["x"]),
            float(cfg["y"]),
            float(cfg["width"]),
            float(cfg["height"]),
        )
        nx, ny, nw, nh, ok = snap_checkbox_bbox_to_square(x, y, w, h, squares)
        if ok:
            stats["checkboxes_snapped"] += 1
            track(nx - x, ny - y)
            cfg = {**cfg, "x": nx, "y": ny, "width": nw, "height": nh}
        snapped_chk[field_id] = cfg

    _ = image_width_px, image_height_px
    stats["applied"] = bool(
        stats["fields_snapped"]
        or stats["signatures_snapped"]
        or stats["checkboxes_snapped"]
    )
    if not stats["applied"]:
        stats["reason"] = "no_confident_match"
    return snapped_fields, snapped_chk, snapped_sigs, stats
