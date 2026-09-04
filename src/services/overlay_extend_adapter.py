"""Translate an Extend.ai detection run into our detected-overlay structures.

Coordinate systems
------------------

Extend returns ``extend_edit:bbox`` as ``{left, top, right, bottom}`` in **PDF
points with a top-left origin** (1 px == 1 pt, i.e. 72 DPI). Our stored
``overlay_config`` uses **bottom-left** PDF points relative to the page
**CropBox** — the box react-pdf renders and pypdfium2 rasterizes.

**Output-space choice.** This adapter emits a
:class:`~src.services.overlay_ai_service.DetectedOverlayConfig` in the same
*top-left* space the existing normaliser consumes, with one deliberate
constraint: the "pixel" unit is one PDF point. That is what lets ticket 2/3
reuse :func:`~src.services.overlay_ai_service.normalize_detected_overlay`
**unchanged** — it only needs ``PageRender`` entries built at 72 DPI::

    PageRender(
        page_index=i,
        image_png=b"",              # no raster => ink-snapping is a no-op
        width_px=round(geom["width"]),
        height_px=round(geom["height"]),
        width_pt=geom["width"],
        height_pt=geom["height"],
        dpi=72,
    )

With ``image_*_px == page_*_pt`` the scale factors inside
``pixel_bbox_to_pdf_bottom_left`` collapse to 1.0 and the conversion reduces to
the documented flip ``y_bl = page_height_pt - bottom`` — no resampling error is
introduced, and Extend's pixel-exact geometry survives intact. The alternative
(emitting bottom-left PDF points directly) would have meant either bypassing
the normaliser or teaching it a second input space, and would have skipped the
min-height/typing-line sizing that the designer relies on.

Ink-snapping degrades cleanly on this path: ``snap_page_fields`` finds no
raster, reports ``no_ink_marks`` and returns the boxes untouched. That is the
intent — Extend's boxes are already on the ink, so the ~900-line heuristic that
compensates for Claude's vision regression has nothing to correct.

CropBox offsets
---------------

Extend rasterizes the page it is given, so on the common ``MediaBox ==
CropBox`` document its origin already matches ours and no shift is needed.
When the two differ we subtract ``origin_x`` from
``extract_pdf_page_geometries`` — the defensive path for the historical
7.92 pt lease-form offset (see ``_rasterize_page_to_ai_png``).

The **vertical** inset is deliberately left alone. That helper's ``origin_y``
is ``crop.bottom - media.bottom``, a *bottom-left* inset; subtracting it from
a top-left ``bbox.top`` is only correct on a symmetrically-cropped page, and
the true top inset (``media.top - crop.top``) is not derivable from what the
helper returns. So this adapter honours an explicit ``origin_y_top`` key when
a caller supplies one and otherwise leaves y unshifted.

Two open questions for ticket 2/3, both no-ops on ``MediaBox == CropBox``
documents and therefore untestable until a real asymmetric-CropBox PDF is run
through the live API: whether Extend reports MediaBox- or CropBox-relative
coordinates at all (if CropBox, the correct offset is zero on *both* axes and
the ``origin_x`` subtraction should go), and what the true ``origin_y_top``
should be. Validate against the lease form before wiring this in.

Scope: geometry only. Signer roles, auto-fill mapping and human labels stay
with the Claude semantic pass (ticket 2/3); this module only seeds ``label``
and ``description``.
"""

from __future__ import annotations

import re
from collections.abc import Callable
from dataclasses import dataclass, field
from typing import Any

import structlog

from src.services.extend_ai_client import (
    ExtendDetectedField,
    ExtendFieldType,
    FormDetectionRun,
)
from src.services.overlay_ai_service import (
    PDF_LETTER_HEIGHT,
    PDF_LETTER_WIDTH,
    DetectedCheckboxFieldPixel,
    DetectedOverlayConfig,
    DetectedSignatureFieldPixel,
    DetectedTextFieldPixel,
    _unique_field_id,
)

logger = structlog.get_logger(__name__)

# Ids we emit must match this, so they survive as overlay_config keys.
_ID_ALLOWED_RE = re.compile(r"[^a-z0-9_:]+")
_ID_COLLAPSE_RE = re.compile(r"_{2,}")
_FALLBACK_FIELD_ID = "field"

# Sub-point boxes are noise, not fields.
_MIN_BOX_SIDE_PT = 0.5

# (base_id, page) -> deduped id, reserving it against later collisions.
_ClaimId = Callable[[str, int], str]

_TEXT_LIKE = (
    ExtendFieldType.TEXT,
    ExtendFieldType.DROPDOWN,
    ExtendFieldType.OPTION_LIST,
)


@dataclass
class ExtendAdapterStats:
    """Diagnostics for one adapter run (surfaced in job meta by ticket 2/3)."""

    text: int = 0
    checkboxes: int = 0
    signatures: int = 0
    radio_groups: int = 0
    radio_options: int = 0
    tables_expanded: int = 0
    table_cells: int = 0
    dropped_unknown: int = 0
    dropped_no_bbox: int = 0
    dropped_empty_area: int = 0
    dropped_tables: int = 0
    clamped: int = 0
    page_geometry_fallback: int = 0
    renamed_duplicates: int = 0
    by_type: dict[str, int] = field(default_factory=dict)

    def note_type(self, field_type: ExtendFieldType) -> None:
        key = str(field_type)
        self.by_type[key] = self.by_type.get(key, 0) + 1

    def as_dict(self) -> dict[str, Any]:
        return {
            "text": self.text,
            "checkboxes": self.checkboxes,
            "signatures": self.signatures,
            "radio_groups": self.radio_groups,
            "radio_options": self.radio_options,
            "tables_expanded": self.tables_expanded,
            "table_cells": self.table_cells,
            "dropped_unknown": self.dropped_unknown,
            "dropped_no_bbox": self.dropped_no_bbox,
            "dropped_empty_area": self.dropped_empty_area,
            "dropped_tables": self.dropped_tables,
            "clamped": self.clamped,
            "page_geometry_fallback": self.page_geometry_fallback,
            "renamed_duplicates": self.renamed_duplicates,
            "by_type": dict(self.by_type),
        }


@dataclass(frozen=True)
class _Rect:
    """A top-left rectangle in CropBox-relative PDF points."""

    x: float
    y: float
    width: float
    height: float


def sanitize_field_id(raw: str) -> str:
    """Coerce an Extend field name to ``^[a-z0-9_:]+$`` snake_case."""
    # Split camelCase / PascalCase first so word boundaries survive lowering.
    spaced = re.sub(r"(?<=[a-z0-9])(?=[A-Z])", "_", str(raw or "").strip())
    cleaned = _ID_ALLOWED_RE.sub("_", spaced.lower())
    cleaned = _ID_COLLAPSE_RE.sub("_", cleaned).strip("_")
    return cleaned or _FALLBACK_FIELD_ID


def humanize_field_id(field_id: str) -> str:
    """Seed a human label from a field id (``driver_full_name`` -> title)."""
    words = [w for w in re.split(r"[_:]+", str(field_id or "")) if w]
    return " ".join(word.capitalize() for word in words)


def extend_run_to_detected_overlay(
    run: FormDetectionRun,
    page_geometries: list[dict[str, float]],
) -> tuple[DetectedOverlayConfig, ExtendAdapterStats]:
    """Convert an Extend detection run into a ``DetectedOverlayConfig``.

    Args:
        run: A completed ``/detect_form`` response.
        page_geometries: Per-page CropBox geometry from
            ``extract_pdf_page_geometries`` (``width``/``height``/``origin_x``/
            ``origin_y``, all in PDF points).

    Returns:
        ``(detected, stats)`` where ``detected`` is in top-left PDF-point space
        (see the module docstring) and ``stats`` records the counts and drops.
    """
    stats = ExtendAdapterStats()
    geometries = list(page_geometries or [])
    if not geometries:
        geometries = [
            {
                "width": PDF_LETTER_WIDTH,
                "height": PDF_LETTER_HEIGHT,
                "origin_x": 0.0,
                "origin_y": 0.0,
            }
        ]
        logger.warning("extend_adapter_missing_page_geometries")

    detected_fields = run.detected_fields()

    fields: dict[str, DetectedTextFieldPixel] = {}
    checkboxes: dict[str, DetectedCheckboxFieldPixel] = {}
    signatures: dict[str, DetectedSignatureFieldPixel] = {}
    # One id space across all three sections: metadata built by
    # ``build_field_metadata_from_detected`` is keyed by id alone, so a text
    # field and a checkbox sharing an id would collide there.
    used_ids: set[str] = set()
    max_page_seen = 0

    def claim(base_id: str, page: int) -> str:
        candidate = _unique_field_id(used_ids, base_id, page)
        if candidate != base_id:
            stats.renamed_duplicates += 1
        used_ids.add(candidate)
        return candidate

    for detected_field in detected_fields:
        page = _page_index(detected_field)
        max_page_seen = max(max_page_seen, page)
        geometry = _geometry_for(geometries, page, stats)
        field_type = detected_field.field_type
        stats.note_type(field_type)

        if field_type is ExtendFieldType.UNKNOWN:
            stats.dropped_unknown += 1
            logger.debug(
                "extend_adapter_skipped_unknown_field",
                field=detected_field.name,
                page=page,
            )
            continue

        if field_type is ExtendFieldType.TABLE:
            _expand_table(
                detected_field,
                page=page,
                geometry=geometry,
                fields=fields,
                checkboxes=checkboxes,
                claim=claim,
                stats=stats,
            )
            continue

        if field_type is ExtendFieldType.RADIO:
            _expand_radio(
                detected_field,
                page=page,
                geometry=geometry,
                checkboxes=checkboxes,
                claim=claim,
                stats=stats,
            )
            continue

        rect = _rect_from_field(detected_field, geometry, stats)
        if rect is None:
            continue

        base_id = sanitize_field_id(detected_field.name)
        field_id = claim(base_id, page)
        meta = _meta_for(detected_field, field_id)

        if field_type is ExtendFieldType.SIGNATURE:
            signatures[field_id] = DetectedSignatureFieldPixel(
                page=page, **_rect_kwargs(rect), **meta
            )
            stats.signatures += 1
        elif field_type is ExtendFieldType.CHECKBOX:
            checkboxes[field_id] = DetectedCheckboxFieldPixel(
                page=page, **_rect_kwargs(rect), **meta
            )
            stats.checkboxes += 1
        elif field_type in _TEXT_LIKE:
            fields[field_id] = DetectedTextFieldPixel(
                page=page, max_lines=1, **_rect_kwargs(rect), **meta
            )
            stats.text += 1
        else:  # pragma: no cover - the enum is exhaustively handled above
            stats.dropped_unknown += 1

    page_count = max(len(geometries), max_page_seen + 1, run.page_count or 0, 1)
    detected = DetectedOverlayConfig(
        page_count=page_count,
        fields=fields,
        checkboxes=checkboxes,
        signatures=signatures,
    )
    logger.info(
        "extend_adapter_converted",
        run_id=run.id,
        page_count=page_count,
        **stats.as_dict(),
    )
    return detected, stats


# --------------------------------------------------------------------------
# Field-type handlers
# --------------------------------------------------------------------------


def _expand_radio(
    group: ExtendDetectedField,
    *,
    page: int,
    geometry: dict[str, float],
    checkboxes: dict[str, DetectedCheckboxFieldPixel],
    claim: _ClaimId,
    stats: ExtendAdapterStats,
) -> None:
    """Radio group -> one checkbox per option, id ``group::option``.

    Per-option geometry is undocumented; when the engine does not supply it we
    fall back to a single checkbox on the group box rather than stacking every
    option on the same rectangle.
    """
    group_base = sanitize_field_id(group.name)
    options = [opt for opt in group.options if opt.bbox is not None]

    if not options:
        rect = _rect_from_field(group, geometry, stats)
        if rect is None:
            return
        field_id = claim(group_base, page)
        checkboxes[field_id] = DetectedCheckboxFieldPixel(
            page=page, **_rect_kwargs(rect), **_meta_for(group, field_id)
        )
        stats.checkboxes += 1
        stats.radio_groups += 1
        logger.info(
            "extend_adapter_radio_without_option_boxes",
            field=group.name,
            page=page,
            options=len(group.enum_values or []),
        )
        return

    stats.radio_groups += 1
    for option in options:
        rect = _rect_from_field(option, geometry, stats)
        if rect is None:
            continue
        option_base = f"{group_base}::{sanitize_field_id(option.name)}"
        field_id = claim(option_base, page)
        meta = _meta_for(option, field_id)
        meta["description"] = meta.get("description") or group.description
        checkboxes[field_id] = DetectedCheckboxFieldPixel(
            page=page, **_rect_kwargs(rect), **meta
        )
        stats.checkboxes += 1
        stats.radio_options += 1


def _expand_table(
    table: ExtendDetectedField,
    *,
    page: int,
    geometry: dict[str, float],
    fields: dict[str, DetectedTextFieldPixel],
    checkboxes: dict[str, DetectedCheckboxFieldPixel],
    claim: _ClaimId,
    stats: ExtendAdapterStats,
) -> None:
    """Expand a table bbox into one entry per cell.

    ``row_heights`` and each column's ``column_width`` are percentages of the
    table bbox (each summing to ~100), columns in ``items.properties`` order.
    """
    table_rect = _rect_from_field(table, geometry, stats)
    if table_rect is None:
        stats.dropped_tables += 1
        return

    columns = table.columns
    if not columns:
        stats.dropped_tables += 1
        logger.warning("extend_adapter_table_without_columns", field=table.name)
        return

    row_spans = _spans(table.row_heights, table_rect.height, table.max_items)
    col_spans = _spans(
        [c.column_width for c in columns], table_rect.width, len(columns)
    )
    if not row_spans or not col_spans:
        stats.dropped_tables += 1
        logger.warning("extend_adapter_table_without_spans", field=table.name)
        return

    table_base = sanitize_field_id(table.name)
    stats.tables_expanded += 1

    for row_index, (row_offset, row_height) in enumerate(row_spans):
        for column, (col_offset, col_width) in zip(columns, col_spans, strict=True):
            cell = _clamp_rect(
                _Rect(
                    x=table_rect.x + col_offset,
                    y=table_rect.y + row_offset,
                    width=col_width,
                    height=row_height,
                ),
                geometry,
                stats,
            )
            if cell is None:
                continue

            column_base = sanitize_field_id(column.name)
            base_id = f"{table_base}__r{row_index}__{column_base}"
            field_id = claim(base_id, page)
            meta = _meta_for(column, field_id)
            meta["description"] = meta.get("description") or table.description

            if column.field_type is ExtendFieldType.CHECKBOX:
                checkboxes[field_id] = DetectedCheckboxFieldPixel(
                    page=page, **_rect_kwargs(cell), **meta
                )
                stats.checkboxes += 1
            else:
                fields[field_id] = DetectedTextFieldPixel(
                    page=page, max_lines=1, **_rect_kwargs(cell), **meta
                )
                stats.text += 1
            stats.table_cells += 1


def _spans(
    percentages: list[float | None] | None,
    total: float,
    count_hint: int | None,
) -> list[tuple[float, float]]:
    """Turn percentage sizes into ``(offset, size)`` pairs spanning ``total``.

    Falls back to an equal split when the percentages are missing or unusable,
    so a partially-annotated table still yields cells.
    """
    values = [
        float(p) for p in (percentages or []) if isinstance(p, (int, float)) and p > 0
    ]
    if len(values) != len(percentages or []) or not values:
        count = (
            count_hint if (count_hint and count_hint > 0) else len(percentages or [])
        )
        if not count:
            return []
        values = [100.0 / count] * count

    denominator = sum(values)
    if denominator <= 0:
        return []

    spans: list[tuple[float, float]] = []
    offset = 0.0
    for value in values:
        size = total * (value / denominator)
        spans.append((offset, size))
        offset += size
    return spans


# --------------------------------------------------------------------------
# Geometry helpers
# --------------------------------------------------------------------------


def _page_index(detected_field: ExtendDetectedField) -> int:
    raw = detected_field.page_index
    if raw is None:
        return 0
    return max(0, int(raw))


def _geometry_for(
    geometries: list[dict[str, float]],
    page: int,
    stats: ExtendAdapterStats,
) -> dict[str, float]:
    """Geometry for ``page``, reusing the last known page when out of range.

    ``extract_pdf_page_geometries`` falls back to a single US-Letter entry when
    it cannot read the PDF, so a short list must not silently drop every page
    past the first.
    """
    if 0 <= page < len(geometries):
        return geometries[page]
    stats.page_geometry_fallback += 1
    logger.warning(
        "extend_adapter_page_geometry_fallback",
        page=page,
        known_pages=len(geometries),
    )
    return geometries[-1]


def _rect_from_field(
    detected_field: ExtendDetectedField,
    geometry: dict[str, float],
    stats: ExtendAdapterStats,
) -> _Rect | None:
    """Extend bbox -> clamped, CropBox-relative top-left rect."""
    bbox = detected_field.bbox
    if bbox is None:
        stats.dropped_no_bbox += 1
        logger.debug("extend_adapter_field_without_bbox", field=detected_field.name)
        return None

    # Shift MediaBox-relative coordinates into CropBox space. Both are zero
    # whenever MediaBox == CropBox, which is the common case.
    #
    # ``origin_x`` is frame-independent (x grows rightward in both), so it
    # applies directly. ``origin_y`` from ``extract_pdf_page_geometries`` is
    # NOT usable here: it is ``crop.bottom - media.bottom``, a *bottom-left*
    # inset, and subtracting it from a top-left ``bbox.top`` is only correct
    # when the page is cropped symmetrically. The true top inset is
    # ``media.top - crop.top``, which that helper does not expose (it returns
    # no MediaBox height). So we honour an explicit ``origin_y_top`` when a
    # caller supplies one and otherwise leave y unshifted — see the module
    # docstring.
    origin_x = float(geometry.get("origin_x") or 0.0)
    origin_y_top = float(geometry.get("origin_y_top") or 0.0)

    return _clamp_rect(
        _Rect(
            x=bbox.left - origin_x,
            y=bbox.top - origin_y_top,
            width=bbox.width,
            height=bbox.height,
        ),
        geometry,
        stats,
    )


def _clamp_rect(
    rect: _Rect,
    geometry: dict[str, float],
    stats: ExtendAdapterStats,
) -> _Rect | None:
    """Clamp to page bounds; drop zero/negative-area boxes with a counter."""
    page_w = float(geometry.get("width") or PDF_LETTER_WIDTH)
    page_h = float(geometry.get("height") or PDF_LETTER_HEIGHT)

    left = min(max(rect.x, 0.0), page_w)
    top = min(max(rect.y, 0.0), page_h)
    right = min(max(rect.x + rect.width, 0.0), page_w)
    bottom = min(max(rect.y + rect.height, 0.0), page_h)

    width = right - left
    height = bottom - top
    if width < _MIN_BOX_SIDE_PT or height < _MIN_BOX_SIDE_PT:
        stats.dropped_empty_area += 1
        logger.warning(
            "extend_adapter_dropped_empty_box",
            width=round(width, 2),
            height=round(height, 2),
        )
        return None

    if (left, top, width, height) != (rect.x, rect.y, rect.width, rect.height):
        stats.clamped += 1
    return _Rect(x=left, y=top, width=width, height=height)


def _rect_kwargs(rect: _Rect) -> dict[str, float]:
    return {
        "x": round(rect.x, 2),
        "y": round(rect.y, 2),
        "width": round(rect.width, 2),
        "height": round(rect.height, 2),
    }


def _meta_for(
    detected_field: ExtendDetectedField,
    field_id: str,
) -> dict[str, str | None]:
    """Seed ``label``/``description`` from the Extend field.

    ``placeholder`` is deliberately left unset — it renders as ghost text in
    the designer, and the Claude semantic pass (ticket 2/3) is what produces a
    format example worth showing.
    """
    description = detected_field.description
    options = [str(v) for v in (detected_field.enum_values or []) if v is not None]
    if options:
        option_text = "Options: " + ", ".join(options)
        description = (
            f"{description} {option_text}".strip() if description else option_text
        )

    return {
        "label": humanize_field_id(field_id),
        "description": description,
    }
