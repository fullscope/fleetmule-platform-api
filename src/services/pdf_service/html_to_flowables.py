"""Convert compiled eSign template HTML to ReportLab Platypus flowables.

Uses stdlib html.parser.HTMLParser to parse the HTML and maps elements to
the appropriate ReportLab flowables.  No third-party HTML libraries are
required — the converter handles the HTML tags that are expected in an
eSign template body.
"""

import base64
import html as html_module
import re as _re_module
from html.parser import HTMLParser
from io import BytesIO

import structlog
from reportlab.lib.colors import HexColor, toColor
from reportlab.lib.enums import TA_CENTER, TA_JUSTIFY, TA_LEFT, TA_RIGHT
from reportlab.lib.units import inch
from reportlab.platypus import HRFlowable, Image, Paragraph, Spacer, Table, TableStyle

# Map CSS text-align values to ReportLab alignment constants
_ALIGN_MAP = {
    "left": TA_LEFT,
    "center": TA_CENTER,
    "right": TA_RIGHT,
    "justify": TA_JUSTIFY,
}

logger = structlog.get_logger()

# Tags that start a new block-level context (flush inline buffer first)
_BLOCK_TAGS = {
    "h1",
    "h2",
    "h3",
    "h4",
    "h5",
    "h6",
    "p",
    "div",
    "section",
    "article",
    "header",
    "footer",
    "ul",
    "ol",
    "li",
    "table",
    "tr",
    "td",
    "th",
    "hr",
    "blockquote",
    "pre",
}

# Inline tags that we pass through as ReportLab XML markup
_INLINE_PASSTHROUGH = {"strong", "b", "em", "i", "u", "a", "span", "br"}


class _HTMLToFlowablesParser(HTMLParser):
    """Stateful parser that converts HTML into a list of ReportLab flowables."""

    def __init__(self, styles: dict, available_width: float):
        super().__init__(convert_charrefs=True)
        self._styles = styles
        self._available_width = available_width
        self._flowables: list = []

        # Inline accumulator — builds the raw markup string for a Paragraph
        self._inline_buf: list[str] = []

        # Tag stack for nesting context
        self._tag_stack: list[str] = []

        # Current block style key (resolved per tag)
        self._current_block_style: str = "body"

        # List state
        self._list_stack: list[str] = []  # "ul" or "ol"
        self._list_counters: list[int] = []

        # Block-level style overrides (None = use style default)
        self._current_alignment: int | None = None
        self._current_left_indent: float | None = None
        self._current_first_line_indent: float | None = None
        self._current_font_size: float | None = None

        # Track which <span> tags opened a <font> so we close correctly
        self._span_has_font: list[bool] = []

        # Skip content inside <style>, <head>, <script> etc.
        self._skip_content: bool = False
        self._skip_tag: str | None = None

        # Table parsing state
        self._in_table: bool = False
        # list[list[dict]] where each cell dict has keys:
        #   markup: str, is_header: bool, bg_color: str | None,
        #   borders: dict | None, width: str | None, colspan: int | None
        self._table_rows: list[list[dict]] = []
        self._current_row: list[dict] = []
        self._current_cell_buf: list[str] = []
        self._cell_is_header: bool = False
        self._current_cell_meta: dict = {}
        self._header_row_indices: list[int] = []
        # (width_pt, color_str) or None = use default gray grid
        self._table_border: tuple[float, str] | None = None

    # ------------------------------------------------------------------
    # Public result
    # ------------------------------------------------------------------

    @property
    def flowables(self) -> list:
        return self._flowables

    # ------------------------------------------------------------------
    # Internal helpers
    # ------------------------------------------------------------------

    def _flush_inline(self) -> None:
        """Build a Paragraph from accumulated inline text and append to flowables."""
        if not self._inline_buf:
            return
        text = "".join(self._inline_buf).strip()
        self._inline_buf = []
        if not text:
            return

        # Choose style
        style_key = self._current_block_style
        style = self._styles.get(style_key) or self._styles.get("body")

        # If we're inside a list, use list_item style
        if self._list_stack:
            style = self._styles.get("list_item") or self._styles.get("body")

        # Apply style overrides (create a derived style to avoid mutating the original)
        needs_copy = (
            self._current_alignment is not None
            or self._current_left_indent is not None
            or self._current_first_line_indent is not None
            or self._current_font_size is not None
        )
        if needs_copy:
            from copy import copy

            style = copy(style)
            if self._current_alignment is not None:
                style.alignment = self._current_alignment
            if self._current_left_indent is not None:
                style.leftIndent = self._current_left_indent
            if self._current_first_line_indent is not None:
                style.firstLineIndent = self._current_first_line_indent
            if self._current_font_size is not None:
                style.fontSize = self._current_font_size
                style.leading = self._current_font_size * 1.2

        try:
            para = Paragraph(text, style)
            self._flowables.append(para)
        except Exception:
            # Fallback: strip all markup and retry
            clean = _re_module.sub(r"<[^>]+>", "", text)
            try:
                para = Paragraph(html_module.escape(clean, quote=False), style)
                self._flowables.append(para)
            except Exception:
                pass  # give up on this paragraph

    @staticmethod
    def _css_length_to_pt(value: str) -> float | None:
        """Convert a CSS length (px, pt, em, in) to ReportLab points."""
        value = value.strip().lower()
        try:
            if value.endswith("px"):
                return float(value[:-2]) * 0.75  # 1px ≈ 0.75pt
            if value.endswith("pt"):
                return float(value[:-2])
            if value.endswith("in"):
                return float(value[:-2]) * 72
            if value.endswith("em"):
                return float(value[:-2]) * 10  # ~10pt per em at body size
            # Bare number → treat as px
            return float(value) * 0.75
        except ValueError:
            return None

    @staticmethod
    def _parse_css_prop(style_str: str, prop: str) -> str | None:
        """Extract a CSS property value from an inline style string."""
        for part in style_str.split(";"):
            part = part.strip()
            if ":" not in part:
                continue
            key, _, val = part.partition(":")
            if key.strip().lower() == prop:
                return val.strip().strip("'\"")
        return None

    @staticmethod
    def _parse_padding(style_str: str) -> dict[str, float] | None:
        """Parse padding CSS properties from an inline style string.

        Handles:
        - Individual: padding-top, padding-right, padding-bottom, padding-left
        - Shorthand: padding: 8px (all sides)
        - Shorthand: padding: 4px 8px (top/bottom, left/right)
        - Shorthand: padding: 4px 8px 4px 8px (top, right, bottom, left)

        Returns dict with keys 'top', 'right', 'bottom', 'left' in points, or None.
        """
        result: dict[str, float] = {}

        # Check for shorthand 'padding' property first
        shorthand = _HTMLToFlowablesParser._parse_css_prop(style_str, "padding")
        if shorthand:
            parts = shorthand.strip().split()
            converted = []
            for part in parts:
                pt = _HTMLToFlowablesParser._css_length_to_pt(part)
                if pt is not None:
                    converted.append(pt)
            if len(converted) == 1:
                result = {
                    "top": converted[0],
                    "right": converted[0],
                    "bottom": converted[0],
                    "left": converted[0],
                }
            elif len(converted) == 2:
                result = {
                    "top": converted[0],
                    "right": converted[1],
                    "bottom": converted[0],
                    "left": converted[1],
                }
            elif len(converted) == 3:
                result = {
                    "top": converted[0],
                    "right": converted[1],
                    "bottom": converted[2],
                    "left": converted[1],
                }
            elif len(converted) >= 4:
                result = {
                    "top": converted[0],
                    "right": converted[1],
                    "bottom": converted[2],
                    "left": converted[3],
                }

        # Individual properties override shorthand (CSS spec precedence)
        for side, prop in (
            ("top", "padding-top"),
            ("right", "padding-right"),
            ("bottom", "padding-bottom"),
            ("left", "padding-left"),
        ):
            val = _HTMLToFlowablesParser._parse_css_prop(style_str, prop)
            if val is not None:
                pt = _HTMLToFlowablesParser._css_length_to_pt(val)
                if pt is not None:
                    result[side] = pt

        return result if result else None

    @staticmethod
    def _parse_border(border_str: str) -> tuple[float, str] | None:
        """Parse CSS border shorthand (e.g., '1px solid black') into (width_pt, color).

        Returns (width_in_points, color_string) or None if unparseable.
        Supports: '1px solid #000', '2pt solid black', 'none', '0'.
        """
        value = border_str.strip().lower()
        if value in ("none", "0"):
            return (0, "")
        parts = border_str.strip().split()
        if not parts:
            return None
        # parts: [width] or [width, style] or [width, style, color]
        width_pt = _HTMLToFlowablesParser._css_length_to_pt(parts[0])
        if width_pt is None:
            return None
        # Color is the last part if we have 3 parts; default to black
        color = "#000000"
        if len(parts) >= 3:
            color = parts[2]
        return (width_pt, color)

    def _resolve_block_style(self, tag: str) -> str:
        """Return the styles dict key for a given block-level tag."""
        mapping = {
            "h1": "title",
            "h2": "section_header",
            "h3": "subsection_header",
            "h4": "subsection_header",
            "h5": "subsection_header",
            "h6": "subsection_header",
            "p": "body",
            "div": "body",
            "section": "body",
            "article": "body",
            "blockquote": "body",
            "pre": "body",
        }
        return mapping.get(tag, "body")

    # ------------------------------------------------------------------
    # HTMLParser overrides
    # ------------------------------------------------------------------

    def handle_starttag(self, tag: str, attrs: list) -> None:
        attrs_dict = dict(attrs)

        # ---- Skip structural / non-renderable tags -------------------
        # Complete HTML documents may contain <html>, <head>, <style>,
        # <body>, <meta>, <script> etc.  We ignore the wrapper tags and
        # suppress all data inside <style>, <head>, and <script>.
        if tag in ("style", "head", "script"):
            self._skip_content = True
            self._skip_tag = tag
            return
        if tag in ("html", "body", "meta", "title", "link", "!doctype"):
            return  # silently ignore wrapper tags

        # ---- Table handling ------------------------------------------
        if tag == "table":
            self._flush_inline()
            self._in_table = True
            self._table_rows = []
            self._current_row = []
            self._header_row_indices = []
            self._table_border = None

            # Parse table-level border: CSS style= takes precedence over border=
            border_attr = attrs_dict.get("border", "")
            style_attr = attrs_dict.get("style", "")
            if style_attr:
                border_css = self._parse_css_prop(style_attr, "border")
                if border_css:
                    self._table_border = self._parse_border(border_css)
            if self._table_border is None and border_attr:
                try:
                    bw = float(border_attr)
                    if bw == 0:
                        self._table_border = (0, "")
                    else:
                        self._table_border = (bw * 0.75, "#000000")  # px to pt
                except ValueError:
                    pass
            return

        if self._in_table:
            if tag == "tr":
                self._current_row = []
            elif tag in ("td", "th"):
                self._current_cell_buf = []
                self._cell_is_header = tag == "th"
                style_attr = attrs_dict.get("style", "")
                bg_color: str | None = None
                if style_attr:
                    bg_color = self._parse_css_prop(style_attr, "background-color")

                # Parse per-cell border properties
                borders: dict = {}
                if style_attr:
                    for side in (
                        "border-bottom",
                        "border-top",
                        "border-left",
                        "border-right",
                    ):
                        border_val = self._parse_css_prop(style_attr, side)
                        if border_val:
                            parsed = self._parse_border(border_val)
                            if parsed:
                                borders[side] = parsed
                    # Also check shorthand 'border' on cell
                    border_all = self._parse_css_prop(style_attr, "border")
                    if border_all:
                        parsed_all = self._parse_border(border_all)
                        if parsed_all:
                            for side in (
                                "border-bottom",
                                "border-top",
                                "border-left",
                                "border-right",
                            ):
                                borders.setdefault(side, parsed_all)

                # Width: HTML attribute takes lower precedence than CSS
                width_val = attrs_dict.get("width", "")
                if style_attr:
                    css_width = self._parse_css_prop(style_attr, "width")
                    if css_width:
                        width_val = css_width

                # Colspan: HTML attribute only
                colspan_val = attrs_dict.get("colspan", "1")
                try:
                    colspan = max(1, int(colspan_val))
                except (ValueError, TypeError):
                    colspan = 1

                # Padding
                padding = self._parse_padding(style_attr) if style_attr else None

                self._current_cell_meta = {
                    "bg_color": bg_color,
                    "borders": borders if borders else None,
                    "width": width_val if width_val else None,
                    "colspan": colspan if colspan > 1 else None,
                    "padding": padding,
                }
            # Passthrough all other tags inside cells as inline markup
            elif tag in _INLINE_PASSTHROUGH:
                self._current_cell_buf.append(self._build_open_tag(tag, attrs_dict))
            return

        # ---- HR -------------------------------------------------------
        if tag == "hr":
            self._flush_inline()
            self._flowables.append(
                HRFlowable(
                    width="100%",
                    thickness=0.5,
                    color=HexColor("#e5e7eb"),
                    spaceAfter=6,
                    spaceBefore=6,
                )
            )
            return

        # ---- Image ----------------------------------------------------
        if tag == "img":
            self._flush_inline()
            src = attrs_dict.get("src", "")
            if src.startswith("data:image"):
                try:
                    if "," in src:
                        b64_str = src.split(",", 1)[1]
                    else:
                        b64_str = src
                    img_data = base64.b64decode(b64_str)
                    img_buffer = BytesIO(img_data)
                    img = Image(img_buffer)
                    # Scale to max 2 inches wide preserving aspect ratio
                    img.drawWidth = 2 * inch
                    if img.imageWidth:
                        img.drawHeight = img.drawWidth * (
                            img.imageHeight / img.imageWidth
                        )
                    else:
                        img.drawHeight = inch
                    self._flowables.append(img)
                except Exception as exc:
                    logger.warning("html_to_flowables_img_error", error=str(exc))
            return

        # ---- List handling -------------------------------------------
        if tag in ("ul", "ol"):
            self._flush_inline()
            self._list_stack.append(tag)
            self._list_counters.append(0)
            return

        if tag == "li":
            self._flush_inline()
            # Compute bullet/number prefix
            if self._list_stack:
                list_type = self._list_stack[-1]
                if list_type == "ol":
                    self._list_counters[-1] += 1
                    prefix = f"{self._list_counters[-1]}. "
                else:
                    prefix = "• "
            else:
                prefix = "• "
            # Start inline buffer with the prefix
            self._inline_buf.append(prefix)
            self._current_block_style = "list_item"
            return

        # ---- Block-level tags ----------------------------------------
        if tag in _BLOCK_TAGS:
            self._flush_inline()
            self._current_block_style = self._resolve_block_style(tag)
            self._tag_stack.append(tag)

            # Parse style overrides from style="..." or align="..." attribute
            self._current_alignment = None
            self._current_left_indent = None
            self._current_first_line_indent = None
            self._current_font_size = None

            align_val = attrs_dict.get("align", "").lower().strip()
            style_attr = attrs_dict.get("style", "")
            if style_attr:
                css_align = self._parse_css_prop(style_attr, "text-align")
                if css_align:
                    align_val = css_align.lower().strip()

                # margin-left / padding-left → leftIndent (whole block indent)
                for prop in ("margin-left", "padding-left"):
                    ml = self._parse_css_prop(style_attr, prop)
                    if ml:
                        pts = self._css_length_to_pt(ml)
                        if pts is not None:
                            self._current_left_indent = (
                                self._current_left_indent or 0
                            ) + pts

                # text-indent → firstLineIndent (first line tab)
                ti = self._parse_css_prop(style_attr, "text-indent")
                if ti:
                    pts = self._css_length_to_pt(ti)
                    if pts is not None:
                        self._current_first_line_indent = pts

                # font-size → fontSize + leading override for the block
                fs = self._parse_css_prop(style_attr, "font-size")
                if fs:
                    pts = self._css_length_to_pt(fs)
                    if pts is not None:
                        self._current_font_size = pts

            if align_val in _ALIGN_MAP:
                self._current_alignment = _ALIGN_MAP[align_val]
            return

        # ---- Inline tags (pass-through as markup) --------------------
        if tag in _INLINE_PASSTHROUGH:
            self._inline_buf.append(self._build_open_tag(tag, attrs_dict))
            return

    def handle_endtag(self, tag: str) -> None:
        # ---- End of skip-content tags --------------------------------
        if tag == self._skip_tag:
            self._skip_content = False
            self._skip_tag = None
            return
        if tag in ("html", "body"):
            return  # silently ignore wrapper close tags

        # ---- Table handling ------------------------------------------
        if tag == "table":
            self._flush_table()
            self._in_table = False
            return

        if self._in_table:
            if tag in ("td", "th"):
                cell_markup = "".join(self._current_cell_buf).strip()
                cell = {
                    "markup": cell_markup,
                    "is_header": self._cell_is_header,
                    "bg_color": self._current_cell_meta.get("bg_color"),
                    "borders": self._current_cell_meta.get("borders"),
                    "width": self._current_cell_meta.get("width"),
                    "colspan": self._current_cell_meta.get("colspan"),
                    "padding": self._current_cell_meta.get("padding"),
                }
                self._current_row.append(cell)
                self._current_cell_buf = []
                self._current_cell_meta = {}
            elif tag == "tr":
                if self._current_row:
                    # Check if this row has any th cells → header row
                    if any(cell["is_header"] for cell in self._current_row):
                        self._header_row_indices.append(len(self._table_rows))
                    self._table_rows.append(list(self._current_row))
                    self._current_row = []
            elif tag in _INLINE_PASSTHROUGH:
                self._current_cell_buf.append(self._build_close_tag(tag))
            return

        # ---- List handling -------------------------------------------
        if tag in ("ul", "ol"):
            self._flush_inline()
            if self._list_stack:
                self._list_stack.pop()
                self._list_counters.pop()
            # Reset block style when leaving list
            self._current_block_style = "body"
            return

        if tag == "li":
            self._flush_inline()
            self._current_block_style = "body" if not self._list_stack else "list_item"
            return

        # ---- Block-level tags ----------------------------------------
        if tag in _BLOCK_TAGS:
            self._flush_inline()
            if self._tag_stack and self._tag_stack[-1] == tag:
                self._tag_stack.pop()
            self._current_block_style = "body"
            self._current_alignment = None
            self._current_left_indent = None
            self._current_first_line_indent = None
            self._current_font_size = None
            return

        # ---- Inline tags (close markup) ------------------------------
        if tag in _INLINE_PASSTHROUGH:
            self._inline_buf.append(self._build_close_tag(tag))
            return

    def handle_data(self, data: str) -> None:
        # Skip content inside <style>, <head>, <script>
        if self._skip_content:
            return

        if self._in_table:
            if self._current_cell_buf is not None:
                self._current_cell_buf.append(html_module.escape(data, quote=False))
            return

        # Normalize whitespace for inline content
        # Preserve single spaces between words but don't accumulate newlines
        normalized = data.replace("\n", " ").replace("\r", "")
        if normalized.strip() or (self._inline_buf and normalized == " "):
            self._inline_buf.append(html_module.escape(normalized, quote=False))

    # ------------------------------------------------------------------
    # Helpers
    # ------------------------------------------------------------------

    def _build_open_tag(self, tag: str, attrs: dict) -> str:
        """Build an opening markup tag string for inline passthrough."""
        # ReportLab supports: <b>, <i>, <u>, <br/>, <font color="...">
        # Map semantic tags to supported equivalents
        tag_map = {
            "strong": "b",
            "em": "i",
            "a": "b",  # Render links as bold (no hyperlink support needed)
        }

        if tag == "br":
            return "<br/>"

        # Handle <span style="color: #xxx; font-size: Npt"> → <font color="#xxx" size="N">
        if tag == "span":
            style_str = attrs.get("style", "")
            if style_str:
                color = self._parse_css_prop(style_str, "color")
                fs_raw = self._parse_css_prop(style_str, "font-size")
                fs_pt = self._css_length_to_pt(fs_raw) if fs_raw else None
                if color or fs_pt is not None:
                    self._span_has_font.append(True)
                    attrs_str = ""
                    if color:
                        attrs_str += f' color="{color}"'
                    if fs_pt is not None:
                        attrs_str += f' size="{fs_pt:g}"'
                    return f"<font{attrs_str}>"
            self._span_has_font.append(False)
            return ""  # No-op wrapper when no color or font-size

        rl_tag = tag_map.get(tag, tag)
        if not rl_tag:
            return ""
        return f"<{rl_tag}>"

    def _build_close_tag(self, tag: str) -> str:
        """Build a closing markup tag string for inline passthrough."""
        tag_map = {
            "strong": "b",
            "em": "i",
            "a": "b",
        }
        if tag == "br":
            return ""
        if tag == "span":
            has_font = self._span_has_font.pop() if self._span_has_font else False
            return "</font>" if has_font else ""
        rl_tag = tag_map.get(tag, tag)
        if not rl_tag:
            return ""
        return f"</{rl_tag}>"

    def _flush_table(self) -> None:
        """Build a ReportLab Table from accumulated table_rows and append."""
        if not self._table_rows:
            return

        styles_dict = self._styles
        body_style = styles_dict.get("body") or styles_dict.get("value")

        # --- Calculate column widths ---
        # First, determine the effective number of columns accounting for colspan.
        effective_cols_per_row = []
        for row in self._table_rows:
            count = 0
            for cell in row:
                count += cell.get("colspan") or 1
            effective_cols_per_row.append(count)
        num_cols = max(effective_cols_per_row) if effective_cols_per_row else 0
        if num_cols == 0:
            return

        # Collect explicit widths per logical column (from non-spanning cells).
        explicit_widths: dict[int, float] = {}  # col_index -> width_in_points
        for row in self._table_rows:
            col_idx = 0
            for cell in row:
                cs = cell.get("colspan") or 1
                w = cell.get("width")
                if w and col_idx not in explicit_widths and cs == 1:
                    # Only apply width from non-spanning cells
                    if isinstance(w, str):
                        w_stripped = w.strip()
                        if w_stripped.endswith("%"):
                            try:
                                pct = float(w_stripped[:-1])
                                explicit_widths[col_idx] = (
                                    self._available_width * pct / 100
                                )
                            except ValueError:
                                pass
                        else:
                            pts = self._css_length_to_pt(w_stripped)
                            if pts is not None:
                                explicit_widths[col_idx] = pts
                col_idx += cs

        # Distribute remaining width to columns without explicit widths.
        total_explicit = sum(explicit_widths.values())
        remaining = max(0.0, self._available_width - total_explicit)
        unspecified_cols = [i for i in range(num_cols) if i not in explicit_widths]
        if unspecified_cols:
            per_col = remaining / len(unspecified_cols)
            for i in unspecified_cols:
                explicit_widths[i] = per_col

        col_widths = [
            explicit_widths.get(i, self._available_width / num_cols)
            for i in range(num_cols)
        ]

        # Build cell content as Paragraphs; track per-cell background overrides
        table_data = []
        # Collect explicit bg_color overrides: {(col, row): color_str}
        cell_bg_overrides: dict[tuple[int, int], str] = {}
        # Track which header rows have ALL cells with explicit bg_color
        header_rows_with_full_bg: set[int] = set()
        # SPAN commands for colspan cells
        style_cmds: list = [
            ("VALIGN", (0, 0), (-1, -1), "TOP"),
            ("TOPPADDING", (0, 0), (-1, -1), 4),
            ("BOTTOMPADDING", (0, 0), (-1, -1), 4),
            ("LEFTPADDING", (0, 0), (-1, -1), 6),
            ("RIGHTPADDING", (0, 0), (-1, -1), 6),
        ]

        for row_idx, row in enumerate(self._table_rows):
            row_cells = []
            row_explicit_bg_count = 0
            col_idx = 0
            for cell in row:
                cs = cell.get("colspan") or 1
                text = cell["markup"].strip() or " "
                try:
                    cell_para = Paragraph(text, body_style)
                except Exception:
                    clean = _re_module.sub(r"<[^>]+>", "", text)
                    cell_para = Paragraph(
                        html_module.escape(clean, quote=False) or " ", body_style
                    )
                row_cells.append(cell_para)

                # Add empty cells for colspan
                for _ in range(cs - 1):
                    row_cells.append(Paragraph(" ", body_style))

                # Track colspan SPAN command
                if cs > 1:
                    end_col = min(col_idx + cs - 1, num_cols - 1)
                    style_cmds.append(("SPAN", (col_idx, row_idx), (end_col, row_idx)))

                if cell.get("bg_color"):
                    # Apply bg to all spanned columns
                    for c in range(col_idx, col_idx + cs):
                        cell_bg_overrides[(c, row_idx)] = cell["bg_color"]
                    row_explicit_bg_count += 1

                col_idx += cs

            # Pad row to num_cols if short (safety)
            while len(row_cells) < num_cols:
                row_cells.append(Paragraph(" ", body_style))

            if row_cells:
                table_data.append(row_cells)

            # If every cell in a header row has an explicit bg_color, suppress the
            # default header shading for that row.
            if row_idx in self._header_row_indices and row_explicit_bg_count == len(
                row
            ):
                header_rows_with_full_bg.add(row_idx)

        if not table_data:
            return

        tbl = Table(
            table_data,
            colWidths=col_widths,
            hAlign="LEFT",
        )

        # Table-level border: explicit attribute/style vs. default gray grid
        if self._table_border is not None:
            width_pt, color = self._table_border
            if width_pt > 0:
                try:
                    style_cmds.append(
                        ("GRID", (0, 0), (-1, -1), width_pt, toColor(color))
                    )
                except Exception:
                    style_cmds.append(
                        ("GRID", (0, 0), (-1, -1), width_pt, HexColor("#000000"))
                    )
            # If width_pt == 0, no GRID command → borderless table
        else:
            # Default: light gray grid (existing behavior)
            style_cmds.append(("GRID", (0, 0), (-1, -1), 0.5, HexColor("#e5e7eb")))

        # Shade header rows (default) — skip rows where every cell has explicit bg
        for idx in self._header_row_indices:
            if idx not in header_rows_with_full_bg:
                style_cmds.append(
                    ("BACKGROUND", (0, idx), (-1, idx), HexColor("#f3f4f6"))
                )

        # Apply per-cell explicit background-color overrides.
        # Use toColor() so both hex (#rrggbb) and named CSS colors work.
        for (col, row), color in cell_bg_overrides.items():
            try:
                style_cmds.append(
                    ("BACKGROUND", (col, row), (col, row), toColor(color))
                )
            except Exception:
                logger.warning(
                    "html_to_flowables_invalid_cell_bg_color",
                    color=color,
                    col=col,
                    row=row,
                )

        # Per-cell border overrides (track col_idx with colspan offsets)
        _BORDER_SIDE_MAP = {
            "border-bottom": "LINEBELOW",
            "border-top": "LINEABOVE",
            "border-left": "LINEBEFORE",
            "border-right": "LINEAFTER",
        }
        for row_idx, row in enumerate(self._table_rows):
            col_idx = 0
            for cell in row:
                cs = cell.get("colspan") or 1
                cell_borders = cell.get("borders")
                if cell_borders:
                    for css_side, rl_cmd in _BORDER_SIDE_MAP.items():
                        if css_side in cell_borders:
                            bw, bc = cell_borders[css_side]
                            if bw > 0:
                                try:
                                    style_cmds.append(
                                        (
                                            rl_cmd,
                                            (col_idx, row_idx),
                                            (col_idx, row_idx),
                                            bw,
                                            toColor(bc),
                                        )
                                    )
                                except Exception:
                                    pass
                col_idx += cs

        # Per-cell padding overrides
        _PADDING_MAP = {
            "top": "TOPPADDING",
            "bottom": "BOTTOMPADDING",
            "left": "LEFTPADDING",
            "right": "RIGHTPADDING",
        }
        for row_idx, row in enumerate(self._table_rows):
            col_idx = 0
            for cell in row:
                cs = cell.get("colspan") or 1
                cell_padding = cell.get("padding")
                if cell_padding:
                    for side, rl_cmd in _PADDING_MAP.items():
                        if side in cell_padding:
                            # Apply to all spanned columns
                            for c in range(col_idx, col_idx + cs):
                                style_cmds.append(
                                    (
                                        rl_cmd,
                                        (c, row_idx),
                                        (c, row_idx),
                                        cell_padding[side],
                                    )
                                )
                col_idx += cs

        tbl.setStyle(TableStyle(style_cmds))
        self._flowables.append(tbl)
        self._flowables.append(Spacer(1, 0.1 * inch))
        self._table_border = None


def html_to_flowables(html_content: str, styles: dict, available_width: float) -> list:
    """Convert an HTML string into a list of ReportLab Platypus flowables.

    Parses compiled eSign template HTML and maps each element to the
    appropriate ReportLab flowable.  Handles block elements (h1-h6, p,
    div), inline markup (b/strong, i/em, u, br), tables, lists, images
    (data-URI base64 PNGs), and horizontal rules.

    Args:
        html_content: HTML string to convert.
        styles: Dict of named ParagraphStyle objects (must include at
            least "body", "title", "section_header", "subsection_header",
            "list_item").
        available_width: Usable page width in points (used for table
            column widths).

    Returns:
        List of ReportLab Platypus flowables.
    """
    if not html_content or not html_content.strip():
        return []

    parser = _HTMLToFlowablesParser(styles=styles, available_width=available_width)
    try:
        parser.feed(html_content)
        # Flush any remaining inline content
        parser._flush_inline()
    except Exception as exc:
        logger.warning("html_to_flowables_parse_error", error=str(exc))
        # Graceful fallback: render everything as a single muted paragraph
        plain = _re_module.sub(r"<[^>]+>", " ", html_content)
        style = styles.get("body")
        if style and plain.strip():
            return [Paragraph(html_module.escape(plain.strip(), quote=False), style)]
        return []

    return parser.flowables
