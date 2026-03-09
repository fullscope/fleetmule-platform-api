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
from reportlab.lib.colors import HexColor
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

        # Track which <span> tags opened a <font> so we close correctly
        self._span_has_font: list[bool] = []

        # Table parsing state
        self._in_table: bool = False
        self._table_rows: list[list] = []  # list[list[str]]  cell markup
        self._current_row: list[tuple[str, bool]] = []
        self._current_cell_buf: list[str] = []
        self._cell_is_header: bool = False
        self._header_row_indices: list[int] = []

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

        # ---- Table handling ------------------------------------------
        if tag == "table":
            self._flush_inline()
            self._in_table = True
            self._table_rows = []
            self._current_row = []
            self._header_row_indices = []
            return

        if self._in_table:
            if tag == "tr":
                self._current_row = []
            elif tag in ("td", "th"):
                self._current_cell_buf = []
                self._cell_is_header = tag == "th"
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

            if align_val in _ALIGN_MAP:
                self._current_alignment = _ALIGN_MAP[align_val]
            return

        # ---- Inline tags (pass-through as markup) --------------------
        if tag in _INLINE_PASSTHROUGH:
            self._inline_buf.append(self._build_open_tag(tag, attrs_dict))
            return

    def handle_endtag(self, tag: str) -> None:
        # ---- Table handling ------------------------------------------
        if tag == "table":
            self._flush_table()
            self._in_table = False
            return

        if self._in_table:
            if tag in ("td", "th"):
                cell_markup = "".join(self._current_cell_buf).strip()
                if self._cell_is_header:
                    # Mark position so we can style header rows
                    pass
                self._current_row.append((cell_markup, self._cell_is_header))
                self._current_cell_buf = []
            elif tag == "tr":
                if self._current_row:
                    # Check if this row has any th cells → header row
                    if any(is_hdr for _, is_hdr in self._current_row):
                        self._header_row_indices.append(len(self._table_rows))
                    self._table_rows.append([markup for markup, _ in self._current_row])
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
            return

        # ---- Inline tags (close markup) ------------------------------
        if tag in _INLINE_PASSTHROUGH:
            self._inline_buf.append(self._build_close_tag(tag))
            return

    def handle_data(self, data: str) -> None:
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

        # Handle <span style="color: #xxx"> → <font color="#xxx">
        if tag == "span":
            style_str = attrs.get("style", "")
            if style_str:
                color = self._parse_css_prop(style_str, "color")
                if color:
                    self._span_has_font.append(True)
                    return f'<font color="{color}">'
            self._span_has_font.append(False)
            return ""  # No-op wrapper when no color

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

        # Build cell content as Paragraphs
        table_data = []
        for row in self._table_rows:
            row_cells = []
            for cell_markup in row:
                text = cell_markup.strip() or " "
                try:
                    cell_para = Paragraph(text, body_style)
                except Exception:
                    clean = _re_module.sub(r"<[^>]+>", "", text)
                    cell_para = Paragraph(
                        html_module.escape(clean, quote=False) or " ", body_style
                    )
                row_cells.append(cell_para)
            if row_cells:
                table_data.append(row_cells)

        if not table_data:
            return

        num_cols = max(len(row) for row in table_data)
        if num_cols == 0:
            return

        col_width = self._available_width / num_cols

        tbl = Table(
            table_data,
            colWidths=[col_width] * num_cols,
            hAlign="LEFT",
        )

        style_cmds = [
            ("VALIGN", (0, 0), (-1, -1), "TOP"),
            ("TOPPADDING", (0, 0), (-1, -1), 4),
            ("BOTTOMPADDING", (0, 0), (-1, -1), 4),
            ("LEFTPADDING", (0, 0), (-1, -1), 6),
            ("RIGHTPADDING", (0, 0), (-1, -1), 6),
            ("GRID", (0, 0), (-1, -1), 0.5, HexColor("#e5e7eb")),
        ]

        # Shade header rows
        for idx in self._header_row_indices:
            style_cmds.append(("BACKGROUND", (0, idx), (-1, idx), HexColor("#f3f4f6")))

        tbl.setStyle(TableStyle(style_cmds))
        self._flowables.append(tbl)
        self._flowables.append(Spacer(1, 0.1 * inch))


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
