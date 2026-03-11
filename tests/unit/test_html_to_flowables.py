"""Unit tests for html_to_flowables — background-color and font-size support."""

import pytest
from reportlab.lib.colors import HexColor, toColor
from reportlab.lib.styles import ParagraphStyle
from reportlab.platypus import Paragraph, Table

from src.services.pdf_service.html_to_flowables import (
    _HTMLToFlowablesParser,
    html_to_flowables,
)

# ---------------------------------------------------------------------------
# Fixtures
# ---------------------------------------------------------------------------


@pytest.fixture
def styles() -> dict:
    """Minimal styles dict that satisfies all style look-ups in the parser."""
    body = ParagraphStyle(
        "Body",
        fontSize=10,
        fontName="Helvetica",
        leading=14,
    )
    return {
        "body": body,
        "title": ParagraphStyle("Title", fontSize=18, fontName="Helvetica-Bold"),
        "section_header": ParagraphStyle(
            "SectionHeader", fontSize=14, fontName="Helvetica-Bold"
        ),
        "subsection_header": ParagraphStyle(
            "SubsectionHeader", fontSize=12, fontName="Helvetica-Bold"
        ),
        "list_item": ParagraphStyle(
            "ListItem", fontSize=10, fontName="Helvetica", leftIndent=20
        ),
    }


@pytest.fixture
def available_width() -> float:
    """Typical usable page width in points (letter page minus margins)."""
    return 468.0  # 6.5 inches


def _make_parser(styles: dict, available_width: float) -> _HTMLToFlowablesParser:
    return _HTMLToFlowablesParser(styles=styles, available_width=available_width)


def _get_bg_commands(tbl: Table) -> list:
    """Extract BACKGROUND commands from a ReportLab Table.

    ReportLab stores background commands separately in ``_bkgrndcmds``
    after ``setStyle()`` is called and the table has been laid out.
    We trigger layout via ``wrap()`` so the internal command lists are
    populated.
    """
    # wrap() populates _bkgrndcmds; use a generous dummy canvas size.
    tbl.wrap(500, 10000)
    return list(tbl._bkgrndcmds)


# ---------------------------------------------------------------------------
# Internal state: cell metadata dict shape
# ---------------------------------------------------------------------------


class TestCellMetadataShape:
    """Verify the parser stores cells as metadata dicts with the expected keys."""

    def test_td_cell_has_markup_key(self, styles, available_width):
        parser = _make_parser(styles, available_width)
        parser.feed("<table><tr><td>Hello</td></tr></table>")
        row = parser._table_rows[0]
        assert "markup" in row[0]

    def test_td_cell_has_is_header_false(self, styles, available_width):
        parser = _make_parser(styles, available_width)
        parser.feed("<table><tr><td>Hello</td></tr></table>")
        assert parser._table_rows[0][0]["is_header"] is False

    def test_th_cell_has_is_header_true(self, styles, available_width):
        parser = _make_parser(styles, available_width)
        parser.feed("<table><tr><th>Header</th></tr></table>")
        assert parser._table_rows[0][0]["is_header"] is True

    def test_td_without_bg_color_has_none(self, styles, available_width):
        parser = _make_parser(styles, available_width)
        parser.feed("<table><tr><td>Hello</td></tr></table>")
        assert parser._table_rows[0][0]["bg_color"] is None

    def test_td_with_bg_color_stores_value(self, styles, available_width):
        parser = _make_parser(styles, available_width)
        parser.feed(
            '<table><tr><td style="background-color: #f0f0f0">A</td></tr></table>'
        )
        assert parser._table_rows[0][0]["bg_color"] == "#f0f0f0"

    def test_th_with_bg_color_stores_value(self, styles, available_width):
        parser = _make_parser(styles, available_width)
        parser.feed(
            '<table><tr><th style="background-color: #1a1a2e">H</th></tr></table>'
        )
        assert parser._table_rows[0][0]["bg_color"] == "#1a1a2e"

    def test_markup_content_preserved(self, styles, available_width):
        parser = _make_parser(styles, available_width)
        parser.feed("<table><tr><td>Cell text</td></tr></table>")
        assert parser._table_rows[0][0]["markup"] == "Cell text"

    def test_multiple_cells_in_row_each_have_meta(self, styles, available_width):
        parser = _make_parser(styles, available_width)
        parser.feed(
            "<table><tr>"
            "<td>A</td>"
            '<td style="background-color: #ff0000">B</td>'
            "<td>C</td>"
            "</tr></table>"
        )
        row = parser._table_rows[0]
        assert len(row) == 3
        assert row[0]["bg_color"] is None
        assert row[1]["bg_color"] == "#ff0000"
        assert row[2]["bg_color"] is None


# ---------------------------------------------------------------------------
# _parse_css_prop helper (used internally for bg-color extraction)
# ---------------------------------------------------------------------------


class TestParseCssProp:
    def test_extracts_background_color_hex(self, styles, available_width):
        parser = _make_parser(styles, available_width)
        result = parser._parse_css_prop(
            "background-color: #abc123; color: red", "background-color"
        )
        assert result == "#abc123"

    def test_extracts_background_color_named(self, styles, available_width):
        parser = _make_parser(styles, available_width)
        result = parser._parse_css_prop(
            "background-color: lightyellow", "background-color"
        )
        assert result == "lightyellow"

    def test_returns_none_when_prop_missing(self, styles, available_width):
        parser = _make_parser(styles, available_width)
        result = parser._parse_css_prop(
            "color: red; font-size: 12px", "background-color"
        )
        assert result is None

    def test_case_insensitive_prop_name(self, styles, available_width):
        parser = _make_parser(styles, available_width)
        result = parser._parse_css_prop("BACKGROUND-COLOR: #fff", "background-color")
        assert result == "#fff"


# ---------------------------------------------------------------------------
# _flush_table: TableStyle BACKGROUND commands
# ---------------------------------------------------------------------------


class TestFlushTableBackgroundCommands:
    """Verify that _flush_table produces correct BACKGROUND style commands."""

    def _parse_and_get_table(self, html: str, styles: dict, width: float) -> Table:
        flowables = html_to_flowables(html, styles, width)
        tables = [f for f in flowables if isinstance(f, Table)]
        assert tables, "Expected at least one Table flowable"
        return tables[0]

    def test_td_with_hex_bg_color_generates_background_cmd(
        self, styles, available_width
    ):
        html = '<table><tr><td style="background-color: #f0f0f0">Gray</td></tr></table>'
        tbl = self._parse_and_get_table(html, styles, available_width)
        bg_cmds = _get_bg_commands(tbl)
        assert any(
            cmd[1] == (0, 0) and cmd[2] == (0, 0) and cmd[3] == toColor("#f0f0f0")
            for cmd in bg_cmds
        ), f"Expected BACKGROUND at (0,0) with #f0f0f0, got: {bg_cmds}"

    def test_th_with_bg_color_overrides_default_header_shading(
        self, styles, available_width
    ):
        html = '<table><tr><th style="background-color: #1a1a2e">Dark Header</th></tr></table>'
        tbl = self._parse_and_get_table(html, styles, available_width)
        bg_cmds = _get_bg_commands(tbl)
        # Should have dark bg applied
        assert any(cmd[3] == toColor("#1a1a2e") for cmd in bg_cmds), (
            "Expected #1a1a2e background on th"
        )
        # Default header shading (#f3f4f6) should NOT be applied (all cells covered)
        assert not any(cmd[3] == toColor("#f3f4f6") for cmd in bg_cmds), (
            "Default header shading should be suppressed when all th cells have explicit bg"
        )

    def test_th_without_bg_color_gets_default_shading(self, styles, available_width):
        html = "<table><tr><th>Plain Header</th></tr></table>"
        tbl = self._parse_and_get_table(html, styles, available_width)
        bg_cmds = _get_bg_commands(tbl)
        assert any(cmd[3] == toColor("#f3f4f6") for cmd in bg_cmds), (
            "Plain th should get default #f3f4f6 shading"
        )

    def test_named_color_on_td_generates_background_cmd(self, styles, available_width):
        html = '<table><tr><td style="background-color: lightyellow">Yellow</td></tr></table>'
        tbl = self._parse_and_get_table(html, styles, available_width)
        bg_cmds = _get_bg_commands(tbl)
        expected_color = toColor("lightyellow")
        assert any(
            cmd[1] == (0, 0) and cmd[2] == (0, 0) and cmd[3] == expected_color
            for cmd in bg_cmds
        ), f"Expected BACKGROUND at (0,0) with lightyellow, got: {bg_cmds}"

    def test_mixed_row_partial_th_bg_still_gets_default_shading(
        self, styles, available_width
    ):
        """When only some th cells have explicit bg, row still gets default shading."""
        html = (
            "<table><tr>"
            '<th style="background-color: #ff0000">Red</th>'
            "<th>Plain</th>"
            "</tr></table>"
        )
        tbl = self._parse_and_get_table(html, styles, available_width)
        bg_cmds = _get_bg_commands(tbl)
        # Default shading should still apply (not all cells covered)
        assert any(cmd[3] == toColor("#f3f4f6") for cmd in bg_cmds), (
            "Default header shading should remain when only some cells have explicit bg"
        )
        # Explicit red override should also exist
        assert any(cmd[3] == toColor("#ff0000") for cmd in bg_cmds), (
            "Explicit red override should be applied"
        )

    def test_cell_bg_color_coords_are_correct(self, styles, available_width):
        """Background command coordinates should match the exact col/row position."""
        html = (
            "<table>"
            "<tr><td>A</td><td>B</td></tr>"
            '<tr><td>C</td><td style="background-color: #abcdef">D</td></tr>'
            "</table>"
        )
        tbl = self._parse_and_get_table(html, styles, available_width)
        bg_cmds = _get_bg_commands(tbl)
        # Cell D is at col=1, row=1
        assert any(
            cmd[1] == (1, 1) and cmd[2] == (1, 1) and cmd[3] == toColor("#abcdef")
            for cmd in bg_cmds
        ), f"Expected BACKGROUND at (1,1) with #abcdef, got: {bg_cmds}"

    def test_multiple_cells_with_bg_color_in_same_row(self, styles, available_width):
        html = (
            "<table><tr>"
            '<td style="background-color: #111111">A</td>'
            '<td style="background-color: #222222">B</td>'
            "</tr></table>"
        )
        tbl = self._parse_and_get_table(html, styles, available_width)
        bg_cmds = _get_bg_commands(tbl)
        assert any(cmd[1] == (0, 0) and cmd[3] == toColor("#111111") for cmd in bg_cmds)
        assert any(cmd[1] == (1, 0) and cmd[3] == toColor("#222222") for cmd in bg_cmds)


# ---------------------------------------------------------------------------
# Regression: existing behavior unchanged
# ---------------------------------------------------------------------------


class TestExistingBehaviorPreserved:
    """Verify no regressions: tables without any background-color work as before."""

    def test_plain_table_renders_without_error(self, styles, available_width):
        html = (
            "<table>"
            "<tr><th>Name</th><th>Age</th></tr>"
            "<tr><td>Alice</td><td>30</td></tr>"
            "<tr><td>Bob</td><td>25</td></tr>"
            "</table>"
        )
        flowables = html_to_flowables(html, styles, available_width)
        tables = [f for f in flowables if isinstance(f, Table)]
        assert len(tables) == 1

    def test_header_row_index_tracked_correctly(self, styles, available_width):
        html = (
            "<table>"
            "<tr><th>H1</th><th>H2</th></tr>"
            "<tr><td>D1</td><td>D2</td></tr>"
            "</table>"
        )
        parser = _HTMLToFlowablesParser(styles=styles, available_width=available_width)
        parser.feed(html)
        assert 0 in parser._header_row_indices

    def test_data_rows_not_in_header_indices(self, styles, available_width):
        html = "<table><tr><th>H1</th></tr><tr><td>D1</td></tr></table>"
        parser = _HTMLToFlowablesParser(styles=styles, available_width=available_width)
        parser.feed(html)
        assert 1 not in parser._header_row_indices

    def test_table_cell_text_content_preserved(self, styles, available_width):
        html = "<table><tr><td>Hello World</td></tr></table>"
        parser = _HTMLToFlowablesParser(styles=styles, available_width=available_width)
        parser.feed(html)
        assert parser._table_rows[0][0]["markup"] == "Hello World"

    def test_empty_table_produces_no_flowable(self, styles, available_width):
        html = "<table></table>"
        flowables = html_to_flowables(html, styles, available_width)
        tables = [f for f in flowables if isinstance(f, Table)]
        assert len(tables) == 0

    def test_table_followed_by_paragraph(self, styles, available_width):
        from reportlab.platypus import Paragraph

        html = "<table><tr><td>A</td></tr></table><p>After table</p>"
        flowables = html_to_flowables(html, styles, available_width)
        assert any(isinstance(f, Table) for f in flowables)
        assert any(isinstance(f, Paragraph) for f in flowables)

    def test_inline_markup_inside_cell_preserved(self, styles, available_width):
        html = "<table><tr><td><b>Bold text</b></td></tr></table>"
        parser = _HTMLToFlowablesParser(styles=styles, available_width=available_width)
        parser.feed(html)
        markup = parser._table_rows[0][0]["markup"]
        assert "<b>" in markup

    def test_multiple_rows_stored_correctly(self, styles, available_width):
        html = (
            "<table>"
            "<tr><td>Row0Col0</td><td>Row0Col1</td></tr>"
            "<tr><td>Row1Col0</td><td>Row1Col1</td></tr>"
            "</table>"
        )
        parser = _HTMLToFlowablesParser(styles=styles, available_width=available_width)
        parser.feed(html)
        assert len(parser._table_rows) == 2
        assert parser._table_rows[0][0]["markup"] == "Row0Col0"
        assert parser._table_rows[1][1]["markup"] == "Row1Col1"

    def test_background_color_with_extra_css_props(self, styles, available_width):
        """background-color parses correctly alongside other CSS properties."""
        html = (
            "<table><tr>"
            '<td style="color: red; background-color: #cccccc; font-size: 12px">X</td>'
            "</tr></table>"
        )
        parser = _HTMLToFlowablesParser(styles=styles, available_width=available_width)
        parser.feed(html)
        assert parser._table_rows[0][0]["bg_color"] == "#cccccc"


# ---------------------------------------------------------------------------
# font-size support on inline <span> and block elements
# ---------------------------------------------------------------------------


class TestFontSizeSupport:
    """Verify font-size is applied to inline spans and block paragraphs."""

    # ------------------------------------------------------------------
    # Inline <span> tests
    # ------------------------------------------------------------------

    def test_span_font_size_pt_produces_font_tag_with_size(
        self, styles, available_width
    ):
        """<span style="font-size: 8pt"> emits <font size="8">."""
        parser = _HTMLToFlowablesParser(styles=styles, available_width=available_width)
        open_tag = parser._build_open_tag("span", {"style": "font-size: 8pt"})
        assert 'size="8"' in open_tag
        assert open_tag.startswith("<font")

    def test_span_font_size_px_converts_to_pt(self, styles, available_width):
        """<span style="font-size: 16px"> converts to 12pt (16 * 0.75)."""
        parser = _HTMLToFlowablesParser(styles=styles, available_width=available_width)
        open_tag = parser._build_open_tag("span", {"style": "font-size: 16px"})
        # 16px * 0.75 = 12pt — :g format strips trailing zeros
        assert 'size="12"' in open_tag

    def test_span_color_and_font_size_combined_in_one_font_tag(
        self, styles, available_width
    ):
        """<span style="color: red; font-size: 12pt"> → <font color="red" size="12">."""
        parser = _HTMLToFlowablesParser(styles=styles, available_width=available_width)
        open_tag = parser._build_open_tag(
            "span", {"style": "color: red; font-size: 12pt"}
        )
        assert 'color="red"' in open_tag
        assert 'size="12"' in open_tag
        assert open_tag.startswith("<font")
        # Only one <font tag, not two
        assert open_tag.count("<font") == 1

    def test_span_font_size_only_pushes_true_onto_span_has_font(
        self, styles, available_width
    ):
        """A span with only font-size (no color) still sets _span_has_font True."""
        parser = _HTMLToFlowablesParser(styles=styles, available_width=available_width)
        parser._build_open_tag("span", {"style": "font-size: 10pt"})
        assert parser._span_has_font == [True]

    def test_span_without_font_size_or_color_pushes_false(
        self, styles, available_width
    ):
        """Spans with no style produce no <font> tag and push False."""
        parser = _HTMLToFlowablesParser(styles=styles, available_width=available_width)
        result = parser._build_open_tag("span", {})
        assert result == ""
        assert parser._span_has_font == [False]

    def test_span_font_size_close_tag_emits_close_font(self, styles, available_width):
        """After a span-with-font-size open, the close tag returns </font>."""
        parser = _HTMLToFlowablesParser(styles=styles, available_width=available_width)
        parser._build_open_tag("span", {"style": "font-size: 9pt"})
        close_tag = parser._build_close_tag("span")
        assert close_tag == "</font>"

    def test_span_font_size_full_render_contains_font_markup(
        self, styles, available_width
    ):
        """End-to-end: html_to_flowables with a font-size span produces a Paragraph."""
        html = '<p><span style="font-size: 8pt">small text</span></p>'
        flowables = html_to_flowables(html, styles, available_width)
        paragraphs = [f for f in flowables if isinstance(f, Paragraph)]
        assert len(paragraphs) == 1

    # ------------------------------------------------------------------
    # Block-level <p> / <div> font-size tests
    # ------------------------------------------------------------------

    def test_block_font_size_pt_sets_current_font_size(self, styles, available_width):
        """Parsing <p style="font-size: 18pt"> sets _current_font_size = 18."""
        parser = _HTMLToFlowablesParser(styles=styles, available_width=available_width)
        parser.feed('<p style="font-size: 18pt">text</p>')
        # After the block closes _current_font_size resets to None;
        # check by inspecting the produced paragraph's style instead.
        flowables = parser.flowables
        paras = [f for f in flowables if isinstance(f, Paragraph)]
        assert len(paras) == 1
        assert paras[0].style.fontSize == 18.0

    def test_block_font_size_sets_leading_to_1_2x(self, styles, available_width):
        """Block font-size 18pt also sets leading = 18 * 1.2 = 21.6."""
        parser = _HTMLToFlowablesParser(styles=styles, available_width=available_width)
        parser.feed('<p style="font-size: 18pt">text</p>')
        para = [f for f in parser.flowables if isinstance(f, Paragraph)][0]
        assert abs(para.style.leading - 21.6) < 0.001

    def test_block_font_size_px_converts(self, styles, available_width):
        """<p style="font-size: 24px"> → fontSize = 18pt (24 * 0.75)."""
        parser = _HTMLToFlowablesParser(styles=styles, available_width=available_width)
        parser.feed('<p style="font-size: 24px">text</p>')
        para = [f for f in parser.flowables if isinstance(f, Paragraph)][0]
        assert para.style.fontSize == 18.0

    def test_block_font_size_does_not_mutate_original_style(
        self, styles, available_width
    ):
        """The original body style's fontSize must not change."""
        original_size = styles["body"].fontSize
        html_to_flowables(
            '<p style="font-size: 20pt">text</p>', styles, available_width
        )
        assert styles["body"].fontSize == original_size

    def test_block_font_size_resets_after_block_ends(self, styles, available_width):
        """After </p>, _current_font_size is None so the next paragraph is unaffected."""
        parser = _HTMLToFlowablesParser(styles=styles, available_width=available_width)
        parser.feed('<p style="font-size: 18pt">big</p><p>normal</p>')
        paras = [f for f in parser.flowables if isinstance(f, Paragraph)]
        assert len(paras) == 2
        # First paragraph has overridden size
        assert paras[0].style.fontSize == 18.0
        # Second paragraph uses the original body style size
        assert paras[1].style.fontSize == styles["body"].fontSize

    def test_block_without_font_size_unaffected(self, styles, available_width):
        """A plain <p> without font-size produces a paragraph with the default size."""
        parser = _HTMLToFlowablesParser(styles=styles, available_width=available_width)
        parser.feed("<p>plain paragraph</p>")
        para = [f for f in parser.flowables if isinstance(f, Paragraph)][0]
        assert para.style.fontSize == styles["body"].fontSize


# ---------------------------------------------------------------------------
# Border support: _parse_border and table/cell border rendering
# ---------------------------------------------------------------------------


def _get_line_commands(tbl: Table) -> list:
    """Extract line-drawing commands from a ReportLab Table after layout.

    ReportLab stores grid/line commands in ``_linecmds`` after wrap().
    """
    tbl.wrap(500, 10000)
    return list(tbl._linecmds)


def _get_table_from_html(html: str, styles: dict, width: float) -> Table:
    flowables = html_to_flowables(html, styles, width)
    tables = [f for f in flowables if isinstance(f, Table)]
    assert tables, "Expected at least one Table flowable"
    return tables[0]


class TestBorderSupport:
    """Verify border parsing and application in tables and cells."""

    # ------------------------------------------------------------------
    # _parse_border unit tests
    # ------------------------------------------------------------------

    def test_parse_border_px_solid_named_color(self, styles, available_width):
        """'1px solid black' → (0.75, 'black')."""
        result = _HTMLToFlowablesParser._parse_border("1px solid black")
        assert result is not None
        width_pt, color = result
        assert abs(width_pt - 0.75) < 0.001
        assert color == "black"

    def test_parse_border_pt_solid_hex_color(self, styles, available_width):
        """'2pt solid #ff0000' → (2.0, '#ff0000')."""
        result = _HTMLToFlowablesParser._parse_border("2pt solid #ff0000")
        assert result is not None
        width_pt, color = result
        assert abs(width_pt - 2.0) < 0.001
        assert color == "#ff0000"

    def test_parse_border_none_returns_zero_width(self, styles, available_width):
        """'none' → (0, '')."""
        result = _HTMLToFlowablesParser._parse_border("none")
        assert result == (0, "")

    def test_parse_border_zero_string_returns_zero_width(self, styles, available_width):
        """'0' → (0, '')."""
        result = _HTMLToFlowablesParser._parse_border("0")
        assert result == (0, "")

    def test_parse_border_defaults_color_to_black(self, styles, available_width):
        """'1px solid' (no color) defaults to '#000000'."""
        result = _HTMLToFlowablesParser._parse_border("1px solid")
        assert result is not None
        _, color = result
        assert color == "#000000"

    def test_parse_border_width_only_defaults_color_to_black(
        self, styles, available_width
    ):
        """'2pt' alone defaults to '#000000'."""
        result = _HTMLToFlowablesParser._parse_border("2pt")
        assert result is not None
        width_pt, color = result
        assert abs(width_pt - 2.0) < 0.001
        assert color == "#000000"

    # ------------------------------------------------------------------
    # Table-level border via CSS style attribute
    # ------------------------------------------------------------------

    def test_table_css_border_2px_solid_black_generates_grid(
        self, styles, available_width
    ):
        """<table style="border: 2px solid black"> produces GRID ~1.5pt width."""
        html = '<table style="border: 2px solid black"><tr><td>A</td></tr></table>'
        tbl = _get_table_from_html(html, styles, available_width)
        line_cmds = _get_line_commands(tbl)
        # Look for a GRID command with width close to 1.5pt (2px * 0.75)
        grid_cmds = [cmd for cmd in line_cmds if cmd[0] == "GRID"]
        assert grid_cmds, f"Expected GRID command, got: {line_cmds}"
        grid_width = grid_cmds[0][3]
        assert abs(grid_width - 1.5) < 0.01, (
            f"Expected ~1.5pt grid width, got {grid_width}"
        )

    def test_table_css_border_color_is_applied(self, styles, available_width):
        """<table style="border: 2px solid black"> uses black color for grid."""
        html = '<table style="border: 2px solid black"><tr><td>A</td></tr></table>'
        tbl = _get_table_from_html(html, styles, available_width)
        line_cmds = _get_line_commands(tbl)
        grid_cmds = [cmd for cmd in line_cmds if cmd[0] == "GRID"]
        assert grid_cmds
        grid_color = grid_cmds[0][4]
        assert grid_color == toColor("black"), (
            f"Expected black grid color, got {grid_color}"
        )

    # ------------------------------------------------------------------
    # Table-level border via HTML border attribute
    # ------------------------------------------------------------------

    def test_table_border_attr_1_generates_grid_with_black_color(
        self, styles, available_width
    ):
        """<table border="1"> produces GRID with black color."""
        html = '<table border="1"><tr><td>A</td></tr></table>'
        tbl = _get_table_from_html(html, styles, available_width)
        line_cmds = _get_line_commands(tbl)
        grid_cmds = [cmd for cmd in line_cmds if cmd[0] == "GRID"]
        assert grid_cmds, f"Expected GRID command for border=1, got: {line_cmds}"
        grid_color = grid_cmds[0][4]
        assert grid_color == toColor("#000000"), (
            f"Expected black grid color, got {grid_color}"
        )

    def test_table_border_attr_0_produces_no_grid(self, styles, available_width):
        """<table border="0"> produces NO GRID command."""
        html = '<table border="0"><tr><td>A</td></tr></table>'
        tbl = _get_table_from_html(html, styles, available_width)
        line_cmds = _get_line_commands(tbl)
        grid_cmds = [cmd for cmd in line_cmds if cmd[0] == "GRID"]
        assert not grid_cmds, f"Expected no GRID command for border=0, got: {grid_cmds}"

    # ------------------------------------------------------------------
    # Default behavior (no border attribute)
    # ------------------------------------------------------------------

    def test_default_table_has_light_gray_grid(self, styles, available_width):
        """Table without border attribute still gets the default light gray 0.5pt grid."""
        html = "<table><tr><td>A</td></tr></table>"
        tbl = _get_table_from_html(html, styles, available_width)
        line_cmds = _get_line_commands(tbl)
        grid_cmds = [cmd for cmd in line_cmds if cmd[0] == "GRID"]
        assert grid_cmds, "Expected default GRID command on plain table"
        grid_width = grid_cmds[0][3]
        grid_color = grid_cmds[0][4]
        assert abs(grid_width - 0.5) < 0.001, (
            f"Expected 0.5pt default grid, got {grid_width}"
        )
        assert grid_color == HexColor("#e5e7eb"), (
            f"Expected #e5e7eb default grid color, got {grid_color}"
        )

    # ------------------------------------------------------------------
    # CSS takes precedence over HTML border attribute
    # ------------------------------------------------------------------

    def test_css_border_overrides_html_border_attr(self, styles, available_width):
        """When both style= and border= are present, CSS takes precedence."""
        # CSS says 3px, HTML attr says 1 — CSS should win
        html = (
            '<table border="1" style="border: 3px solid black">'
            "<tr><td>A</td></tr></table>"
        )
        tbl = _get_table_from_html(html, styles, available_width)
        line_cmds = _get_line_commands(tbl)
        grid_cmds = [cmd for cmd in line_cmds if cmd[0] == "GRID"]
        assert grid_cmds
        grid_width = grid_cmds[0][3]
        # 3px * 0.75 = 2.25pt
        assert abs(grid_width - 2.25) < 0.01, (
            f"CSS border should take precedence: expected ~2.25pt, got {grid_width}"
        )

    # ------------------------------------------------------------------
    # Per-cell border: border-bottom
    # ------------------------------------------------------------------

    def test_td_border_bottom_generates_linebelow_command(
        self, styles, available_width
    ):
        """<td style="border-bottom: 1px solid black"> produces LINEBELOW command."""
        html = (
            '<table border="0">'
            '<tr><td style="border-bottom: 1px solid black">Sig</td></tr>'
            "</table>"
        )
        tbl = _get_table_from_html(html, styles, available_width)
        line_cmds = _get_line_commands(tbl)
        linebelow_cmds = [cmd for cmd in line_cmds if cmd[0] == "LINEBELOW"]
        assert linebelow_cmds, (
            f"Expected LINEBELOW command for border-bottom cell, got: {line_cmds}"
        )
        # Should be at row 0, col 0
        assert linebelow_cmds[0][1] == (0, 0), (
            f"Expected LINEBELOW at (0,0), got {linebelow_cmds[0][1]}"
        )

    def test_td_border_bottom_width_converts_from_px(self, styles, available_width):
        """border-bottom: 1px → 0.75pt line width."""
        html = (
            '<table border="0">'
            '<tr><td style="border-bottom: 1px solid black">X</td></tr>'
            "</table>"
        )
        tbl = _get_table_from_html(html, styles, available_width)
        line_cmds = _get_line_commands(tbl)
        linebelow_cmds = [cmd for cmd in line_cmds if cmd[0] == "LINEBELOW"]
        assert linebelow_cmds
        line_width = linebelow_cmds[0][3]
        assert abs(line_width - 0.75) < 0.001, (
            f"Expected 0.75pt line from 1px, got {line_width}"
        )

    # ------------------------------------------------------------------
    # Per-cell border: border none suppresses line
    # ------------------------------------------------------------------

    def test_td_border_none_does_not_generate_line_commands(
        self, styles, available_width
    ):
        """<td style="border: none"> produces no LINE* commands for that cell."""
        html = '<table><tr><td style="border: none">No border</td></tr></table>'
        parser = _HTMLToFlowablesParser(styles=styles, available_width=available_width)
        parser.feed(html)
        # The cell should have borders stored but all with width 0
        cell = parser._table_rows[0][0]
        assert cell.get("borders") is not None
        for side, (bw, _) in cell["borders"].items():
            assert bw == 0, f"Expected 0 width for {side}, got {bw}"

    # ------------------------------------------------------------------
    # Cell metadata: borders key present
    # ------------------------------------------------------------------

    def test_td_without_border_style_has_none_borders(self, styles, available_width):
        """A plain <td> with no style has borders=None in cell metadata."""
        parser = _HTMLToFlowablesParser(styles=styles, available_width=available_width)
        parser.feed("<table><tr><td>Hello</td></tr></table>")
        cell = parser._table_rows[0][0]
        assert cell.get("borders") is None

    def test_td_with_border_bottom_stores_borders_dict(self, styles, available_width):
        """<td style="border-bottom: 2pt solid red"> stores borders dict correctly."""
        parser = _HTMLToFlowablesParser(styles=styles, available_width=available_width)
        parser.feed(
            '<table><tr><td style="border-bottom: 2pt solid red">X</td></tr></table>'
        )
        cell = parser._table_rows[0][0]
        borders = cell.get("borders")
        assert borders is not None
        assert "border-bottom" in borders
        bw, bc = borders["border-bottom"]
        assert abs(bw - 2.0) < 0.001
        assert bc == "red"


# ---------------------------------------------------------------------------
# Width and colspan support
# ---------------------------------------------------------------------------


class TestWidthAndColspan:
    """Verify width and colspan parsing, column width calculation, and SPAN commands."""

    # ------------------------------------------------------------------
    # Cell metadata: width key
    # ------------------------------------------------------------------

    def test_td_html_width_attr_stores_in_metadata(self, styles, available_width):
        """<td width="70%"> stores width="70%" in cell metadata."""
        parser = _make_parser(styles, available_width)
        parser.feed('<table><tr><td width="70%">A</td></tr></table>')
        cell = parser._table_rows[0][0]
        assert cell.get("width") == "70%"

    def test_td_css_width_stores_in_metadata(self, styles, available_width):
        """<td style="width: 200px"> stores width="200px" in cell metadata."""
        parser = _make_parser(styles, available_width)
        parser.feed('<table><tr><td style="width: 200px">A</td></tr></table>')
        cell = parser._table_rows[0][0]
        assert cell.get("width") == "200px"

    def test_td_css_width_overrides_html_attr(self, styles, available_width):
        """CSS width takes precedence over HTML width attribute."""
        parser = _make_parser(styles, available_width)
        parser.feed(
            '<table><tr><td width="50%" style="width: 100px">A</td></tr></table>'
        )
        cell = parser._table_rows[0][0]
        assert cell.get("width") == "100px"

    def test_td_without_width_has_none(self, styles, available_width):
        """<td> without width has width=None in cell metadata."""
        parser = _make_parser(styles, available_width)
        parser.feed("<table><tr><td>A</td></tr></table>")
        cell = parser._table_rows[0][0]
        assert cell.get("width") is None

    # ------------------------------------------------------------------
    # Cell metadata: colspan key
    # ------------------------------------------------------------------

    def test_th_colspan_2_stores_colspan_in_metadata(self, styles, available_width):
        """<th colspan="2"> stores colspan=2 in cell metadata."""
        parser = _make_parser(styles, available_width)
        parser.feed('<table><tr><th colspan="2">Header</th></tr></table>')
        cell = parser._table_rows[0][0]
        assert cell.get("colspan") == 2

    def test_td_colspan_3_stores_colspan_in_metadata(self, styles, available_width):
        """<td colspan="3"> stores colspan=3 in cell metadata."""
        parser = _make_parser(styles, available_width)
        parser.feed('<table><tr><td colspan="3">Span</td></tr></table>')
        cell = parser._table_rows[0][0]
        assert cell.get("colspan") == 3

    def test_td_without_colspan_has_none(self, styles, available_width):
        """<td> without colspan attribute has colspan=None in cell metadata."""
        parser = _make_parser(styles, available_width)
        parser.feed("<table><tr><td>A</td></tr></table>")
        cell = parser._table_rows[0][0]
        assert cell.get("colspan") is None

    def test_td_colspan_1_is_treated_as_no_colspan(self, styles, available_width):
        """<td colspan="1"> is normalized to colspan=None (no span)."""
        parser = _make_parser(styles, available_width)
        parser.feed('<table><tr><td colspan="1">A</td></tr></table>')
        cell = parser._table_rows[0][0]
        assert cell.get("colspan") is None

    def test_invalid_colspan_defaults_to_no_colspan(self, styles, available_width):
        """<td colspan="abc"> falls back to colspan=None."""
        parser = _make_parser(styles, available_width)
        parser.feed('<table><tr><td colspan="abc">A</td></tr></table>')
        cell = parser._table_rows[0][0]
        assert cell.get("colspan") is None

    # ------------------------------------------------------------------
    # Column width calculation: percentage widths
    # ------------------------------------------------------------------

    def test_percentage_width_produces_correct_col_widths(
        self, styles, available_width
    ):
        """<td width="70%"> and <td width="30%"> produce matching colWidths."""
        html = (
            "<table>"
            '<tr><td width="70%">Label</td><td width="30%">Value</td></tr>'
            "</table>"
        )
        flowables = html_to_flowables(html, styles, available_width)
        tables = [f for f in flowables if isinstance(f, Table)]
        assert tables, "Expected a Table flowable"
        tbl = tables[0]
        assert tbl._colWidths is not None
        assert len(tbl._colWidths) == 2
        expected_col0 = available_width * 0.70
        expected_col1 = available_width * 0.30
        assert abs(tbl._colWidths[0] - expected_col0) < 0.01, (
            f"Expected col0={expected_col0:.2f}, got {tbl._colWidths[0]:.2f}"
        )
        assert abs(tbl._colWidths[1] - expected_col1) < 0.01, (
            f"Expected col1={expected_col1:.2f}, got {tbl._colWidths[1]:.2f}"
        )

    def test_px_width_converts_to_points(self, styles, available_width):
        """<td style="width: 200px"> sets column width to 150pt (200 * 0.75)."""
        html = '<table><tr><td style="width: 200px">A</td><td>B</td></tr></table>'
        flowables = html_to_flowables(html, styles, available_width)
        tables = [f for f in flowables if isinstance(f, Table)]
        assert tables
        tbl = tables[0]
        # 200px * 0.75 = 150pt
        assert abs(tbl._colWidths[0] - 150.0) < 0.01, (
            f"Expected 150pt for 200px col, got {tbl._colWidths[0]}"
        )

    def test_mixed_specified_unspecified_widths_distribute_remainder(
        self, styles, available_width
    ):
        """One column with 30% width; remaining two share the leftover 70% equally."""
        html = '<table><tr><td width="30%">A</td><td>B</td><td>C</td></tr></table>'
        flowables = html_to_flowables(html, styles, available_width)
        tables = [f for f in flowables if isinstance(f, Table)]
        assert tables
        tbl = tables[0]
        assert len(tbl._colWidths) == 3
        expected_col0 = available_width * 0.30
        remaining = available_width - expected_col0
        expected_col1 = expected_col2 = remaining / 2
        assert abs(tbl._colWidths[0] - expected_col0) < 0.01
        assert abs(tbl._colWidths[1] - expected_col1) < 0.01
        assert abs(tbl._colWidths[2] - expected_col2) < 0.01

    # ------------------------------------------------------------------
    # Column width calculation: equal split with no widths (regression)
    # ------------------------------------------------------------------

    def test_table_without_width_attrs_uses_equal_columns(
        self, styles, available_width
    ):
        """Table without any width attributes still renders with equal columns."""
        html = "<table><tr><td>A</td><td>B</td><td>C</td></tr></table>"
        flowables = html_to_flowables(html, styles, available_width)
        tables = [f for f in flowables if isinstance(f, Table)]
        assert tables
        tbl = tables[0]
        assert len(tbl._colWidths) == 3
        expected = available_width / 3
        for w in tbl._colWidths:
            assert abs(w - expected) < 0.01, (
                f"Expected equal col width {expected:.2f}, got {w:.2f}"
            )

    # ------------------------------------------------------------------
    # Colspan: SPAN command generation
    # ------------------------------------------------------------------

    def test_colspan_2_generates_span_command(self, styles, available_width):
        """<th colspan="2"> produces a SPAN style command in the table."""
        html = (
            "<table>"
            '<tr><th colspan="2">Wide Header</th></tr>'
            "<tr><td>A</td><td>B</td></tr>"
            "</table>"
        )
        flowables = html_to_flowables(html, styles, available_width)
        tables = [f for f in flowables if isinstance(f, Table)]
        assert tables
        tbl = tables[0]
        # Inspect the style commands stored on the table
        tbl.wrap(500, 10000)
        # After wrap(), ReportLab populates _spanCmds with SPAN entries.
        # We verify that a SPAN from (0,0) to (1,0) was registered.
        span_cmds = list(tbl._spanCmds)
        assert any(cmd[1] == (0, 0) and cmd[2] == (1, 0) for cmd in span_cmds), (
            f"Expected SPAN (0,0)-(1,0), got: {span_cmds}"
        )

    def test_colspan_produces_correct_visual_column_count(
        self, styles, available_width
    ):
        """A row with colspan=2 cell + 1 normal cell produces 3 visual columns total."""
        html = '<table><tr><td colspan="2">Span</td><td>C</td></tr></table>'
        flowables = html_to_flowables(html, styles, available_width)
        tables = [f for f in flowables if isinstance(f, Table)]
        assert tables
        tbl = tables[0]
        # 3 logical columns: [span(2), C]
        assert len(tbl._colWidths) == 3

    def test_colspan_cell_with_bg_color_covers_spanned_columns(
        self, styles, available_width
    ):
        """A colspan cell with bg_color applies the color to all spanned visual columns."""
        html = (
            "<table>"
            '<tr><td colspan="2" style="background-color: #ff0000">Span</td>'
            "<td>C</td></tr>"
            "</table>"
        )
        flowables = html_to_flowables(html, styles, available_width)
        tables = [f for f in flowables if isinstance(f, Table)]
        assert tables
        tbl = tables[0]
        bg_cmds = _get_bg_commands(tbl)
        # Both col=0 and col=1 at row=0 should have the red background
        from reportlab.lib.colors import toColor as _toColor

        red = _toColor("#ff0000")
        assert any(
            cmd[1] == (0, 0) and cmd[2] == (0, 0) and cmd[3] == red for cmd in bg_cmds
        ), f"Expected red bg at (0,0), got: {bg_cmds}"
        assert any(
            cmd[1] == (1, 0) and cmd[2] == (1, 0) and cmd[3] == red for cmd in bg_cmds
        ), f"Expected red bg at (1,0), got: {bg_cmds}"

    # ------------------------------------------------------------------
    # Regression: plain table still works with no width/colspan attrs
    # ------------------------------------------------------------------

    def test_plain_table_no_width_no_colspan_renders_without_error(
        self, styles, available_width
    ):
        """Plain tables without width or colspan still render correctly."""
        html = (
            "<table>"
            "<tr><th>Name</th><th>Age</th><th>City</th></tr>"
            "<tr><td>Alice</td><td>30</td><td>NYC</td></tr>"
            "<tr><td>Bob</td><td>25</td><td>LA</td></tr>"
            "</table>"
        )
        flowables = html_to_flowables(html, styles, available_width)
        tables = [f for f in flowables if isinstance(f, Table)]
        assert len(tables) == 1
        tbl = tables[0]
        # Should be 3 equal-width columns
        assert len(tbl._colWidths) == 3
        expected = available_width / 3
        for w in tbl._colWidths:
            assert abs(w - expected) < 0.01


# ---------------------------------------------------------------------------
# Padding support
# ---------------------------------------------------------------------------


class TestPaddingSupport:
    """Verify _parse_padding() and padding application on table cells."""

    # ------------------------------------------------------------------
    # _parse_padding unit tests
    # ------------------------------------------------------------------

    def test_parse_padding_shorthand_1_value_all_sides(
        self, styles, available_width
    ):
        """padding: 12px → all sides = 9pt (12 * 0.75)."""
        result = _HTMLToFlowablesParser._parse_padding("padding: 12px")
        assert result is not None
        assert abs(result["top"] - 9.0) < 0.001
        assert abs(result["right"] - 9.0) < 0.001
        assert abs(result["bottom"] - 9.0) < 0.001
        assert abs(result["left"] - 9.0) < 0.001

    def test_parse_padding_shorthand_2_values_top_bottom_left_right(
        self, styles, available_width
    ):
        """padding: 4px 8px → top/bottom=3pt, left/right=6pt."""
        result = _HTMLToFlowablesParser._parse_padding("padding: 4px 8px")
        assert result is not None
        assert abs(result["top"] - 3.0) < 0.001
        assert abs(result["bottom"] - 3.0) < 0.001
        assert abs(result["right"] - 6.0) < 0.001
        assert abs(result["left"] - 6.0) < 0.001

    def test_parse_padding_shorthand_4_values(self, styles, available_width):
        """padding: 1px 2px 3px 4px → top=0.75, right=1.5, bottom=2.25, left=3."""
        result = _HTMLToFlowablesParser._parse_padding("padding: 1px 2px 3px 4px")
        assert result is not None
        assert abs(result["top"] - 0.75) < 0.001
        assert abs(result["right"] - 1.5) < 0.001
        assert abs(result["bottom"] - 2.25) < 0.001
        assert abs(result["left"] - 3.0) < 0.001

    def test_parse_padding_individual_left_only(self, styles, available_width):
        """padding-left: 20px → only 'left' key = 15pt."""
        result = _HTMLToFlowablesParser._parse_padding("padding-left: 20px")
        assert result is not None
        assert "left" in result
        assert abs(result["left"] - 15.0) < 0.001
        # Other sides should not be present
        assert "top" not in result
        assert "right" not in result
        assert "bottom" not in result

    def test_parse_padding_no_padding_returns_none(self, styles, available_width):
        """A style string without any padding property returns None."""
        result = _HTMLToFlowablesParser._parse_padding("color: red")
        assert result is None

    def test_parse_padding_empty_string_returns_none(self, styles, available_width):
        """An empty style string returns None."""
        result = _HTMLToFlowablesParser._parse_padding("")
        assert result is None

    # ------------------------------------------------------------------
    # Cell metadata: padding key stored
    # ------------------------------------------------------------------

    def test_td_with_padding_shorthand_stores_padding_in_metadata(
        self, styles, available_width
    ):
        """<td style="padding: 12px"> stores padding dict in cell metadata."""
        parser = _make_parser(styles, available_width)
        parser.feed('<table><tr><td style="padding: 12px">A</td></tr></table>')
        cell = parser._table_rows[0][0]
        padding = cell.get("padding")
        assert padding is not None
        assert abs(padding["top"] - 9.0) < 0.001
        assert abs(padding["right"] - 9.0) < 0.001
        assert abs(padding["bottom"] - 9.0) < 0.001
        assert abs(padding["left"] - 9.0) < 0.001

    def test_td_with_padding_left_only_stores_only_left(
        self, styles, available_width
    ):
        """<td style="padding-left: 20px"> stores only 'left' in padding dict."""
        parser = _make_parser(styles, available_width)
        parser.feed(
            '<table><tr><td style="padding-left: 20px">A</td></tr></table>'
        )
        cell = parser._table_rows[0][0]
        padding = cell.get("padding")
        assert padding is not None
        assert "left" in padding
        assert abs(padding["left"] - 15.0) < 0.001
        assert "top" not in padding
        assert "right" not in padding
        assert "bottom" not in padding

    def test_td_without_padding_has_none_in_metadata(self, styles, available_width):
        """A plain <td> without padding style has padding=None in cell metadata."""
        parser = _make_parser(styles, available_width)
        parser.feed("<table><tr><td>Hello</td></tr></table>")
        cell = parser._table_rows[0][0]
        assert cell.get("padding") is None

    # ------------------------------------------------------------------
    # End-to-end: padding values applied via _cellStyles after setStyle
    # ------------------------------------------------------------------

    def test_padded_cell_produces_toppadding_in_cell_styles(
        self, styles, available_width
    ):
        """<td style="padding: 12px"> sets topPadding=9 on cell (0,0)."""
        html = '<table><tr><td style="padding: 12px">A</td></tr></table>'
        flowables = html_to_flowables(html, styles, available_width)
        tables = [f for f in flowables if isinstance(f, Table)]
        assert tables
        tbl = tables[0]
        # _cellStyles[row][col] is populated after setStyle()
        cell_style = tbl._cellStyles[0][0]
        assert abs(cell_style.topPadding - 9.0) < 0.001, (
            f"Expected topPadding=9pt, got {cell_style.topPadding}"
        )

    def test_padded_cell_produces_bottompadding_in_cell_styles(
        self, styles, available_width
    ):
        """<td style="padding: 12px"> sets bottomPadding=9 on cell (0,0)."""
        html = '<table><tr><td style="padding: 12px">A</td></tr></table>'
        flowables = html_to_flowables(html, styles, available_width)
        tables = [f for f in flowables if isinstance(f, Table)]
        assert tables
        tbl = tables[0]
        cell_style = tbl._cellStyles[0][0]
        assert abs(cell_style.bottomPadding - 9.0) < 0.001, (
            f"Expected bottomPadding=9pt, got {cell_style.bottomPadding}"
        )

    def test_padding_left_only_sets_leftpadding_keeps_default_toppadding(
        self, styles, available_width
    ):
        """<td style="padding-left: 20px"> sets leftPadding=15, keeps topPadding=4."""
        html = '<table><tr><td style="padding-left: 20px">A</td></tr></table>'
        flowables = html_to_flowables(html, styles, available_width)
        tables = [f for f in flowables if isinstance(f, Table)]
        assert tables
        tbl = tables[0]
        cell_style = tbl._cellStyles[0][0]
        assert abs(cell_style.leftPadding - 15.0) < 0.001, (
            f"Expected leftPadding=15pt from 20px, got {cell_style.leftPadding}"
        )
        # Top padding should remain at the default (4)
        assert abs(cell_style.topPadding - 4.0) < 0.001, (
            f"Expected topPadding=4 (default), got {cell_style.topPadding}"
        )

    def test_unpadded_cells_keep_default_padding(self, styles, available_width):
        """Cells without explicit padding retain the global defaults (top=4, left=6)."""
        html = "<table><tr><td>A</td></tr></table>"
        flowables = html_to_flowables(html, styles, available_width)
        tables = [f for f in flowables if isinstance(f, Table)]
        assert tables
        tbl = tables[0]
        cell_style = tbl._cellStyles[0][0]
        assert abs(cell_style.topPadding - 4.0) < 0.001, (
            f"Expected default topPadding=4, got {cell_style.topPadding}"
        )
        assert abs(cell_style.bottomPadding - 4.0) < 0.001
        assert abs(cell_style.leftPadding - 6.0) < 0.001
        assert abs(cell_style.rightPadding - 6.0) < 0.001

    def test_colspan_padded_cell_applies_to_all_spanned_columns(
        self, styles, available_width
    ):
        """<td colspan="2" style="padding: 8px"> applies padding to col 0 and col 1."""
        html = (
            "<table>"
            '<tr><td colspan="2" style="padding: 8px">Span</td><td>C</td></tr>'
            "</table>"
        )
        flowables = html_to_flowables(html, styles, available_width)
        tables = [f for f in flowables if isinstance(f, Table)]
        assert tables
        tbl = tables[0]
        expected_pt = 8 * 0.75  # 6pt
        # Both col 0 and col 1 (the spanned columns) should have topPadding overridden
        cell_style_col0 = tbl._cellStyles[0][0]
        cell_style_col1 = tbl._cellStyles[0][1]
        assert abs(cell_style_col0.topPadding - expected_pt) < 0.001, (
            f"Expected topPadding={expected_pt} for col 0, got {cell_style_col0.topPadding}"
        )
        assert abs(cell_style_col1.topPadding - expected_pt) < 0.001, (
            f"Expected topPadding={expected_pt} for col 1, got {cell_style_col1.topPadding}"
        )
