"""Tests for _expand_repeat_blocks() repeatable field group expansion."""

from src.api.v1.endpoints.public import (
    _compile_esign_html_public,
    _expand_repeat_blocks,
)


class TestExpandRepeatBlocks:
    """Unit tests for HTML REPEAT block expansion."""

    def test_basic_expansion_two_rows(self):
        """Two rows expand correctly with INDEX and ROW_NUM replaced."""
        html = """<table>
<!-- REPEAT:accidents -->
<tr><td>ROW_NUM</td><td>{{accidents__INDEX__date}}</td><td>{{accidents__INDEX__location}}</td></tr>
<!-- END:accidents -->
</table>"""
        values = {
            "accidents__count": "2",
            "accidents__0__date": "2024-01-15",
            "accidents__0__location": "I-95",
            "accidents__1__date": "2024-03-20",
            "accidents__1__location": "Hwy 40",
        }
        result = _expand_repeat_blocks(html, values)
        assert "accidents__0__date" in result
        assert "accidents__1__date" in result
        assert "INDEX" not in result
        assert result.count("<tr>") == 2
        # ROW_NUM replaced with 1-based numbers
        assert ">1<" in result
        assert ">2<" in result

    def test_zero_rows_removes_block(self):
        """Block is completely removed when count is 0."""
        html = """<table>
<thead><tr><th>Date</th></tr></thead>
<tbody>
<!-- REPEAT:items -->
<tr><td>{{items__INDEX__date}}</td></tr>
<!-- END:items -->
</tbody>
</table>"""
        values = {"items__count": "0"}
        result = _expand_repeat_blocks(html, values)
        assert "items__" not in result
        assert "<thead>" in result  # Surrounding HTML preserved
        assert "<tbody>" in result

    def test_missing_count_treated_as_zero(self):
        """When count key is missing, block is removed."""
        html = """<!-- REPEAT:foo -->
<p>{{foo__INDEX__bar}}</p>
<!-- END:foo -->"""
        result = _expand_repeat_blocks(html, {})
        assert result.strip() == ""

    def test_no_repeat_blocks_passthrough(self):
        """HTML without REPEAT blocks passes through unchanged."""
        html = "<p>{{field_name}}</p><div>Hello</div>"
        result = _expand_repeat_blocks(html, {"field_name": "test"})
        assert result == html  # Unchanged

    def test_multiple_groups(self):
        """Multiple REPEAT groups in same HTML expand independently."""
        html = """<!-- REPEAT:a -->
<p>{{a__INDEX__x}}</p>
<!-- END:a -->
<!-- REPEAT:b -->
<p>{{b__INDEX__y}}</p>
<!-- END:b -->"""
        values = {"a__count": "2", "b__count": "1"}
        result = _expand_repeat_blocks(html, values)
        assert result.count("a__0__x") == 1
        assert result.count("a__1__x") == 1
        assert result.count("b__0__y") == 1
        assert "b__1__y" not in result

    def test_invalid_count_treated_as_zero(self):
        """Non-numeric count is treated as 0."""
        html = """<!-- REPEAT:g -->
<p>row</p>
<!-- END:g -->"""
        values = {"g__count": "abc"}
        result = _expand_repeat_blocks(html, values)
        assert "row" not in result


class TestCompileHtmlWithRepeatableFields:
    """End-to-end tests for _compile_esign_html_public with repeatable groups."""

    def test_regular_and_repeatable_fields_together(self):
        """Regular fields and repeatable groups compile correctly together."""
        html = """<h1>{{title}}</h1>
<table>
<!-- REPEAT:items -->
<tr><td>{{items__INDEX__name}}</td><td>{{items__INDEX__qty}}</td></tr>
<!-- END:items -->
</table>
<p>{{footer}}</p>"""

        values = {
            "title": "Order Form",
            "footer": "Thank you",
            "items__count": "2",
            "items__0__name": "Widget",
            "items__0__qty": "5",
            "items__1__name": "Gadget",
            "items__1__qty": "3",
        }

        result = _compile_esign_html_public(html, values)
        assert "Order Form" in result
        assert "Thank you" in result
        assert "Widget" in result
        assert "Gadget" in result
        assert "5" in result
        assert "3" in result
        assert "INDEX" not in result
        assert "{{" not in result

    def test_repeatable_with_unfilled_leaves_blank_by_default(self):
        """Unfilled repeatable sub-fields stay blank (no label-as-value leakage)."""
        html = """<!-- REPEAT:accidents -->
<tr><td>{{accidents__INDEX__date}}</td><td>{{accidents__INDEX__location}}</td></tr>
<!-- END:accidents -->"""

        fields_definition = {
            "sections": [
                {
                    "id": "s1",
                    "title": "Section 1",
                    "fields": [
                        {
                            "id": "accidents",
                            "type": "repeatable_group",
                            "label": "Accidents",
                            "fields": [
                                {"id": "date", "label": "Date", "type": "date"},
                                {"id": "location", "label": "Location", "type": "text"},
                            ],
                        }
                    ],
                }
            ]
        }

        # Only fill the date field; location is intentionally omitted
        values = {
            "accidents__count": "1",
            "accidents__0__date": "2024-01-15",
        }

        result = _compile_esign_html_public(html, values, fields_definition)
        assert "01/15/2024" in result  # date sub-field typed via nested lookup
        assert "Accidents  0  Location" not in result
        assert "{{" not in result

    def test_repeatable_with_unfilled_can_opt_into_label_fallback(self):
        """Opt-in label fallback still works for authoring/debug previews."""
        html = """<!-- REPEAT:accidents -->
<tr><td>{{accidents__INDEX__date}}</td><td>{{accidents__INDEX__location}}</td></tr>
<!-- END:accidents -->"""

        fields_definition = {
            "sections": [
                {
                    "id": "s1",
                    "title": "Section 1",
                    "fields": [
                        {
                            "id": "accidents",
                            "type": "repeatable_group",
                            "label": "Accidents",
                            "fields": [
                                {"id": "date", "label": "Date", "type": "date"},
                                {"id": "location", "label": "Location", "type": "text"},
                            ],
                        }
                    ],
                }
            ]
        }

        values = {
            "accidents__count": "1",
            "accidents__0__date": "2024-01-15",
        }

        result = _compile_esign_html_public(
            html, values, fields_definition, use_label_fallback=True
        )
        assert "01/15/2024" in result
        # Indexed key is not in label_lookup, so format_field_label is used
        assert "Accidents  0  Location" in result
        assert "{{" not in result

    def test_zero_rows_with_regular_fields(self):
        """Zero-row repeatable group is removed while regular fields still render."""
        html = """<p>Name: {{name}}</p>
<!-- REPEAT:refs -->
<p>Ref: {{refs__INDEX__phone}}</p>
<!-- END:refs -->
<p>Done</p>"""

        values = {"name": "John", "refs__count": "0"}
        result = _compile_esign_html_public(html, values)
        assert "John" in result
        assert "Done" in result
        # The entire REPEAT block is removed when count is 0
        assert "Ref:" not in result

    def test_checkbox_in_repeatable_group_renders_yes_no(self):
        """Checkbox sub-fields in repeatable groups render Yes/No via nested type lookup."""
        html = """<!-- REPEAT:items -->
<p>{{items__INDEX__approved}}</p>
<!-- END:items -->"""

        fields_definition = {
            "sections": [
                {
                    "id": "s1",
                    "title": "Section",
                    "fields": [
                        {
                            "id": "items",
                            "type": "repeatable_group",
                            "label": "Items",
                            "fields": [
                                {
                                    "id": "approved",
                                    "label": "Approved",
                                    "type": "checkbox",
                                },
                            ],
                        }
                    ],
                }
            ]
        }

        values = {
            "items__count": "2",
            "items__0__approved": "true",
            "items__1__approved": "false",
        }

        result = _compile_esign_html_public(html, values, fields_definition)
        assert "Yes" in result
        assert "No" in result
        assert "true" not in result
        assert "false" not in result
        assert "{{" not in result


class TestRepeatBlockEdgeCases:
    """Edge cases for repeat block expansion."""

    def test_nested_html_in_repeat_block(self):
        """Complex HTML with nested tags inside REPEAT block is preserved."""
        html = """<!-- REPEAT:accidents -->
<div class="row">
  <div class="col"><span>{{accidents__INDEX__date}}</span></div>
  <div class="col"><span>{{accidents__INDEX__location}}</span></div>
</div>
<!-- END:accidents -->"""
        values = {
            "accidents__count": "1",
            "accidents__0__date": "2024-01-15",
            "accidents__0__location": "NC",
        }
        result = _expand_repeat_blocks(html, values)
        assert 'class="row"' in result
        assert "accidents__0__date" in result
        assert "accidents__0__location" in result
        assert "INDEX" not in result

    def test_row_num_replacement(self):
        """ROW_NUM is replaced with the 1-based row number for each copy."""
        html = """<!-- REPEAT:items -->
<td>ROW_NUM. {{items__INDEX__name}}</td>
<!-- END:items -->"""
        values = {"items__count": "3"}
        result = _expand_repeat_blocks(html, values)
        assert "1." in result
        assert "2." in result
        assert "3." in result
        assert "ROW_NUM" not in result

    def test_large_count_expands_all_rows(self):
        """A large count value expands without error and produces the correct row count."""
        html = """<!-- REPEAT:x -->
<p>{{x__INDEX__v}}</p>
<!-- END:x -->"""
        values = {"x__count": "50"}
        result = _expand_repeat_blocks(html, values)
        assert result.count("<p>") == 50

    def test_negative_count_treated_as_zero(self):
        """Negative count produces no rows (treated same as zero)."""
        html = """<!-- REPEAT:g -->row<!-- END:g -->"""
        values = {"g__count": "-3"}
        result = _expand_repeat_blocks(html, values)
        assert "row" not in result
