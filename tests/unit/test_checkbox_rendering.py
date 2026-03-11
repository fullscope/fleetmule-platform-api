"""
Unit tests for checkbox field rendering helpers in the esign endpoint.
"""
import pytest

from src.api.v1.endpoints.esign import _build_sample_values, _normalize_checkbox_value


class TestNormalizeCheckboxValue:
    """Tests for _normalize_checkbox_value()."""

    def test_true_bool_returns_checked(self):
        assert _normalize_checkbox_value(True) == "[X]"

    def test_false_bool_returns_unchecked(self):
        assert _normalize_checkbox_value(False) == "[ ]"

    def test_none_returns_unchecked(self):
        assert _normalize_checkbox_value(None) == "[ ]"

    def test_empty_string_returns_unchecked(self):
        assert _normalize_checkbox_value("") == "[ ]"

    def test_yes_string_returns_checked(self):
        assert _normalize_checkbox_value("yes") == "[X]"

    def test_yes_uppercase_returns_checked(self):
        assert _normalize_checkbox_value("YES") == "[X]"

    def test_no_string_returns_unchecked(self):
        assert _normalize_checkbox_value("no") == "[ ]"

    def test_true_string_returns_checked(self):
        assert _normalize_checkbox_value("true") == "[X]"

    def test_false_string_returns_unchecked(self):
        assert _normalize_checkbox_value("false") == "[ ]"

    def test_one_string_returns_checked(self):
        assert _normalize_checkbox_value("1") == "[X]"

    def test_zero_string_returns_unchecked(self):
        assert _normalize_checkbox_value("0") == "[ ]"

    def test_on_string_returns_checked(self):
        assert _normalize_checkbox_value("on") == "[X]"

    def test_off_string_returns_unchecked(self):
        assert _normalize_checkbox_value("off") == "[ ]"

    def test_x_string_returns_checked(self):
        assert _normalize_checkbox_value("x") == "[X]"

    def test_bracket_x_lowercase_returns_checked(self):
        assert _normalize_checkbox_value("[x]") == "[X]"

    def test_bracket_x_uppercase_returns_checked(self):
        assert _normalize_checkbox_value("[X]") == "[X]"

    def test_bracket_space_returns_unchecked(self):
        assert _normalize_checkbox_value("[ ]") == "[ ]"

    def test_whitespace_around_value_is_stripped(self):
        assert _normalize_checkbox_value("  yes  ") == "[X]"

    def test_unknown_string_returns_unchecked(self):
        assert _normalize_checkbox_value("maybe") == "[ ]"


class TestBuildSampleValues:
    """Tests for _build_sample_values() with checkbox fields."""

    def test_checkbox_field_renders_as_checked_bracket(self):
        fields_definition = {
            "sections": [
                {
                    "fields": [
                        {"id": "agree", "type": "checkbox", "label": "I agree"}
                    ]
                }
            ]
        }
        result = _build_sample_values(fields_definition)
        assert result["agree"] == "[X]"

    def test_date_field_renders_as_sample_date(self):
        fields_definition = {
            "sections": [
                {
                    "fields": [
                        {"id": "hire_date", "type": "date", "label": "Hire Date"}
                    ]
                }
            ]
        }
        result = _build_sample_values(fields_definition)
        assert result["hire_date"] == "03/07/2026"

    def test_signature_field_renders_as_html_signature(self):
        fields_definition = {
            "sections": [
                {
                    "fields": [
                        {
                            "id": "driver_sig",
                            "type": "signature",
                            "label": "Driver Signature",
                        }
                    ]
                }
            ]
        }
        result = _build_sample_values(fields_definition)
        assert "<hr/>" in result["driver_sig"]
        assert "Driver Signature" in result["driver_sig"]

    def test_text_field_renders_as_label(self):
        fields_definition = {
            "sections": [
                {
                    "fields": [
                        {"id": "full_name", "type": "text", "label": "Full Name"}
                    ]
                }
            ]
        }
        result = _build_sample_values(fields_definition)
        assert result["full_name"] == "Full Name"

    def test_unknown_type_falls_back_to_label(self):
        fields_definition = {
            "sections": [
                {
                    "fields": [
                        {"id": "my_field", "type": "custom", "label": "My Field"}
                    ]
                }
            ]
        }
        result = _build_sample_values(fields_definition)
        assert result["my_field"] == "My Field"

    def test_multiple_field_types_in_one_section(self):
        fields_definition = {
            "sections": [
                {
                    "fields": [
                        {"id": "name", "type": "text", "label": "Name"},
                        {"id": "dob", "type": "date", "label": "DOB"},
                        {"id": "consent", "type": "checkbox", "label": "Consent"},
                        {"id": "sig", "type": "signature", "label": "Signature"},
                    ]
                }
            ]
        }
        result = _build_sample_values(fields_definition)
        assert result["name"] == "Name"
        assert result["dob"] == "03/07/2026"
        assert result["consent"] == "[X]"
        assert "<hr/>" in result["sig"]

    def test_empty_fields_definition_returns_empty_dict(self):
        assert _build_sample_values(None) == {}
        assert _build_sample_values({}) == {}
