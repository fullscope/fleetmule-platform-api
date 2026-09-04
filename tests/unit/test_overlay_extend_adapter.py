"""Unit tests for src/services/overlay_extend_adapter.py.

The fixture below mirrors the shape of a real ``/detect_form`` response
(verified live 2026-09-04), trimmed to one example of each field type plus an
``unknown``. No network, no API key.
"""

import pytest

from src.services.extend_ai_client import FormDetectionRun
from src.services.overlay_ai_service import (
    PageRender,
    normalize_detected_overlay,
    pixel_bbox_to_pdf_bottom_left,
)
from src.services.overlay_extend_adapter import (
    extend_run_to_detected_overlay,
    humanize_field_id,
    sanitize_field_id,
)

# US Letter, MediaBox == CropBox.
LETTER_GEOMETRY = [
    {"width": 612.0, "height": 792.0, "origin_x": 0.0, "origin_y": 0.0},
    {"width": 612.0, "height": 792.0, "origin_x": 0.0, "origin_y": 0.0},
]


def _bbox(top, left, right, bottom):
    return {"top": top, "left": left, "right": right, "bottom": bottom}


def _run(properties: dict, *, page_count: int = 2) -> FormDetectionRun:
    return FormDetectionRun.model_validate(
        {
            "object": "form_detection_run",
            "id": "sgr_test",
            "status": "PROCESSED",
            "file": {"id": "file_test", "metadata": {"pageCount": page_count}},
            "metrics": {"pageCount": page_count},
            "output": {
                "schema": {"type": "object", "properties": properties},
                "annotatedSchema": {"type": "object", "properties": {}},
            },
        }
    )


FULL_PROPERTIES = {
    "driver_full_name_1": {
        "type": ["string", "null"],
        "description": "Enter the driver's full name.",
        "extend_edit:field_type": "text",
        "extend_edit:page_index": 0,
        # bottom 350.26 on a 792pt page => y_bl 441.74
        "extend_edit:bbox": _bbox(top=330.26, left=100.0, right=400.0, bottom=350.26),
    },
    "license_class": {
        "type": ["string", "null"],
        "extend_edit:field_type": "text",
        "extend_edit:page_index": 0,
        "extend_edit:bbox": _bbox(top=400.0, left=100.0, right=140.0, bottom=418.0),
        "extend_edit:text_edit_options": {"combing": True, "maxLength": 3},
    },
    "overall_evaluation_fail": {
        "type": ["boolean", "null"],
        "extend_edit:field_type": "checkbox",
        "extend_edit:page_index": 1,
        "extend_edit:bbox": _bbox(top=595.24, left=139.66, right=155.93, bottom=614.97),
    },
    "examiner_signature_1": {
        "type": ["string", "null"],
        "description": "Examiner signature.",
        "extend_edit:field_type": "signature",
        "extend_edit:page_index": 1,
        "extend_edit:bbox": _bbox(top=600.0, left=352.54, right=497.76, bottom=640.0),
    },
    "preferred_contact": {
        "type": ["string", "null"],
        "description": "How to reach the driver.",
        "extend_edit:field_type": "dropdown",
        "extend_edit:page_index": 0,
        "enum": ["Phone", "Email"],
        "extend_edit:bbox": _bbox(top=450.0, left=100.0, right=260.0, bottom=468.0),
    },
    "mystery_widget": {
        "type": ["string", "null"],
        "extend_edit:field_type": "unknown",
        "extend_edit:page_index": 0,
        "extend_edit:bbox": _bbox(top=500.0, left=100.0, right=200.0, bottom=520.0),
    },
}


class TestFieldTypeMapping:
    @pytest.fixture
    def converted(self):
        return extend_run_to_detected_overlay(_run(FULL_PROPERTIES), LETTER_GEOMETRY)

    def test_routes_each_type_to_its_section(self, converted):
        detected, _ = converted
        # dropdown lands in fields alongside the two text fields
        assert set(detected.fields) == {
            "driver_full_name_1",
            "license_class",
            "preferred_contact",
        }
        assert set(detected.checkboxes) == {"overall_evaluation_fail"}
        assert set(detected.signatures) == {"examiner_signature_1"}

    def test_unknown_field_type_is_skipped(self, converted):
        detected, stats = converted
        all_ids = {*detected.fields, *detected.checkboxes, *detected.signatures}
        assert "mystery_widget" not in all_ids
        assert stats.dropped_unknown == 1

    def test_stats_count_each_section(self, converted):
        _, stats = converted
        assert stats.text == 3
        assert stats.checkboxes == 1
        assert stats.signatures == 1
        assert stats.by_type["text"] == 2
        assert stats.by_type["signature"] == 1

    def test_page_index_is_preserved_zero_based(self, converted):
        detected, _ = converted
        assert detected.fields["driver_full_name_1"].page == 0
        assert detected.signatures["examiner_signature_1"].page == 1
        assert detected.page_count == 2

    def test_description_preserved_and_label_seeded(self, converted):
        detected, _ = converted
        name_field = detected.fields["driver_full_name_1"]
        assert name_field.description == "Enter the driver's full name."
        assert name_field.label == "Driver Full Name 1"
        # placeholder stays for the Claude semantic pass (ticket 2/3)
        assert name_field.placeholder is None

    def test_dropdown_options_appended_to_description(self, converted):
        detected, _ = converted
        assert detected.fields["preferred_contact"].description == (
            "How to reach the driver. Options: Phone, Email"
        )


class TestCoordinateConversion:
    """Output is top-left, 1 unit == 1 PDF point, CropBox-relative."""

    def test_bbox_becomes_top_left_point_rect(self):
        detected, _ = extend_run_to_detected_overlay(
            _run(FULL_PROPERTIES), LETTER_GEOMETRY
        )
        field = detected.fields["driver_full_name_1"]
        assert field.x == pytest.approx(100.0)
        assert field.y == pytest.approx(330.26)
        assert field.width == pytest.approx(300.0)
        assert field.height == pytest.approx(20.0)

    def test_y_flip_matches_page_height_minus_bottom(self):
        """bottom 350.26 on a 792pt page -> y_bl 441.74."""
        detected, _ = extend_run_to_detected_overlay(
            _run(FULL_PROPERTIES), LETTER_GEOMETRY
        )
        field = detected.fields["driver_full_name_1"]

        _, pdf_y, _, _ = pixel_bbox_to_pdf_bottom_left(
            field.x,
            field.y,
            field.width,
            field.height,
            page_width_pt=612.0,
            page_height_pt=792.0,
            # 1 px == 1 pt is exactly what makes this a pure flip.
            image_width_px=612,
            image_height_px=792,
        )
        assert pdf_y == pytest.approx(792.0 - 350.26)
        assert pdf_y == pytest.approx(441.74)

    def test_normalize_detected_overlay_consumes_the_output_unchanged(self):
        """Ticket 2/3's reuse path: 72-DPI PageRenders, no normaliser change."""
        detected, _ = extend_run_to_detected_overlay(
            _run(FULL_PROPERTIES), LETTER_GEOMETRY
        )
        renders = [
            PageRender(
                page_index=index,
                image_png=b"",
                width_px=round(geom["width"]),
                height_px=round(geom["height"]),
                width_pt=geom["width"],
                height_pt=geom["height"],
                dpi=72,
            )
            for index, geom in enumerate(LETTER_GEOMETRY)
        ]

        overlay_config, meta = normalize_detected_overlay(
            detected, renders, page_geometries=LETTER_GEOMETRY
        )

        assert overlay_config["page_count"] == 2
        signature = overlay_config["signatures"]["examiner_signature_1"]
        assert signature["page"] == 1
        assert signature["x"] == pytest.approx(352.54, abs=0.01)
        # 792 - 640 = 152; the signature keeps its 40pt height (>= the 36pt min)
        assert signature["y"] == pytest.approx(152.0, abs=0.01)
        assert signature["height"] == pytest.approx(40.0, abs=0.01)
        # No raster is supplied, so ink-snapping correctly no-ops.
        assert meta["geometry_snap"]["max_dx"] == 0

    def test_cropbox_origin_x_is_subtracted(self):
        """A CropBox inset from the MediaBox shifts x by origin_x."""
        geometry = [
            {"width": 612.0, "height": 792.0, "origin_x": 7.92, "origin_y": 5.0},
        ]
        properties = {
            "shifted": {
                "extend_edit:field_type": "text",
                "extend_edit:page_index": 0,
                "extend_edit:bbox": _bbox(
                    top=100.0, left=107.92, right=207.92, bottom=120.0
                ),
            }
        }
        detected, _ = extend_run_to_detected_overlay(_run(properties), geometry)
        field = detected.fields["shifted"]
        assert field.x == pytest.approx(100.0)
        assert field.width == pytest.approx(100.0)
        # origin_y is a *bottom-left* inset and must NOT be applied to a
        # top-left y — doing so is only correct on a symmetric crop.
        assert field.y == pytest.approx(100.0)

    def test_explicit_origin_y_top_shifts_y(self):
        """Callers that know the true top inset can supply origin_y_top."""
        geometry = [
            {
                "width": 612.0,
                "height": 792.0,
                "origin_x": 0.0,
                "origin_y": 5.0,
                "origin_y_top": 12.0,
            },
        ]
        properties = {
            "shifted": {
                "extend_edit:field_type": "text",
                "extend_edit:page_index": 0,
                "extend_edit:bbox": _bbox(
                    top=112.0, left=100.0, right=200.0, bottom=132.0
                ),
            }
        }
        detected, _ = extend_run_to_detected_overlay(_run(properties), geometry)
        assert detected.fields["shifted"].y == pytest.approx(100.0)

    def test_boxes_are_clamped_to_page_bounds(self):
        properties = {
            "overhang": {
                "extend_edit:field_type": "text",
                "extend_edit:page_index": 0,
                # Runs 100pt past the right edge and 50pt past the bottom.
                "extend_edit:bbox": _bbox(
                    top=760.0, left=500.0, right=712.0, bottom=842.0
                ),
            }
        }
        detected, stats = extend_run_to_detected_overlay(
            _run(properties),
            [{"width": 612.0, "height": 792.0, "origin_x": 0.0, "origin_y": 0.0}],
        )
        field = detected.fields["overhang"]
        assert field.x + field.width == pytest.approx(612.0)
        assert field.y + field.height == pytest.approx(792.0)
        assert stats.clamped == 1

    def test_zero_area_box_is_dropped_with_a_counter(self):
        properties = {
            "collapsed": {
                "extend_edit:field_type": "text",
                "extend_edit:page_index": 0,
                "extend_edit:bbox": _bbox(
                    top=100.0, left=200.0, right=200.0, bottom=120.0
                ),
            },
            "offpage": {
                "extend_edit:field_type": "checkbox",
                "extend_edit:page_index": 0,
                # Entirely past the right edge; clamps to nothing.
                "extend_edit:bbox": _bbox(
                    top=100.0, left=700.0, right=740.0, bottom=120.0
                ),
            },
        }
        detected, stats = extend_run_to_detected_overlay(
            _run(properties), LETTER_GEOMETRY
        )
        assert detected.fields == {}
        assert detected.checkboxes == {}
        assert stats.dropped_empty_area == 2

    def test_field_without_bbox_is_dropped(self):
        properties = {
            "no_geometry": {
                "extend_edit:field_type": "text",
                "extend_edit:page_index": 0,
            }
        }
        detected, stats = extend_run_to_detected_overlay(
            _run(properties), LETTER_GEOMETRY
        )
        assert detected.fields == {}
        assert stats.dropped_no_bbox == 1

    def test_page_beyond_known_geometry_reuses_the_last_page(self):
        properties = {
            "late_field": {
                "extend_edit:field_type": "text",
                "extend_edit:page_index": 4,
                "extend_edit:bbox": _bbox(
                    top=100.0, left=50.0, right=150.0, bottom=120.0
                ),
            }
        }
        detected, stats = extend_run_to_detected_overlay(
            _run(properties), LETTER_GEOMETRY
        )
        assert detected.fields["late_field"].page == 4
        assert detected.page_count == 5
        assert stats.page_geometry_fallback == 1


class TestTableExpansion:
    TABLE_PROPERTIES = {
        "general_driving_habits_table": {
            "type": "array",
            "maxItems": 2,
            "description": "Rate each driving habit.",
            "extend_edit:field_type": "table",
            "extend_edit:page_index": 1,
            # 200pt wide x 100pt tall table.
            "extend_edit:bbox": _bbox(top=400.0, left=100.0, right=300.0, bottom=500.0),
            "extend_edit:row_heights": [60.0, 40.0],
            "items": {
                "type": "object",
                "properties": {
                    "habit": {
                        "type": ["string", "null"],
                        "extend_edit:field_type": "text",
                        "extend_edit:column_width": 75,
                    },
                    "needs_improvement": {
                        "type": ["boolean", "null"],
                        "extend_edit:field_type": "checkbox",
                        "extend_edit:column_width": 25,
                    },
                },
            },
        }
    }

    @pytest.fixture
    def converted(self):
        return extend_run_to_detected_overlay(
            _run(self.TABLE_PROPERTIES), LETTER_GEOMETRY
        )

    def test_expands_to_rows_times_columns_cells(self, converted):
        detected, stats = converted
        assert stats.tables_expanded == 1
        assert stats.table_cells == 4
        assert set(detected.fields) == {
            "general_driving_habits_table__r0__habit",
            "general_driving_habits_table__r1__habit",
        }
        assert set(detected.checkboxes) == {
            "general_driving_habits_table__r0__needs_improvement",
            "general_driving_habits_table__r1__needs_improvement",
        }

    def test_cell_rects_follow_row_height_and_column_width_percentages(self, converted):
        detected, _ = converted

        # Row 0 = 60% of 100pt tall, starting at the table top.
        row0 = detected.fields["general_driving_habits_table__r0__habit"]
        assert row0.x == pytest.approx(100.0)
        assert row0.y == pytest.approx(400.0)
        assert row0.width == pytest.approx(150.0)  # 75% of 200pt
        assert row0.height == pytest.approx(60.0)

        # Row 1 starts 60pt down and is 40pt tall.
        row1 = detected.fields["general_driving_habits_table__r1__habit"]
        assert row1.y == pytest.approx(460.0)
        assert row1.height == pytest.approx(40.0)

        # Second column starts 150pt right of the table left edge.
        checkbox = detected.checkboxes[
            "general_driving_habits_table__r0__needs_improvement"
        ]
        assert checkbox.x == pytest.approx(250.0)
        assert checkbox.width == pytest.approx(50.0)  # 25% of 200pt

    def test_cells_inherit_the_table_page_and_description(self, converted):
        detected, _ = converted
        cell = detected.fields["general_driving_habits_table__r0__habit"]
        assert cell.page == 1
        assert cell.description == "Rate each driving habit."

    def test_missing_row_heights_fall_back_to_an_equal_split(self):
        properties = {
            "t": {
                "type": "array",
                "maxItems": 4,
                "extend_edit:field_type": "table",
                "extend_edit:page_index": 0,
                "extend_edit:bbox": _bbox(
                    top=100.0, left=0.0, right=200.0, bottom=300.0
                ),
                "items": {
                    "type": "object",
                    "properties": {
                        "col": {"extend_edit:field_type": "text"},
                    },
                },
            }
        }
        detected, stats = extend_run_to_detected_overlay(
            _run(properties), LETTER_GEOMETRY
        )
        assert stats.table_cells == 4
        # 200pt tall / 4 rows, full 200pt width for the single column.
        assert detected.fields["t__r0__col"].height == pytest.approx(50.0)
        assert detected.fields["t__r0__col"].width == pytest.approx(200.0)
        assert detected.fields["t__r3__col"].y == pytest.approx(250.0)

    def test_table_without_columns_is_dropped(self):
        properties = {
            "t": {
                "type": "array",
                "extend_edit:field_type": "table",
                "extend_edit:page_index": 0,
                "extend_edit:bbox": _bbox(
                    top=100.0, left=0.0, right=200.0, bottom=300.0
                ),
            }
        }
        detected, stats = extend_run_to_detected_overlay(
            _run(properties), LETTER_GEOMETRY
        )
        assert detected.fields == {}
        assert stats.dropped_tables == 1


class TestRadioGroups:
    def test_per_option_boxes_become_double_colon_checkboxes(self):
        properties = {
            "overall_evaluation": {
                "extend_edit:field_type": "radio",
                "extend_edit:page_index": 0,
                "enum": ["Pass", "Fail"],
                "extend_edit:bbox": _bbox(
                    top=100.0, left=100.0, right=300.0, bottom=120.0
                ),
                "extend_edit:options": [
                    {
                        "value": "Pass",
                        "extend_edit:bbox": _bbox(
                            top=100.0, left=100.0, right=116.0, bottom=116.0
                        ),
                    },
                    {
                        "value": "Fail",
                        "extend_edit:bbox": _bbox(
                            top=100.0, left=200.0, right=216.0, bottom=116.0
                        ),
                    },
                ],
            }
        }
        detected, stats = extend_run_to_detected_overlay(
            _run(properties), LETTER_GEOMETRY
        )
        assert set(detected.checkboxes) == {
            "overall_evaluation::pass",
            "overall_evaluation::fail",
        }
        assert detected.checkboxes["overall_evaluation::fail"].x == pytest.approx(200.0)
        assert stats.radio_options == 2
        assert stats.radio_groups == 1

    def test_radio_without_option_boxes_falls_back_to_one_checkbox(self):
        properties = {
            "overall_evaluation": {
                "extend_edit:field_type": "radio",
                "extend_edit:page_index": 0,
                "enum": ["Pass", "Fail"],
                "extend_edit:bbox": _bbox(
                    top=100.0, left=100.0, right=300.0, bottom=120.0
                ),
            }
        }
        detected, stats = extend_run_to_detected_overlay(
            _run(properties), LETTER_GEOMETRY
        )
        assert set(detected.checkboxes) == {"overall_evaluation"}
        assert stats.radio_options == 0
        assert stats.radio_groups == 1


class TestIdHandling:
    def test_sanitises_to_the_allowed_charset(self):
        assert sanitize_field_id("Driver Full Name!") == "driver_full_name"
        assert sanitize_field_id("driverFullName") == "driver_full_name"
        assert sanitize_field_id("  __weird--id__  ") == "weird_id"
        # Non-ASCII is replaced, not transliterated.
        assert sanitize_field_id("Ünïcode ✓") == "n_code"
        assert sanitize_field_id("") == "field"
        assert sanitize_field_id("!!!") == "field"

    def test_sanitised_ids_reach_the_output(self):
        properties = {
            "Driver Full Name!": {
                "extend_edit:field_type": "text",
                "extend_edit:page_index": 0,
                "extend_edit:bbox": _bbox(
                    top=100.0, left=50.0, right=150.0, bottom=120.0
                ),
            }
        }
        detected, _ = extend_run_to_detected_overlay(_run(properties), LETTER_GEOMETRY)
        assert set(detected.fields) == {"driver_full_name"}

    def test_duplicate_ids_are_deduped_by_page_suffix(self):
        properties = {
            "signature": {
                "extend_edit:field_type": "signature",
                "extend_edit:page_index": 0,
                "extend_edit:bbox": _bbox(
                    top=100.0, left=50.0, right=250.0, bottom=140.0
                ),
            },
            "Signature": {
                "extend_edit:field_type": "signature",
                "extend_edit:page_index": 1,
                "extend_edit:bbox": _bbox(
                    top=200.0, left=50.0, right=250.0, bottom=240.0
                ),
            },
        }
        detected, stats = extend_run_to_detected_overlay(
            _run(properties), LETTER_GEOMETRY
        )
        assert set(detected.signatures) == {"signature", "signature_p1"}
        assert stats.renamed_duplicates == 1

    def test_ids_are_unique_across_sections(self):
        """A text field and a checkbox sharing a name must not collide."""
        properties = {
            "consent": {
                "extend_edit:field_type": "text",
                "extend_edit:page_index": 0,
                "extend_edit:bbox": _bbox(
                    top=100.0, left=50.0, right=250.0, bottom=120.0
                ),
            },
            "Consent": {
                "extend_edit:field_type": "checkbox",
                "extend_edit:page_index": 0,
                "extend_edit:bbox": _bbox(
                    top=200.0, left=50.0, right=66.0, bottom=216.0
                ),
            },
        }
        detected, _ = extend_run_to_detected_overlay(_run(properties), LETTER_GEOMETRY)
        assert set(detected.fields) == {"consent"}
        assert set(detected.checkboxes) == {"consent_p0"}

    def test_humanize_builds_a_title_case_label(self):
        assert humanize_field_id("driver_full_name_1") == "Driver Full Name 1"
        assert humanize_field_id("group::option") == "Group Option"


class TestEmptyInputs:
    def test_run_without_output_yields_an_empty_config(self):
        run = FormDetectionRun.model_validate({"id": "sgr_x", "status": "PROCESSED"})
        detected, stats = extend_run_to_detected_overlay(run, LETTER_GEOMETRY)
        assert detected.fields == {}
        assert detected.page_count == 2
        assert stats.as_dict()["text"] == 0

    def test_missing_page_geometries_fall_back_to_us_letter(self):
        properties = {
            "f": {
                "extend_edit:field_type": "text",
                "extend_edit:page_index": 0,
                "extend_edit:bbox": _bbox(
                    top=100.0, left=50.0, right=150.0, bottom=120.0
                ),
            }
        }
        detected, _ = extend_run_to_detected_overlay(_run(properties), [])
        assert detected.fields["f"].x == pytest.approx(50.0)
