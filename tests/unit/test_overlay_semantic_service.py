"""
Unit tests for src/services/overlay_semantic_service.py.

The semantic pass labels geometry it did not produce, so these tests focus on
the two things that can silently corrupt an overlay: the prompt leaking
coordinate instructions back in, and the ref-keyed merge attaching a label to
the wrong box.
"""

from src.services.overlay_ai_service import (
    OVERLAY_AI_RENDER_DPI,
    DetectedCheckboxFieldPixel,
    DetectedOverlayConfig,
    DetectedSignatureFieldPixel,
    DetectedTextFieldPixel,
    PageRender,
    anthropic_vision_image_size,
    build_field_metadata_from_detected,
)
from src.services.overlay_semantic_service import (
    SEMANTIC_PROMPT_VERSION,
    SEMANTIC_SYSTEM_PROMPT,
    TEXTAREA_MAX_LINES,
    SemanticField,
    apply_required_to_field_metadata,
    build_geometry_items,
    build_semantic_user_parts,
    format_geometry_listing,
    merge_semantics,
    sanitize_field_id,
    titleise,
)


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
    )


def _geometry(page: int = 0) -> DetectedOverlayConfig:
    """Adapter-shaped output: one text box, one checkbox, one signature."""
    return DetectedOverlayConfig(
        page_count=page + 1,
        fields={
            "driver_full_name_1": DetectedTextFieldPixel(
                page=page, x=100, y=200, width=300, height=24
            ),
        },
        checkboxes={
            "overall_evaluation_fail": DetectedCheckboxFieldPixel(
                page=page, x=50, y=400, width=14, height=14
            ),
        },
        signatures={
            "examiner_signature_1": DetectedSignatureFieldPixel(
                page=page, x=80, y=600, width=250, height=40
            ),
        },
    )


class TestSemanticPrompt:
    def test_prompt_version_is_one(self) -> None:
        assert SEMANTIC_PROMPT_VERSION == 1

    def test_prompt_has_no_coordinate_instructions(self) -> None:
        lowered = SEMANTIC_SYSTEM_PROMPT.lower()
        for banned in ("ruler", "pixel", "underline_y", "y_ratio", "bounding box"):
            assert banned not in lowered, f"prompt still mentions {banned!r}"

    def test_prompt_forbids_emitting_coordinates(self) -> None:
        assert "Never output coordinates" in SEMANTIC_SYSTEM_PROMPT

    def test_prompt_keeps_signer_and_auto_fill_rules(self) -> None:
        assert "Signer assignment" in SEMANTIC_SYSTEM_PROMPT
        assert "Placeholder vs description" in SEMANTIC_SYSTEM_PROMPT
        # The auto-fill catalog section is injected from the shared builder.
        assert "auto_fill" in SEMANTIC_SYSTEM_PROMPT
        assert "Never set `auto_fill`" in SEMANTIC_SYSTEM_PROMPT

    def test_prompt_drops_the_page_zero_rule(self) -> None:
        # Geometry is fixed by Extend, so this vision-era rule is meaningless.
        assert "Never place all fields on page 0" not in SEMANTIC_SYSTEM_PROMPT

    def test_user_parts_list_fields_without_leaking_pixel_space(self) -> None:
        renders = [_letter_page_render(0)]
        items = build_geometry_items(_geometry())
        parts = build_semantic_user_parts(
            renders,
            items,
            fields_definition=None,
            batch_index=0,
            batch_count=1,
        )
        text = "\n".join(p for p in parts if isinstance(p, str))
        assert "#0" in text
        assert "Do not return coordinates." in text
        assert "ruler" not in text.lower()


class TestGeometryItems:
    def test_items_are_numbered_and_stable(self) -> None:
        items = build_geometry_items(_geometry())
        assert [item.ref for item in items] == [0, 1, 2]
        # Ordered fields -> checkboxes -> signatures within a page.
        assert [item.section for item in items] == [
            "fields",
            "checkboxes",
            "signatures",
        ]
        assert build_geometry_items(_geometry()) == items

    def test_listing_reports_points_not_pixels(self) -> None:
        renders = [_letter_page_render(0)]
        items = build_geometry_items(_geometry())
        listing = format_geometry_listing(items, renders)
        assert "detected_id=driver_full_name_1" in listing
        assert "type=text" in listing
        assert "type=checkbox" in listing
        assert "type=signature" in listing
        assert "bbox_pt=" in listing


class TestMergeSemantics:
    def test_merges_by_ref_and_keeps_extend_geometry(self) -> None:
        geometry = _geometry()
        items = build_geometry_items(geometry)
        merged, required, stats = merge_semantics(
            items,
            [
                SemanticField(
                    ref=0,
                    field_id="driver_full_name",
                    label="Driver Full Name",
                    kind="text",
                    signer_role="driver",
                    auto_fill="driver.fullName",
                ),
            ],
        )

        assert "driver_full_name" in merged.fields
        box = merged.fields["driver_full_name"]
        source = geometry.fields["driver_full_name_1"]
        assert (box.x, box.y, box.width, box.height) == (
            source.x,
            source.y,
            source.width,
            source.height,
        )
        assert box.signer_role == "driver"
        assert box.auto_fill == "driver.fullName"
        assert stats.labelled_count == 1
        assert stats.unlabelled_count == 2
        assert required == {}

    def test_unlabelled_fields_get_titleised_defaults(self) -> None:
        items = build_geometry_items(_geometry())
        merged, _required, stats = merge_semantics(items, [])

        assert stats.labelled_count == 0
        assert stats.unlabelled_count == 3
        # Kind inferred from where the adapter put each box.
        assert merged.fields["driver_full_name_1"].label == "Driver Full Name 1"
        assert "overall_evaluation_fail" in merged.checkboxes
        assert "examiner_signature_1" in merged.signatures

    def test_invented_refs_are_dropped(self) -> None:
        items = build_geometry_items(_geometry())
        merged, _required, stats = merge_semantics(
            items,
            [
                SemanticField(ref=0, field_id="real", label="Real"),
                SemanticField(ref=99, field_id="invented", label="Invented"),
                SemanticField(ref=-1, field_id="negative", label="Negative"),
            ],
        )

        assert stats.dropped_invented == 2
        assert "invented" not in merged.fields
        assert "negative" not in merged.fields
        assert "real" in merged.fields
        # Geometry count is unchanged: every Extend box still lands somewhere.
        total = len(merged.fields) + len(merged.checkboxes) + len(merged.signatures)
        assert total == len(items)

    def test_duplicate_refs_keep_the_first_answer(self) -> None:
        items = build_geometry_items(_geometry())
        merged, _required, stats = merge_semantics(
            items,
            [
                SemanticField(ref=0, field_id="first", label="First"),
                SemanticField(ref=0, field_id="second", label="Second"),
            ],
        )
        assert stats.duplicate_refs == 1
        assert "first" in merged.fields
        assert "second" not in merged.fields

    def test_radio_ids_are_composed_from_the_group(self) -> None:
        items = build_geometry_items(_geometry())
        merged, _required, _stats = merge_semantics(
            items,
            [
                SemanticField(
                    ref=1,
                    field_id="fail",
                    label="Fail",
                    kind="radio",
                    radio_group="overall_evaluation",
                ),
            ],
        )
        assert "overall_evaluation::fail" in merged.checkboxes

    def test_kind_decides_the_target_structure(self) -> None:
        items = build_geometry_items(_geometry())
        merged, _required, _stats = merge_semantics(
            items,
            [
                # Extend called it text; the model knows it is a sign-here line.
                SemanticField(
                    ref=0, field_id="owner_signature", label="Sign", kind="signature"
                ),
                # Extend called it a signature; it is really an initials blank.
                SemanticField(
                    ref=2, field_id="owner_initials", label="Initials", kind="initials"
                ),
            ],
        )
        assert "owner_signature" in merged.signatures
        assert "owner_initials" in merged.fields

    def test_textarea_gets_multiple_lines(self) -> None:
        items = build_geometry_items(_geometry())
        merged, _required, _stats = merge_semantics(
            items,
            [
                SemanticField(ref=0, field_id="notes", label="Notes", kind="textarea"),
            ],
        )
        assert merged.fields["notes"].max_lines == TEXTAREA_MAX_LINES

    def test_single_line_kinds_get_one_line(self) -> None:
        items = build_geometry_items(_geometry())
        merged, _required, _stats = merge_semantics(
            items,
            [SemanticField(ref=0, field_id="hired_on", label="Date", kind="date")],
        )
        assert merged.fields["hired_on"].max_lines == 1

    def test_auto_fill_is_never_set_on_checkboxes(self) -> None:
        items = build_geometry_items(_geometry())
        merged, _required, _stats = merge_semantics(
            items,
            [
                SemanticField(
                    ref=1,
                    field_id="agrees",
                    label="Agrees",
                    kind="checkbox",
                    auto_fill="driver.fullName",
                ),
            ],
        )
        assert merged.checkboxes["agrees"].auto_fill is None

    def test_colliding_ids_are_deduped(self) -> None:
        geometry = DetectedOverlayConfig(
            page_count=1,
            fields={
                "a": DetectedTextFieldPixel(page=0, x=1, y=1, width=10, height=10),
                "b": DetectedTextFieldPixel(page=0, x=2, y=2, width=10, height=10),
            },
        )
        items = build_geometry_items(geometry)
        merged, _required, _stats = merge_semantics(
            items,
            [
                SemanticField(ref=0, field_id="same", label="One"),
                SemanticField(ref=1, field_id="same", label="Two"),
            ],
        )
        assert len(merged.fields) == 2
        assert "same" in merged.fields
        assert "same_p0" in merged.fields


class TestRequiredPropagation:
    def test_required_reaches_field_metadata(self) -> None:
        items = build_geometry_items(_geometry())
        merged, required, _stats = merge_semantics(
            items,
            [
                SemanticField(
                    ref=0,
                    field_id="driver_full_name",
                    label="Driver Full Name",
                    required=True,
                ),
                SemanticField(ref=2, field_id="examiner_signature", label="Sign"),
            ],
        )
        assert required == {"driver_full_name": True}

        metadata = build_field_metadata_from_detected(merged, None)
        metadata = apply_required_to_field_metadata(metadata, required)

        assert metadata["driver_full_name"]["required"] is True
        assert metadata["driver_full_name"]["label"] == "Driver Full Name"
        assert "required" not in metadata.get("examiner_signature", {})

    def test_required_on_a_radio_option_keys_off_the_group(self) -> None:
        items = build_geometry_items(_geometry())
        _merged, required, _stats = merge_semantics(
            items,
            [
                SemanticField(
                    ref=1,
                    field_id="fail",
                    label="Fail",
                    kind="radio",
                    radio_group="overall_evaluation",
                    required=True,
                ),
            ],
        )
        assert required == {"overall_evaluation": True}


class TestIdHelpers:
    def test_sanitize_lowercases_and_strips_unsafe_characters(self) -> None:
        assert (
            sanitize_field_id("Driver Full-Name!", fallback="x") == "driver_full_name"
        )
        assert sanitize_field_id("group::Option", fallback="x") == "group::option"
        assert sanitize_field_id("", fallback="fallback_id") == "fallback_id"
        assert sanitize_field_id(None, fallback="fallback_id") == "fallback_id"

    def test_titleise_reads_like_a_label(self) -> None:
        assert titleise("driver_license_number") == "Driver License Number"
        assert titleise("group::option") == "Group Option"
        assert titleise("") == "Field"
