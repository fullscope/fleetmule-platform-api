"""Unit tests for esign_auto_fill_catalog (mirrors web autoFillGroups.ts)."""

from src.services.esign_auto_fill_catalog import (
    AUTO_FILL_ENTRIES,
    AUTO_FILL_LABEL_SYNONYMS,
    VALID_AUTO_FILL_KEYS,
    format_auto_fill_prompt_section,
    infer_auto_fill_from_text,
    resolve_auto_fill,
    sanitize_auto_fill_key,
    section_hint_from_field_id,
)


class TestAutoFillCatalog:
    def test_entry_count_matches_ui_groups(self) -> None:
        # Keep in sync with fleetmule-platform-web autoFillGroups.ts option count.
        # ENG-769 added "Emergency Contact Name" (driver.emergencyContactName).
        assert len(AUTO_FILL_ENTRIES) == 50
        assert len(VALID_AUTO_FILL_KEYS) == 50

    def test_prompt_lists_ui_labels(self) -> None:
        section = format_auto_fill_prompt_section()
        assert '"USDOT Number" → `company.usdot`' in section
        assert '"Full Name" → `driver.fullName`' in section
        assert '"Today (MM/DD/YYYY)" → `date.today`' in section
        assert '"License Plate" → `vehicle.licensePlate`' in section

    def test_sanitize_rejects_unknown_keys(self) -> None:
        assert sanitize_auto_fill_key("driver.fullName") == "driver.fullName"
        assert sanitize_auto_fill_key("driver.name") is None

    def test_infer_from_ui_label(self) -> None:
        assert infer_auto_fill_from_text("USDOT Number") == "company.usdot"
        assert infer_auto_fill_from_text("Date of Birth") == "driver.dateOfBirth"

    def test_infer_from_pdf_synonym(self) -> None:
        assert infer_auto_fill_from_text("Applicant Name") == "driver.fullName"
        assert infer_auto_fill_from_text("CDL #") == "driver.licenseNumber"

    def test_ambiguous_phone_uses_section_hint(self) -> None:
        assert (
            infer_auto_fill_from_text("Phone", section_hint="company")
            == "company.phone"
        )
        assert (
            infer_auto_fill_from_text("Phone", section_hint="driver") == "driver.phone"
        )

    def test_section_hint_from_field_id(self) -> None:
        assert section_hint_from_field_id("company_phone") == "company"
        assert section_hint_from_field_id("driver_license_number") == "driver"

    def test_resolve_prefers_valid_ai_key(self) -> None:
        assert (
            resolve_auto_fill(
                ai_key="driver.email",
                hint_key="driver.phone",
                label="Email",
                field_id="contact_email",
            )
            == "driver.email"
        )

    def test_resolve_infers_from_label_when_ai_invalid(self) -> None:
        assert (
            resolve_auto_fill(
                ai_key="driver.name",
                label="MC Number",
                field_id="mc_number",
            )
            == "company.mc_number"
        )

    def test_emergency_contact_name_key_is_valid(self) -> None:
        # ENG-769: a NAME slot, not the pre-existing PHONE/EMAIL slot.
        assert "driver.emergencyContactName" in VALID_AUTO_FILL_KEYS
        assert sanitize_auto_fill_key("driver.emergencyContactName") == (
            "driver.emergencyContactName"
        )

    def test_emergency_contact_name_synonym_resolves_to_the_name_key(self) -> None:
        assert AUTO_FILL_LABEL_SYNONYMS["emergency contact name"] == (
            "driver.emergencyContactName"
        )
        assert infer_auto_fill_from_text("Emergency Contact Name") == (
            "driver.emergencyContactName"
        )

    def test_emergency_contact_phone_synonym_is_unchanged(self) -> None:
        # Only the NAME synonym was repointed; the phone synonym still maps
        # to the pre-existing phone-number slot.
        assert AUTO_FILL_LABEL_SYNONYMS["emergency contact phone"] == (
            "driver.emergencyContact"
        )
