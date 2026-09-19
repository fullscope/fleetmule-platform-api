"""Unit tests for the canonical permit document_type mapping.

This module is the single source of truth consumed by
``permit_document_service.attach_permit_document``,
``workers/tasks/permit_automation.py``, and ``api/v1/endpoints/vehicles.py``.
"""

from src.services.permit_document_types import (
    PERMIT_CANONICAL_DOC_TYPE,
    PERMIT_DOC_TYPE_ALIASES,
    canonical_permit_document_type,
    permit_doc_types_for,
    portal_display_name,
)


class TestCanonicalPermitDocumentType:
    def test_returns_exact_canonical_name_for_mapped_types(self):
        assert (
            canonical_permit_document_type("oregon") == "Oregon weight-mile tax permit"
        )
        assert (
            canonical_permit_document_type("kentucky")
            == "Kentucky weight-distance tax permit"
        )
        assert (
            canonical_permit_document_type("new_mexico")
            == "New Mexico weight-distance tax permit"
        )
        assert (
            canonical_permit_document_type("new_york")
            == "New York highway use tax permit"
        )
        assert (
            canonical_permit_document_type("connecticut")
            == "Connecticut carrier tax permit"
        )
        assert (
            canonical_permit_document_type("california_ctc")
            == "California carrier transport certificate"
        )

    def test_humanizes_unmapped_permit_type(self):
        """No raw snake_case leaks through for unmapped permit types."""
        assert canonical_permit_document_type("new_jersey") == "New Jersey Permit"
        assert (
            canonical_permit_document_type("lease_agreement")
            == "Lease Agreement Permit"
        )
        assert canonical_permit_document_type("irp") == "Irp Permit"

    def test_every_canonical_value_is_present_in_the_map(self):
        # Sanity check: the mapping module hasn't been accidentally emptied.
        assert len(PERMIT_CANONICAL_DOC_TYPE) >= 6


class TestPermitDocTypesFor:
    def test_includes_canonical_and_legacy_lowercased_forms(self):
        forms = permit_doc_types_for("oregon")
        assert "oregon weight-mile tax permit" in forms
        assert "oregon permit" in forms

    def test_includes_legacy_portal_display_name_form(self):
        """Docs written as "{portal display name} Permit" before the canonical
        mapping landed must still count as a real permit."""
        assert "oregon wmt permit" in permit_doc_types_for("oregon")
        assert "kentucky kyu permit" in permit_doc_types_for("kentucky")
        assert "new mexico tap permit" in permit_doc_types_for("new_mexico")
        assert "new york oscar permit" in permit_doc_types_for("new_york")
        assert "california ctc permit" in permit_doc_types_for("california_ctc")

    def test_permit_attempt_proof_is_not_an_accepted_form(self):
        """The failure-proof document_type must never match a real permit."""
        for permit_type, portal_name in (
            ("kentucky", "Kentucky KYU"),
            ("california_ctc", "California CTC"),
        ):
            forms = permit_doc_types_for(permit_type)
            assert f"{portal_name.lower()} permit attempt" not in forms
            assert f"{permit_type} permit attempt" not in forms

    def test_unmapped_permit_type_only_has_legacy_form(self):
        """No canonical name and no portal registry entry → legacy form only."""
        forms = permit_doc_types_for("new_jersey")
        assert forms == {"new_jersey permit"}

    def test_registry_only_permit_type_has_no_canonical_form(self):
        """``irp`` has a registry entry (name "IRP") but no canonical doc type."""
        assert permit_doc_types_for("irp") == {"irp permit"}


class TestPermitDocTypeAliases:
    def test_clean_air_certificate_counts_as_the_ca_ctc_permit(self):
        """CARB Clean Truck Check issues California's clean-air certificate, so
        a document filed under that required-doc name IS the CTC permit."""
        forms = permit_doc_types_for("california_ctc")
        assert "clean air emissions certificate" in forms

    def test_aliases_are_excluded_when_requested(self):
        """Write-side callers must not match documents this system never wrote."""
        forms = permit_doc_types_for("california_ctc", include_aliases=False)
        assert "clean air emissions certificate" not in forms
        # The forms we did write are still matched.
        assert "california carrier transport certificate" in forms
        assert "california ctc permit" in forms
        assert "california_ctc permit" in forms

    def test_alias_does_not_leak_to_other_permit_types(self):
        for permit_type in ("oregon", "kentucky", "new_mexico", "new_york"):
            assert "clean air emissions certificate" not in permit_doc_types_for(
                permit_type
            )

    def test_every_alias_names_a_real_required_document(self):
        """An alias that doesn't match a configured required-document name
        could never appear on a vehicle — it would be dead config."""
        from fleetmule_core.constants.required_documents import (
            DEFAULT_REQUIRED_DOCUMENTS,
            LEGACY_REQUIRED_DOCUMENTS,
        )

        # Either baseline counts: carriers created before the current one still
        # resolve the legacy vehicle list, which is where these aliases live.
        vehicle_docs = {
            d.lower()
            for defaults in (LEGACY_REQUIRED_DOCUMENTS, DEFAULT_REQUIRED_DOCUMENTS)
            for d in defaults["vehicle"]
        }
        for aliases in PERMIT_DOC_TYPE_ALIASES.values():
            for alias in aliases:
                assert alias.lower() in vehicle_docs


class TestPortalDisplayName:
    def test_returns_registry_name(self):
        assert portal_display_name("kentucky") == "Kentucky KYU"
        assert portal_display_name("california_ctc") == "California CTC"

    def test_returns_none_for_permit_type_without_registry_entry(self):
        # Canonical document_type exists, but there is no PermitType member.
        assert portal_display_name("connecticut") is None
        assert portal_display_name("new_jersey") is None
