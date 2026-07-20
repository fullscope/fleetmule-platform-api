"""Unit tests for the canonical permit document_type mapping.

This module is the single source of truth consumed by
``permit_document_service.attach_permit_document``,
``workers/tasks/permit_automation.py``, and ``api/v1/endpoints/vehicles.py``.
"""

from src.services.permit_document_types import (
    PERMIT_CANONICAL_DOC_TYPE,
    canonical_permit_document_type,
    permit_doc_types_for,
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

    def test_unmapped_permit_type_only_has_legacy_form(self):
        forms = permit_doc_types_for("irp")
        assert forms == {"irp permit"}
