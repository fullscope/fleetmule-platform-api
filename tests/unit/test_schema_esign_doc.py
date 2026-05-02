"""Unit tests closing coverage gaps in esign.py and document.py validators."""

import pytest
from pydantic import ValidationError

from src.schemas.document import PresignedUrlRequest
from src.schemas.esign import EsignSignatureCreate

# ---------------------------------------------------------------------------
# Shared fixture data for PresignedUrlRequest
# ---------------------------------------------------------------------------

_PRESIGNED_BASE = {
    "filename": "test.pdf",
    "content_type": "application/pdf",
    "entity_type": "driver",
    "entity_id": 1,
    "document_type": "license",
}

# ---------------------------------------------------------------------------
# Shared fixture data for EsignSignatureCreate
# ---------------------------------------------------------------------------

_ESIGN_SIGNATURE_BASE = {
    "signer_name": "Jane Driver",
    "signature_data": "data:image/png;base64,abc123",
    "user_agent": "Mozilla/5.0",
}


# ---------------------------------------------------------------------------
# EsignSignatureCreate.validate_signature_data (lines 341-349 of esign.py)
# ---------------------------------------------------------------------------


class TestEsignSignatureCreateValidator:
    """Tests for EsignSignatureCreate.validate_signature_data field validator."""

    def test_valid_signature_data_passes(self):
        """Valid data URI with correct prefix must pass validation."""
        obj = EsignSignatureCreate(**_ESIGN_SIGNATURE_BASE)
        assert obj.signature_data == "data:image/png;base64,abc123"

    def test_valid_signature_data_jpeg(self):
        """JPEG data URI must also pass validation."""
        obj = EsignSignatureCreate(
            **{**_ESIGN_SIGNATURE_BASE, "signature_data": "data:image/jpeg;base64,xyz"}
        )
        assert obj.signature_data.startswith("data:image/")

    def test_signature_data_too_long_raises(self):
        """signature_data longer than 500_000 chars must raise ValueError."""
        long_value = "data:image/" + "a" * 500_001
        with pytest.raises(ValidationError, match="exceeds maximum"):
            EsignSignatureCreate(
                **{**_ESIGN_SIGNATURE_BASE, "signature_data": long_value}
            )

    def test_signature_data_wrong_prefix_raises(self):
        """signature_data not starting with 'data:image/' must raise ValueError."""
        with pytest.raises(ValidationError, match="must be a valid image data URI"):
            EsignSignatureCreate(
                **{**_ESIGN_SIGNATURE_BASE, "signature_data": "not-a-data-uri"}
            )

    def test_signature_data_at_exact_max_length_passes(self):
        """signature_data at exactly 500_000 chars must pass validation."""
        # Prefix is 11 chars ("data:image/"), fill rest up to exactly 500_000
        value = "data:image/" + "a" * (500_000 - len("data:image/"))
        obj = EsignSignatureCreate(**{**_ESIGN_SIGNATURE_BASE, "signature_data": value})
        assert len(obj.signature_data) == 500_000

    def test_signature_data_base64_scheme_wrong_prefix_raises(self):
        """data:application/ prefix must be rejected."""
        with pytest.raises(ValidationError, match="must be a valid image data URI"):
            EsignSignatureCreate(
                **{
                    **_ESIGN_SIGNATURE_BASE,
                    "signature_data": "data:application/pdf;base64,abc",
                }
            )


# ---------------------------------------------------------------------------
# PresignedUrlRequest.clean_document_type (line 74 of document.py)
# ---------------------------------------------------------------------------


class TestPresignedUrlRequestDocumentType:
    """Tests for PresignedUrlRequest.clean_document_type field validator."""

    def test_document_type_strips_whitespace(self):
        """Leading/trailing whitespace must be stripped from document_type."""
        req = PresignedUrlRequest(**{**_PRESIGNED_BASE, "document_type": "  invoice  "})
        assert req.document_type == "invoice"

    def test_document_type_whitespace_only_returns_general(self):
        """Whitespace-only document_type must fall back to 'general' (line 74)."""
        req = PresignedUrlRequest(**{**_PRESIGNED_BASE, "document_type": "   "})
        assert req.document_type == "general"

    def test_document_type_empty_string_returns_general(self):
        """Empty string document_type must fall back to 'general'."""
        req = PresignedUrlRequest(**{**_PRESIGNED_BASE, "document_type": ""})
        assert req.document_type == "general"

    def test_document_type_already_clean_unchanged(self):
        """document_type with no surrounding whitespace must be returned as-is."""
        req = PresignedUrlRequest(**{**_PRESIGNED_BASE, "document_type": "report"})
        assert req.document_type == "report"

    def test_document_type_tab_whitespace_returns_general(self):
        """Tab-only document_type must also fall back to 'general'."""
        req = PresignedUrlRequest(**{**_PRESIGNED_BASE, "document_type": "\t"})
        assert req.document_type == "general"
