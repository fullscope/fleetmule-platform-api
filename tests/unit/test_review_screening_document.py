"""Unit tests for review_screening_document input validation."""

import pytest
from fleetmule_core.services.screening_review.service import review_screening_document


class TestReviewScreeningDocumentValidation:
    """Test input validation — no Gemini API calls needed."""

    @pytest.mark.asyncio
    async def test_raises_on_empty_document_bytes(self):
        with pytest.raises(ValueError, match="document_bytes must not be empty"):
            await review_screening_document(
                google_api_key="fake-key",
                candidate_name="Test Driver",
                screening_type="mvr",
                document_bytes=[],
                document_media_types=[],
            )

    @pytest.mark.asyncio
    async def test_raises_on_mismatched_lengths(self):
        with pytest.raises(
            ValueError,
            match="document_bytes and document_media_types must have the same length",
        ):
            await review_screening_document(
                google_api_key="fake-key",
                candidate_name="Test Driver",
                screening_type="psp",
                document_bytes=[b"pdf-data"],
                document_media_types=["application/pdf", "image/png"],
            )
