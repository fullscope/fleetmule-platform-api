"""Unit tests for screening_document_link_service (ENG-444)."""

from unittest.mock import AsyncMock, MagicMock, patch

import pytest


def _make_document(*, id: int = 1, entity_id: int = 5) -> MagicMock:
    doc = MagicMock()
    doc.id = id
    doc.entity_id = entity_id
    return doc


class TestLinkAndDispatchScreeningReview:
    async def test_dispatches_ai_review_when_document_links_to_a_step(self):
        from src.services.screening_document_link_service import (
            link_and_dispatch_screening_review,
        )

        document = _make_document(id=42, entity_id=7)
        db = AsyncMock()

        with (
            patch(
                "fleetmule_core.services.docs.documents.link_screening_document",
                new=AsyncMock(return_value="mvr"),
            ),
            patch(
                "src.workers.tasks.screening_ai_review.run_screening_ai_review"
            ) as mock_task,
        ):
            await link_and_dispatch_screening_review(db, document)

        # ENG-444 regression: document (re-)analysis is not a screening
        # order, so this call site must never trigger a "PSP/MVR Complete"
        # notification — only real orders/webhooks may.
        mock_task.delay.assert_called_once_with(
            driver_id=7,
            screening_type="mvr",
            send_notification=False,
            document_id=42,
        )

    async def test_no_dispatch_when_document_does_not_link_to_a_step(self):
        from src.services.screening_document_link_service import (
            link_and_dispatch_screening_review,
        )

        document = _make_document()
        db = AsyncMock()

        with (
            patch(
                "fleetmule_core.services.docs.documents.link_screening_document",
                new=AsyncMock(return_value=None),
            ),
            patch(
                "src.workers.tasks.screening_ai_review.run_screening_ai_review"
            ) as mock_task,
        ):
            await link_and_dispatch_screening_review(db, document)

        mock_task.delay.assert_not_called()

    async def test_never_raises_when_linking_fails(self):
        from src.services.screening_document_link_service import (
            link_and_dispatch_screening_review,
        )

        document = _make_document()
        db = AsyncMock()

        with patch(
            "fleetmule_core.services.docs.documents.link_screening_document",
            new=AsyncMock(side_effect=RuntimeError("boom")),
        ):
            await link_and_dispatch_screening_review(db, document)  # must not raise


if __name__ == "__main__":
    pytest.main([__file__])
