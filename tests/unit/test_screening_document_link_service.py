"""Unit tests for screening_document_link_service (ENG-444)."""

from unittest.mock import AsyncMock, MagicMock, patch

import pytest


def _make_document(*, id: int = 1, entity_id: int = 5) -> MagicMock:
    doc = MagicMock()
    doc.id = id
    doc.entity_id = entity_id
    return doc


def _make_driver(*, ai_screening_reviews: dict | None = None) -> MagicMock:
    driver = MagicMock()
    driver.ai_screening_reviews = ai_screening_reviews
    return driver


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
                "fleetmule_core.models.driver.Driver.find",
                new=AsyncMock(return_value=_make_driver()),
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
            source="document",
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

    async def test_skips_dispatch_when_existing_review_covers_same_document(self):
        """De-dupe: existing review for this step already has this document_id."""
        from src.services.screening_document_link_service import (
            link_and_dispatch_screening_review,
        )

        document = _make_document(id=42, entity_id=7)
        db = AsyncMock()
        driver = _make_driver(ai_screening_reviews={"mvr": {"document_id": 42}})

        with (
            patch(
                "fleetmule_core.services.docs.documents.link_screening_document",
                new=AsyncMock(return_value="mvr"),
            ),
            patch(
                "fleetmule_core.models.driver.Driver.find",
                new=AsyncMock(return_value=driver),
            ),
            patch(
                "src.workers.tasks.screening_ai_review.run_screening_ai_review"
            ) as mock_task,
        ):
            await link_and_dispatch_screening_review(db, document)

        mock_task.delay.assert_not_called()

    async def test_dispatches_when_existing_review_is_for_different_document(self):
        """A newer re-upload's document_id differs from the stored review → not de-duped."""
        from src.services.screening_document_link_service import (
            link_and_dispatch_screening_review,
        )

        document = _make_document(id=99, entity_id=7)
        db = AsyncMock()
        driver = _make_driver(ai_screening_reviews={"mvr": {"document_id": 42}})

        with (
            patch(
                "fleetmule_core.services.docs.documents.link_screening_document",
                new=AsyncMock(return_value="mvr"),
            ),
            patch(
                "fleetmule_core.models.driver.Driver.find",
                new=AsyncMock(return_value=driver),
            ),
            patch(
                "src.workers.tasks.screening_ai_review.run_screening_ai_review"
            ) as mock_task,
        ):
            await link_and_dispatch_screening_review(db, document)

        mock_task.delay.assert_called_once_with(
            driver_id=7,
            screening_type="mvr",
            send_notification=False,
            document_id=99,
            source="document",
        )

    async def test_dispatches_when_existing_review_has_no_document_id(self):
        """An existing review with no document_id (e.g. an older review saved
        before this field existed, or a text-only ordered review) never
        matches — not de-duped."""
        from src.services.screening_document_link_service import (
            link_and_dispatch_screening_review,
        )

        document = _make_document(id=42, entity_id=7)
        db = AsyncMock()
        driver = _make_driver(
            ai_screening_reviews={"mvr": {"score": 70, "document_id": None}}
        )

        with (
            patch(
                "fleetmule_core.services.docs.documents.link_screening_document",
                new=AsyncMock(return_value="mvr"),
            ),
            patch(
                "fleetmule_core.models.driver.Driver.find",
                new=AsyncMock(return_value=driver),
            ),
            patch(
                "src.workers.tasks.screening_ai_review.run_screening_ai_review"
            ) as mock_task,
        ):
            await link_and_dispatch_screening_review(db, document)

        mock_task.delay.assert_called_once_with(
            driver_id=7,
            screening_type="mvr",
            send_notification=False,
            document_id=42,
            source="document",
        )

    async def test_force_redispatches_even_when_review_covers_document(self):
        """force=True bypasses the de-dupe (used by the manual Extract endpoint)."""
        from src.services.screening_document_link_service import (
            link_and_dispatch_screening_review,
        )

        document = _make_document(id=42, entity_id=7)
        db = AsyncMock()
        driver = _make_driver(ai_screening_reviews={"mvr": {"document_id": 42}})

        with (
            patch(
                "fleetmule_core.services.docs.documents.link_screening_document",
                new=AsyncMock(return_value="mvr"),
            ),
            patch(
                "fleetmule_core.models.driver.Driver.find",
                new=AsyncMock(return_value=driver),
            ),
            patch(
                "src.workers.tasks.screening_ai_review.run_screening_ai_review"
            ) as mock_task,
        ):
            await link_and_dispatch_screening_review(db, document, force=True)

        mock_task.delay.assert_called_once_with(
            driver_id=7,
            screening_type="mvr",
            send_notification=False,
            document_id=42,
            source="document",
        )


if __name__ == "__main__":
    pytest.main([__file__])
