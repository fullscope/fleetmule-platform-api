"""Unit tests for the recompute-dispatch + review-JSON persistence behaviour
of ``_run_screening_ai_review_async`` (molly-doc-score-2).

After a review is saved and the notification/commit block runs, an MVR/PSP
review that actually produced a result must dispatch
``recompute_driver_score`` for the driver so the composite score reflects the
freshly-persisted AI sub-score. A failed review (``review_result is None``)
or a non-scoring screening type (``cdl_review``/``clearinghouse``) must never
dispatch. The persisted review JSON must also carry ``document_id`` (only
when a document was actually used) and ``source``.

Uses a real (in-memory SQLite) DB via the ``db`` fixture — ``get_async_db``
is patched to yield it, mirroring
``tests/workers/test_driver_scoring_sync.py``. AI calls, usage recording, and
the recompute dispatch itself are mocked.
"""

from __future__ import annotations

from contextlib import asynccontextmanager
from unittest.mock import AsyncMock, MagicMock, patch

import pytest
from fleetmule_core.models.carrier import Carrier as Client
from fleetmule_core.models.driver import Driver
from fleetmule_core.services.screening_review.models import ScreeningReviewResult
from sqlmodel.ext.asyncio.session import AsyncSession

_PATCH_GET_ASYNC_DB = "src.workers.tasks.screening_ai_review.get_async_db"
_PATCH_REVIEW_SCREENING = "fleetmule_core.services.screening_review.review_screening"
_PATCH_REVIEW_SCREENING_DOCUMENT = (
    "fleetmule_core.services.screening_review.review_screening_document"
)
_PATCH_DOWNLOAD_DOCUMENT_FILES = (
    "src.workers.tasks.screening_ai_review._download_document_files"
)
_PATCH_RECORD_USAGE = "fleetmule_core.services.usage.usage_service.record_usage"
_PATCH_RECOMPUTE = "src.workers.tasks.driver_scoring_sync.recompute_driver_score"


def _mock_get_async_db(db: AsyncSession):
    """Return an async context manager factory that always yields ``db``."""

    @asynccontextmanager
    async def _fake():
        yield db

    return _fake


async def _make_carrier(db: AsyncSession, usdot: str) -> Client:
    carrier = Client(name="Screening Recompute Test Carrier", usdot_number=usdot)
    await carrier.save(db)
    return carrier


async def _make_driver(db: AsyncSession, client_id: int, **kwargs) -> Driver:
    driver = Driver(
        client_id=client_id, first_name="Test", last_name="Driver", **kwargs
    )
    await driver.save(db)
    return driver


def _set_api_key(monkeypatch: pytest.MonkeyPatch) -> None:
    from src.settings.settings import get_settings

    settings = get_settings()
    monkeypatch.setattr(
        settings,
        "GOOGLE_API_KEY",
        MagicMock(get_secret_value=lambda: "test-key"),
    )


class TestRecomputeDispatch:
    """Recompute dispatch after ``_run_screening_ai_review_async`` runs."""

    @pytest.mark.asyncio
    async def test_dispatches_recompute_after_mvr_review_saved(
        self, db: AsyncSession, monkeypatch: pytest.MonkeyPatch
    ):
        from src.workers.tasks.screening_ai_review import (
            _run_screening_ai_review_async,
        )

        carrier = await _make_carrier(db, usdot="RCMP0001")
        driver = await _make_driver(db, carrier.id, mvr_status="clear")
        _set_api_key(monkeypatch)

        review_result = ScreeningReviewResult(
            summary="MVR reviewed.",
            decision="flag_for_review",
            key_findings=["finding"],
            risk_factors=["risk"],
            score=62,
        )

        with (
            patch(_PATCH_GET_ASYNC_DB, new=_mock_get_async_db(db)),
            patch(
                _PATCH_REVIEW_SCREENING,
                new=AsyncMock(return_value=(review_result, 10, 5)),
            ),
            patch(_PATCH_RECORD_USAGE, new=AsyncMock()),
            patch(_PATCH_RECOMPUTE) as mock_recompute,
        ):
            await _run_screening_ai_review_async(
                driver_id=driver.id,
                screening_type="mvr",
                send_notification=False,
            )

        mock_recompute.delay.assert_called_once_with(driver.id)

    @pytest.mark.asyncio
    async def test_dispatches_recompute_after_psp_review_saved(
        self, db: AsyncSession, monkeypatch: pytest.MonkeyPatch
    ):
        from src.workers.tasks.screening_ai_review import (
            _run_screening_ai_review_async,
        )

        carrier = await _make_carrier(db, usdot="RCMP0002")
        driver = await _make_driver(db, carrier.id, psp_status="clear")
        _set_api_key(monkeypatch)

        review_result = ScreeningReviewResult(
            summary="PSP reviewed.",
            decision="flag_for_review",
            key_findings=["finding"],
            risk_factors=["risk"],
            score=48,
        )

        with (
            patch(_PATCH_GET_ASYNC_DB, new=_mock_get_async_db(db)),
            patch(
                _PATCH_REVIEW_SCREENING,
                new=AsyncMock(return_value=(review_result, 10, 5)),
            ),
            patch(_PATCH_RECORD_USAGE, new=AsyncMock()),
            patch(_PATCH_RECOMPUTE) as mock_recompute,
        ):
            await _run_screening_ai_review_async(
                driver_id=driver.id,
                screening_type="psp",
                send_notification=False,
            )

        mock_recompute.delay.assert_called_once_with(driver.id)

    @pytest.mark.asyncio
    async def test_no_recompute_when_review_failed(
        self, db: AsyncSession, monkeypatch: pytest.MonkeyPatch
    ):
        """AI call raises → review_result stays None → no recompute dispatch."""
        from src.workers.tasks.screening_ai_review import (
            _run_screening_ai_review_async,
        )

        carrier = await _make_carrier(db, usdot="RCMP0003")
        driver = await _make_driver(db, carrier.id, mvr_status="clear")
        _set_api_key(monkeypatch)

        with (
            patch(_PATCH_GET_ASYNC_DB, new=_mock_get_async_db(db)),
            patch(
                _PATCH_REVIEW_SCREENING,
                new=AsyncMock(side_effect=RuntimeError("ai boom")),
            ),
            patch(_PATCH_RECOMPUTE) as mock_recompute,
        ):
            await _run_screening_ai_review_async(
                driver_id=driver.id,
                screening_type="mvr",
                send_notification=False,
            )

        mock_recompute.delay.assert_not_called()

    @pytest.mark.asyncio
    async def test_no_recompute_for_cdl_review(
        self, db: AsyncSession, monkeypatch: pytest.MonkeyPatch
    ):
        """A successfully-saved cdl_review never dispatches recompute — only
        mvr/psp feed the composite score's sub-scores."""
        from src.workers.tasks.screening_ai_review import (
            _run_screening_ai_review_async,
        )

        carrier = await _make_carrier(db, usdot="RCMP0004")
        driver = await _make_driver(db, carrier.id)
        _set_api_key(monkeypatch)

        review_result = ScreeningReviewResult(
            summary="CDL reviewed.",
            decision="flag_for_review",
            key_findings=[],
            risk_factors=[],
            score=None,
        )

        with (
            patch(_PATCH_GET_ASYNC_DB, new=_mock_get_async_db(db)),
            patch(
                _PATCH_DOWNLOAD_DOCUMENT_FILES,
                new=AsyncMock(return_value=([b"pdfbytes"], ["application/pdf"])),
            ),
            patch(
                _PATCH_REVIEW_SCREENING_DOCUMENT,
                new=AsyncMock(return_value=(review_result, 10, 5)),
            ),
            patch(_PATCH_RECORD_USAGE, new=AsyncMock()),
            patch(_PATCH_RECOMPUTE) as mock_recompute,
        ):
            await _run_screening_ai_review_async(
                driver_id=driver.id,
                screening_type="cdl_review",
                send_notification=False,
                document_id=999,
            )

        mock_recompute.delay.assert_not_called()


class TestReviewJsonPersistence:
    """The persisted review JSON carries ``document_id`` and ``source``."""

    @pytest.mark.asyncio
    async def test_review_json_contains_document_id_and_source(
        self, db: AsyncSession, monkeypatch: pytest.MonkeyPatch
    ):
        from src.workers.tasks.screening_ai_review import (
            _run_screening_ai_review_async,
        )

        carrier = await _make_carrier(db, usdot="RCMP0005")
        driver = await _make_driver(db, carrier.id)
        _set_api_key(monkeypatch)

        review_result = ScreeningReviewResult(
            summary="MVR from uploaded document.",
            decision="flag_for_review",
            key_findings=["finding"],
            risk_factors=[],
            score=71,
        )

        with (
            patch(_PATCH_GET_ASYNC_DB, new=_mock_get_async_db(db)),
            patch(
                _PATCH_DOWNLOAD_DOCUMENT_FILES,
                new=AsyncMock(return_value=([b"pdfbytes"], ["application/pdf"])),
            ),
            patch(
                _PATCH_REVIEW_SCREENING_DOCUMENT,
                new=AsyncMock(return_value=(review_result, 10, 5)),
            ),
            patch(_PATCH_RECORD_USAGE, new=AsyncMock()),
            patch(_PATCH_RECOMPUTE),
        ):
            await _run_screening_ai_review_async(
                driver_id=driver.id,
                screening_type="mvr",
                send_notification=False,
                document_id=321,
                source="document",
            )

        await db.refresh(driver)
        stored = driver.ai_screening_reviews["mvr"]
        assert stored["document_id"] == 321
        assert stored["source"] == "document"
        assert stored["score"] == 71

    @pytest.mark.asyncio
    async def test_review_json_document_id_is_null_when_document_not_used(
        self, db: AsyncSession, monkeypatch: pytest.MonkeyPatch
    ):
        """A document_id resolves from the driver's FK, but the download
        fails/returns nothing (``_download_document_files`` → ``([], [])``),
        so the code falls back to the text-only review path
        (``used_document`` stays ``False``). The persisted ``document_id``
        must be ``None`` even though a document_id *was* resolved — proving
        the ``if used_document`` guard actually gates it (a mutant that
        dropped the guard and always stored ``document_id`` would fail this
        assertion, unlike the previous no-FK version of this test). Source
        defaults to "ordered"."""
        from src.workers.tasks.screening_ai_review import (
            _run_screening_ai_review_async,
        )

        carrier = await _make_carrier(db, usdot="RCMP0006")
        driver = await _make_driver(
            db, carrier.id, mvr_status="clear", mvr_report_document_id=555
        )
        _set_api_key(monkeypatch)

        review_result = ScreeningReviewResult(
            summary="MVR from text data.",
            decision="flag_for_review",
            key_findings=[],
            risk_factors=[],
            score=88,
        )

        with (
            patch(_PATCH_GET_ASYNC_DB, new=_mock_get_async_db(db)),
            patch(
                _PATCH_DOWNLOAD_DOCUMENT_FILES,
                new=AsyncMock(return_value=([], [])),
            ),
            patch(
                _PATCH_REVIEW_SCREENING,
                new=AsyncMock(return_value=(review_result, 10, 5)),
            ),
            patch(_PATCH_RECORD_USAGE, new=AsyncMock()),
            patch(_PATCH_RECOMPUTE),
        ):
            await _run_screening_ai_review_async(
                driver_id=driver.id,
                screening_type="mvr",
                send_notification=False,
            )

        await db.refresh(driver)
        stored = driver.ai_screening_reviews["mvr"]
        assert stored["document_id"] is None
        assert stored["source"] == "ordered"


if __name__ == "__main__":
    pytest.main([__file__])
