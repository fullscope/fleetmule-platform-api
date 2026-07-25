"""Integration tests for the nightly driver-score batch task (driver-score-2).

Covers batch resilience: the run must never abort because one driver's
scoring call raised, and it must never abort because a chunk's DB session
could not be acquired. Both cases must be counted accurately in the returned
processed/updated/failed/skipped totals, and processing must continue past
the failure (including into later chunks) rather than stopping short — this
is the production bug behind driver-score-2 (only 2043 of 3059 non-archived
drivers were touched on the last successful run date).
"""

from __future__ import annotations

from contextlib import asynccontextmanager
from unittest.mock import patch

import pytest
from fleetmule_core.models.carrier import Carrier as Client
from fleetmule_core.models.driver import Driver
from sqlmodel.ext.asyncio.session import AsyncSession

_PATCH_GET_ASYNC_DB = "src.workers.tasks.driver_scoring_sync.get_async_db"
_PATCH_UPDATE_SCORES = (
    "fleetmule_core.services.driver_scoring_service.update_driver_all_scores"
)

# ---------------------------------------------------------------------------
# Helpers
# ---------------------------------------------------------------------------


async def _create_carrier(db: AsyncSession, usdot: str) -> Client:
    carrier = Client(name="Batch Resilience Test Carrier", usdot_number=usdot)
    await carrier.save(db)
    return carrier


async def _create_driver(db: AsyncSession, client_id: int, *, suffix: str) -> Driver:
    driver = Driver(
        client_id=client_id,
        first_name="Batch",
        last_name=f"Driver{suffix}",
    )
    await driver.save(db)
    return driver


def _mock_get_async_db(db: AsyncSession):
    """Return an async context manager factory that always yields ``db``."""

    @asynccontextmanager
    async def _fake():
        yield db

    return _fake


# ---------------------------------------------------------------------------
# Tests
# ---------------------------------------------------------------------------


class TestRecomputeBatchResilience:
    """``_recompute_batch`` must survive per-driver and per-chunk failures."""

    @pytest.mark.asyncio
    async def test_continues_past_raising_driver_and_reports_accurate_counts(
        self, db: AsyncSession
    ):
        """One driver's scoring call raising must not abort the batch.

        With ``_CHUNK_SIZE`` forced to 2 and 5 drivers, the failing driver
        lands in a chunk that is not the last one — proving the run
        continues into later chunks after a failure rather than stopping.
        """
        carrier = await _create_carrier(db, usdot="9990100")
        drivers = [
            await _create_driver(db, carrier.id, suffix=str(i)) for i in range(5)
        ]
        failing_id = drivers[2].id

        from fleetmule_core.services.driver_scoring_service import (
            update_driver_all_scores as real_update,
        )

        async def flaky_update(db_, driver_id, *, weights=None):
            if driver_id == failing_id:
                raise RuntimeError("simulated scoring failure")
            return await real_update(db_, driver_id, weights=weights)

        with (
            patch(_PATCH_GET_ASYNC_DB, _mock_get_async_db(db)),
            patch("src.workers.tasks.driver_scoring_sync._CHUNK_SIZE", 2),
            patch(_PATCH_UPDATE_SCORES, flaky_update),
        ):
            from src.workers.tasks.driver_scoring_sync import _recompute_batch

            result = await _recompute_batch()

        assert result["processed"] == 5
        assert result["updated"] == 4
        assert result["failed"] == 1
        assert result["skipped"] == 0
        assert result["elapsed_seconds"] >= 0

        # The failing driver was never scored (its nested savepoint rolled
        # back before touching the row).
        failing_driver = await Driver.find(db, failing_id)
        assert failing_driver.overall_score_updated_at is None

        # Every other driver — including ones in chunks processed *after*
        # the failing driver's chunk — was scored. This is the proof the
        # run kept going instead of aborting on the first failure.
        for d in drivers:
            if d.id == failing_id:
                continue
            refreshed = await Driver.find(db, d.id)
            assert refreshed.overall_score_updated_at is not None

    @pytest.mark.asyncio
    async def test_driver_not_found_counts_as_skipped_not_failed(
        self, db: AsyncSession
    ):
        """A driver deleted between the initial select and processing
        (``ValueError`` from ``update_driver_all_scores``) is a ``skipped``
        outcome, not a ``failed`` one.
        """
        carrier = await _create_carrier(db, usdot="9990101")
        drivers = [
            await _create_driver(db, carrier.id, suffix=str(i)) for i in range(3)
        ]
        missing_id = drivers[1].id

        from fleetmule_core.services.driver_scoring_service import (
            update_driver_all_scores as real_update,
        )

        async def update_with_missing(db_, driver_id, *, weights=None):
            if driver_id == missing_id:
                raise ValueError(f"Driver {driver_id} not found")
            return await real_update(db_, driver_id, weights=weights)

        with (
            patch(_PATCH_GET_ASYNC_DB, _mock_get_async_db(db)),
            patch(_PATCH_UPDATE_SCORES, update_with_missing),
        ):
            from src.workers.tasks.driver_scoring_sync import _recompute_batch

            result = await _recompute_batch()

        assert result["processed"] == 3
        assert result["updated"] == 2
        assert result["failed"] == 0
        assert result["skipped"] == 1

    @pytest.mark.asyncio
    async def test_chunk_session_failure_counts_whole_chunk_failed_and_continues(
        self, db: AsyncSession
    ):
        """A failure acquiring a *chunk's* session (not just the per-driver
        scoring call) must not abort the whole run either — every driver in
        that chunk is counted as failed, and later chunks still run.

        This proves the diagnosed failure mode ("an exception escaping the
        per-driver try, e.g. raised while acquiring the session") is now
        handled at the chunk level too.
        """
        carrier = await _create_carrier(db, usdot="9990102")
        drivers = [
            await _create_driver(db, carrier.id, suffix=str(i)) for i in range(4)
        ]

        real_get_async_db = _mock_get_async_db(db)
        call_count = {"n": 0}

        @asynccontextmanager
        async def flaky_get_async_db():
            call_count["n"] += 1
            # Call #1 is the initial "select all drivers" query outside the
            # chunk loop — must succeed. Call #2 is chunk #1's session
            # acquisition — force it to fail. All later calls succeed.
            if call_count["n"] == 2:
                raise ConnectionError("simulated DB connection failure")
            async with real_get_async_db() as session:
                yield session

        with (
            patch(_PATCH_GET_ASYNC_DB, flaky_get_async_db),
            patch("src.workers.tasks.driver_scoring_sync._CHUNK_SIZE", 2),
        ):
            from src.workers.tasks.driver_scoring_sync import _recompute_batch

            result = await _recompute_batch()

        assert result["processed"] == 4
        assert result["updated"] == 2
        assert result["failed"] == 2
        assert result["skipped"] == 0

        # Exactly 2 of the 4 drivers actually got scored — the chunk whose
        # session acquisition failed contributed none.
        scored = [
            d for d in drivers if (await Driver.find(db, d.id)).overall_score_updated_at
        ]
        assert len(scored) == 2
