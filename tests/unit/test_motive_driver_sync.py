"""Unit tests for Motive driver-sync task score handling."""

from __future__ import annotations

from contextlib import asynccontextmanager
from unittest.mock import AsyncMock, MagicMock, patch

import pytest
from fleetmule_core.models.carrier_integration import (
    IntegrationStatus,
    TelematicsProvider,
)

from src.workers.tasks.motive_driver_sync import _sync


class _Integration:
    def __init__(self) -> None:
        self.id = 7
        self.provider = TelematicsProvider.motive
        self.status = IntegrationStatus.active
        self.last_sync_at = None
        self.last_sync_error = None
        self.last_sync_summary = None

    async def save(self, db) -> None:
        return None


@asynccontextmanager
async def _fake_db():
    db = MagicMock()
    db.commit = AsyncMock()
    db.rollback = AsyncMock()
    yield db


def _patches(*, monthly, live):
    integration = _Integration()
    return integration, [
        patch("src.workers.tasks.motive_driver_sync.get_async_db", _fake_db),
        patch(
            "fleetmule_core.models.carrier_integration.CarrierIntegration.find",
            new=AsyncMock(return_value=integration),
        ),
        patch(
            "fleetmule_core.services.motive_credential_service.get_api_key",
            return_value="key",
        ),
        patch("src.services.motive_compat.get_motive_service", return_value=object()),
        patch(
            "fleetmule_core.db.encryption.get_encryption_service",
            return_value=object(),
        ),
        patch(
            "fleetmule_core.services.motive_driver_sync_service.sync_motive_drivers",
            new=AsyncMock(
                return_value={"matched": 1, "unmatched": 0, "events_backfilled": 0}
            ),
        ),
        patch(
            "fleetmule_core.services.driver_safety_score_service.sync_motive_monthly_scores",
            new=monthly,
        ),
        patch(
            "fleetmule_core.services.driver_safety_score_service.sync_motive_live_scores",
            new=live,
        ),
        patch(
            "src.workers.tasks.motive_driver_sync.app.send_task",
        ),
    ]


@pytest.mark.asyncio
async def test_monthly_does_not_write_live_and_live_covers_all_drivers() -> None:
    monthly = AsyncMock(
        return_value={
            "updated": 1,
            "snapshots": 1,
            "updated_driver_ids": [11],
            "no_data_driver_ids": [12],
        }
    )
    live = AsyncMock(
        return_value={"updated": 2, "updated_driver_ids": [11, 12], "no_data": 0}
    )
    integration, patches = _patches(monthly=monthly, live=live)
    for p in patches:
        p.start()
    try:
        result = await _sync(7)
    finally:
        for p in patches:
            p.stop()

    monthly.assert_awaited_once()
    assert monthly.await_args.kwargs["update_live_driver"] is False
    live.assert_awaited_once()
    assert "driver_ids" not in live.await_args.kwargs
    assert integration.last_sync_error is None
    assert result["matched"] == 1
    assert result["scores"]["live"]["updated"] == 2


@pytest.mark.asyncio
async def test_score_sync_failure_sets_last_sync_error() -> None:
    monthly = AsyncMock(side_effect=RuntimeError("scorecard 403"))
    live = AsyncMock()
    integration, patches = _patches(monthly=monthly, live=live)
    for p in patches:
        p.start()
    try:
        result = await _sync(7)
    finally:
        for p in patches:
            p.stop()

    live.assert_not_awaited()
    assert integration.last_sync_error is not None
    assert "scorecard" in integration.last_sync_error.lower()
    assert integration.last_sync_at is not None
    assert result["matched"] == 1
    assert result["scores"]["live"] == {}
