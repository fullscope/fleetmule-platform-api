"""Unit tests for the daily safety-score finalize beat."""

from __future__ import annotations

from contextlib import asynccontextmanager
from unittest.mock import AsyncMock, MagicMock, patch

import pytest
from fleetmule_core.models.carrier_integration import TelematicsProvider

from src.workers.tasks.safety_score_finalize import _finalize


class _Integration:
    def __init__(self, *, provider: TelematicsProvider) -> None:
        self.id = 9
        self.provider = provider


@asynccontextmanager
async def _fake_db():
    db = MagicMock()
    db.commit = AsyncMock()
    yield db


def _patches(*, provider, finalize, monthly=None):
    integration = _Integration(provider=provider)
    patches = [
        patch("src.workers.tasks.safety_score_finalize.get_async_db", _fake_db),
        patch(
            "fleetmule_core.models.carrier_integration.CarrierIntegration.find",
            new=AsyncMock(return_value=integration),
        ),
        patch(
            "fleetmule_core.db.encryption.get_encryption_service",
            return_value=object(),
        ),
        patch(
            "fleetmule_core.integrations.samsara.samsara_service.get_samsara_service",
            return_value=object(),
        ),
        patch(
            "fleetmule_core.services.driver_safety_score_service.finalize_previous_month_scores",
            new=finalize,
        ),
    ]
    if monthly is not None:
        patches.append(
            patch(
                "fleetmule_core.services.driver_safety_score_service.sync_samsara_monthly_scores",
                new=monthly,
            )
        )
    return patches


def _run_patches(patches):
    for p in patches:
        p.start()
    return patches


@pytest.mark.asyncio
async def test_samsara_finalizes_prior_month_and_refreshes_open_month() -> None:
    finalize = AsyncMock(return_value={"skipped": True, "snapshots": 0})
    monthly = AsyncMock(return_value={"snapshots": 4, "updated": 4})
    patches = _patches(
        provider=TelematicsProvider.samsara, finalize=finalize, monthly=monthly
    )
    _run_patches(patches)
    try:
        result = await _finalize(9)
    finally:
        for p in patches:
            p.stop()

    finalize.assert_awaited_once()
    monthly.assert_awaited_once()
    assert monthly.await_args.kwargs["is_final"] is False
    assert monthly.await_args.kwargs["update_live_driver"] is False
    assert result["open_month"]["snapshots"] == 4
    assert result["skipped"] is True


@pytest.mark.asyncio
async def test_motive_does_not_call_samsara_open_month() -> None:
    finalize = AsyncMock(return_value={"skipped": False, "snapshots": 2})
    monthly = AsyncMock()
    patches = _patches(
        provider=TelematicsProvider.motive, finalize=finalize, monthly=monthly
    )
    patches.append(
        patch("src.services.motive_compat.get_motive_service", return_value=object())
    )
    _run_patches(patches)
    try:
        result = await _finalize(9)
    finally:
        for p in patches:
            p.stop()

    finalize.assert_awaited_once()
    monthly.assert_not_awaited()
    assert "open_month" not in result
    assert result["snapshots"] == 2
