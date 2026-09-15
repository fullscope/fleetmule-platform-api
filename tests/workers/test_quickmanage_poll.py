"""Tests for the QuickManage and Datatruck fleet-sync poll tasks.

Both mirror ``safety_event_poll`` — select active integrations for one
provider, dispatch a sync for each whose ``sync_interval_minutes`` has
elapsed — and both normalise ``last_sync_at`` through
``_poll_datetimes.as_utc`` first.

That guard only ever fires under SQLite: Postgres round-trips
``DateTime(timezone=True)`` tz-aware, so in production the value is already
correct and the comparison never raised. A test is therefore the only thing
that can regress-protect it, which is why
``test_safety_event_poll.py::test_naive_last_sync_at_does_not_raise`` exists
and why its counterparts live here.
"""

from __future__ import annotations

from contextlib import asynccontextmanager
from datetime import UTC, datetime, timedelta
from unittest.mock import patch

import pytest
from fleetmule_core.models.carrier import Carrier as Client
from fleetmule_core.models.carrier_integration import (
    CarrierIntegration,
    IntegrationRegion,
    IntegrationStatus,
    TelematicsProvider,
)
from sqlmodel.ext.asyncio.session import AsyncSession


def _mock_get_async_db(db: AsyncSession):
    @asynccontextmanager
    async def _fake():
        yield db

    return _fake


async def _make_carrier(db: AsyncSession, *, usdot: str) -> Client:
    carrier = Client(name="Poll Test Carrier", usdot_number=usdot)
    await carrier.save(db)
    return carrier


async def _make_integration(
    db: AsyncSession,
    carrier: Client,
    *,
    provider: TelematicsProvider,
    last_sync_at: datetime | None = None,
    sync_interval_minutes: int = 60,
    status: IntegrationStatus = IntegrationStatus.active,
) -> CarrierIntegration:
    integration = CarrierIntegration(
        client_id=carrier.id,
        provider=provider,
        api_token_encrypted="enc-token",
        region=IntegrationRegion.us,
        status=status,
        sync_interval_minutes=sync_interval_minutes,
        last_sync_at=last_sync_at,
    )
    await integration.save(db)
    return integration


class TestQuickmanagePoll:
    _MODULE = "src.workers.tasks.quickmanage_poll"
    _PROVIDER = TelematicsProvider.quickmanage
    _SYNC_TASK = "src.workers.tasks.quickmanage_sync.sync_quickmanage_for_integration"

    async def _run(self, db: AsyncSession):
        from importlib import import_module

        poll = import_module(self._MODULE)._poll
        with (
            patch(f"{self._MODULE}.get_async_db", _mock_get_async_db(db)),
            patch(f"{self._MODULE}.app") as mock_app,
        ):
            await poll()
        return mock_app

    @pytest.mark.asyncio
    async def test_never_synced_integration_is_dispatched(self, db: AsyncSession):
        carrier = await _make_carrier(db, usdot="4000001")
        integration = await _make_integration(
            db, carrier, provider=self._PROVIDER, last_sync_at=None
        )

        mock_app = await self._run(db)

        mock_app.send_task.assert_called_once_with(
            self._SYNC_TASK, args=[integration.id]
        )

    @pytest.mark.asyncio
    async def test_integration_within_its_interval_is_skipped(self, db: AsyncSession):
        carrier = await _make_carrier(db, usdot="4000002")
        await _make_integration(
            db,
            carrier,
            provider=self._PROVIDER,
            last_sync_at=datetime.now(UTC) - timedelta(minutes=5),
            sync_interval_minutes=60,
        )

        mock_app = await self._run(db)

        mock_app.send_task.assert_not_called()

    @pytest.mark.asyncio
    async def test_integration_past_its_interval_is_dispatched(self, db: AsyncSession):
        carrier = await _make_carrier(db, usdot="4000003")
        integration = await _make_integration(
            db,
            carrier,
            provider=self._PROVIDER,
            last_sync_at=datetime.now(UTC) - timedelta(minutes=90),
            sync_interval_minutes=60,
        )

        mock_app = await self._run(db)

        mock_app.send_task.assert_called_once_with(
            self._SYNC_TASK, args=[integration.id]
        )

    @pytest.mark.asyncio
    async def test_inactive_integration_is_never_dispatched(self, db: AsyncSession):
        carrier = await _make_carrier(db, usdot="4000004")
        await _make_integration(
            db,
            carrier,
            provider=self._PROVIDER,
            last_sync_at=None,
            status=IntegrationStatus.error,
        )

        mock_app = await self._run(db)

        mock_app.send_task.assert_not_called()

    @pytest.mark.asyncio
    async def test_another_providers_integration_is_never_dispatched(
        self, db: AsyncSession
    ):
        carrier = await _make_carrier(db, usdot="4000005")
        await _make_integration(
            db, carrier, provider=TelematicsProvider.samsara, last_sync_at=None
        )

        mock_app = await self._run(db)

        mock_app.send_task.assert_not_called()

    @pytest.mark.asyncio
    async def test_naive_last_sync_at_does_not_raise(self, db: AsyncSession):
        """SQLite strips tzinfo from DateTime(timezone=True) columns on
        flush — _poll() must treat a naive last_sync_at as UTC rather than
        raising TypeError when compared against datetime.now(UTC)."""
        carrier = await _make_carrier(db, usdot="4000006")
        await _make_integration(
            db,
            carrier,
            provider=self._PROVIDER,
            # What SQLite hands back for a value written as aware UTC: the
            # same instant with tzinfo stripped. Deriving it from local wall
            # time instead would make the interval assertion below depend on
            # the machine's UTC offset.
            last_sync_at=(datetime.now(UTC) - timedelta(minutes=5)).replace(
                tzinfo=None
            ),
            sync_interval_minutes=60,
        )

        mock_app = await self._run(db)  # must not raise

        # Naive value read as UTC: 5 minutes into a 60-minute interval.
        mock_app.send_task.assert_not_called()


class TestDatatruckPoll(TestQuickmanagePoll):
    """The same contract for the sibling poll, which carried no guard at all
    until the three were unified on ``as_utc``."""

    _MODULE = "src.workers.tasks.datatruck_poll"
    _PROVIDER = TelematicsProvider.datatruck
    _SYNC_TASK = "src.workers.tasks.datatruck_sync.sync_datatruck_for_integration"
