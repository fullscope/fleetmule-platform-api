"""Tests for the Samsara maintenance sync task (driver auto-match + score sync).

Confirms this task runs for ALL active Samsara integrations regardless of
webhook registration status — unlike safety_event_poll.py, which skips
webhook-registered integrations. Samsara has no webhook for driver-roster
or safety-score changes, so this is the only delivery path for that data
whether or not safety events themselves arrive via webhook.
"""

from __future__ import annotations

from contextlib import asynccontextmanager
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

_PATCH_GET_ASYNC_DB = "src.workers.tasks.samsara_maintenance_sync.get_async_db"


def _mock_get_async_db(db: AsyncSession):
    @asynccontextmanager
    async def _fake():
        yield db

    return _fake


async def _make_carrier(db: AsyncSession, *, usdot: str) -> Client:
    carrier = Client(name="Maintenance Test Carrier", usdot_number=usdot)
    await carrier.save(db)
    return carrier


async def _make_integration(
    db: AsyncSession,
    carrier: Client,
    *,
    webhook_id: str | None = None,
    provider: TelematicsProvider = TelematicsProvider.samsara,
    status: IntegrationStatus = IntegrationStatus.active,
) -> CarrierIntegration:
    integration = CarrierIntegration(
        client_id=carrier.id,
        provider=provider,
        api_token_encrypted="enc-token",
        region=IntegrationRegion.us,
        status=status,
        samsara_webhook_id=webhook_id,
    )
    await integration.save(db)
    return integration


class TestSamsaraMaintenancePollDispatchesRegardlessOfWebhook:
    @pytest.mark.asyncio
    async def test_webhook_registered_integration_still_dispatched(
        self, db: AsyncSession
    ):
        """Unlike safety_event_poll, this task does NOT skip webhook-registered
        integrations — driver roster/score data has no webhook equivalent."""
        from src.workers.tasks.samsara_maintenance_sync import _poll

        carrier = await _make_carrier(db, usdot="3100001")
        integration = await _make_integration(
            db, carrier, webhook_id="samsara-webhook-789"
        )

        with (
            patch(_PATCH_GET_ASYNC_DB, _mock_get_async_db(db)),
            patch("src.workers.tasks.samsara_maintenance_sync.app") as mock_app,
        ):
            await _poll()

        mock_app.send_task.assert_called_once_with(
            "src.workers.tasks.samsara_maintenance_sync.sync_samsara_maintenance_for_integration",
            args=[integration.id],
        )

    @pytest.mark.asyncio
    async def test_non_webhook_integration_also_dispatched(self, db: AsyncSession):
        from src.workers.tasks.samsara_maintenance_sync import _poll

        carrier = await _make_carrier(db, usdot="3100002")
        integration = await _make_integration(db, carrier, webhook_id=None)

        with (
            patch(_PATCH_GET_ASYNC_DB, _mock_get_async_db(db)),
            patch("src.workers.tasks.samsara_maintenance_sync.app") as mock_app,
        ):
            await _poll()

        mock_app.send_task.assert_called_once_with(
            "src.workers.tasks.samsara_maintenance_sync.sync_samsara_maintenance_for_integration",
            args=[integration.id],
        )

    @pytest.mark.asyncio
    async def test_inactive_integration_not_dispatched(self, db: AsyncSession):
        from src.workers.tasks.samsara_maintenance_sync import _poll

        carrier = await _make_carrier(db, usdot="3100003")
        await _make_integration(
            db, carrier, webhook_id=None, status=IntegrationStatus.inactive
        )

        with (
            patch(_PATCH_GET_ASYNC_DB, _mock_get_async_db(db)),
            patch("src.workers.tasks.samsara_maintenance_sync.app") as mock_app,
        ):
            await _poll()

        mock_app.send_task.assert_not_called()

    @pytest.mark.asyncio
    async def test_non_samsara_integration_not_dispatched(self, db: AsyncSession):
        from src.workers.tasks.samsara_maintenance_sync import _poll

        carrier = await _make_carrier(db, usdot="3100004")
        await _make_integration(
            db, carrier, webhook_id=None, provider=TelematicsProvider.datatruck
        )

        with (
            patch(_PATCH_GET_ASYNC_DB, _mock_get_async_db(db)),
            patch("src.workers.tasks.samsara_maintenance_sync.app") as mock_app,
        ):
            await _poll()

        mock_app.send_task.assert_not_called()


class TestSamsaraMaintenanceSyncForIntegration:
    @pytest.mark.asyncio
    async def test_calls_run_samsara_maintenance_with_loaded_integration(
        self, db: AsyncSession
    ):
        from src.workers.tasks.samsara_maintenance_sync import _sync

        carrier = await _make_carrier(db, usdot="3100005")
        integration = await _make_integration(db, carrier, webhook_id=None)

        with (
            patch(_PATCH_GET_ASYNC_DB, _mock_get_async_db(db)),
            patch(
                "src.workers.tasks.safety_event_sync.run_samsara_maintenance"
            ) as mock_maintenance,
        ):
            mock_maintenance.return_value = None
            await _sync(integration.id)

        assert mock_maintenance.call_count == 1
        call_args = mock_maintenance.call_args[0]
        assert call_args[1].id == integration.id

    @pytest.mark.asyncio
    async def test_integration_not_found_does_not_raise(self, db: AsyncSession):
        from src.workers.tasks.samsara_maintenance_sync import _sync

        with patch(_PATCH_GET_ASYNC_DB, _mock_get_async_db(db)):
            await _sync(999999)  # must not raise

    @pytest.mark.asyncio
    async def test_wrong_provider_skips_maintenance(self, db: AsyncSession):
        from src.workers.tasks.samsara_maintenance_sync import _sync

        carrier = await _make_carrier(db, usdot="3100006")
        integration = await _make_integration(
            db, carrier, webhook_id=None, provider=TelematicsProvider.quickmanage
        )

        with (
            patch(_PATCH_GET_ASYNC_DB, _mock_get_async_db(db)),
            patch(
                "src.workers.tasks.safety_event_sync.run_samsara_maintenance"
            ) as mock_maintenance,
        ):
            await _sync(integration.id)

        mock_maintenance.assert_not_called()
