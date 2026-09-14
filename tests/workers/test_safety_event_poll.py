"""Tests for the Samsara safety-event poll task.

Covers the core "replace polling with webhook" behavior: an integration
with a registered Samsara webhook (``samsara_webhook_id`` set) must never be
dispatched by this poll — its safety events arrive via
``POST /webhooks/samsara/{token}`` instead. Integrations without a
registered webhook must continue to be polled exactly as before.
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

_PATCH_GET_ASYNC_DB = "src.workers.tasks.safety_event_poll.get_async_db"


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
    webhook_id: str | None = None,
    last_sync_at: datetime | None = None,
    sync_interval_minutes: int = 60,
) -> CarrierIntegration:
    integration = CarrierIntegration(
        client_id=carrier.id,
        provider=TelematicsProvider.samsara,
        api_token_encrypted="enc-token",
        region=IntegrationRegion.us,
        status=IntegrationStatus.active,
        sync_interval_minutes=sync_interval_minutes,
        last_sync_at=last_sync_at,
        samsara_webhook_id=webhook_id,
    )
    await integration.save(db)
    return integration


class TestSafetyEventPollSkipsWebhookRegistered:
    @pytest.mark.asyncio
    async def test_webhook_registered_integration_is_never_dispatched(
        self, db: AsyncSession
    ):
        from src.workers.tasks.safety_event_poll import _poll

        carrier = await _make_carrier(db, usdot="3000001")
        await _make_integration(
            db, carrier, webhook_id="samsara-webhook-123", last_sync_at=None
        )

        with (
            patch(_PATCH_GET_ASYNC_DB, _mock_get_async_db(db)),
            patch("src.workers.tasks.safety_event_poll.app") as mock_app,
        ):
            await _poll()

        mock_app.send_task.assert_not_called()

    @pytest.mark.asyncio
    async def test_non_webhook_integration_still_dispatched(self, db: AsyncSession):
        from src.workers.tasks.safety_event_poll import _poll

        carrier = await _make_carrier(db, usdot="3000002")
        integration = await _make_integration(
            db, carrier, webhook_id=None, last_sync_at=None
        )

        with (
            patch(_PATCH_GET_ASYNC_DB, _mock_get_async_db(db)),
            patch("src.workers.tasks.safety_event_poll.app") as mock_app,
        ):
            await _poll()

        mock_app.send_task.assert_called_once_with(
            "src.workers.tasks.safety_event_sync.sync_safety_events_for_integration",
            args=[integration.id],
        )

    @pytest.mark.asyncio
    async def test_mixed_fleet_only_non_webhook_integration_dispatched(
        self, db: AsyncSession
    ):
        """A carrier with two Samsara integrations — impossible in practice
        (one provider per carrier via the unique constraint) — is not the
        scenario here; this exercises two DIFFERENT carriers, one webhook,
        one not, in the same poll run."""
        from src.workers.tasks.safety_event_poll import _poll

        webhook_carrier = await _make_carrier(db, usdot="3000003")
        await _make_integration(
            db, webhook_carrier, webhook_id="samsara-webhook-456", last_sync_at=None
        )

        polling_carrier = await _make_carrier(db, usdot="3000004")
        polling_integration = await _make_integration(
            db, polling_carrier, webhook_id=None, last_sync_at=None
        )

        with (
            patch(_PATCH_GET_ASYNC_DB, _mock_get_async_db(db)),
            patch("src.workers.tasks.safety_event_poll.app") as mock_app,
        ):
            await _poll()

        mock_app.send_task.assert_called_once_with(
            "src.workers.tasks.safety_event_sync.sync_safety_events_for_integration",
            args=[polling_integration.id],
        )

    @pytest.mark.asyncio
    async def test_non_webhook_integration_within_interval_is_skipped(
        self, db: AsyncSession
    ):
        """Existing interval-elapsed behavior is unaffected by the webhook filter."""
        from src.workers.tasks.safety_event_poll import _poll

        carrier = await _make_carrier(db, usdot="3000005")
        await _make_integration(
            db,
            carrier,
            webhook_id=None,
            last_sync_at=datetime.now(UTC) - timedelta(minutes=5),
            sync_interval_minutes=60,
        )

        with (
            patch(_PATCH_GET_ASYNC_DB, _mock_get_async_db(db)),
            patch("src.workers.tasks.safety_event_poll.app") as mock_app,
        ):
            await _poll()

        mock_app.send_task.assert_not_called()

    @pytest.mark.asyncio
    async def test_naive_last_sync_at_does_not_raise(self, db: AsyncSession):
        """SQLite strips tzinfo from DateTime(timezone=True) columns on
        flush — _poll() must treat a naive last_sync_at as UTC rather than
        raising TypeError when compared against datetime.now(UTC)."""
        from src.workers.tasks.safety_event_poll import _poll

        carrier = await _make_carrier(db, usdot="3000006")
        await _make_integration(
            db,
            carrier,
            webhook_id=None,
            # Naive *UTC*, which is what SQLite gives back from a
            # DateTime(timezone=True) column — not naive local. Using
            # ``datetime.now()`` made the elapsed time the machine's UTC offset
            # plus five minutes, so this passed on a UTC runner and dispatched
            # a sync on any developer west of it.
            last_sync_at=datetime.now(UTC).replace(tzinfo=None) - timedelta(minutes=5),
            sync_interval_minutes=60,
        )

        with (
            patch(_PATCH_GET_ASYNC_DB, _mock_get_async_db(db)),
            patch("src.workers.tasks.safety_event_poll.app") as mock_app,
        ):
            await _poll()  # must not raise

        mock_app.send_task.assert_not_called()
