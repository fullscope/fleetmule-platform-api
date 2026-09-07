"""Tests for permanent-credential-failure handling in
``src/workers/tasks/safety_event_sync.py``.

Production bug: a corrupted/wrong-key ``api_token_encrypted`` makes
``EncryptionService.decrypt`` raise ``EncryptionError`` deep inside
``fleetmule_core.services.safety_event_service``. That is never transient,
but before this fix the task treated it like any other exception: it
retried 3x every dispatch and the integration's ``status`` stayed
``active``, so ``safety_event_poll`` kept re-dispatching it every 30
minutes forever. These tests cover the fix: on ``EncryptionError`` the task
flips the integration to ``error``, does not retry, and stops before
running the auto-match/score-sync maintenance steps (which would fail on
the exact same decrypt).
"""

from __future__ import annotations

from contextlib import asynccontextmanager
from unittest.mock import AsyncMock, MagicMock, patch

import pytest
from fleetmule_core.db.encryption import EncryptionError
from fleetmule_core.models.carrier import Carrier as Client
from fleetmule_core.models.carrier_integration import (
    CarrierIntegration,
    IntegrationRegion,
    IntegrationStatus,
    TelematicsProvider,
)
from sqlmodel.ext.asyncio.session import AsyncSession
from structlog.testing import capture_logs

_PATCH_GET_ASYNC_DB = "src.workers.tasks.safety_event_sync.get_async_db"
_SYNC_SAFETY_EVENTS = "fleetmule_core.services.safety_event_service.sync_safety_events"
_AUTO_MATCH_DRIVERS = "fleetmule_core.services.safety_event_service.auto_match_drivers"
_SYNC_DRIVER_SCORES = (
    "fleetmule_core.services.safety_event_service.sync_driver_safety_scores"
)


def _mock_get_async_db(db: AsyncSession):
    @asynccontextmanager
    async def _fake():
        yield db

    return _fake


async def _make_carrier(db: AsyncSession, *, usdot: str) -> Client:
    carrier = Client(name="Credential Failure Test Carrier", usdot_number=usdot)
    await carrier.save(db)
    return carrier


async def _make_integration(db: AsyncSession, carrier: Client) -> CarrierIntegration:
    integration = CarrierIntegration(
        client_id=carrier.id,
        provider=TelematicsProvider.samsara,
        api_token_encrypted="corrupted-not-a-fernet-token",
        region=IntegrationRegion.us,
        status=IntegrationStatus.active,
    )
    await integration.save(db)
    return integration


class TestSyncMarksIntegrationErrorOnEncryptionFailure:
    @pytest.mark.asyncio
    async def test_sets_status_error_and_last_sync_error(self, db: AsyncSession):
        from src.workers.tasks.safety_event_sync import _sync

        carrier = await _make_carrier(db, usdot="9200001")
        integration = await _make_integration(db, carrier)

        with (
            patch(_PATCH_GET_ASYNC_DB, _mock_get_async_db(db)),
            patch(
                _SYNC_SAFETY_EVENTS,
                new=AsyncMock(side_effect=EncryptionError("bad token")),
            ),
        ):
            result = await _sync(integration.id)

        assert result == {
            "fetched": 0,
            "created": 0,
            "updated": 0,
            "disabled": True,
        }
        assert integration.status == IntegrationStatus.error
        assert integration.last_sync_error is not None
        assert "reconnect" in integration.last_sync_error.lower()

    @pytest.mark.asyncio
    async def test_does_not_run_maintenance_after_credential_failure(
        self, db: AsyncSession
    ):
        """auto-match / score-sync would just fail on the same decrypt —
        must not even be attempted once credentials are known bad."""
        from src.workers.tasks.safety_event_sync import _sync

        carrier = await _make_carrier(db, usdot="9200002")
        integration = await _make_integration(db, carrier)

        with (
            patch(_PATCH_GET_ASYNC_DB, _mock_get_async_db(db)),
            patch(
                _SYNC_SAFETY_EVENTS,
                new=AsyncMock(side_effect=EncryptionError("bad token")),
            ),
            patch(
                "src.workers.tasks.safety_event_sync.run_samsara_maintenance",
                new=AsyncMock(),
            ) as mock_maintenance,
        ):
            await _sync(integration.id)

        mock_maintenance.assert_not_called()

    @pytest.mark.asyncio
    async def test_logs_single_credential_unreadable_warning(self, db: AsyncSession):
        from src.workers.tasks.safety_event_sync import _sync

        carrier = await _make_carrier(db, usdot="9200003")
        integration = await _make_integration(db, carrier)

        with (
            patch(_PATCH_GET_ASYNC_DB, _mock_get_async_db(db)),
            patch(
                _SYNC_SAFETY_EVENTS,
                new=AsyncMock(side_effect=EncryptionError("bad token")),
            ),
            capture_logs() as logs,
        ):
            await _sync(integration.id)

        warnings = [
            log
            for log in logs
            if log.get("event") == "safety_integration_credential_unreadable"
        ]
        assert len(warnings) == 1
        assert warnings[0]["integration_id"] == integration.id

    def test_bound_task_does_not_retry_when_sync_handles_credential_error(self):
        """``_sync`` swallows ``EncryptionError`` internally (proved by the
        tests above) and returns a result dict instead of raising, so
        ``run_async`` never raises and the task wrapper must never reach its
        ``self.retry()`` branch. ``run_async`` is stubbed here (following the
        existing convention in ``tests/workers/test_clearinghouse_tasks.py``)
        so this test exercises only the task wrapper's control flow, not the
        already-covered internals of ``_sync``."""
        from src.workers.tasks.safety_event_sync import (
            sync_safety_events_for_integration,
        )

        disabled_result = {
            "fetched": 0,
            "created": 0,
            "updated": 0,
            "disabled": True,
        }

        def _run_async_side_effect(coro):
            coro.close()  # avoid "coroutine was never awaited" warning
            return disabled_result

        raw_fn = sync_safety_events_for_integration.__class__.__wrapped__
        mock_self = MagicMock()

        with patch(
            "src.workers.tasks.safety_event_sync.run_async",
            side_effect=_run_async_side_effect,
        ):
            result = raw_fn(mock_self, 12345)

        mock_self.retry.assert_not_called()
        assert result == disabled_result


class TestRunSamsaraMaintenanceCredentialFailure:
    @pytest.mark.asyncio
    async def test_auto_match_credential_error_marks_integration_and_stops(
        self, db: AsyncSession
    ):
        from src.workers.tasks.safety_event_sync import run_samsara_maintenance

        carrier = await _make_carrier(db, usdot="9200005")
        integration = await _make_integration(db, carrier)

        with (
            patch(
                _AUTO_MATCH_DRIVERS,
                new=AsyncMock(side_effect=EncryptionError("bad token")),
            ),
            patch(_SYNC_DRIVER_SCORES, new=AsyncMock()) as mock_score_sync,
        ):
            await run_samsara_maintenance(db, integration, MagicMock(), MagicMock())

        mock_score_sync.assert_not_called()
        assert integration.status == IntegrationStatus.error
        assert integration.last_sync_error is not None

    @pytest.mark.asyncio
    async def test_score_sync_credential_error_marks_integration(
        self, db: AsyncSession
    ):
        from src.workers.tasks.safety_event_sync import run_samsara_maintenance

        carrier = await _make_carrier(db, usdot="9200006")
        integration = await _make_integration(db, carrier)

        with (
            patch(
                _AUTO_MATCH_DRIVERS,
                new=AsyncMock(return_value={"matched": 0, "unmatched": 0}),
            ),
            patch(
                _SYNC_DRIVER_SCORES,
                new=AsyncMock(side_effect=EncryptionError("bad token")),
            ),
        ):
            await run_samsara_maintenance(db, integration, MagicMock(), MagicMock())

        assert integration.status == IntegrationStatus.error
        assert integration.last_sync_error is not None
