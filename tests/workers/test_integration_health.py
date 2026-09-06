"""Tests for the shared credential-failure helper in
``src/workers/tasks/_integration_health.py``.

An ``EncryptionError`` decrypting a ``CarrierIntegration`` token is a
permanent (non-transient) failure — see the module docstring. These tests
cover the helper in isolation from any specific Celery task.
"""

from __future__ import annotations

import pytest
from fleetmule_core.models.carrier import Carrier as Client
from fleetmule_core.models.carrier_integration import (
    CarrierIntegration,
    IntegrationRegion,
    IntegrationStatus,
    TelematicsProvider,
)
from sqlmodel.ext.asyncio.session import AsyncSession
from structlog.testing import capture_logs


async def _make_carrier(db: AsyncSession, *, usdot: str) -> Client:
    carrier = Client(name="Integration Health Test Carrier", usdot_number=usdot)
    await carrier.save(db)
    return carrier


async def _make_integration(
    db: AsyncSession, carrier: Client, **overrides
) -> CarrierIntegration:
    defaults = {
        "client_id": carrier.id,
        "provider": TelematicsProvider.samsara,
        "api_token_encrypted": "corrupted-not-a-fernet-token",
        "region": IntegrationRegion.us,
        "status": IntegrationStatus.active,
    }
    defaults.update(overrides)
    integration = CarrierIntegration(**defaults)
    await integration.save(db)
    return integration


class TestMarkIntegrationCredentialsUnreadable:
    @pytest.mark.asyncio
    async def test_sets_status_error_and_default_message(self, db: AsyncSession):
        from src.workers.tasks._integration_health import (
            DEFAULT_UNREADABLE_CREDENTIALS_MESSAGE,
            mark_integration_credentials_unreadable,
        )

        carrier = await _make_carrier(db, usdot="9100001")
        integration = await _make_integration(db, carrier)

        await mark_integration_credentials_unreadable(db, integration)

        assert integration.status == IntegrationStatus.error
        assert integration.last_sync_error == DEFAULT_UNREADABLE_CREDENTIALS_MESSAGE

    @pytest.mark.asyncio
    async def test_custom_reason_is_persisted(self, db: AsyncSession):
        from src.workers.tasks._integration_health import (
            mark_integration_credentials_unreadable,
        )

        carrier = await _make_carrier(db, usdot="9100002")
        integration = await _make_integration(db, carrier)

        await mark_integration_credentials_unreadable(
            db, integration, reason="custom unreadable message"
        )

        assert integration.status == IntegrationStatus.error
        assert integration.last_sync_error == "custom unreadable message"

    @pytest.mark.asyncio
    async def test_last_sync_at_untouched(self, db: AsyncSession):
        from datetime import UTC, datetime

        from src.workers.tasks._integration_health import (
            mark_integration_credentials_unreadable,
        )

        carrier = await _make_carrier(db, usdot="9100003")
        original_sync_at = datetime(2026, 1, 1, tzinfo=UTC)
        integration = await _make_integration(
            db, carrier, last_sync_at=original_sync_at
        )

        await mark_integration_credentials_unreadable(db, integration)

        assert integration.last_sync_at is not None
        # SQLite loses tz-awareness on read; compare naive values.
        assert integration.last_sync_at.replace(
            tzinfo=None
        ) == original_sync_at.replace(tzinfo=None)

    @pytest.mark.asyncio
    async def test_logs_single_structured_warning(self, db: AsyncSession):
        from src.workers.tasks._integration_health import (
            mark_integration_credentials_unreadable,
        )

        carrier = await _make_carrier(db, usdot="9100004")
        integration = await _make_integration(db, carrier)

        with capture_logs() as logs:
            await mark_integration_credentials_unreadable(db, integration)

        warnings = [
            log
            for log in logs
            if log.get("event") == "safety_integration_credential_unreadable"
        ]
        assert len(warnings) == 1
        assert warnings[0]["log_level"] == "warning"
        assert warnings[0]["integration_id"] == integration.id
        assert warnings[0]["client_id"] == carrier.id
        assert warnings[0]["provider"] == str(integration.provider)
