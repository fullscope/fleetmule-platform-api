"""Integration tests for permit_automation Celery task helpers."""

from __future__ import annotations

import pytest
from fleetmule_core.models.carrier import Carrier as Client
from fleetmule_core.models.driver import Vehicle
from fleetmule_core.models.permit import PermitStatus, PermitType, VehiclePermit
from sqlmodel.ext.asyncio.session import AsyncSession

# Temporarily disabled: the permit browser-automation Celery task
# (_get_document_browser / run_permit_automation) is under active change
# (KY KYID migration, NY OSCAR wizard fixes, message sanitization, NM removal).
# Re-enable once the portal integrations stabilize.
pytestmark = pytest.mark.skip(
    reason="Permit browser automations under active change — temporarily disabled"
)

# ---------------------------------------------------------------------------
# Helpers
# ---------------------------------------------------------------------------


async def _create_carrier(db: AsyncSession, usdot: str = "8999001") -> Client:
    carrier = Client(
        name="Automation Task Test Carrier",
        usdot_number=usdot,
        driver_count=1,
        vehicle_count=1,
    )
    await carrier.save(db)
    return carrier


async def _create_vehicle(db: AsyncSession, client_id: int) -> Vehicle:
    vehicle = Vehicle(
        client_id=client_id,
        unit_number="UNIT-PA-01",
        vin="1HGBH41JXMN109186",
        vehicle_type="tractor",
        status="active",
    )
    await vehicle.save(db)
    return vehicle


async def _create_permit(
    db: AsyncSession,
    client_id: int,
    vehicle_id: int,
    permit_type: PermitType = PermitType.oregon,
    status: PermitStatus = PermitStatus.pending,
    retry_count: int = 0,
) -> VehiclePermit:
    permit = VehiclePermit(
        client_id=client_id,
        vehicle_id=vehicle_id,
        permit_type=permit_type,
        status=status,
        retry_count=retry_count,
    )
    await permit.save(db)
    return permit


# ---------------------------------------------------------------------------
# Tests: _get_automation_class
# ---------------------------------------------------------------------------


class TestGetAutomationClass:
    """_get_automation_class must return None for unregistered permit types."""

    def test_returns_none_for_unknown_permit_type(self):
        """Unregistered permit type must return None."""
        from src.workers.tasks.permit_automation import _get_automation_class

        result = _get_automation_class("unknown_state")
        assert result is None

    def test_returns_automation_class_for_oregon(self):
        """Oregon is a registered permit type — must return its automation class."""
        from src.workers.tasks.permit_automation import _get_automation_class

        result = _get_automation_class("oregon")
        assert result is not None

    def test_returns_none_for_empty_string(self):
        """Empty string permit type must return None without raising."""
        from src.workers.tasks.permit_automation import _get_automation_class

        result = _get_automation_class("")
        assert result is None


# ---------------------------------------------------------------------------
# Tests: _mark_permit_failed
# ---------------------------------------------------------------------------


class TestMarkPermitFailed:
    """_mark_permit_failed must update permit status and create a failure task."""

    async def test_mark_permit_failed_sets_status_to_failed(self, db):
        """_mark_permit_failed must set permit.status = failed."""
        from contextlib import asynccontextmanager
        from unittest.mock import AsyncMock, patch

        carrier = await _create_carrier(db)
        vehicle = await _create_vehicle(db, carrier.id)
        permit = await _create_permit(db, carrier.id, vehicle.id)

        original_id = permit.id

        @asynccontextmanager
        async def mock_get_async_db():
            yield db

        with patch(
            "src.workers.tasks.permit_automation.get_async_db", mock_get_async_db
        ):
            from src.workers.tasks.permit_automation import _mark_permit_failed

            await _mark_permit_failed(original_id, "Playwright crashed")

        # Re-fetch from db to verify changes
        updated = await db.get(VehiclePermit, original_id)
        assert updated.status == PermitStatus.failed
        assert "Permanently failed" in updated.error_message
        assert "Playwright crashed" in updated.error_message

    async def test_mark_permit_failed_increments_retry_count(self, db):
        """_mark_permit_failed must increment permit.retry_count."""
        from contextlib import asynccontextmanager
        from unittest.mock import patch

        carrier = await _create_carrier(db, usdot="8999002")
        vehicle = await _create_vehicle(db, carrier.id)
        permit = await _create_permit(db, carrier.id, vehicle.id, retry_count=2)
        original_id = permit.id

        @asynccontextmanager
        async def mock_get_async_db():
            yield db

        with patch(
            "src.workers.tasks.permit_automation.get_async_db", mock_get_async_db
        ):
            from src.workers.tasks.permit_automation import _mark_permit_failed

            await _mark_permit_failed(original_id, "Max retries reached")

        updated = await db.get(VehiclePermit, original_id)
        assert updated.retry_count == 3

    async def test_mark_permit_failed_handles_missing_permit_gracefully(self, db):
        """_mark_permit_failed must not raise when the permit no longer exists."""
        from contextlib import asynccontextmanager
        from unittest.mock import patch

        @asynccontextmanager
        async def mock_get_async_db():
            yield db

        with patch(
            "src.workers.tasks.permit_automation.get_async_db", mock_get_async_db
        ):
            from src.workers.tasks.permit_automation import _mark_permit_failed

            # Should not raise — permit 999999 does not exist
            await _mark_permit_failed(999999, "some error")
