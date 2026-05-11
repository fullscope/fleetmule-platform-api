"""Unit tests for permit_renewal_service."""

from datetime import UTC, datetime, timedelta
from unittest.mock import AsyncMock, MagicMock, patch

import pytest
from fleetmule_core.models.permit import PermitStatus, PermitType, VehiclePermit


def _make_permit(
    *,
    id: int = 1,
    client_id: int = 10,
    vehicle_id: int = 20,
    permit_type: PermitType = PermitType.oregon,
    status: PermitStatus = PermitStatus.completed,
    state_code: str | None = "OR",
    renewal_due_at: datetime | None = None,
    auto_renew: bool = False,
) -> VehiclePermit:
    """Build a VehiclePermit without persisting it."""
    permit = VehiclePermit(
        client_id=client_id,
        vehicle_id=vehicle_id,
        permit_type=permit_type,
        status=status,
        state_code=state_code,
        renewal_due_at=renewal_due_at,
        auto_renew=auto_renew,
    )
    permit.id = id
    return permit


def _make_db() -> AsyncMock:
    """Return a lightweight mock of AsyncSession."""
    db = AsyncMock()
    db.add = MagicMock()
    return db


# ===========================================================================
# scan_upcoming_renewals
# ===========================================================================


class TestScanUpcomingRenewals:
    """Unit tests for scan_upcoming_renewals."""

    async def test_scan_returns_permits_within_window(self, db):
        """Permits with renewal_due_at within days_ahead must be returned."""
        from src.services.permit_renewal_service import scan_upcoming_renewals

        carrier_id = 100

        from fleetmule_core.models.carrier import Carrier as Client

        carrier = Client(
            name="Scan Carrier", usdot_number="SCAN001", driver_count=1, vehicle_count=1
        )
        await carrier.save(db)
        carrier_id = carrier.id

        from fleetmule_core.models.driver import Vehicle

        vehicle = Vehicle(
            client_id=carrier_id, unit_number="S-001", vin="SCAN0001234567890"
        )
        await vehicle.save(db)

        # Permit due in 10 days (within default 30-day window)
        due_soon = _make_permit(
            client_id=carrier_id,
            vehicle_id=vehicle.id,
            renewal_due_at=datetime.now(UTC) + timedelta(days=10),
            status=PermitStatus.completed,
        )
        due_soon.id = None
        await due_soon.save(db)

        results = await scan_upcoming_renewals(db, days_ahead=30)
        permit_ids = [p.id for p in results]
        assert due_soon.id in permit_ids

    async def test_scan_excludes_permits_outside_window(self, db):
        """Permits with renewal_due_at beyond days_ahead must NOT be returned."""
        from fleetmule_core.models.carrier import Carrier as Client
        from fleetmule_core.models.driver import Vehicle

        from src.services.permit_renewal_service import scan_upcoming_renewals

        carrier = Client(
            name="Scan Carrier2",
            usdot_number="SCAN002",
            driver_count=1,
            vehicle_count=1,
        )
        await carrier.save(db)

        vehicle = Vehicle(
            client_id=carrier.id, unit_number="S-002", vin="SCAN0021234567890"
        )
        await vehicle.save(db)

        # Permit due in 60 days (outside 30-day window)
        far_permit = _make_permit(
            client_id=carrier.id,
            vehicle_id=vehicle.id,
            renewal_due_at=datetime.now(UTC) + timedelta(days=60),
            status=PermitStatus.completed,
        )
        far_permit.id = None
        await far_permit.save(db)

        results = await scan_upcoming_renewals(db, days_ahead=30)
        permit_ids = [p.id for p in results]
        assert far_permit.id not in permit_ids

    async def test_scan_excludes_non_completed_permits(self, db):
        """Only permits with status=completed should be returned."""
        from fleetmule_core.models.carrier import Carrier as Client
        from fleetmule_core.models.driver import Vehicle

        from src.services.permit_renewal_service import scan_upcoming_renewals

        carrier = Client(
            name="Scan Carrier3",
            usdot_number="SCAN003",
            driver_count=1,
            vehicle_count=1,
        )
        await carrier.save(db)

        vehicle = Vehicle(
            client_id=carrier.id, unit_number="S-003", vin="SCAN0031234567890"
        )
        await vehicle.save(db)

        # Pending permit with near renewal_due_at
        pending_permit = VehiclePermit(
            client_id=carrier.id,
            vehicle_id=vehicle.id,
            permit_type=PermitType.oregon,
            status=PermitStatus.pending,
            renewal_due_at=datetime.now(UTC) + timedelta(days=5),
        )
        await pending_permit.save(db)

        # Failed permit with near renewal_due_at
        failed_permit = VehiclePermit(
            client_id=carrier.id,
            vehicle_id=vehicle.id,
            permit_type=PermitType.new_mexico,
            status=PermitStatus.failed,
            renewal_due_at=datetime.now(UTC) + timedelta(days=5),
        )
        await failed_permit.save(db)

        results = await scan_upcoming_renewals(db, days_ahead=30)
        permit_ids = [p.id for p in results]
        assert pending_permit.id not in permit_ids
        assert failed_permit.id not in permit_ids

    async def test_scan_excludes_permits_without_renewal_due_at(self, db):
        """Permits with renewal_due_at=None must never be returned."""
        from fleetmule_core.models.carrier import Carrier as Client
        from fleetmule_core.models.driver import Vehicle

        from src.services.permit_renewal_service import scan_upcoming_renewals

        carrier = Client(
            name="Scan Carrier4",
            usdot_number="SCAN004",
            driver_count=1,
            vehicle_count=1,
        )
        await carrier.save(db)

        vehicle = Vehicle(
            client_id=carrier.id, unit_number="S-004", vin="SCAN0041234567890"
        )
        await vehicle.save(db)

        permit_no_renewal = VehiclePermit(
            client_id=carrier.id,
            vehicle_id=vehicle.id,
            permit_type=PermitType.oregon,
            status=PermitStatus.completed,
            renewal_due_at=None,
        )
        await permit_no_renewal.save(db)

        results = await scan_upcoming_renewals(db, days_ahead=30)
        permit_ids = [p.id for p in results]
        assert permit_no_renewal.id not in permit_ids


# ===========================================================================
# trigger_renewal
# ===========================================================================


class TestTriggerRenewal:
    """Unit tests for trigger_renewal."""

    async def test_trigger_renewal_creates_new_permit_with_correct_fields(self, db):
        """trigger_renewal must create a new permit copying type/client/vehicle/state."""
        from fleetmule_core.models.carrier import Carrier as Client
        from fleetmule_core.models.driver import Vehicle

        from src.services.permit_renewal_service import trigger_renewal

        carrier = Client(
            name="Renew Carrier1",
            usdot_number="RENEW001",
            driver_count=1,
            vehicle_count=1,
        )
        await carrier.save(db)

        vehicle = Vehicle(
            client_id=carrier.id, unit_number="R-001", vin="RENEW0011234567890"
        )
        await vehicle.save(db)

        original = VehiclePermit(
            client_id=carrier.id,
            vehicle_id=vehicle.id,
            permit_type=PermitType.new_mexico,
            status=PermitStatus.completed,
            state_code="NM",
        )
        await original.save(db)

        with patch("src.workers.celery_app.app.send_task"):
            new_permit = await trigger_renewal(db, original)

        assert new_permit.id is not None
        assert new_permit.id != original.id
        assert new_permit.permit_type == original.permit_type
        assert new_permit.client_id == original.client_id
        assert new_permit.vehicle_id == original.vehicle_id
        assert new_permit.state_code == original.state_code
        assert new_permit.status == PermitStatus.triggered

    async def test_trigger_renewal_sets_renewed_from_id(self, db):
        """trigger_renewal must set renewed_from_id to the original permit's id."""
        from fleetmule_core.models.carrier import Carrier as Client
        from fleetmule_core.models.driver import Vehicle

        from src.services.permit_renewal_service import trigger_renewal

        carrier = Client(
            name="Renew Carrier2",
            usdot_number="RENEW002",
            driver_count=1,
            vehicle_count=1,
        )
        await carrier.save(db)

        vehicle = Vehicle(
            client_id=carrier.id, unit_number="R-002", vin="RENEW0021234567890"
        )
        await vehicle.save(db)

        original = VehiclePermit(
            client_id=carrier.id,
            vehicle_id=vehicle.id,
            permit_type=PermitType.oregon,
            status=PermitStatus.completed,
        )
        await original.save(db)

        with patch("src.workers.celery_app.app.send_task"):
            new_permit = await trigger_renewal(db, original)

        assert new_permit.renewed_from_id == original.id

    async def test_trigger_renewal_sets_renewal_triggered_at(self, db):
        """trigger_renewal must set renewal_triggered_at to approximately now."""
        from fleetmule_core.models.carrier import Carrier as Client
        from fleetmule_core.models.driver import Vehicle

        from src.services.permit_renewal_service import trigger_renewal

        carrier = Client(
            name="Renew Carrier3",
            usdot_number="RENEW003",
            driver_count=1,
            vehicle_count=1,
        )
        await carrier.save(db)

        vehicle = Vehicle(
            client_id=carrier.id, unit_number="R-003", vin="RENEW0031234567890"
        )
        await vehicle.save(db)

        original = VehiclePermit(
            client_id=carrier.id,
            vehicle_id=vehicle.id,
            permit_type=PermitType.oregon,
            status=PermitStatus.completed,
        )
        await original.save(db)

        before = datetime.now(UTC)
        with patch("src.workers.celery_app.app.send_task"):
            new_permit = await trigger_renewal(db, original)
        after = datetime.now(UTC)

        assert new_permit.renewal_triggered_at is not None
        triggered = new_permit.renewal_triggered_at
        # SQLite stores without timezone; compare naive vs naive
        if triggered.tzinfo is None:
            triggered = triggered.replace(tzinfo=UTC)
        assert before <= triggered <= after

    async def test_trigger_renewal_dispatches_celery_task(self, db):
        """trigger_renewal must dispatch run_permit_automation for the new permit."""
        from fleetmule_core.models.carrier import Carrier as Client
        from fleetmule_core.models.driver import Vehicle

        from src.services.permit_renewal_service import trigger_renewal

        carrier = Client(
            name="Renew Carrier4",
            usdot_number="RENEW004",
            driver_count=1,
            vehicle_count=1,
        )
        await carrier.save(db)

        vehicle = Vehicle(
            client_id=carrier.id, unit_number="R-004", vin="RENEW0041234567890"
        )
        await vehicle.save(db)

        original = VehiclePermit(
            client_id=carrier.id,
            vehicle_id=vehicle.id,
            permit_type=PermitType.oregon,
            status=PermitStatus.completed,
        )
        await original.save(db)

        dispatched: list[dict] = []

        def fake_send_task(name, args=None, queue=None, **kwargs):
            dispatched.append({"name": name, "args": args, "queue": queue})

        with patch("src.workers.celery_app.app.send_task", side_effect=fake_send_task):
            new_permit = await trigger_renewal(db, original)

        assert len(dispatched) == 1
        assert "permit_automation" in dispatched[0]["name"]
        assert dispatched[0]["args"] == [new_permit.id]


# ===========================================================================
# process_auto_renewals
# ===========================================================================


class TestProcessAutoRenewals:
    """Unit tests for process_auto_renewals."""

    async def test_process_auto_renewals_auto_renews_when_flag_is_true(self, db):
        """Permits with auto_renew=True must have trigger_renewal called."""
        from fleetmule_core.models.carrier import Carrier as Client
        from fleetmule_core.models.driver import Vehicle

        from src.services.permit_renewal_service import process_auto_renewals

        carrier = Client(
            name="Auto Carrier1",
            usdot_number="AUTO001",
            driver_count=1,
            vehicle_count=1,
        )
        await carrier.save(db)

        vehicle = Vehicle(
            client_id=carrier.id, unit_number="A-001", vin="AUTO0011234567890"
        )
        await vehicle.save(db)

        permit = VehiclePermit(
            client_id=carrier.id,
            vehicle_id=vehicle.id,
            permit_type=PermitType.oregon,
            status=PermitStatus.completed,
            renewal_due_at=datetime.now(UTC) + timedelta(days=5),
            auto_renew=True,
        )
        await permit.save(db)

        with patch("src.workers.celery_app.app.send_task"):
            summary = await process_auto_renewals(db, days_ahead=30)

        assert summary["auto_renewed"] >= 1
        assert summary["total_upcoming"] >= 1

    async def test_process_auto_renewals_creates_task_when_flag_is_false(self, db):
        """Permits with auto_renew=False must create an ops task instead."""
        from fleetmule_core.models.carrier import Carrier as Client
        from fleetmule_core.models.driver import Vehicle
        from fleetmule_core.models.task import Task

        from src.services.permit_renewal_service import process_auto_renewals

        carrier = Client(
            name="Auto Carrier2",
            usdot_number="AUTO002",
            driver_count=1,
            vehicle_count=1,
        )
        await carrier.save(db)

        vehicle = Vehicle(
            client_id=carrier.id, unit_number="A-002", vin="AUTO0021234567890"
        )
        await vehicle.save(db)

        permit = VehiclePermit(
            client_id=carrier.id,
            vehicle_id=vehicle.id,
            permit_type=PermitType.new_mexico,
            status=PermitStatus.completed,
            renewal_due_at=datetime.now(UTC) + timedelta(days=5),
            auto_renew=False,
        )
        await permit.save(db)

        summary = await process_auto_renewals(db, days_ahead=30)

        assert summary["manual_alerts_created"] >= 1
        assert summary["total_upcoming"] >= 1

    async def test_process_auto_renewals_returns_correct_summary_counts(self, db):
        """process_auto_renewals must return accurate counts in the summary dict."""
        from fleetmule_core.models.carrier import Carrier as Client
        from fleetmule_core.models.driver import Vehicle

        from src.services.permit_renewal_service import process_auto_renewals

        carrier = Client(
            name="Auto Carrier3",
            usdot_number="AUTO003",
            driver_count=1,
            vehicle_count=1,
        )
        await carrier.save(db)

        vehicle = Vehicle(
            client_id=carrier.id, unit_number="A-003", vin="AUTO0031234567890"
        )
        await vehicle.save(db)

        # 2 auto-renew, 1 manual
        for i in range(2):
            p = VehiclePermit(
                client_id=carrier.id,
                vehicle_id=vehicle.id,
                permit_type=PermitType.oregon,
                status=PermitStatus.completed,
                renewal_due_at=datetime.now(UTC) + timedelta(days=5),
                auto_renew=True,
            )
            await p.save(db)

        p_manual = VehiclePermit(
            client_id=carrier.id,
            vehicle_id=vehicle.id,
            permit_type=PermitType.new_mexico,
            status=PermitStatus.completed,
            renewal_due_at=datetime.now(UTC) + timedelta(days=5),
            auto_renew=False,
        )
        await p_manual.save(db)

        with patch("src.workers.celery_app.app.send_task"):
            summary = await process_auto_renewals(db, days_ahead=30)

        assert summary["auto_renewed"] == 2
        assert summary["manual_alerts_created"] == 1
        assert summary["total_upcoming"] == 3

    async def test_process_auto_renewals_returns_zero_when_nothing_due(self, db):
        """process_auto_renewals must return zeros when no permits need renewal."""
        from src.services.permit_renewal_service import process_auto_renewals

        summary = await process_auto_renewals(db, days_ahead=1)

        assert summary["auto_renewed"] == 0
        assert summary["manual_alerts_created"] == 0
        assert summary["total_upcoming"] == 0
