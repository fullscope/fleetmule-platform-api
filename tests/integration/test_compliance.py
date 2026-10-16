"""
Integration tests for compliance endpoints:
- GET /inspections
- GET /inspections/{id}/violations
- GET /crashes
- GET /violations
- GET /sync-status
- POST /sync
"""

import importlib.util
from datetime import UTC, date, datetime, timedelta
from unittest.mock import AsyncMock, MagicMock, patch

import pytest
from fleetmule_core.models.carrier import (
    Alert,
    AlertSeverity,
    AlertStatus,
    UserClientMembership,
)
from fleetmule_core.models.carrier import Carrier as Client
from fleetmule_core.models.dispute import (
    Dispute,
    DisputeResolution,
    DisputeStatus,
    Lawyer,
)
from fleetmule_core.models.driver import Driver, DriverStatus, Vehicle
from fleetmule_core.models.fmcsa import (
    FmcsaCrash,
    FmcsaDataType,
    FmcsaInspection,
    FmcsaSyncLog,
    FmcsaSyncStatus,
    FmcsaViolation,
    ViolationType,
)
from fleetmule_core.models.user import User
from fleetmule_core.rbac.carrier_role_service import auto_assign_carrier_owner
from httpx import AsyncClient
from sqlalchemy.ext.asyncio import AsyncSession, create_async_engine
from sqlmodel import SQLModel
from sqlmodel.ext.asyncio.session import AsyncSession as SQLModelSession

from src.api.v1.endpoints import compliance as compliance_endpoints
from tests.conftest import ENG776_IN_CORE, requires_eng776_core

# ---------------------------------------------------------------------------
# Helpers
# ---------------------------------------------------------------------------


async def _make_client_with_dot(db: AsyncSession, usdot: str = "1234567") -> Client:
    c = Client(
        name="Test Carrier LLC",
        usdot_number=usdot,
        driver_count=5,
        vehicle_count=3,
    )
    await c.save(db)
    return c


async def _add_membership(db: AsyncSession, user: User, carrier: Client) -> None:
    """Add UserClientMembership only (no carrier role).

    Use this for tests that verify permission-denial at the carrier-permission
    level.  For tests that need the user to fully access the carrier (including
    carrier-tier permission checks), use ``_add_carrier_owner_access`` below.
    """
    m = UserClientMembership(
        user_id=user.id,
        client_id=carrier.id,
        access_scope="full",
    )
    await m.save(db)
    # NOTE: no auto_assign_carrier_owner — test_user will get 403 at ClientDep
    # (no user_carrier_roles row), which is still a 403 so permission-denial
    # assertions remain valid.


async def _add_carrier_owner_access(
    db: AsyncSession, user: User, carrier: Client
) -> None:
    """Add UserClientMembership + carrier_owner role for *user* on *carrier*."""
    m = UserClientMembership(
        user_id=user.id,
        client_id=carrier.id,
        access_scope="full",
    )
    await m.save(db)
    await auto_assign_carrier_owner(db, user=user, carrier=carrier)


async def _make_inspection(
    db: AsyncSession,
    client_id: int,
    raw_payload: dict | None = None,
    **kwargs,
) -> FmcsaInspection:
    defaults: dict = {
        "client_id": client_id,
        "carrier_usdot": "1234567",
        "report_number": "RPT-001",
        "inspection_date": date(2025, 1, 15),
        "total_violations_count": 2,
    }
    defaults.update(kwargs)
    if raw_payload is not None:
        defaults["raw_payload"] = raw_payload
    insp = FmcsaInspection(**defaults)
    await insp.save(db)
    return insp


async def _make_violation(
    db: AsyncSession, inspection_id: int, **kwargs
) -> FmcsaViolation:
    defaults: dict = {
        "inspection_id": inspection_id,
        "violation_code": "393.9A",
        "violation_type": ViolationType.vehicle,
        "oos_status": False,
    }
    defaults.update(kwargs)
    v = FmcsaViolation(**defaults)
    await v.save(db)
    return v


async def _make_dispute(
    db: AsyncSession,
    client_id: int,
    violation: FmcsaViolation | None = None,
    **kwargs,
) -> Dispute:
    """Create a Dispute, populating the durable snapshot columns from *violation*
    the way ``dispute_service.open_dispute`` does at creation time."""
    defaults: dict = {
        "client_id": client_id,
        "status": DisputeStatus.open,
        "opened_at": datetime.now(UTC),
    }
    if violation is not None:
        defaults["violation_id"] = violation.id
        defaults["violation_code"] = violation.violation_code
        defaults["inspection_id"] = violation.inspection_id
        defaults["inspection_report_number"] = f"RPT-{violation.inspection_id}"
    defaults.update(kwargs)
    d = Dispute(**defaults)
    await d.save(db)
    return d


async def _make_lawyer(db: AsyncSession, client_id: int, **kwargs) -> Lawyer:
    defaults: dict = {
        "client_id": client_id,
        "name": "Jane Lawyer",
        "email": "jane@example.com",
    }
    defaults.update(kwargs)
    lawyer = Lawyer(**defaults)
    await lawyer.save(db)
    return lawyer


async def _make_crash(db: AsyncSession, client_id: int, **kwargs) -> FmcsaCrash:
    defaults: dict = {
        "client_id": client_id,
        "carrier_usdot": "1234567",
        "report_number": "CRASH-001",
        "crash_date": date(2025, 3, 10),
        "fatalities": 0,
        "injuries": 1,
    }
    defaults.update(kwargs)
    c = FmcsaCrash(**defaults)
    await c.save(db)
    return c


async def _make_sync_log(
    db: AsyncSession,
    client_id: int,
    data_type: FmcsaDataType = FmcsaDataType.inspections,
) -> FmcsaSyncLog:
    log = FmcsaSyncLog(
        client_id=client_id,
        data_type=data_type,
        last_synced_at=datetime.now(UTC),
        record_count=5,
        status=FmcsaSyncStatus.success,
    )
    await log.save(db)
    return log


async def _make_driver(db: AsyncSession, client_id: int, **kwargs) -> Driver:
    defaults = {
        "client_id": client_id,
        "first_name": "John",
        "last_name": "Doe",
    }
    defaults.update(kwargs)
    d = Driver(**defaults)
    await d.save(db)
    return d


async def _make_vehicle(db: AsyncSession, client_id: int, **kwargs) -> Vehicle:
    defaults = {
        "client_id": client_id,
        "unit_number": "UNIT-001",
    }
    defaults.update(kwargs)
    v = Vehicle(**defaults)
    await v.save(db)
    return v


# ---------------------------------------------------------------------------
# GET /inspections
# ---------------------------------------------------------------------------


class TestGetInspectionsEndpoint:
    """Test GET /api/v1/carriers/{client_id}/compliance/inspections"""

    @pytest.mark.asyncio
    async def test_get_inspections_empty_returns_empty_list(
        self,
        client: AsyncClient,
        db: AsyncSession,
        admin_user: User,
        admin_token: str,
    ):
        """Returns empty list when no inspections exist for client."""
        carrier = await _make_client_with_dot(db)
        await _add_carrier_owner_access(db, admin_user, carrier)

        response = await client.get(
            f"/api/v1/carriers/{carrier.id}/compliance/inspections",
            headers={"Authorization": f"Bearer {admin_token}"},
        )

        assert response.status_code == 200
        assert response.json() == []

    @pytest.mark.asyncio
    async def test_get_inspections_returns_client_inspections(
        self,
        client: AsyncClient,
        db: AsyncSession,
        admin_user: User,
        admin_token: str,
    ):
        """Returns inspections belonging to the client, ordered by date desc."""
        carrier = await _make_client_with_dot(db)
        await _add_carrier_owner_access(db, admin_user, carrier)

        insp1 = await _make_inspection(
            db,
            carrier.id,
            report_number="RPT-001",
            inspection_date=date(2025, 1, 1),
        )
        insp2 = await _make_inspection(
            db,
            carrier.id,
            report_number="RPT-002",
            inspection_date=date(2025, 6, 1),
        )

        response = await client.get(
            f"/api/v1/carriers/{carrier.id}/compliance/inspections",
            headers={"Authorization": f"Bearer {admin_token}"},
        )

        assert response.status_code == 200
        data = response.json()
        assert len(data) == 2
        # Should be ordered by inspection_date descending
        assert data[0]["report_number"] == insp2.report_number
        assert data[1]["report_number"] == insp1.report_number

    @pytest.mark.asyncio
    async def test_get_inspections_excludes_other_clients(
        self,
        client: AsyncClient,
        db: AsyncSession,
        admin_user: User,
        admin_token: str,
    ):
        """Inspections from other clients are not returned."""
        carrier = await _make_client_with_dot(db, usdot="1111111")
        other_carrier = await _make_client_with_dot(db, usdot="2222222")
        await _add_carrier_owner_access(db, admin_user, carrier)

        # Add inspection to other carrier
        await _make_inspection(db, other_carrier.id, report_number="OTHER-001")

        response = await client.get(
            f"/api/v1/carriers/{carrier.id}/compliance/inspections",
            headers={"Authorization": f"Bearer {admin_token}"},
        )

        assert response.status_code == 200
        assert response.json() == []

    @pytest.mark.asyncio
    async def test_get_inspections_no_dot_returns_400(
        self,
        client: AsyncClient,
        db: AsyncSession,
        admin_user: User,
        admin_token: str,
    ):
        """Returns 400 when client has an empty DOT number."""
        # usdot_number is NOT NULL in DB; use empty string to simulate missing DOT
        carrier = Client(
            name="No DOT Co", usdot_number="", driver_count=1, vehicle_count=1
        )
        await carrier.save(db)
        await _add_carrier_owner_access(db, admin_user, carrier)

        response = await client.get(
            f"/api/v1/carriers/{carrier.id}/compliance/inspections",
            headers={"Authorization": f"Bearer {admin_token}"},
        )

        assert response.status_code == 400
        assert "DOT" in response.json()["detail"]

    @pytest.mark.asyncio
    async def test_get_inspections_response_schema(
        self,
        client: AsyncClient,
        db: AsyncSession,
        admin_user: User,
        admin_token: str,
    ):
        """Response matches InspectionRead schema fields."""
        carrier = await _make_client_with_dot(db)
        await _add_carrier_owner_access(db, admin_user, carrier)
        await _make_inspection(
            db,
            carrier.id,
            report_number="RPT-SCHEMA",
            inspection_date=date(2025, 5, 20),
            state="TX",
            level=1,
            oos_vehicle=True,
            total_violations_count=3,
        )

        response = await client.get(
            f"/api/v1/carriers/{carrier.id}/compliance/inspections",
            headers={"Authorization": f"Bearer {admin_token}"},
        )

        assert response.status_code == 200
        item = response.json()[0]
        assert "id" in item
        assert item["report_number"] == "RPT-SCHEMA"
        assert item["inspection_date"] == "2025-05-20"
        assert item["state"] == "TX"
        assert item["level"] == 1
        assert item["oos_vehicle"] is True
        assert item["total_violations_count"] == 3


# ---------------------------------------------------------------------------
# GET /inspections/{inspection_id}/violations
# ---------------------------------------------------------------------------


class TestGetInspectionViolationsEndpoint:
    """Test GET /api/v1/carriers/{client_id}/compliance/inspections/{id}/violations"""

    @pytest.mark.asyncio
    async def test_get_inspection_violations_returns_violations(
        self,
        client: AsyncClient,
        db: AsyncSession,
        admin_user: User,
        admin_token: str,
    ):
        """Returns violations for the specified inspection."""
        carrier = await _make_client_with_dot(db)
        await _add_carrier_owner_access(db, admin_user, carrier)
        insp = await _make_inspection(db, carrier.id)
        await _make_violation(db, insp.id, violation_code="393.9A")
        await _make_violation(db, insp.id, violation_code="395.8")

        response = await client.get(
            f"/api/v1/carriers/{carrier.id}/compliance/inspections/{insp.id}/violations",
            headers={"Authorization": f"Bearer {admin_token}"},
        )

        assert response.status_code == 200
        data = response.json()
        assert len(data) == 2
        codes = {d["violation_code"] for d in data}
        assert codes == {"393.9A", "395.8"}

    @pytest.mark.asyncio
    async def test_get_inspection_violations_returns_empty_list(
        self,
        client: AsyncClient,
        db: AsyncSession,
        admin_user: User,
        admin_token: str,
    ):
        """Returns empty list when inspection has no violations."""
        carrier = await _make_client_with_dot(db)
        await _add_carrier_owner_access(db, admin_user, carrier)
        insp = await _make_inspection(db, carrier.id)

        response = await client.get(
            f"/api/v1/carriers/{carrier.id}/compliance/inspections/{insp.id}/violations",
            headers={"Authorization": f"Bearer {admin_token}"},
        )

        assert response.status_code == 200
        assert response.json() == []

    @pytest.mark.asyncio
    async def test_get_inspection_violations_not_found_returns_404(
        self,
        client: AsyncClient,
        db: AsyncSession,
        admin_user: User,
        admin_token: str,
    ):
        """Returns 404 when inspection does not exist."""
        carrier = await _make_client_with_dot(db)
        await _add_carrier_owner_access(db, admin_user, carrier)

        response = await client.get(
            f"/api/v1/carriers/{carrier.id}/compliance/inspections/99999/violations",
            headers={"Authorization": f"Bearer {admin_token}"},
        )

        assert response.status_code == 404

    @pytest.mark.asyncio
    async def test_get_inspection_violations_cross_client_returns_404(
        self,
        client: AsyncClient,
        db: AsyncSession,
        admin_user: User,
        admin_token: str,
    ):
        """Cannot access violations for an inspection belonging to another client."""
        carrier = await _make_client_with_dot(db, usdot="1111111")
        other_carrier = await _make_client_with_dot(db, usdot="2222222")
        await _add_carrier_owner_access(db, admin_user, carrier)

        # Inspection belongs to other_carrier
        insp = await _make_inspection(db, other_carrier.id)
        await _make_violation(db, insp.id)

        response = await client.get(
            f"/api/v1/carriers/{carrier.id}/compliance/inspections/{insp.id}/violations",
            headers={"Authorization": f"Bearer {admin_token}"},
        )

        assert response.status_code == 404

    @pytest.mark.asyncio
    async def test_get_inspection_violations_response_schema(
        self,
        client: AsyncClient,
        db: AsyncSession,
        admin_user: User,
        admin_token: str,
    ):
        """Response fields match ViolationRead schema."""
        carrier = await _make_client_with_dot(db)
        await _add_carrier_owner_access(db, admin_user, carrier)
        insp = await _make_inspection(db, carrier.id)
        await _make_violation(
            db,
            insp.id,
            violation_code="393.9A",
            violation_type=ViolationType.vehicle,
            oos_status=True,
            basic_category="Vehicle Maintenance",
        )

        response = await client.get(
            f"/api/v1/carriers/{carrier.id}/compliance/inspections/{insp.id}/violations",
            headers={"Authorization": f"Bearer {admin_token}"},
        )

        assert response.status_code == 200
        item = response.json()[0]
        assert item["violation_code"] == "393.9A"
        assert item["violation_type"] == "vehicle"
        assert item["oos_status"] is True
        assert item["basic_category"] == "Vehicle Maintenance"
        assert item["inspection_id"] == insp.id


# ---------------------------------------------------------------------------
# GET /crashes
# ---------------------------------------------------------------------------


class TestGetCrashesEndpoint:
    """Test GET /api/v1/carriers/{client_id}/compliance/crashes"""

    @pytest.mark.asyncio
    async def test_get_crashes_empty_returns_empty_list(
        self,
        client: AsyncClient,
        db: AsyncSession,
        admin_user: User,
        admin_token: str,
    ):
        """Returns empty list when no crashes exist."""
        carrier = await _make_client_with_dot(db)
        await _add_carrier_owner_access(db, admin_user, carrier)

        response = await client.get(
            f"/api/v1/carriers/{carrier.id}/compliance/crashes",
            headers={"Authorization": f"Bearer {admin_token}"},
        )

        assert response.status_code == 200
        assert response.json() == []

    @pytest.mark.asyncio
    async def test_get_crashes_returns_client_crashes_ordered_by_date_desc(
        self,
        client: AsyncClient,
        db: AsyncSession,
        admin_user: User,
        admin_token: str,
    ):
        """Returns crashes ordered by crash_date descending."""
        carrier = await _make_client_with_dot(db)
        await _add_carrier_owner_access(db, admin_user, carrier)

        c1 = await _make_crash(
            db, carrier.id, report_number="CRASH-A", crash_date=date(2024, 1, 1)
        )
        c2 = await _make_crash(
            db, carrier.id, report_number="CRASH-B", crash_date=date(2025, 6, 1)
        )

        response = await client.get(
            f"/api/v1/carriers/{carrier.id}/compliance/crashes",
            headers={"Authorization": f"Bearer {admin_token}"},
        )

        assert response.status_code == 200
        data = response.json()
        assert len(data) == 2
        assert data[0]["report_number"] == c2.report_number
        assert data[1]["report_number"] == c1.report_number

    @pytest.mark.asyncio
    async def test_get_crashes_no_dot_returns_400(
        self,
        client: AsyncClient,
        db: AsyncSession,
        admin_user: User,
        admin_token: str,
    ):
        """Returns 400 when client has an empty DOT number."""
        # usdot_number is NOT NULL in DB; use empty string to simulate missing DOT
        carrier = Client(
            name="No DOT", usdot_number="", driver_count=1, vehicle_count=1
        )
        await carrier.save(db)
        await _add_carrier_owner_access(db, admin_user, carrier)

        response = await client.get(
            f"/api/v1/carriers/{carrier.id}/compliance/crashes",
            headers={"Authorization": f"Bearer {admin_token}"},
        )

        assert response.status_code == 400

    @pytest.mark.asyncio
    async def test_get_crashes_response_schema(
        self,
        client: AsyncClient,
        db: AsyncSession,
        admin_user: User,
        admin_token: str,
    ):
        """Response matches CrashRead schema."""
        carrier = await _make_client_with_dot(db)
        await _add_carrier_owner_access(db, admin_user, carrier)
        await _make_crash(
            db,
            carrier.id,
            report_number="CRASH-SCH",
            crash_date=date(2025, 3, 10),
            state="CA",
            fatalities=0,
            injuries=2,
            tow_away=True,
        )

        response = await client.get(
            f"/api/v1/carriers/{carrier.id}/compliance/crashes",
            headers={"Authorization": f"Bearer {admin_token}"},
        )

        assert response.status_code == 200
        item = response.json()[0]
        assert item["report_number"] == "CRASH-SCH"
        assert item["crash_date"] == "2025-03-10"
        assert item["state"] == "CA"
        assert item["injuries"] == 2
        assert item["tow_away"] is True


# ---------------------------------------------------------------------------
# GET /violations
# ---------------------------------------------------------------------------


class TestGetViolationsEndpoint:
    """Test GET /api/v1/carriers/{client_id}/compliance/violations"""

    @pytest.mark.asyncio
    async def test_get_violations_returns_all_client_violations(
        self,
        client: AsyncClient,
        db: AsyncSession,
        admin_user: User,
        admin_token: str,
    ):
        """Returns all violations across all inspections for the client."""
        carrier = await _make_client_with_dot(db)
        await _add_carrier_owner_access(db, admin_user, carrier)
        insp = await _make_inspection(db, carrier.id)
        await _make_violation(db, insp.id, violation_code="393.9A")
        await _make_violation(db, insp.id, violation_code="395.8")

        response = await client.get(
            f"/api/v1/carriers/{carrier.id}/compliance/violations",
            headers={"Authorization": f"Bearer {admin_token}"},
        )

        assert response.status_code == 200
        data = response.json()
        assert len(data) == 2

    @pytest.mark.asyncio
    async def test_get_violations_filter_by_inspection_id(
        self,
        client: AsyncClient,
        db: AsyncSession,
        admin_user: User,
        admin_token: str,
    ):
        """Filters violations by inspection_id query param."""
        carrier = await _make_client_with_dot(db)
        await _add_carrier_owner_access(db, admin_user, carrier)

        insp1 = await _make_inspection(db, carrier.id, report_number="RPT-1")
        insp2 = await _make_inspection(db, carrier.id, report_number="RPT-2")
        v1 = await _make_violation(db, insp1.id, violation_code="393.9A")
        await _make_violation(db, insp2.id, violation_code="395.8")

        response = await client.get(
            f"/api/v1/carriers/{carrier.id}/compliance/violations",
            params={"inspection_id": insp1.id},
            headers={"Authorization": f"Bearer {admin_token}"},
        )

        assert response.status_code == 200
        data = response.json()
        assert len(data) == 1
        assert data[0]["violation_code"] == v1.violation_code

    @pytest.mark.asyncio
    async def test_get_violations_excludes_other_clients(
        self,
        client: AsyncClient,
        db: AsyncSession,
        admin_user: User,
        admin_token: str,
    ):
        """Violations from other clients are not returned."""
        carrier = await _make_client_with_dot(db, usdot="1111111")
        other_carrier = await _make_client_with_dot(db, usdot="2222222")
        await _add_carrier_owner_access(db, admin_user, carrier)

        other_insp = await _make_inspection(db, other_carrier.id)
        await _make_violation(db, other_insp.id)

        response = await client.get(
            f"/api/v1/carriers/{carrier.id}/compliance/violations",
            headers={"Authorization": f"Bearer {admin_token}"},
        )

        assert response.status_code == 200
        assert response.json() == []

    @pytest.mark.asyncio
    async def test_get_violations_empty_returns_empty_list(
        self,
        client: AsyncClient,
        db: AsyncSession,
        admin_user: User,
        admin_token: str,
    ):
        """Returns empty list when no violations exist."""
        carrier = await _make_client_with_dot(db)
        await _add_carrier_owner_access(db, admin_user, carrier)

        response = await client.get(
            f"/api/v1/carriers/{carrier.id}/compliance/violations",
            headers={"Authorization": f"Bearer {admin_token}"},
        )

        assert response.status_code == 200
        assert response.json() == []


# ---------------------------------------------------------------------------
# GET /sync-status
# ---------------------------------------------------------------------------


class TestGetSyncStatusEndpoint:
    """Test GET /api/v1/carriers/{client_id}/compliance/sync-status"""

    @pytest.mark.asyncio
    async def test_get_sync_status_empty_when_no_syncs(
        self,
        client: AsyncClient,
        db: AsyncSession,
        admin_user: User,
        admin_token: str,
    ):
        """Returns empty list when no sync logs exist for client."""
        carrier = await _make_client_with_dot(db)
        await _add_carrier_owner_access(db, admin_user, carrier)

        response = await client.get(
            f"/api/v1/carriers/{carrier.id}/compliance/sync-status",
            headers={"Authorization": f"Bearer {admin_token}"},
        )

        assert response.status_code == 200
        assert response.json() == []

    @pytest.mark.asyncio
    async def test_get_sync_status_returns_existing_logs(
        self,
        client: AsyncClient,
        db: AsyncSession,
        admin_user: User,
        admin_token: str,
    ):
        """Returns sync log entries for the client."""
        carrier = await _make_client_with_dot(db)
        await _add_carrier_owner_access(db, admin_user, carrier)

        await _make_sync_log(db, carrier.id, FmcsaDataType.inspections)
        await _make_sync_log(db, carrier.id, FmcsaDataType.crashes)

        response = await client.get(
            f"/api/v1/carriers/{carrier.id}/compliance/sync-status",
            headers={"Authorization": f"Bearer {admin_token}"},
        )

        assert response.status_code == 200
        data = response.json()
        assert len(data) == 2
        data_types = {d["data_type"] for d in data}
        assert "inspections" in data_types
        assert "crashes" in data_types

    @pytest.mark.asyncio
    async def test_get_sync_status_response_schema(
        self,
        client: AsyncClient,
        db: AsyncSession,
        admin_user: User,
        admin_token: str,
    ):
        """Response fields match SyncStatusRead schema."""
        carrier = await _make_client_with_dot(db)
        await _add_carrier_owner_access(db, admin_user, carrier)
        await _make_sync_log(db, carrier.id, FmcsaDataType.violations)

        response = await client.get(
            f"/api/v1/carriers/{carrier.id}/compliance/sync-status",
            headers={"Authorization": f"Bearer {admin_token}"},
        )

        assert response.status_code == 200
        item = response.json()[0]
        assert "data_type" in item
        assert "last_synced_at" in item
        assert "record_count" in item
        assert "status" in item
        assert item["data_type"] == "violations"
        assert item["status"] == "success"
        assert item["record_count"] == 5


# ---------------------------------------------------------------------------
# POST /sync
# ---------------------------------------------------------------------------


class TestPostSyncEndpoint:
    """Test POST /api/v1/carriers/{client_id}/compliance/sync"""

    @pytest.mark.asyncio
    async def test_sync_no_dot_returns_400(
        self,
        client: AsyncClient,
        db: AsyncSession,
        admin_user: User,
        admin_token: str,
    ):
        """Returns 400 when client has an empty DOT number."""
        # usdot_number is NOT NULL in DB; use empty string to simulate missing DOT
        carrier = Client(
            name="No DOT Sync", usdot_number="", driver_count=1, vehicle_count=1
        )
        await carrier.save(db)
        await _add_carrier_owner_access(db, admin_user, carrier)

        response = await client.post(
            f"/api/v1/carriers/{carrier.id}/compliance/sync",
            headers={"Authorization": f"Bearer {admin_token}"},
        )

        assert response.status_code == 400
        assert "DOT" in response.json()["detail"]

    @pytest.mark.asyncio
    async def test_sync_calls_socrata_service(
        self,
        client: AsyncClient,
        db: AsyncSession,
        admin_user: User,
        admin_token: str,
    ):
        """POST /sync calls the socrata service sync_all and returns SyncResponse."""
        carrier = await _make_client_with_dot(db, usdot="9876543")
        await _add_carrier_owner_access(db, admin_user, carrier)

        mock_service = MagicMock()
        mock_service.sync_all = AsyncMock(
            return_value={
                "inspections": {"records_found": 3, "records_upserted": 3},
                "violations": {"inspections_processed": 3, "violations_found": 7},
                "crashes": {"records_found": 1, "records_upserted": 1},
            }
        )
        mock_service.get_sync_status = AsyncMock(
            return_value=[
                {
                    "data_type": "inspections",
                    "last_synced_at": datetime.now(UTC).isoformat(),
                    "record_count": 3,
                    "status": "success",
                    "error_message": None,
                }
            ]
        )

        mock_fmcsa = MagicMock()
        mock_fmcsa.cache = MagicMock()
        mock_fmcsa.cache.ttl = 3600
        mock_carrier = MagicMock()
        mock_carrier.inspections_total = 3
        mock_fmcsa.get_carrier_by_dot = AsyncMock(return_value=mock_carrier)

        with (
            patch(
                "src.api.v1.endpoints.compliance.get_socrata_service",
                return_value=mock_service,
            ),
            patch(
                "src.api.v1.endpoints.compliance.get_fmcsa_service",
                return_value=mock_fmcsa,
            ),
        ):
            response = await client.post(
                f"/api/v1/carriers/{carrier.id}/compliance/sync",
                params={"refresh": True},
                headers={"Authorization": f"Bearer {admin_token}"},
            )

        assert response.status_code == 200
        data = response.json()
        assert "status" in data
        assert "sync_statuses" in data
        assert isinstance(data["sync_statuses"], list)

    @pytest.mark.asyncio
    async def test_sync_requires_manage_permission(
        self,
        client: AsyncClient,
        db: AsyncSession,
        test_user: User,
        test_token: str,
    ):
        """Non-admin users without COMPLIANCE_MANAGE permission cannot sync."""
        carrier = await _make_client_with_dot(db)
        await _add_membership(db, test_user, carrier)

        response = await client.post(
            f"/api/v1/carriers/{carrier.id}/compliance/sync",
            headers={"Authorization": f"Bearer {test_token}"},
        )

        # manager role does not have compliance.manage by default
        assert response.status_code in (403, 401)

    @pytest.mark.asyncio
    async def test_sync_returns_cached_when_recently_synced(
        self,
        client: AsyncClient,
        db: AsyncSession,
        admin_user: User,
        admin_token: str,
    ):
        """Returns cached status when all data types were synced within the last hour."""
        carrier = await _make_client_with_dot(db, usdot="5555555")
        await _add_carrier_owner_access(db, admin_user, carrier)

        recent_ts = datetime.now(UTC).isoformat()
        mock_service = MagicMock()
        mock_service.get_sync_status = AsyncMock(
            return_value=[
                {
                    "data_type": "inspections",
                    "last_synced_at": recent_ts,
                    "record_count": 10,
                    "status": "success",
                    "error_message": None,
                },
                {
                    "data_type": "crashes",
                    "last_synced_at": recent_ts,
                    "record_count": 2,
                    "status": "success",
                    "error_message": None,
                },
            ]
        )

        with patch(
            "src.api.v1.endpoints.compliance.get_socrata_service",
            return_value=mock_service,
        ):
            response = await client.post(
                f"/api/v1/carriers/{carrier.id}/compliance/sync",
                # refresh=False (default) — should detect recent sync
                headers={"Authorization": f"Bearer {admin_token}"},
            )

        assert response.status_code == 200
        data = response.json()
        assert data["status"] == "cached"
        assert len(data["sync_statuses"]) == 2
        # sync_all should NOT have been called
        mock_service.sync_all.assert_not_called()


# ---------------------------------------------------------------------------
# Inspection enrichment — new fields from raw_payload
# ---------------------------------------------------------------------------


class TestInspectionEnrichmentNewFields:
    """Test that new raw_payload fields are correctly surfaced via InspectionRead."""

    @pytest.mark.asyncio
    async def test_inspection_enrichment_returns_all_new_fields(
        self,
        client: AsyncClient,
        db: AsyncSession,
        admin_user: User,
        admin_token: str,
    ):
        """All 17 new InspectionRead fields are populated from raw_payload."""
        carrier = await _make_client_with_dot(db, usdot="3452424")
        await _add_carrier_owner_access(db, admin_user, carrier)

        raw_payload = {
            # New location/context fields
            "location_desc": "I-40 WEST NEAR MM42",
            "shipper_name": "AMAZON",
            "insp_facility": "R",
            "post_acc_ind": "N",
            "traffic_enf": "Y",
            # New timing fields
            "insp_start_time": "1015",
            "insp_end_time": "1055",
            # New weight field
            "gross_comb_veh_wt": "120350",
            # New unit-2 (trailer) fields
            "unit_type_desc2": "SEMI-TRAILER",
            "unit_make2": "HYUNDAI TR",
            "unit_license2": "HV39937",
            "unit_license_state2": "OR",
            "unit_decal_number": "35884210",
            # New per-BASIC violation counts
            "unsafe_viol": "1",
            "fatigued_viol": "0",
            "dr_fitness_viol": "0",
            "subt_alcohol_viol": "0",
            "vh_maint_viol": "2",
            "hm_viol": "0",
            # Existing enriched fields (must still work)
            "unit_type_desc": "TRUCK TRACTOR",
            "unit_make": "FRHT",
            "unit_license": "3265874",
            "unit_license_state": "IN",
            "time_weight": "2",
            "county_code_state": "NC",
        }

        await _make_inspection(
            db,
            carrier.id,
            report_number="RPT-ENRICH",
            raw_payload=raw_payload,
        )

        response = await client.get(
            f"/api/v1/carriers/{carrier.id}/compliance/inspections",
            headers={"Authorization": f"Bearer {admin_token}"},
        )

        assert response.status_code == 200
        data = response.json()
        assert len(data) == 1
        item = data[0]

        # Location & context
        assert item["location_desc"] == "I-40 WEST NEAR MM42"
        assert item["shipper_name"] == "AMAZON"
        assert item["insp_facility"] == "Roadside"  # decoded from "R"
        assert item["post_acc_ind"] is False  # "N" -> False
        assert item["traffic_enf"] is True  # "Y" -> True

        # Timing
        assert item["insp_start_time"] == "1015"
        assert item["insp_end_time"] == "1055"

        # Weight
        assert item["gross_comb_veh_wt"] == 120350

        # Unit 2 (trailer) details
        assert item["unit_type_desc2"] == "SEMI-TRAILER"
        assert item["unit_make2"] == "HYUNDAI TR"
        assert item["unit_license2"] == "HV39937"
        assert item["unit_license_state2"] == "OR"
        assert item["unit_decal_number"] == "35884210"

        # Per-BASIC violation counts
        assert item["unsafe_viol"] == 1
        assert item["fatigued_viol"] == 0
        assert item["dr_fitness_viol"] == 0
        assert item["subt_alcohol_viol"] == 0
        assert item["vh_maint_viol"] == 2
        assert item["hm_viol"] == 0

        # Pre-existing enriched fields still work
        assert item["unit_type_desc"] == "TRUCK TRACTOR"
        assert item["time_weight"] == 2.0
        assert item["county_code_state"] == "NC"

    @pytest.mark.asyncio
    async def test_inspection_enrichment_facility_fixed_decoded(
        self,
        client: AsyncClient,
        db: AsyncSession,
        admin_user: User,
        admin_token: str,
    ):
        """insp_facility code 'F' is decoded to 'Fixed'."""
        carrier = await _make_client_with_dot(db, usdot="3452425")
        await _add_carrier_owner_access(db, admin_user, carrier)

        await _make_inspection(
            db,
            carrier.id,
            report_number="RPT-FIXED",
            raw_payload={"insp_facility": "F"},
        )

        response = await client.get(
            f"/api/v1/carriers/{carrier.id}/compliance/inspections",
            headers={"Authorization": f"Bearer {admin_token}"},
        )

        assert response.status_code == 200
        item = response.json()[0]
        assert item["insp_facility"] == "Fixed"

    @pytest.mark.asyncio
    async def test_inspection_enrichment_null_when_no_raw_payload(
        self,
        client: AsyncClient,
        db: AsyncSession,
        admin_user: User,
        admin_token: str,
    ):
        """All new enriched fields are None when raw_payload is absent."""
        carrier = await _make_client_with_dot(db, usdot="3452426")
        await _add_carrier_owner_access(db, admin_user, carrier)

        await _make_inspection(db, carrier.id, report_number="RPT-NORAW")

        response = await client.get(
            f"/api/v1/carriers/{carrier.id}/compliance/inspections",
            headers={"Authorization": f"Bearer {admin_token}"},
        )

        assert response.status_code == 200
        item = response.json()[0]
        assert item["location_desc"] is None
        assert item["shipper_name"] is None
        assert item["insp_facility"] is None
        assert item["insp_start_time"] is None
        assert item["gross_comb_veh_wt"] is None
        assert item["unit_type_desc2"] is None
        assert item["unsafe_viol"] is None


# ---------------------------------------------------------------------------
# Crash condition decoding
# ---------------------------------------------------------------------------


class TestCrashConditionDecoding:
    """Test that crash condition numeric IDs are decoded to human-readable strings."""

    @pytest.mark.asyncio
    async def test_crash_condition_decoding_returns_decoded_strings(
        self,
        client: AsyncClient,
        db: AsyncSession,
        admin_user: User,
        admin_token: str,
    ):
        """Decoded condition fields are populated from raw_payload numeric IDs."""
        carrier = await _make_client_with_dot(db, usdot="3676133")
        await _add_carrier_owner_access(db, admin_user, carrier)

        raw_payload = {
            "light_condition_id": "1",
            "weather_condition_id": "2",
            "road_surface_condition_id": "1",
            "vehicle_configuration_id": "5",
            "cargo_body_type_id": "1",
            "report_time": "1005",
            "location": "S CHURCH ST",
            "agency": "MURFREESBORO POLICE DEPT",
            "vehicles_in_accident": "2",
            "crash_event_seq_id_desc": "1:20:COLLISION INVOLVING OTHER MOVABLE OBJECT",
            "federal_recordable": "Y",
            "truck_bus_ind": "T",
            "vehicle_license_number": "3298775",
            "vehicle_lic_state": "IN",
            "city": "MURFREESBORO",
        }

        await _make_crash(
            db,
            carrier.id,
            report_number="CRASH-DECODE",
            raw_payload=raw_payload,
        )

        response = await client.get(
            f"/api/v1/carriers/{carrier.id}/compliance/crashes",
            headers={"Authorization": f"Bearer {admin_token}"},
        )

        assert response.status_code == 200
        data = response.json()
        assert len(data) == 1
        item = data[0]

        # Decoded condition strings
        assert item["light_condition_decoded"] == "Daylight"
        assert item["weather_condition_decoded"] == "Rain"
        assert item["road_surface_condition_decoded"] == "Dry"
        assert item["vehicle_configuration"] == "Tractor/Semi-Trailer"
        assert item["cargo_body_type"] == "Van/Enclosed Box"

        # Backward-compatible fields also populated
        assert item["light_condition"] == "Daylight"
        assert item["weather_condition"] == "Rain"
        assert item["road_surface_condition"] == "Dry"

        # Additional context fields
        assert item["report_time"] == "1005"
        assert item["location"] == "S CHURCH ST"
        assert item["agency"] == "MURFREESBORO POLICE DEPT"
        assert item["vehicles_in_accident"] == 2
        assert item["crash_event_seq_id_desc"] == (
            "1:20:COLLISION INVOLVING OTHER MOVABLE OBJECT"
        )
        assert item["federal_recordable"] is True
        assert item["truck_bus_ind"] == "T"

        # City
        assert item["city"] == "MURFREESBORO"

        # Vehicle license (via vehicle_lic_state fallback)
        assert item["vehicle_license_number"] == "3298775"
        assert item["vehicle_license_state"] == "IN"

    @pytest.mark.asyncio
    async def test_crash_condition_null_when_no_raw_payload(
        self,
        client: AsyncClient,
        db: AsyncSession,
        admin_user: User,
        admin_token: str,
    ):
        """All decoded condition fields are None when raw_payload is absent."""
        carrier = await _make_client_with_dot(db, usdot="3676134")
        await _add_carrier_owner_access(db, admin_user, carrier)

        await _make_crash(db, carrier.id, report_number="CRASH-NORAW")

        response = await client.get(
            f"/api/v1/carriers/{carrier.id}/compliance/crashes",
            headers={"Authorization": f"Bearer {admin_token}"},
        )

        assert response.status_code == 200
        item = response.json()[0]
        assert item["light_condition_decoded"] is None
        assert item["weather_condition_decoded"] is None
        assert item["road_surface_condition_decoded"] is None
        assert item["vehicle_configuration"] is None
        assert item["cargo_body_type"] is None
        assert item["report_time"] is None
        assert item["location"] is None
        assert item["agency"] is None


# ---------------------------------------------------------------------------
# Violation citation_number and unit_number round-trip
# ---------------------------------------------------------------------------


class TestViolationCitationAndUnitNumber:
    """Test that citation_number and unit_number are stored and returned."""

    @pytest.mark.asyncio
    async def test_violation_citation_number_and_unit_number_round_trip(
        self,
        client: AsyncClient,
        db: AsyncSession,
        admin_user: User,
        admin_token: str,
    ):
        """citation_number and unit_number are returned in ViolationRead response."""
        carrier = await _make_client_with_dot(db, usdot="9998877")
        await _add_carrier_owner_access(db, admin_user, carrier)
        insp = await _make_inspection(db, carrier.id, report_number="RPT-CITE")
        await _make_violation(
            db,
            insp.id,
            violation_code="393.9A",
            citation_number="DA681789",
            unit_number="Tractor",
        )

        response = await client.get(
            f"/api/v1/carriers/{carrier.id}/compliance/violations",
            headers={"Authorization": f"Bearer {admin_token}"},
        )

        assert response.status_code == 200
        data = response.json()
        assert len(data) == 1
        item = data[0]
        assert item["citation_number"] == "DA681789"
        assert item["unit_number"] == "Tractor"

    @pytest.mark.asyncio
    async def test_violation_citation_null_when_not_set(
        self,
        client: AsyncClient,
        db: AsyncSession,
        admin_user: User,
        admin_token: str,
    ):
        """citation_number and unit_number are None when not stored."""
        carrier = await _make_client_with_dot(db, usdot="9998878")
        await _add_carrier_owner_access(db, admin_user, carrier)
        insp = await _make_inspection(db, carrier.id, report_number="RPT-NOCITE")
        await _make_violation(db, insp.id, violation_code="395.8")

        response = await client.get(
            f"/api/v1/carriers/{carrier.id}/compliance/violations",
            headers={"Authorization": f"Bearer {admin_token}"},
        )

        assert response.status_code == 200
        item = response.json()[0]
        assert item["citation_number"] is None
        assert item["unit_number"] is None

    @pytest.mark.asyncio
    async def test_violation_citation_via_inspection_violations_endpoint(
        self,
        client: AsyncClient,
        db: AsyncSession,
        admin_user: User,
        admin_token: str,
    ):
        """citation_number and unit_number are also returned by the
        /inspections/{id}/violations sub-route."""
        carrier = await _make_client_with_dot(db, usdot="9998879")
        await _add_carrier_owner_access(db, admin_user, carrier)
        insp = await _make_inspection(db, carrier.id, report_number="RPT-SUBCITE")
        await _make_violation(
            db,
            insp.id,
            violation_code="396.17C-PI",
            citation_number="TX123456",
            unit_number="Trailer",
        )

        response = await client.get(
            f"/api/v1/carriers/{carrier.id}/compliance/inspections/{insp.id}/violations",
            headers={"Authorization": f"Bearer {admin_token}"},
        )

        assert response.status_code == 200
        item = response.json()[0]
        assert item["citation_number"] == "TX123456"
        assert item["unit_number"] == "Trailer"


# ---------------------------------------------------------------------------
# GET /inspections — filter params (driver_id / vehicle_id) and enrichment
# ---------------------------------------------------------------------------


class TestGetInspectionsFilterParams:
    """Test GET /api/v1/carriers/{client_id}/compliance/inspections with filters."""

    @pytest.mark.asyncio
    async def test_get_inspections_filter_by_driver_id(
        self,
        client: AsyncClient,
        db: AsyncSession,
        admin_user: User,
        admin_token: str,
    ):
        """Filtering by driver_id returns only inspections linked to that driver."""
        carrier = await _make_client_with_dot(db, usdot="7100001")
        await _add_carrier_owner_access(db, admin_user, carrier)
        driver = await _make_driver(db, carrier.id)

        await _make_inspection(
            db, carrier.id, report_number="RPT-FDRV-001", driver_id=driver.id
        )
        await _make_inspection(db, carrier.id, report_number="RPT-FDRV-002")

        response = await client.get(
            f"/api/v1/carriers/{carrier.id}/compliance/inspections",
            params={"driver_id": driver.id},
            headers={"Authorization": f"Bearer {admin_token}"},
        )

        assert response.status_code == 200
        data = response.json()
        assert len(data) == 1
        assert data[0]["report_number"] == "RPT-FDRV-001"

    @pytest.mark.asyncio
    async def test_get_inspections_filter_by_vehicle_id(
        self,
        client: AsyncClient,
        db: AsyncSession,
        admin_user: User,
        admin_token: str,
    ):
        """Filtering by vehicle_id returns only inspections linked to that vehicle."""
        carrier = await _make_client_with_dot(db, usdot="7100002")
        await _add_carrier_owner_access(db, admin_user, carrier)
        vehicle = await _make_vehicle(db, carrier.id, unit_number="UNIT-FV-001")

        await _make_inspection(
            db, carrier.id, report_number="RPT-FVEH-001", vehicle_id=vehicle.id
        )
        await _make_inspection(db, carrier.id, report_number="RPT-FVEH-002")

        response = await client.get(
            f"/api/v1/carriers/{carrier.id}/compliance/inspections",
            params={"vehicle_id": vehicle.id},
            headers={"Authorization": f"Bearer {admin_token}"},
        )

        assert response.status_code == 200
        data = response.json()
        assert len(data) == 1
        assert data[0]["report_number"] == "RPT-FVEH-001"

    @pytest.mark.asyncio
    async def test_get_inspections_returns_driver_name(
        self,
        client: AsyncClient,
        db: AsyncSession,
        admin_user: User,
        admin_token: str,
    ):
        """When inspection is linked to a driver the response includes driver_name."""
        carrier = await _make_client_with_dot(db, usdot="7100003")
        await _add_carrier_owner_access(db, admin_user, carrier)
        driver = await _make_driver(
            db, carrier.id, first_name="Alice", last_name="Walker"
        )

        await _make_inspection(
            db, carrier.id, report_number="RPT-DNAME-001", driver_id=driver.id
        )

        response = await client.get(
            f"/api/v1/carriers/{carrier.id}/compliance/inspections",
            headers={"Authorization": f"Bearer {admin_token}"},
        )

        assert response.status_code == 200
        data = response.json()
        assert len(data) == 1
        assert data[0]["driver_name"] == "Alice Walker"

    @pytest.mark.asyncio
    async def test_get_inspections_returns_vehicle_unit_number(
        self,
        client: AsyncClient,
        db: AsyncSession,
        admin_user: User,
        admin_token: str,
    ):
        """When inspection is linked to a vehicle the response includes vehicle_unit_number."""
        carrier = await _make_client_with_dot(db, usdot="7100004")
        await _add_carrier_owner_access(db, admin_user, carrier)
        vehicle = await _make_vehicle(db, carrier.id, unit_number="TRUCK-42")

        await _make_inspection(
            db, carrier.id, report_number="RPT-VUNIT-001", vehicle_id=vehicle.id
        )

        response = await client.get(
            f"/api/v1/carriers/{carrier.id}/compliance/inspections",
            headers={"Authorization": f"Bearer {admin_token}"},
        )

        assert response.status_code == 200
        data = response.json()
        assert len(data) == 1
        assert data[0]["vehicle_unit_number"] == "TRUCK-42"


async def _seed_filter_inspections(
    db: AsyncSession, carrier: Client
) -> tuple[Driver, Vehicle]:
    """Five inspections that each filter splits differently.

    RPT-A  L1  2025-01-10  2 viols  vehicle OOS  driver Alice   unit TRK-7
    RPT-B  L2  2025-03-05  0 viols  clean        driver Bob
    RPT-C  L3  2025-05-20  1 viol   driver OOS   no driver
    RPT-D  L2  2025-07-01  0 viols  vehicle OOS  no driver (OOS, not clean)
    RPT-E  --  2025-09-15  3 viols  no OOS       driver Alice
    """
    alice = await _make_driver(db, carrier.id, first_name="Alice", last_name="Zane")
    bob = await _make_driver(db, carrier.id, first_name="Bob", last_name="Adams")
    truck = await _make_vehicle(db, carrier.id, unit_number="TRK-7")
    await _make_inspection(
        db,
        carrier.id,
        report_number="RPT-A",
        level=1,
        inspection_date=date(2025, 1, 10),
        total_violations_count=2,
        oos_vehicle=True,
        oos_total=1,
        driver_id=alice.id,
        vehicle_id=truck.id,
        state="TX",
    )
    await _make_inspection(
        db,
        carrier.id,
        report_number="RPT-B",
        level=2,
        inspection_date=date(2025, 3, 5),
        total_violations_count=0,
        driver_id=bob.id,
        state="OK",
    )
    await _make_inspection(
        db,
        carrier.id,
        report_number="RPT-C",
        level=3,
        inspection_date=date(2025, 5, 20),
        total_violations_count=1,
        oos_driver=True,
        oos_total=1,
        state="TX",
    )
    await _make_inspection(
        db,
        carrier.id,
        report_number="RPT-D",
        level=2,
        inspection_date=date(2025, 7, 1),
        total_violations_count=0,
        oos_vehicle=True,
        oos_total=1,
        state="NM",
    )
    await _make_inspection(
        db,
        carrier.id,
        report_number="RPT-E",
        level=None,
        inspection_date=date(2025, 9, 15),
        total_violations_count=3,
        driver_id=alice.id,
        vin="1FUJGLDR5CLBP8834",
    )
    return alice, truck


class TestGetInspectionsExtendedFilters:
    """Level, OOS, result, linkage, date, text and sort on GET /inspections."""

    async def _get(self, client, carrier, token, **params) -> list[str]:
        response = await client.get(
            f"/api/v1/carriers/{carrier.id}/compliance/inspections",
            params=params,
            headers={"Authorization": f"Bearer {token}"},
        )
        assert response.status_code == 200, response.text
        return [row["report_number"] for row in response.json()]

    @pytest.fixture
    async def carrier(self, db: AsyncSession, admin_user: User) -> Client:
        carrier = await _make_client_with_dot(db, usdot="7200001")
        await _add_carrier_owner_access(db, admin_user, carrier)
        await _seed_filter_inspections(db, carrier)
        return carrier

    @pytest.mark.asyncio
    async def test_no_filters_keeps_newest_first(self, client, carrier, admin_token):
        assert await self._get(client, carrier, admin_token) == [
            "RPT-E",
            "RPT-D",
            "RPT-C",
            "RPT-B",
            "RPT-A",
        ]

    @pytest.mark.asyncio
    async def test_filter_by_one_level(self, client, carrier, admin_token):
        assert await self._get(client, carrier, admin_token, level=2) == [
            "RPT-D",
            "RPT-B",
        ]

    @pytest.mark.asyncio
    async def test_filter_by_several_levels(self, client, carrier, admin_token):
        assert await self._get(client, carrier, admin_token, level=[1, 3]) == [
            "RPT-C",
            "RPT-A",
        ]

    @pytest.mark.asyncio
    async def test_level_outside_one_to_six_is_refused(
        self, client: AsyncClient, carrier: Client, admin_token: str
    ):
        response = await client.get(
            f"/api/v1/carriers/{carrier.id}/compliance/inspections",
            params={"level": 7},
            headers={"Authorization": f"Bearer {admin_token}"},
        )
        assert response.status_code == 422

    @pytest.mark.asyncio
    @pytest.mark.parametrize(
        ("oos", "expected"),
        [
            ("any", ["RPT-D", "RPT-C", "RPT-A"]),
            ("vehicle", ["RPT-D", "RPT-A"]),
            ("driver", ["RPT-C"]),
            ("none", ["RPT-E", "RPT-B"]),
        ],
    )
    async def test_filter_by_oos(self, client, carrier, admin_token, oos, expected):
        assert await self._get(client, carrier, admin_token, oos=oos) == expected

    @pytest.mark.asyncio
    async def test_unknown_oos_value_is_refused(
        self, client: AsyncClient, carrier: Client, admin_token: str
    ):
        response = await client.get(
            f"/api/v1/carriers/{carrier.id}/compliance/inspections",
            params={"oos": "trailer"},
            headers={"Authorization": f"Bearer {admin_token}"},
        )
        assert response.status_code == 422

    @pytest.mark.asyncio
    async def test_clean_excludes_an_oos_order_without_violations(
        self, client, carrier, admin_token
    ):
        """RPT-D has no violation but a vehicle OOS order: not clean."""
        assert await self._get(client, carrier, admin_token, result="clean") == [
            "RPT-B"
        ]

    @pytest.mark.asyncio
    async def test_filter_with_violations(self, client, carrier, admin_token):
        assert await self._get(client, carrier, admin_token, result="violations") == [
            "RPT-E",
            "RPT-C",
            "RPT-A",
        ]

    @pytest.mark.asyncio
    async def test_filter_driver_unlinked(self, client, carrier, admin_token):
        assert await self._get(client, carrier, admin_token, driver_linked="false") == [
            "RPT-D",
            "RPT-C",
        ]

    @pytest.mark.asyncio
    async def test_filter_driver_linked(self, client, carrier, admin_token):
        assert await self._get(client, carrier, admin_token, driver_linked="true") == [
            "RPT-E",
            "RPT-B",
            "RPT-A",
        ]

    @pytest.mark.asyncio
    async def test_filter_by_date_range_is_inclusive(
        self, client, carrier, admin_token
    ):
        assert await self._get(
            client,
            carrier,
            admin_token,
            date_from="2025-03-05",
            date_to="2025-07-01",
        ) == ["RPT-D", "RPT-C", "RPT-B"]

    @pytest.mark.asyncio
    @pytest.mark.parametrize(
        ("q", "expected"),
        [
            ("rpt-c", ["RPT-C"]),
            ("alice zane", ["RPT-E", "RPT-A"]),
            ("trk-7", ["RPT-A"]),
            ("P8834", ["RPT-E"]),
            ("NM", ["RPT-D"]),
            ("100%", []),
        ],
    )
    async def test_text_search(self, client, carrier, admin_token, q, expected):
        assert await self._get(client, carrier, admin_token, q=q) == expected

    @pytest.mark.asyncio
    async def test_filters_combine(self, client, carrier, admin_token):
        assert await self._get(
            client, carrier, admin_token, oos="any", level=[1, 2]
        ) == ["RPT-D", "RPT-A"]

    @pytest.mark.asyncio
    async def test_sort_by_violations_desc_ties_newest_first(
        self, client, carrier, admin_token
    ):
        """B and D both have 0 violations; the newer, D, comes first."""
        assert await self._get(
            client, carrier, admin_token, sort_by="violations", sort_order="desc"
        ) == ["RPT-E", "RPT-A", "RPT-C", "RPT-D", "RPT-B"]

    @pytest.mark.asyncio
    async def test_sort_by_level_puts_no_level_last_both_ways(
        self, client, carrier, admin_token
    ):
        asc = await self._get(
            client, carrier, admin_token, sort_by="level", sort_order="asc"
        )
        desc = await self._get(
            client, carrier, admin_token, sort_by="level", sort_order="desc"
        )
        assert asc == ["RPT-A", "RPT-D", "RPT-B", "RPT-C", "RPT-E"]
        assert desc == ["RPT-C", "RPT-D", "RPT-B", "RPT-A", "RPT-E"]

    @pytest.mark.asyncio
    async def test_sort_by_driver_last_name(self, client, carrier, admin_token):
        """Adams before Zane; inspections with no driver sort last."""
        assert await self._get(
            client, carrier, admin_token, sort_by="driver", sort_order="asc"
        ) == ["RPT-B", "RPT-E", "RPT-A", "RPT-D", "RPT-C"]

    @pytest.mark.asyncio
    async def test_sort_by_date_ascending(self, client, carrier, admin_token):
        assert await self._get(
            client, carrier, admin_token, sort_by="inspection_date", sort_order="asc"
        ) == ["RPT-A", "RPT-B", "RPT-C", "RPT-D", "RPT-E"]

    @pytest.mark.asyncio
    async def test_unknown_sort_column_falls_back_to_newest_first(
        self, client, carrier, admin_token
    ):
        assert await self._get(
            client, carrier, admin_token, sort_by="raw_payload", sort_order="asc"
        ) == ["RPT-E", "RPT-D", "RPT-C", "RPT-B", "RPT-A"]

    @pytest.mark.asyncio
    async def test_q_longer_than_100_characters_is_refused(
        self, client: AsyncClient, carrier: Client, admin_token: str
    ):
        response = await client.get(
            f"/api/v1/carriers/{carrier.id}/compliance/inspections",
            params={"q": "x" * 101},
            headers={"Authorization": f"Bearer {admin_token}"},
        )
        assert response.status_code == 422


class TestListInspectionsPage:
    """GET /inspections/page — the web table's paged, filtered view."""

    @pytest.fixture
    async def carrier(self, db: AsyncSession, admin_user: User) -> Client:
        carrier = await _make_client_with_dot(db, usdot="7300001")
        await _add_carrier_owner_access(db, admin_user, carrier)
        await _seed_filter_inspections(db, carrier)
        return carrier

    @pytest.mark.asyncio
    async def test_page_carries_total_and_enriched_rows(
        self, client: AsyncClient, carrier: Client, admin_token: str
    ):
        response = await client.get(
            f"/api/v1/carriers/{carrier.id}/compliance/inspections/page",
            params={"size": 2, "page": 1},
            headers={"Authorization": f"Bearer {admin_token}"},
        )
        assert response.status_code == 200, response.text
        body = response.json()
        assert body["total"] == 5
        assert body["pages"] == 3
        assert [r["report_number"] for r in body["items"]] == ["RPT-E", "RPT-D"]
        assert body["items"][0]["driver_name"] == "Alice Zane"
        assert "total_severity_weight" in body["items"][0]

    @pytest.mark.asyncio
    async def test_later_pages_continue_without_repeats(
        self, client: AsyncClient, carrier: Client, admin_token: str
    ):
        seen: list[str] = []
        for page in (1, 2, 3):
            response = await client.get(
                f"/api/v1/carriers/{carrier.id}/compliance/inspections/page",
                params={"size": 2, "page": page, "sort_by": "violations"},
                headers={"Authorization": f"Bearer {admin_token}"},
            )
            assert response.status_code == 200
            seen += [r["report_number"] for r in response.json()["items"]]
        assert seen == ["RPT-E", "RPT-A", "RPT-C", "RPT-D", "RPT-B"]

    @pytest.mark.asyncio
    async def test_total_counts_only_matching_rows(
        self, client: AsyncClient, carrier: Client, admin_token: str
    ):
        response = await client.get(
            f"/api/v1/carriers/{carrier.id}/compliance/inspections/page",
            params={"oos": "any", "level": [2]},
            headers={"Authorization": f"Bearer {admin_token}"},
        )
        assert response.status_code == 200
        body = response.json()
        assert body["total"] == 1
        assert [r["report_number"] for r in body["items"]] == ["RPT-D"]

    @pytest.mark.asyncio
    async def test_excludes_other_carriers(
        self,
        client: AsyncClient,
        db: AsyncSession,
        carrier: Client,
        admin_token: str,
    ):
        other = await _make_client_with_dot(db, usdot="7300002")
        await _make_inspection(db, other.id, report_number="RPT-OTHER")
        response = await client.get(
            f"/api/v1/carriers/{carrier.id}/compliance/inspections/page",
            params={"q": "RPT-OTHER"},
            headers={"Authorization": f"Bearer {admin_token}"},
        )
        assert response.status_code == 200
        assert response.json()["total"] == 0

    @pytest.mark.asyncio
    async def test_inspection_detail_route_still_resolves(
        self,
        client: AsyncClient,
        db: AsyncSession,
        carrier: Client,
        admin_token: str,
    ):
        """Mounting /inspections/page must not shadow /inspections/{id}."""
        insp = await _make_inspection(db, carrier.id, report_number="RPT-DETAIL")
        response = await client.get(
            f"/api/v1/carriers/{carrier.id}/compliance/inspections/{insp.id}",
            headers={"Authorization": f"Bearer {admin_token}"},
        )
        assert response.status_code == 200
        assert response.json()["report_number"] == "RPT-DETAIL"

    @pytest.mark.asyncio
    async def test_carrier_without_dot_is_refused(
        self,
        client: AsyncClient,
        db: AsyncSession,
        admin_user: User,
        admin_token: str,
    ):
        carrier = Client(name="No DOT LLC", usdot_number="")
        await carrier.save(db)
        await _add_carrier_owner_access(db, admin_user, carrier)
        response = await client.get(
            f"/api/v1/carriers/{carrier.id}/compliance/inspections/page",
            headers={"Authorization": f"Bearer {admin_token}"},
        )
        assert response.status_code == 400

    @pytest.mark.asyncio
    async def test_user_without_carrier_role_is_refused(
        self,
        client: AsyncClient,
        db: AsyncSession,
        test_user: User,
        test_token: str,
    ):
        carrier = await _make_client_with_dot(db, usdot="7300003")
        await _add_membership(db, test_user, carrier)
        response = await client.get(
            f"/api/v1/carriers/{carrier.id}/compliance/inspections/page",
            headers={"Authorization": f"Bearer {test_token}"},
        )
        assert response.status_code == 403


# ---------------------------------------------------------------------------
# GET /inspections & /inspections/{id} — has_dispute flag
# ---------------------------------------------------------------------------


class TestInspectionHasDisputeFlag:
    """has_dispute must survive FMCSA violation pruning.

    Dispute.violation_id is ON DELETE SET NULL — when a violation sync prunes
    a violation row, its dispute survives with violation_id=NULL. has_dispute
    must be computed off the durable Dispute.inspection_id snapshot, not off a
    join through the (now possibly missing) violation.
    """

    @pytest.mark.asyncio
    async def test_list_has_dispute_true_when_violation_still_live(
        self,
        client: AsyncClient,
        db: AsyncSession,
        admin_user: User,
        admin_token: str,
    ):
        """has_dispute is True for a dispute whose violation still exists."""
        carrier = await _make_client_with_dot(db, usdot="7800001")
        await _add_carrier_owner_access(db, admin_user, carrier)
        insp = await _make_inspection(db, carrier.id, report_number="RPT-HD-001")
        violation = await _make_violation(db, insp.id)
        dispute = await _make_dispute(db, carrier.id, violation=violation)

        response = await client.get(
            f"/api/v1/carriers/{carrier.id}/compliance/inspections",
            headers={"Authorization": f"Bearer {admin_token}"},
        )

        assert response.status_code == 200
        data = response.json()
        assert len(data) == 1
        assert data[0]["has_dispute"] is True
        assert data[0]["dispute_id"] == dispute.id
        assert data[0]["dispute_status"] == "open"
        assert data[0]["dispute_opened_at"] is not None
        assert data[0]["dispute_due_date"] is None
        assert data[0]["dispute_lawyer_name"] is None
        assert data[0]["dispute_count"] == 1

    @pytest.mark.asyncio
    async def test_list_has_dispute_true_when_violation_pruned(
        self,
        client: AsyncClient,
        db: AsyncSession,
        admin_user: User,
        admin_token: str,
    ):
        """has_dispute stays True after the dispute's violation is pruned
        (violation_id set NULL), because the snapshot inspection_id survives."""
        carrier = await _make_client_with_dot(db, usdot="7800002")
        await _add_carrier_owner_access(db, admin_user, carrier)
        insp = await _make_inspection(db, carrier.id, report_number="RPT-HD-002")
        violation = await _make_violation(db, insp.id)
        dispute = await _make_dispute(db, carrier.id, violation=violation)

        # Simulate an FMCSA sync pruning the violation. In production the FK
        # is ON DELETE SET NULL so the dispute survives with violation_id set
        # to NULL while its snapshot columns (inspection_id, violation_code,
        # ...) remain populated. SQLite in tests doesn't enforce FK actions
        # (no PRAGMA foreign_keys=ON), so we simulate the resulting state
        # explicitly rather than relying on cascade behavior.
        await violation.delete(db)
        dispute.violation_id = None
        await dispute.save(db)
        assert dispute.violation_id is None
        assert dispute.inspection_id == insp.id

        response = await client.get(
            f"/api/v1/carriers/{carrier.id}/compliance/inspections",
            headers={"Authorization": f"Bearer {admin_token}"},
        )

        assert response.status_code == 200
        data = response.json()
        assert len(data) == 1
        assert data[0]["has_dispute"] is True
        assert data[0]["dispute_id"] == dispute.id
        assert data[0]["dispute_status"] == "open"
        assert data[0]["dispute_count"] == 1

    @pytest.mark.asyncio
    async def test_list_has_dispute_false_when_no_dispute(
        self,
        client: AsyncClient,
        db: AsyncSession,
        admin_user: User,
        admin_token: str,
    ):
        """has_dispute is False when the inspection has no dispute at all."""
        carrier = await _make_client_with_dot(db, usdot="7800003")
        await _add_carrier_owner_access(db, admin_user, carrier)
        await _make_inspection(db, carrier.id, report_number="RPT-HD-003")

        response = await client.get(
            f"/api/v1/carriers/{carrier.id}/compliance/inspections",
            headers={"Authorization": f"Bearer {admin_token}"},
        )

        assert response.status_code == 200
        data = response.json()
        assert len(data) == 1
        assert data[0]["has_dispute"] is False
        assert data[0]["dispute_id"] is None
        assert data[0]["dispute_status"] is None
        assert data[0]["dispute_opened_at"] is None
        assert data[0]["dispute_due_date"] is None
        assert data[0]["dispute_lawyer_name"] is None
        assert data[0]["dispute_count"] == 0

    @pytest.mark.asyncio
    async def test_detail_has_dispute_true_when_violation_pruned(
        self,
        client: AsyncClient,
        db: AsyncSession,
        admin_user: User,
        admin_token: str,
    ):
        """GET /inspections/{id} also keys has_dispute off the snapshot, so it
        stays True even after the dispute's violation has been pruned."""
        carrier = await _make_client_with_dot(db, usdot="7800004")
        await _add_carrier_owner_access(db, admin_user, carrier)
        insp = await _make_inspection(db, carrier.id, report_number="RPT-HD-004")
        violation = await _make_violation(db, insp.id)
        dispute = await _make_dispute(db, carrier.id, violation=violation)

        # See comment in the list-endpoint test above re: simulating
        # ON DELETE SET NULL, which SQLite doesn't enforce in tests.
        await violation.delete(db)
        dispute.violation_id = None
        await dispute.save(db)
        assert dispute.violation_id is None

        response = await client.get(
            f"/api/v1/carriers/{carrier.id}/compliance/inspections/{insp.id}",
            headers={"Authorization": f"Bearer {admin_token}"},
        )

        assert response.status_code == 200
        body = response.json()
        assert body["has_dispute"] is True
        assert body["dispute_id"] == dispute.id
        assert body["dispute_status"] == "open"
        assert body["dispute_count"] == 1

    @pytest.mark.asyncio
    async def test_list_primary_dispute_prefers_active_over_newer_terminal(
        self,
        client: AsyncClient,
        db: AsyncSession,
        admin_user: User,
        admin_token: str,
    ):
        """An older open dispute beats a newer resolved one as the primary."""
        carrier = await _make_client_with_dot(db, usdot="7800005")
        await _add_carrier_owner_access(db, admin_user, carrier)
        insp = await _make_inspection(db, carrier.id, report_number="RPT-HD-005")
        v_open = await _make_violation(db, insp.id, violation_code="393.9A")
        v_resolved = await _make_violation(
            db, insp.id, violation_code="392.2S", sequence_no=1
        )
        open_dispute = await _make_dispute(
            db,
            carrier.id,
            violation=v_open,
            opened_at=datetime(2026, 1, 1, tzinfo=UTC),
        )
        await _make_dispute(
            db,
            carrier.id,
            violation=v_resolved,
            status=DisputeStatus.resolved,
            opened_at=datetime(2026, 6, 1, tzinfo=UTC),
        )

        response = await client.get(
            f"/api/v1/carriers/{carrier.id}/compliance/inspections",
            headers={"Authorization": f"Bearer {admin_token}"},
        )

        assert response.status_code == 200
        row = response.json()[0]
        assert row["has_dispute"] is True
        assert row["dispute_id"] == open_dispute.id
        assert row["dispute_status"] == "open"
        assert row["dispute_count"] == 2

    @pytest.mark.asyncio
    async def test_list_primary_dispute_prefers_newest_among_active(
        self,
        client: AsyncClient,
        db: AsyncSession,
        admin_user: User,
        admin_token: str,
    ):
        """Among active disputes, newest opened_at is the primary."""
        carrier = await _make_client_with_dot(db, usdot="7800006")
        await _add_carrier_owner_access(db, admin_user, carrier)
        insp = await _make_inspection(db, carrier.id, report_number="RPT-HD-006")
        v_old = await _make_violation(db, insp.id, violation_code="393.9A")
        v_new = await _make_violation(
            db, insp.id, violation_code="392.2S", sequence_no=1
        )
        await _make_dispute(
            db,
            carrier.id,
            violation=v_old,
            status=DisputeStatus.under_review,
            opened_at=datetime(2026, 2, 1, tzinfo=UTC),
        )
        newest = await _make_dispute(
            db,
            carrier.id,
            violation=v_new,
            status=DisputeStatus.escalated,
            opened_at=datetime(2026, 4, 1, tzinfo=UTC),
        )

        response = await client.get(
            f"/api/v1/carriers/{carrier.id}/compliance/inspections",
            headers={"Authorization": f"Bearer {admin_token}"},
        )

        assert response.status_code == 200
        row = response.json()[0]
        assert row["dispute_id"] == newest.id
        assert row["dispute_status"] == "escalated"
        assert row["dispute_count"] == 2

    @pytest.mark.asyncio
    async def test_list_dispute_includes_lawyer_name_and_due_date(
        self,
        client: AsyncClient,
        db: AsyncSession,
        admin_user: User,
        admin_token: str,
    ):
        carrier = await _make_client_with_dot(db, usdot="7800007")
        await _add_carrier_owner_access(db, admin_user, carrier)
        insp = await _make_inspection(db, carrier.id, report_number="RPT-HD-007")
        violation = await _make_violation(db, insp.id)
        lawyer = await _make_lawyer(
            db, carrier.id, name="Pat Counsel", email="pat-7800007@example.com"
        )
        dispute = await _make_dispute(
            db,
            carrier.id,
            violation=violation,
            lawyer_id=lawyer.id,
            due_date=date(2026, 8, 1),
        )

        response = await client.get(
            f"/api/v1/carriers/{carrier.id}/compliance/inspections",
            headers={"Authorization": f"Bearer {admin_token}"},
        )

        assert response.status_code == 200
        row = response.json()[0]
        assert row["dispute_id"] == dispute.id
        assert row["dispute_lawyer_name"] == "Pat Counsel"
        assert row["dispute_due_date"] == "2026-08-01"

    @pytest.mark.asyncio
    async def test_list_ignores_other_tenant_dispute(
        self,
        client: AsyncClient,
        db: AsyncSession,
        admin_user: User,
        admin_token: str,
    ):
        """A dispute for another carrier must not flag this inspection."""
        carrier = await _make_client_with_dot(db, usdot="7800008")
        other = await _make_client_with_dot(db, usdot="7800009")
        await _add_carrier_owner_access(db, admin_user, carrier)
        insp = await _make_inspection(db, carrier.id, report_number="RPT-HD-008")
        await _make_dispute(
            db,
            other.id,
            inspection_id=insp.id,
            violation_code="393.9A",
            inspection_report_number=insp.report_number,
        )

        response = await client.get(
            f"/api/v1/carriers/{carrier.id}/compliance/inspections",
            headers={"Authorization": f"Bearer {admin_token}"},
        )

        assert response.status_code == 200
        row = response.json()[0]
        assert row["has_dispute"] is False
        assert row["dispute_id"] is None
        assert row["dispute_count"] == 0

    @pytest.mark.asyncio
    async def test_detail_dispute_includes_lawyer_name_and_due_date(
        self,
        client: AsyncClient,
        db: AsyncSession,
        admin_user: User,
        admin_token: str,
    ):
        carrier = await _make_client_with_dot(db, usdot="7800010")
        await _add_carrier_owner_access(db, admin_user, carrier)
        insp = await _make_inspection(db, carrier.id, report_number="RPT-HD-010")
        violation = await _make_violation(db, insp.id)
        lawyer = await _make_lawyer(
            db, carrier.id, name="Alex Counsel", email="alex-7800010@example.com"
        )
        dispute = await _make_dispute(
            db,
            carrier.id,
            violation=violation,
            lawyer_id=lawyer.id,
            due_date=date(2026, 9, 15),
            status=DisputeStatus.awaiting_response,
        )

        response = await client.get(
            f"/api/v1/carriers/{carrier.id}/compliance/inspections/{insp.id}",
            headers={"Authorization": f"Bearer {admin_token}"},
        )

        assert response.status_code == 200
        body = response.json()
        assert body["has_dispute"] is True
        assert body["dispute_id"] == dispute.id
        assert body["dispute_status"] == "awaiting_response"
        assert body["dispute_lawyer_name"] == "Alex Counsel"
        assert body["dispute_due_date"] == "2026-09-15"
        assert body["dispute_count"] == 1


# ---------------------------------------------------------------------------
# GET /inspections/{id}
# ---------------------------------------------------------------------------


class TestGetInspectionDetail:
    """Test GET /api/v1/carriers/{client_id}/compliance/inspections/{id}"""

    @pytest.mark.asyncio
    async def test_get_inspection_detail_success(
        self,
        client: AsyncClient,
        db: AsyncSession,
        admin_user: User,
        admin_token: str,
    ):
        """Returns a single inspection with all expected fields."""
        carrier = await _make_client_with_dot(db, usdot="7200001")
        await _add_carrier_owner_access(db, admin_user, carrier)
        insp = await _make_inspection(
            db,
            carrier.id,
            report_number="RPT-DETAIL-001",
            inspection_date=date(2025, 4, 10),
            state="TX",
            level=2,
            total_violations_count=3,
        )

        response = await client.get(
            f"/api/v1/carriers/{carrier.id}/compliance/inspections/{insp.id}",
            headers={"Authorization": f"Bearer {admin_token}"},
        )

        assert response.status_code == 200
        data = response.json()
        assert data["id"] == insp.id
        assert data["report_number"] == "RPT-DETAIL-001"
        assert data["inspection_date"] == "2025-04-10"
        assert data["state"] == "TX"
        assert data["level"] == 2
        assert data["total_violations_count"] == 3

    @pytest.mark.asyncio
    async def test_get_inspection_detail_not_found(
        self,
        client: AsyncClient,
        db: AsyncSession,
        admin_user: User,
        admin_token: str,
    ):
        """Returns 404 when the inspection does not exist."""
        carrier = await _make_client_with_dot(db, usdot="7200002")
        await _add_carrier_owner_access(db, admin_user, carrier)

        response = await client.get(
            f"/api/v1/carriers/{carrier.id}/compliance/inspections/99999",
            headers={"Authorization": f"Bearer {admin_token}"},
        )

        assert response.status_code == 404

    @pytest.mark.asyncio
    async def test_get_inspection_detail_cross_tenant(
        self,
        client: AsyncClient,
        db: AsyncSession,
        admin_user: User,
        admin_token: str,
    ):
        """Returns 404 when the inspection belongs to a different client."""
        carrier = await _make_client_with_dot(db, usdot="7200003")
        other_carrier = await _make_client_with_dot(db, usdot="7200004")
        await _add_carrier_owner_access(db, admin_user, carrier)

        insp = await _make_inspection(
            db, other_carrier.id, report_number="RPT-XTEN-001"
        )

        response = await client.get(
            f"/api/v1/carriers/{carrier.id}/compliance/inspections/{insp.id}",
            headers={"Authorization": f"Bearer {admin_token}"},
        )

        assert response.status_code == 404


# ---------------------------------------------------------------------------
# PATCH /inspections/{id}
# ---------------------------------------------------------------------------


class TestUpdateInspection:
    """Test PATCH /api/v1/carriers/{client_id}/compliance/inspections/{id}"""

    @pytest.mark.asyncio
    async def test_update_inspection_notes_success(
        self,
        client: AsyncClient,
        db: AsyncSession,
        admin_user: User,
        admin_token: str,
    ):
        """PATCH with notes saves the value and returns the updated inspection."""
        carrier = await _make_client_with_dot(db, usdot="7300001")
        await _add_carrier_owner_access(db, admin_user, carrier)
        insp = await _make_inspection(db, carrier.id, report_number="RPT-UPD-001")

        response = await client.patch(
            f"/api/v1/carriers/{carrier.id}/compliance/inspections/{insp.id}",
            json={"notes": "Reviewed by safety manager"},
            headers={"Authorization": f"Bearer {admin_token}"},
        )

        assert response.status_code == 200
        data = response.json()
        assert data["notes"] == "Reviewed by safety manager"
        assert data["id"] == insp.id

    @pytest.mark.asyncio
    async def test_update_inspection_not_found(
        self,
        client: AsyncClient,
        db: AsyncSession,
        admin_user: User,
        admin_token: str,
    ):
        """PATCH on a non-existent inspection returns 404."""
        carrier = await _make_client_with_dot(db, usdot="7300002")
        await _add_carrier_owner_access(db, admin_user, carrier)

        response = await client.patch(
            f"/api/v1/carriers/{carrier.id}/compliance/inspections/99999",
            json={"notes": "should not save"},
            headers={"Authorization": f"Bearer {admin_token}"},
        )

        assert response.status_code == 404


# ---------------------------------------------------------------------------
# POST /inspections/{id}/link-driver
# ---------------------------------------------------------------------------


class TestLinkDriverToInspection:
    """Test POST /api/v1/carriers/{client_id}/compliance/inspections/{id}/link-driver"""

    @pytest.mark.asyncio
    async def test_link_driver_success(
        self,
        client: AsyncClient,
        db: AsyncSession,
        admin_user: User,
        admin_token: str,
    ):
        """Manual driver assignment sets link_method to manual."""
        carrier = await _make_client_with_dot(db, usdot="7400001")
        await _add_carrier_owner_access(db, admin_user, carrier)
        insp = await _make_inspection(db, carrier.id, report_number="RPT-LINK-001")
        driver = await _make_driver(
            db, carrier.id, first_name="Jane", last_name="Smith"
        )

        response = await client.post(
            f"/api/v1/carriers/{carrier.id}/compliance/inspections/{insp.id}/link-driver",
            json={"driver_id": driver.id},
            headers={"Authorization": f"Bearer {admin_token}"},
        )

        assert response.status_code == 200
        data = response.json()
        assert data["driver_id"] == driver.id
        assert data["link_method"] == "manual"
        assert data["linked_at"] is not None
        assert data["driver_name"] == "Jane Smith"

    @pytest.mark.asyncio
    async def test_link_driver_not_found_inspection(
        self,
        client: AsyncClient,
        db: AsyncSession,
        admin_user: User,
        admin_token: str,
    ):
        """Returns 404 when the inspection does not exist."""
        carrier = await _make_client_with_dot(db, usdot="7400002")
        await _add_carrier_owner_access(db, admin_user, carrier)
        driver = await _make_driver(db, carrier.id)

        response = await client.post(
            f"/api/v1/carriers/{carrier.id}/compliance/inspections/99999/link-driver",
            json={"driver_id": driver.id},
            headers={"Authorization": f"Bearer {admin_token}"},
        )

        assert response.status_code == 404

    @pytest.mark.asyncio
    async def test_link_driver_not_found_driver(
        self,
        client: AsyncClient,
        db: AsyncSession,
        admin_user: User,
        admin_token: str,
    ):
        """Returns 404 when the specified driver does not exist."""
        carrier = await _make_client_with_dot(db, usdot="7400003")
        await _add_carrier_owner_access(db, admin_user, carrier)
        insp = await _make_inspection(db, carrier.id, report_number="RPT-LINK-003")

        response = await client.post(
            f"/api/v1/carriers/{carrier.id}/compliance/inspections/{insp.id}/link-driver",
            json={"driver_id": 99999},
            headers={"Authorization": f"Bearer {admin_token}"},
        )

        assert response.status_code == 404

    @pytest.mark.asyncio
    async def test_link_driver_cross_tenant(
        self,
        client: AsyncClient,
        db: AsyncSession,
        admin_user: User,
        admin_token: str,
    ):
        """Returns 404 when the driver belongs to a different client."""
        carrier = await _make_client_with_dot(db, usdot="7400004")
        other_carrier = await _make_client_with_dot(db, usdot="7400005")
        await _add_carrier_owner_access(db, admin_user, carrier)
        insp = await _make_inspection(db, carrier.id, report_number="RPT-LINK-004")
        other_driver = await _make_driver(db, other_carrier.id)

        response = await client.post(
            f"/api/v1/carriers/{carrier.id}/compliance/inspections/{insp.id}/link-driver",
            json={"driver_id": other_driver.id},
            headers={"Authorization": f"Bearer {admin_token}"},
        )

        assert response.status_code == 404

    @pytest.mark.asyncio
    @pytest.mark.parametrize(
        ("driver_status", "usdot"),
        [
            (DriverStatus.inactive, "7400006"),
            (DriverStatus.terminated, "7400007"),
            (DriverStatus.archived, "7400008"),
        ],
    )
    async def test_link_former_driver_keeps_status(
        self,
        client: AsyncClient,
        db: AsyncSession,
        admin_user: User,
        admin_token: str,
        driver_status: DriverStatus,
        usdot: str,
    ):
        """A former driver links as-is: no restore first, status untouched."""
        carrier = await _make_client_with_dot(db, usdot=usdot)
        await _add_carrier_owner_access(db, admin_user, carrier)
        insp = await _make_inspection(
            db, carrier.id, report_number=f"RPT-LINK-{driver_status.value}"
        )
        driver = await _make_driver(
            db,
            carrier.id,
            first_name="Former",
            last_name="Driver",
            status=driver_status,
        )

        response = await client.post(
            f"/api/v1/carriers/{carrier.id}/compliance/inspections/{insp.id}/link-driver",
            json={"driver_id": driver.id},
            headers={"Authorization": f"Bearer {admin_token}"},
        )

        assert response.status_code == 200
        assert response.json()["driver_id"] == driver.id
        await db.refresh(driver)
        assert driver.status == driver_status


# ---------------------------------------------------------------------------
# DELETE /inspections/{id}/link-driver
# ---------------------------------------------------------------------------


class TestUnlinkDriverFromInspection:
    """Test DELETE /api/v1/carriers/{client_id}/compliance/inspections/{id}/link-driver"""

    @pytest.mark.asyncio
    async def test_unlink_driver_success(
        self,
        client: AsyncClient,
        db: AsyncSession,
        admin_user: User,
        admin_token: str,
    ):
        """Unlinking a driver clears driver_id, link_method, and linked_at."""
        carrier = await _make_client_with_dot(db, usdot="7500001")
        await _add_carrier_owner_access(db, admin_user, carrier)
        driver = await _make_driver(db, carrier.id)
        insp = await _make_inspection(
            db,
            carrier.id,
            report_number="RPT-UNLINK-001",
            driver_id=driver.id,
        )
        # Set link fields directly on the model so they exist before we unlink
        insp.link_method = "manual"
        await insp.save(db)

        response = await client.delete(
            f"/api/v1/carriers/{carrier.id}/compliance/inspections/{insp.id}/link-driver",
            headers={"Authorization": f"Bearer {admin_token}"},
        )

        assert response.status_code == 200
        data = response.json()
        assert data["driver_id"] is None
        assert data["link_method"] is None
        assert data["linked_at"] is None

    @pytest.mark.usefixtures("broker_dispatch_inline")
    @pytest.mark.asyncio
    async def test_unlink_driver_dispatches_score_recompute_for_previous_driver(
        self,
        client: AsyncClient,
        db: AsyncSession,
        admin_user: User,
        admin_token: str,
    ):
        """Unlinking must recompute the *previously* linked driver's score.

        Regression test for SUP-119: a driver's persisted composite/roadside
        score must not keep reflecting an inspection's violations after that
        inspection is unlinked from them, otherwise the score panel shows a
        stale "missing inspection" driven risk factor even though the driver
        page correctly reports zero linked inspections.
        """
        carrier = await _make_client_with_dot(db, usdot="7500002")
        await _add_carrier_owner_access(db, admin_user, carrier)
        driver = await _make_driver(db, carrier.id)
        insp = await _make_inspection(
            db,
            carrier.id,
            report_number="RPT-UNLINK-002",
            driver_id=driver.id,
        )
        insp.link_method = "manual"
        await insp.save(db)

        with patch(
            "src.workers.tasks.driver_scoring_sync.recompute_driver_score"
        ) as mock_recompute:
            response = await client.delete(
                f"/api/v1/carriers/{carrier.id}/compliance/inspections/{insp.id}/link-driver",
                headers={"Authorization": f"Bearer {admin_token}"},
            )

        assert response.status_code == 200
        mock_recompute.delay.assert_called_once_with(driver.id)

    @pytest.mark.asyncio
    async def test_unlink_driver_no_prior_driver_skips_recompute(
        self,
        client: AsyncClient,
        db: AsyncSession,
        admin_user: User,
        admin_token: str,
    ):
        """Unlinking an inspection with no driver attached dispatches nothing."""
        carrier = await _make_client_with_dot(db, usdot="7500003")
        await _add_carrier_owner_access(db, admin_user, carrier)
        insp = await _make_inspection(db, carrier.id, report_number="RPT-UNLINK-003")

        with patch(
            "src.workers.tasks.driver_scoring_sync.recompute_driver_score"
        ) as mock_recompute:
            response = await client.delete(
                f"/api/v1/carriers/{carrier.id}/compliance/inspections/{insp.id}/link-driver",
                headers={"Authorization": f"Bearer {admin_token}"},
            )

        assert response.status_code == 200
        mock_recompute.delay.assert_not_called()


# ---------------------------------------------------------------------------
# POST /inspections/{id}/link-vehicle
# ---------------------------------------------------------------------------


class TestLinkVehicleToInspection:
    """Test POST /api/v1/carriers/{client_id}/compliance/inspections/{id}/link-vehicle"""

    @pytest.mark.asyncio
    async def test_link_vehicle_success(
        self,
        client: AsyncClient,
        db: AsyncSession,
        admin_user: User,
        admin_token: str,
    ):
        """Manual vehicle assignment sets vehicle_id and link_method to manual."""
        carrier = await _make_client_with_dot(db, usdot="7600001")
        await _add_carrier_owner_access(db, admin_user, carrier)
        insp = await _make_inspection(db, carrier.id, report_number="RPT-LVEH-001")
        vehicle = await _make_vehicle(db, carrier.id, unit_number="UNIT-LVEH-001")

        response = await client.post(
            f"/api/v1/carriers/{carrier.id}/compliance/inspections/{insp.id}/link-vehicle",
            json={"vehicle_id": vehicle.id},
            headers={"Authorization": f"Bearer {admin_token}"},
        )

        assert response.status_code == 200
        data = response.json()
        assert data["vehicle_id"] == vehicle.id
        assert data["link_method"] == "manual"
        assert data["linked_at"] is not None
        assert data["vehicle_unit_number"] == "UNIT-LVEH-001"

    @pytest.mark.asyncio
    async def test_link_vehicle_not_found_inspection(
        self,
        client: AsyncClient,
        db: AsyncSession,
        admin_user: User,
        admin_token: str,
    ):
        """Returns 404 when the inspection does not exist."""
        carrier = await _make_client_with_dot(db, usdot="7600002")
        await _add_carrier_owner_access(db, admin_user, carrier)
        vehicle = await _make_vehicle(db, carrier.id, unit_number="UNIT-LVEH-002")

        response = await client.post(
            f"/api/v1/carriers/{carrier.id}/compliance/inspections/99999/link-vehicle",
            json={"vehicle_id": vehicle.id},
            headers={"Authorization": f"Bearer {admin_token}"},
        )

        assert response.status_code == 404

    @pytest.mark.asyncio
    async def test_link_vehicle_not_found_vehicle(
        self,
        client: AsyncClient,
        db: AsyncSession,
        admin_user: User,
        admin_token: str,
    ):
        """Returns 404 when the specified vehicle does not exist."""
        carrier = await _make_client_with_dot(db, usdot="7600003")
        await _add_carrier_owner_access(db, admin_user, carrier)
        insp = await _make_inspection(db, carrier.id, report_number="RPT-LVEH-003")

        response = await client.post(
            f"/api/v1/carriers/{carrier.id}/compliance/inspections/{insp.id}/link-vehicle",
            json={"vehicle_id": 99999},
            headers={"Authorization": f"Bearer {admin_token}"},
        )

        assert response.status_code == 404


# ---------------------------------------------------------------------------
# DELETE /inspections/{id}/link-vehicle
# ---------------------------------------------------------------------------


class TestUnlinkVehicleFromInspection:
    """Test DELETE /api/v1/carriers/{client_id}/compliance/inspections/{id}/link-vehicle"""

    @pytest.mark.asyncio
    async def test_unlink_vehicle_success(
        self,
        client: AsyncClient,
        db: AsyncSession,
        admin_user: User,
        admin_token: str,
    ):
        """Unlinking a vehicle clears vehicle_id."""
        carrier = await _make_client_with_dot(db, usdot="7700001")
        await _add_carrier_owner_access(db, admin_user, carrier)
        vehicle = await _make_vehicle(db, carrier.id, unit_number="UNIT-UVEH-001")
        insp = await _make_inspection(
            db,
            carrier.id,
            report_number="RPT-UVEH-001",
            vehicle_id=vehicle.id,
        )
        insp.link_method = "manual"
        await insp.save(db)

        response = await client.delete(
            f"/api/v1/carriers/{carrier.id}/compliance/inspections/{insp.id}/link-vehicle",
            headers={"Authorization": f"Bearer {admin_token}"},
        )

        assert response.status_code == 200
        data = response.json()
        assert data["vehicle_id"] is None


# ---------------------------------------------------------------------------
# Auto-links made inside a request are committed
# ---------------------------------------------------------------------------


class TestAutoLinksSurviveTheRequest:
    """``link_inspections_for_client`` only flushes and ``get_db`` never
    commits, so a route that links without committing loses the links when
    the request ends.

    The shared ``db`` fixture cannot show that: the route and the test read
    the same session, where flushed rows look saved. These tests give each
    step its own session on their own engine — seed and commit, run the route
    on a session closed without commit exactly as ``get_db`` closes it, then
    read back from a fresh one.
    """

    @pytest.fixture
    async def engine(self, tmp_path):
        engine = create_async_engine(f"sqlite+aiosqlite:///{tmp_path / 'links.db'}")
        async with engine.begin() as conn:
            await conn.run_sync(SQLModel.metadata.create_all)
        yield engine
        await engine.dispose()

    @staticmethod
    async def _seed(engine) -> tuple[int, int, int]:
        """A carrier whose one driver was employed on the inspection date, so
        the employment tier links the inspection to them."""
        async with SQLModelSession(engine, expire_on_commit=False) as db:
            carrier = await _make_client_with_dot(db)
            driver = await _make_driver(
                db, carrier.id, date_of_hire=datetime(2020, 1, 1, tzinfo=UTC)
            )
            insp = await _make_inspection(db, carrier.id)
            await db.commit()
            return carrier.id, driver.id, insp.id

    @staticmethod
    async def _driver_id(engine, inspection_id: int) -> int | None:
        async with SQLModelSession(engine) as db:
            return (await db.get(FmcsaInspection, inspection_id)).driver_id

    @pytest.mark.asyncio
    async def test_relink_commits_the_link(self, engine):
        client_id, driver_id, insp_id = await self._seed(engine)

        async with SQLModelSession(engine, expire_on_commit=False) as db:
            carrier = await db.get(Client, client_id)
            result = await compliance_endpoints.relink_inspection(
                inspection_id=insp_id, db=db, current_user=None, client=carrier
            )

        assert result["driver_linked"] == 1
        assert await self._driver_id(engine, insp_id) == driver_id

    @pytest.mark.asyncio
    async def test_sync_commits_the_links_without_a_carrierok_refresh(self, engine):
        """CarrierOk's refresh bookkeeping commits the session, which used to
        save the links by accident; with it off nothing else did."""
        client_id, driver_id, insp_id = await self._seed(engine)

        async def sync_all(client_id, usdot_number, db, link_fn=None):
            # sync_all's own last step, minus the FMCSA fetches before it.
            return {"linking": await link_fn(client_id=client_id, db=db)}

        service = MagicMock()
        service.sync_all = sync_all
        service.get_sync_status = AsyncMock(return_value=[])

        with (
            patch(
                "src.api.v1.endpoints.compliance.get_socrata_service",
                return_value=service,
            ),
            patch(
                "src.api.v1.endpoints.compliance.get_fmcsa_service",
                side_effect=RuntimeError("no FMCSA in tests"),
            ),
            patch(
                "fleetmule_core.services.carrierok_sms_service.is_carrierok_enabled",
                return_value=False,
            ),
        ):
            async with SQLModelSession(engine, expire_on_commit=False) as db:
                carrier = await db.get(Client, client_id)
                await compliance_endpoints.sync_compliance_data(
                    db=db, current_user=None, client=carrier, refresh=True
                )

        assert await self._driver_id(engine, insp_id) == driver_id


# ---------------------------------------------------------------------------
# ALERT-1: manual alert resolve/dismiss removed — alerts only ever close via
# the system compliance scan's auto-resolve.
# ---------------------------------------------------------------------------


class TestAlertResolveDismissEndpointsRemoved:
    """POST /alerts/{id}/resolve and /alerts/{id}/dismiss no longer exist."""

    @pytest.mark.asyncio
    async def test_resolve_alert_route_returns_404(
        self,
        client: AsyncClient,
        db: AsyncSession,
        admin_user: User,
        admin_token: str,
    ):
        """The manual resolve endpoint has been removed — route no longer exists."""
        carrier = await _make_client_with_dot(db, usdot="7700002")
        await _add_carrier_owner_access(db, admin_user, carrier)

        response = await client.post(
            f"/api/v1/carriers/{carrier.id}/compliance/alerts/1/resolve",
            headers={"Authorization": f"Bearer {admin_token}"},
        )

        assert response.status_code == 404

    @pytest.mark.asyncio
    async def test_dismiss_alert_route_returns_404(
        self,
        client: AsyncClient,
        db: AsyncSession,
        admin_user: User,
        admin_token: str,
    ):
        """The manual dismiss endpoint has been removed — route no longer exists."""
        carrier = await _make_client_with_dot(db, usdot="7700003")
        await _add_carrier_owner_access(db, admin_user, carrier)

        response = await client.post(
            f"/api/v1/carriers/{carrier.id}/compliance/alerts/1/dismiss",
            headers={"Authorization": f"Bearer {admin_token}"},
        )

        assert response.status_code == 404


# ---------------------------------------------------------------------------
# Row bounds on the unpaginated FMCSA list endpoints
# ---------------------------------------------------------------------------


class TestComplianceListBounds:
    """These routes return a plain array, so the only thing standing between a
    long-lived carrier and a full-table materialisation is the SQL bound."""

    @pytest.mark.asyncio
    async def test_inspections_limit_caps_rows_newest_first(
        self,
        client: AsyncClient,
        db: AsyncSession,
        admin_user: User,
        admin_token: str,
    ):
        carrier = await _make_client_with_dot(db)
        await _add_carrier_owner_access(db, admin_user, carrier)
        for day in range(1, 6):
            await _make_inspection(
                db,
                carrier.id,
                report_number=f"RPT-{day}",
                inspection_date=date(2025, 1, day),
            )

        response = await client.get(
            f"/api/v1/carriers/{carrier.id}/compliance/inspections",
            params={"limit": 2},
            headers={"Authorization": f"Bearer {admin_token}"},
        )

        assert response.status_code == 200
        data = response.json()
        assert len(data) == 2
        assert [row["report_number"] for row in data] == ["RPT-5", "RPT-4"]

    @pytest.mark.asyncio
    async def test_inspections_offset_continues_where_limit_stopped(
        self,
        client: AsyncClient,
        db: AsyncSession,
        admin_user: User,
        admin_token: str,
    ):
        """The tie-breaking sort is what makes this hold — without it the two
        windows could overlap or skip a row."""
        carrier = await _make_client_with_dot(db)
        await _add_carrier_owner_access(db, admin_user, carrier)
        for day in range(1, 6):
            await _make_inspection(
                db,
                carrier.id,
                report_number=f"RPT-{day}",
                inspection_date=date(2025, 1, day),
            )

        headers = {"Authorization": f"Bearer {admin_token}"}
        url = f"/api/v1/carriers/{carrier.id}/compliance/inspections"
        first = await client.get(url, params={"limit": 2}, headers=headers)
        second = await client.get(
            url, params={"limit": 2, "offset": 2}, headers=headers
        )

        assert first.status_code == second.status_code == 200
        assert [row["report_number"] for row in second.json()] == ["RPT-3", "RPT-2"]
        overlap = {row["id"] for row in first.json()} & {
            row["id"] for row in second.json()
        }
        assert not overlap

    @pytest.mark.asyncio
    async def test_inspections_same_date_rows_page_without_overlap(
        self,
        client: AsyncClient,
        db: AsyncSession,
        admin_user: User,
        admin_token: str,
    ):
        carrier = await _make_client_with_dot(db)
        await _add_carrier_owner_access(db, admin_user, carrier)
        for n in range(4):
            await _make_inspection(
                db,
                carrier.id,
                report_number=f"SAME-{n}",
                inspection_date=date(2025, 2, 1),
            )

        headers = {"Authorization": f"Bearer {admin_token}"}
        url = f"/api/v1/carriers/{carrier.id}/compliance/inspections"
        page1 = await client.get(url, params={"limit": 2}, headers=headers)
        page2 = await client.get(url, params={"limit": 2, "offset": 2}, headers=headers)

        ids1 = [row["id"] for row in page1.json()]
        ids2 = [row["id"] for row in page2.json()]
        assert len(ids1) == len(ids2) == 2
        assert not set(ids1) & set(ids2)

    @pytest.mark.asyncio
    async def test_violations_respect_limit_and_offset(
        self,
        client: AsyncClient,
        db: AsyncSession,
        admin_user: User,
        admin_token: str,
    ):
        carrier = await _make_client_with_dot(db)
        await _add_carrier_owner_access(db, admin_user, carrier)
        insp = await _make_inspection(db, carrier.id)
        made = [
            await _make_violation(db, insp.id, violation_code=code)
            for code in ("393.9A", "395.8", "396.3A1")
        ]

        headers = {"Authorization": f"Bearer {admin_token}"}
        url = f"/api/v1/carriers/{carrier.id}/compliance/violations"
        capped = await client.get(url, params={"limit": 1}, headers=headers)
        skipped = await client.get(
            url, params={"limit": 1, "offset": 1}, headers=headers
        )

        assert len(capped.json()) == 1
        assert len(skipped.json()) == 1
        # Newest first: the capped page returns the most recent violation, and
        # offset walks backwards from it without overlap.
        assert capped.json()[0]["id"] == made[-1].id
        assert skipped.json()[0]["id"] == made[-2].id

    @pytest.mark.asyncio
    async def test_crashes_respect_limit(
        self,
        client: AsyncClient,
        db: AsyncSession,
        admin_user: User,
        admin_token: str,
    ):
        carrier = await _make_client_with_dot(db)
        await _add_carrier_owner_access(db, admin_user, carrier)
        for day in range(1, 4):
            await _make_crash(
                db,
                carrier.id,
                report_number=f"CRASH-{day}",
                crash_date=date(2025, 3, day),
            )

        response = await client.get(
            f"/api/v1/carriers/{carrier.id}/compliance/crashes",
            params={"limit": 1},
            headers={"Authorization": f"Bearer {admin_token}"},
        )

        assert response.status_code == 200
        assert [row["report_number"] for row in response.json()] == ["CRASH-3"]

    @pytest.mark.asyncio
    async def test_inspection_violations_respect_limit(
        self,
        client: AsyncClient,
        db: AsyncSession,
        admin_user: User,
        admin_token: str,
    ):
        carrier = await _make_client_with_dot(db)
        await _add_carrier_owner_access(db, admin_user, carrier)
        insp = await _make_inspection(db, carrier.id)
        for code in ("393.9A", "395.8"):
            await _make_violation(db, insp.id, violation_code=code)

        response = await client.get(
            f"/api/v1/carriers/{carrier.id}/compliance/inspections/"
            f"{insp.id}/violations",
            params={"limit": 1},
            headers={"Authorization": f"Bearer {admin_token}"},
        )

        assert response.status_code == 200
        assert len(response.json()) == 1

    @pytest.mark.asyncio
    async def test_limit_above_the_ceiling_is_rejected(
        self,
        client: AsyncClient,
        db: AsyncSession,
        admin_user: User,
        admin_token: str,
    ):
        """A caller cannot opt out of the bound by asking for everything."""
        carrier = await _make_client_with_dot(db)
        await _add_carrier_owner_access(db, admin_user, carrier)

        response = await client.get(
            f"/api/v1/carriers/{carrier.id}/compliance/inspections",
            params={"limit": 100_000},
            headers={"Authorization": f"Bearer {admin_token}"},
        )

        assert response.status_code == 422

    @pytest.mark.asyncio
    async def test_default_limit_returns_rows_without_an_explicit_bound(
        self,
        client: AsyncClient,
        db: AsyncSession,
        admin_user: User,
        admin_token: str,
    ):
        """fm-web sends no limit, so the default must still return its rows."""
        carrier = await _make_client_with_dot(db)
        await _add_carrier_owner_access(db, admin_user, carrier)
        await _make_inspection(db, carrier.id, report_number="RPT-DEFAULT")

        response = await client.get(
            f"/api/v1/carriers/{carrier.id}/compliance/inspections",
            headers={"Authorization": f"Bearer {admin_token}"},
        )

        assert response.status_code == 200
        assert [row["report_number"] for row in response.json()] == ["RPT-DEFAULT"]


# ---------------------------------------------------------------------------
# Alert type filtering / sorting and the acknowledgment flow
# ---------------------------------------------------------------------------


async def _make_alert_row(
    db: AsyncSession,
    carrier: Client,
    *,
    category: str,
    entity_type: str,
    entity_id: int,
    severity: AlertSeverity = AlertSeverity.warning,
    status: AlertStatus = AlertStatus.active,
) -> Alert:
    alert = Alert(
        client_id=carrier.id,
        category=category,
        severity=severity,
        status=status,
        title=f"{entity_type} alert",
        message="test",
        entity_type=entity_type,
        entity_id=entity_id,
        entity_name=f"{entity_type}-{entity_id}",
    )
    await alert.save(db)
    return alert


class TestAlertTypeFiltering:
    @pytest.mark.asyncio
    async def test_filter_by_entity_type(
        self,
        client: AsyncClient,
        db: AsyncSession,
        admin_user: User,
        admin_token: str,
    ):
        carrier = await _make_client_with_dot(db, usdot="7710001")
        await _add_carrier_owner_access(db, admin_user, carrier)
        await _make_alert_row(
            db, carrier, category="cdl", entity_type="driver", entity_id=1
        )
        await _make_alert_row(
            db, carrier, category="doc:Registration", entity_type="vehicle", entity_id=2
        )
        await _make_alert_row(
            db,
            carrier,
            category="doc:MCS-150",
            entity_type="carrier",
            entity_id=carrier.id,
        )

        response = await client.get(
            f"/api/v1/carriers/{carrier.id}/compliance/alerts?entity_type=vehicle",
            headers={"Authorization": f"Bearer {admin_token}"},
        )

        assert response.status_code == 200
        items = response.json()["items"]
        assert len(items) == 1
        assert items[0]["entity_type"] == "vehicle"

    @pytest.mark.asyncio
    async def test_invalid_entity_type_rejected(
        self,
        client: AsyncClient,
        db: AsyncSession,
        admin_user: User,
        admin_token: str,
    ):
        carrier = await _make_client_with_dot(db, usdot="7710002")
        await _add_carrier_owner_access(db, admin_user, carrier)

        response = await client.get(
            f"/api/v1/carriers/{carrier.id}/compliance/alerts?entity_type=truck",
            headers={"Authorization": f"Bearer {admin_token}"},
        )

        assert response.status_code == 400

    @pytest.mark.asyncio
    async def test_sort_by_type_groups_driver_vehicle_carrier(
        self,
        client: AsyncClient,
        db: AsyncSession,
        admin_user: User,
        admin_token: str,
    ):
        """Explicit rank, not alphabetical — alpha would give carrier first."""
        carrier = await _make_client_with_dot(db, usdot="7710003")
        await _add_carrier_owner_access(db, admin_user, carrier)
        await _make_alert_row(
            db,
            carrier,
            category="doc:MCS-150",
            entity_type="carrier",
            entity_id=carrier.id,
        )
        await _make_alert_row(
            db, carrier, category="doc:Registration", entity_type="vehicle", entity_id=2
        )
        await _make_alert_row(
            db, carrier, category="cdl", entity_type="driver", entity_id=1
        )

        response = await client.get(
            f"/api/v1/carriers/{carrier.id}/compliance/alerts?sort_by=type&sort_order=asc",
            headers={"Authorization": f"Bearer {admin_token}"},
        )

        assert response.status_code == 200
        types = [i["entity_type"] for i in response.json()["items"]]
        assert types == ["driver", "vehicle", "carrier"]

    @pytest.mark.asyncio
    async def test_summary_reports_type_breakdown_and_acknowledged(
        self,
        client: AsyncClient,
        db: AsyncSession,
        admin_user: User,
        admin_token: str,
    ):
        carrier = await _make_client_with_dot(db, usdot="7710004")
        await _add_carrier_owner_access(db, admin_user, carrier)
        await _make_alert_row(
            db, carrier, category="cdl", entity_type="driver", entity_id=1
        )
        await _make_alert_row(
            db,
            carrier,
            category="doc:Registration",
            entity_type="vehicle",
            entity_id=2,
            status=AlertStatus.acknowledged,
        )

        response = await client.get(
            f"/api/v1/carriers/{carrier.id}/compliance/alerts/summary",
            headers={"Authorization": f"Bearer {admin_token}"},
        )

        assert response.status_code == 200
        body = response.json()
        # Acknowledged alerts are excluded from the active totals.
        assert body["total"] == 1
        assert body["by_entity_type"] == {"driver": 1}
        assert body["acknowledged"] == 1


class TestAlertAcknowledgeEndpoints:
    @pytest.mark.asyncio
    async def test_acknowledge_removes_from_active_list(
        self,
        client: AsyncClient,
        db: AsyncSession,
        admin_user: User,
        admin_token: str,
    ):
        carrier = await _make_client_with_dot(db, usdot="7720001")
        await _add_carrier_owner_access(db, admin_user, carrier)
        alert = await _make_alert_row(
            db, carrier, category="cdl", entity_type="driver", entity_id=1
        )
        headers = {"Authorization": f"Bearer {admin_token}"}

        ack = await client.post(
            f"/api/v1/carriers/{carrier.id}/compliance/alerts/{alert.id}/acknowledge",
            headers=headers,
            json={"note": "Renewal booked"},
        )
        assert ack.status_code == 200
        assert ack.json()["status"] == "acknowledged"
        assert ack.json()["acknowledgment_note"] == "Renewal booked"

        active = await client.get(
            f"/api/v1/carriers/{carrier.id}/compliance/alerts?status_filter=active",
            headers=headers,
        )
        assert active.json()["items"] == []

        acknowledged = await client.get(
            f"/api/v1/carriers/{carrier.id}/compliance/alerts?status_filter=acknowledged",
            headers=headers,
        )
        assert len(acknowledged.json()["items"]) == 1

    @pytest.mark.asyncio
    async def test_double_acknowledge_returns_409(
        self,
        client: AsyncClient,
        db: AsyncSession,
        admin_user: User,
        admin_token: str,
    ):
        carrier = await _make_client_with_dot(db, usdot="7720002")
        await _add_carrier_owner_access(db, admin_user, carrier)
        alert = await _make_alert_row(
            db, carrier, category="cdl", entity_type="driver", entity_id=1
        )
        headers = {"Authorization": f"Bearer {admin_token}"}
        url = f"/api/v1/carriers/{carrier.id}/compliance/alerts/{alert.id}/acknowledge"

        body = {"note": "Seen"}
        assert (await client.post(url, headers=headers, json=body)).status_code == 200
        assert (await client.post(url, headers=headers, json=body)).status_code == 409

    @pytest.mark.asyncio
    async def test_reopen_returns_alert_to_active(
        self,
        client: AsyncClient,
        db: AsyncSession,
        admin_user: User,
        admin_token: str,
    ):
        carrier = await _make_client_with_dot(db, usdot="7720003")
        await _add_carrier_owner_access(db, admin_user, carrier)
        alert = await _make_alert_row(
            db, carrier, category="cdl", entity_type="driver", entity_id=1
        )
        headers = {"Authorization": f"Bearer {admin_token}"}
        base = f"/api/v1/carriers/{carrier.id}/compliance/alerts/{alert.id}"

        await client.post(f"{base}/acknowledge", headers=headers, json={"note": "Seen"})
        reopened = await client.post(f"{base}/reopen", headers=headers, json={})

        assert reopened.status_code == 200
        assert reopened.json()["status"] == "active"
        assert reopened.json()["acknowledged_at"] is None

    @pytest.mark.asyncio
    async def test_reopen_without_a_body(
        self,
        client: AsyncClient,
        db: AsyncSession,
        admin_user: User,
        admin_token: str,
    ):
        """The note is optional, so no body at all is a valid call."""
        carrier = await _make_client_with_dot(db, usdot="7720009")
        await _add_carrier_owner_access(db, admin_user, carrier)
        alert = await _make_alert_row(
            db, carrier, category="cdl", entity_type="driver", entity_id=1
        )
        headers = {"Authorization": f"Bearer {admin_token}"}
        base = f"/api/v1/carriers/{carrier.id}/compliance/alerts/{alert.id}"

        await client.post(f"{base}/acknowledge", headers=headers, json={"note": "Seen"})
        reopened = await client.post(f"{base}/reopen", headers=headers)

        assert reopened.status_code == 200, reopened.text
        assert reopened.json()["status"] == "active"

    @pytest.mark.asyncio
    async def test_history_records_acknowledge_then_reopen(
        self,
        client: AsyncClient,
        db: AsyncSession,
        admin_user: User,
        admin_token: str,
    ):
        carrier = await _make_client_with_dot(db, usdot="7720004")
        await _add_carrier_owner_access(db, admin_user, carrier)
        alert = await _make_alert_row(
            db, carrier, category="cdl", entity_type="driver", entity_id=1
        )
        headers = {"Authorization": f"Bearer {admin_token}"}
        base = f"/api/v1/carriers/{carrier.id}/compliance/alerts/{alert.id}"

        await client.post(f"{base}/acknowledge", headers=headers, json={"note": "wait"})
        await client.post(f"{base}/reopen", headers=headers, json={"note": "no good"})
        await client.post(f"{base}/comments", headers=headers, json={"note": "chased"})

        history = await client.get(f"{base}/acknowledgments", headers=headers)
        assert history.status_code == 200
        entries = history.json()
        assert [e["action"] for e in entries] == [
            "acknowledged",
            "reopened",
            "comment",
        ]
        assert entries[0]["note"] == "wait"
        assert entries[0]["actor_name"] == admin_user.email

    @pytest.mark.asyncio
    async def test_bulk_acknowledge_reports_skipped(
        self,
        client: AsyncClient,
        db: AsyncSession,
        admin_user: User,
        admin_token: str,
    ):
        carrier = await _make_client_with_dot(db, usdot="7720005")
        await _add_carrier_owner_access(db, admin_user, carrier)
        a1 = await _make_alert_row(
            db, carrier, category="cdl", entity_type="driver", entity_id=1
        )
        a2 = await _make_alert_row(
            db, carrier, category="doc:Registration", entity_type="vehicle", entity_id=2
        )
        headers = {"Authorization": f"Bearer {admin_token}"}

        response = await client.post(
            f"/api/v1/carriers/{carrier.id}/compliance/alerts/acknowledge-bulk",
            headers=headers,
            json={"alert_ids": [a1.id, a2.id, 999_999], "note": "Quarterly sweep"},
        )

        assert response.status_code == 200
        body = response.json()
        assert len(body["acknowledged"]) == 2
        # The unknown id is reported, not silently dropped.
        assert [s["alert_id"] for s in body["skipped"]] == [999_999]

    @pytest.mark.asyncio
    async def test_bulk_acknowledge_requires_note(
        self,
        client: AsyncClient,
        db: AsyncSession,
        admin_user: User,
        admin_token: str,
    ):
        carrier = await _make_client_with_dot(db, usdot="7720006")
        await _add_carrier_owner_access(db, admin_user, carrier)
        alert = await _make_alert_row(
            db, carrier, category="cdl", entity_type="driver", entity_id=1
        )

        response = await client.post(
            f"/api/v1/carriers/{carrier.id}/compliance/alerts/acknowledge-bulk",
            headers={"Authorization": f"Bearer {admin_token}"},
            json={"alert_ids": [alert.id], "note": ""},
        )

        assert response.status_code == 422

    @pytest.mark.asyncio
    async def test_acknowledge_cross_carrier_alert_returns_404(
        self,
        client: AsyncClient,
        db: AsyncSession,
        admin_user: User,
        admin_token: str,
    ):
        carrier = await _make_client_with_dot(db, usdot="7720007")
        other = await _make_client_with_dot(db, usdot="7720008")
        await _add_carrier_owner_access(db, admin_user, carrier)
        foreign = await _make_alert_row(
            db, other, category="cdl", entity_type="driver", entity_id=1
        )

        response = await client.post(
            f"/api/v1/carriers/{carrier.id}/compliance/alerts/{foreign.id}/acknowledge",
            headers={"Authorization": f"Bearer {admin_token}"},
            json={"note": "Seen"},
        )

        assert response.status_code == 404


class TestAlertAcknowledgeNote:
    """Every acknowledgment keeps a reason (ENG-776)."""

    @pytest.mark.asyncio
    @pytest.mark.parametrize("body", [{}, {"note": ""}, {"note": "   "}])
    async def test_acknowledge_without_a_note_is_422(
        self,
        client: AsyncClient,
        db: AsyncSession,
        admin_user: User,
        admin_token: str,
        body: dict,
    ):
        carrier = await _make_client_with_dot(db, usdot="7740001")
        await _add_carrier_owner_access(db, admin_user, carrier)
        alert = await _make_alert_row(
            db, carrier, category="cdl", entity_type="driver", entity_id=1
        )

        response = await client.post(
            f"/api/v1/carriers/{carrier.id}/compliance/alerts/{alert.id}/acknowledge",
            headers={"Authorization": f"Bearer {admin_token}"},
            json=body,
        )

        assert response.status_code == 422
        await db.refresh(alert)
        assert alert.status == AlertStatus.active

    @pytest.mark.asyncio
    async def test_bulk_whitespace_note_is_422(
        self,
        client: AsyncClient,
        db: AsyncSession,
        admin_user: User,
        admin_token: str,
    ):
        carrier = await _make_client_with_dot(db, usdot="7740002")
        await _add_carrier_owner_access(db, admin_user, carrier)
        alert = await _make_alert_row(
            db, carrier, category="cdl", entity_type="driver", entity_id=1
        )

        response = await client.post(
            f"/api/v1/carriers/{carrier.id}/compliance/alerts/acknowledge-bulk",
            headers={"Authorization": f"Bearer {admin_token}"},
            json={"alert_ids": [alert.id], "note": "  \n "},
        )

        assert response.status_code == 422


async def _expired_cdl_alert(db: AsyncSession, carrier: Client) -> Alert:
    alert = await _make_alert_row(
        db,
        carrier,
        category="cdl",
        entity_type="driver",
        entity_id=1,
        severity=AlertSeverity.critical,
    )
    alert.due_date = datetime.now(UTC) - timedelta(days=3)
    await alert.save(db)
    return alert


@requires_eng776_core
class TestAlertAcknowledgeRules:
    @pytest.mark.asyncio
    async def test_expired_blocking_alert_is_acknowledged_but_stays_active(
        self,
        client: AsyncClient,
        db: AsyncSession,
        admin_user: User,
        admin_token: str,
    ):
        carrier = await _make_client_with_dot(db, usdot="7750001")
        await _add_carrier_owner_access(db, admin_user, carrier)
        alert = await _expired_cdl_alert(db, carrier)
        headers = {"Authorization": f"Bearer {admin_token}"}
        base = f"/api/v1/carriers/{carrier.id}/compliance/alerts"

        before = await client.get(f"{base}?status_filter=active", headers=headers)
        assert before.json()["items"][0]["dispatch_blocking"] is True

        ack = await client.post(
            f"{base}/{alert.id}/acknowledge",
            headers=headers,
            json={"note": "Fleet manager informed"},
        )

        assert ack.status_code == 200, ack.text
        body = ack.json()
        assert body["status"] == "active"
        assert body["dispatch_blocking"] is True
        assert body["hidden_until"] is None
        assert body["acknowledgment_note"] == "Fleet manager informed"
        active = await client.get(f"{base}?status_filter=active", headers=headers)
        assert [a["id"] for a in active.json()["items"]] == [alert.id]
        summary = await client.get(f"{base}/summary", headers=headers)
        assert summary.json()["critical"] == 1

    @pytest.mark.asyncio
    async def test_bulk_acknowledge_leaves_a_blocking_alert_active(
        self,
        client: AsyncClient,
        db: AsyncSession,
        admin_user: User,
        admin_token: str,
    ):
        carrier = await _make_client_with_dot(db, usdot="7750011")
        await _add_carrier_owner_access(db, admin_user, carrier)
        blocking = await _expired_cdl_alert(db, carrier)
        other = await _make_alert_row(
            db, carrier, category="doc:Registration", entity_type="vehicle", entity_id=2
        )

        response = await client.post(
            f"/api/v1/carriers/{carrier.id}/compliance/alerts/acknowledge-bulk",
            headers={"Authorization": f"Bearer {admin_token}"},
            json={"alert_ids": [blocking.id, other.id], "note": "Quarterly sweep"},
        )

        assert response.status_code == 200, response.text
        states = {
            a["id"]: (a["status"], a["dispatch_blocking"])
            for a in response.json()["acknowledged"]
        }
        assert states == {
            blocking.id: ("active", True),
            other.id: ("acknowledged", False),
        }

    @pytest.mark.asyncio
    async def test_a_resolved_expired_alert_does_not_report_blocking(
        self,
        client: AsyncClient,
        db: AsyncSession,
        admin_user: User,
        admin_token: str,
    ):
        carrier = await _make_client_with_dot(db, usdot="7750012")
        await _add_carrier_owner_access(db, admin_user, carrier)
        alert = await _expired_cdl_alert(db, carrier)
        alert.status = AlertStatus.resolved
        alert.resolved_at = datetime.now(UTC)
        await alert.save(db)

        listed = await client.get(
            f"/api/v1/carriers/{carrier.id}/compliance/alerts?status_filter=resolved",
            headers={"Authorization": f"Bearer {admin_token}"},
        )

        assert [(a["id"], a["dispatch_blocking"]) for a in listed.json()["items"]] == [
            (alert.id, False)
        ]

    @pytest.mark.asyncio
    async def test_other_alerts_are_hidden_for_seven_days(
        self,
        client: AsyncClient,
        db: AsyncSession,
        admin_user: User,
        admin_token: str,
    ):
        carrier = await _make_client_with_dot(db, usdot="7750002")
        await _add_carrier_owner_access(db, admin_user, carrier)
        alert = await _make_alert_row(
            db, carrier, category="cdl", entity_type="driver", entity_id=1
        )

        ack = await client.post(
            f"/api/v1/carriers/{carrier.id}/compliance/alerts/{alert.id}/acknowledge",
            headers={"Authorization": f"Bearer {admin_token}"},
            json={"note": "Renewal booked"},
        )

        body = ack.json()
        assert body["status"] == "acknowledged"
        assert body["dispatch_blocking"] is False
        acked_at = datetime.fromisoformat(body["acknowledged_at"])
        hidden_until = datetime.fromisoformat(body["hidden_until"])
        assert hidden_until - acked_at.replace(tzinfo=hidden_until.tzinfo) == timedelta(
            days=7
        )

    @pytest.mark.asyncio
    async def test_returning_alert_offers_and_reuses_its_last_note(
        self,
        client: AsyncClient,
        db: AsyncSession,
        admin_user: User,
        admin_token: str,
    ):
        carrier = await _make_client_with_dot(db, usdot="7750003")
        await _add_carrier_owner_access(db, admin_user, carrier)
        alert = await _make_alert_row(
            db, carrier, category="cdl", entity_type="driver", entity_id=1
        )
        headers = {"Authorization": f"Bearer {admin_token}"}
        base = f"/api/v1/carriers/{carrier.id}/compliance/alerts"

        first = await client.post(
            f"{base}/{alert.id}/acknowledge",
            headers=headers,
            json={"note": "Renewal booked for the 30th"},
        )
        written_at = first.json()["acknowledgment_note_written_at"]
        await client.post(f"{base}/{alert.id}/reopen", headers=headers)

        listed = await client.get(f"{base}?status_filter=active", headers=headers)
        last = listed.json()["items"][0]["last_acknowledgment"]
        assert last["note"] == "Renewal booked for the 30th"
        assert last["actor_name"] == admin_user.email
        assert last["note_written_at"] == written_at

        again = await client.post(f"{base}/{alert.id}/reacknowledge", headers=headers)

        assert again.status_code == 200, again.text
        body = again.json()
        assert body["status"] == "acknowledged"
        assert body["acknowledgment_note"] == "Renewal booked for the 30th"
        assert body["acknowledgment_note_written_at"] == written_at
        assert body["acknowledged_at"] != written_at
        history = await client.get(
            f"{base}/{alert.id}/acknowledgments", headers=headers
        )
        assert [e["action"] for e in history.json()] == [
            "acknowledged",
            "reopened",
            "acknowledged",
        ]
        assert history.json()[-1]["note_written_at"] == written_at

    @pytest.mark.asyncio
    async def test_reacknowledge_without_an_earlier_note_is_409(
        self,
        client: AsyncClient,
        db: AsyncSession,
        admin_user: User,
        admin_token: str,
    ):
        carrier = await _make_client_with_dot(db, usdot="7750004")
        await _add_carrier_owner_access(db, admin_user, carrier)
        alert = await _make_alert_row(
            db, carrier, category="cdl", entity_type="driver", entity_id=1
        )

        response = await client.post(
            f"/api/v1/carriers/{carrier.id}/compliance/alerts/{alert.id}/reacknowledge",
            headers={"Authorization": f"Bearer {admin_token}"},
        )

        assert response.status_code == 409

    @pytest.mark.asyncio
    async def test_reacknowledge_cross_carrier_alert_is_404(
        self,
        client: AsyncClient,
        db: AsyncSession,
        admin_user: User,
        admin_token: str,
    ):
        carrier = await _make_client_with_dot(db, usdot="7750005")
        other = await _make_client_with_dot(db, usdot="7750006")
        await _add_carrier_owner_access(db, admin_user, carrier)
        foreign = await _make_alert_row(
            db, other, category="cdl", entity_type="driver", entity_id=1
        )

        response = await client.post(
            f"/api/v1/carriers/{carrier.id}/compliance/alerts/{foreign.id}/reacknowledge",
            headers={"Authorization": f"Bearer {admin_token}"},
        )

        assert response.status_code == 404

    @pytest.mark.asyncio
    async def test_viewer_cannot_reacknowledge(
        self,
        client: AsyncClient,
        db: AsyncSession,
        test_user: User,
        test_token: str,
        super_admin_user: User,
    ):
        from fleetmule_core.rbac.carrier_role_service import assign_carrier_role

        carrier = await _make_client_with_dot(db, usdot="7750view")
        await _add_membership(db, test_user, carrier)
        await assign_carrier_role(
            db,
            user=test_user,
            carrier_id=carrier.id,
            role_name="viewer",
            actor=super_admin_user,
        )
        alert = await _make_alert_row(
            db, carrier, category="cdl", entity_type="driver", entity_id=1
        )

        response = await client.post(
            f"/api/v1/carriers/{carrier.id}/compliance/alerts/{alert.id}/reacknowledge",
            headers={"Authorization": f"Bearer {test_token}"},
        )

        assert response.status_code == 403


@pytest.mark.skipif(ENG776_IN_CORE, reason="pin window only")
@pytest.mark.asyncio
async def test_reacknowledge_is_503_on_a_core_without_it(
    client: AsyncClient,
    db: AsyncSession,
    admin_user: User,
    admin_token: str,
):
    carrier = await _make_client_with_dot(db, usdot="7750007")
    await _add_carrier_owner_access(db, admin_user, carrier)
    alert = await _make_alert_row(
        db, carrier, category="cdl", entity_type="driver", entity_id=1
    )

    response = await client.post(
        f"/api/v1/carriers/{carrier.id}/compliance/alerts/{alert.id}/reacknowledge",
        headers={"Authorization": f"Bearer {admin_token}"},
    )

    assert response.status_code == 503


class TestAlertAcknowledgePermissions:
    """`compliance.alerts.acknowledge`, not `compliance.manage`.

    driver_ops and fleet_manager own driver/vehicle alerts but do not hold
    compliance.manage — gating on that key would lock out the roles that
    actually clear these alerts.
    """

    @pytest.mark.asyncio
    @pytest.mark.parametrize("role_name", ["driver_ops", "fleet_manager"])
    async def test_role_can_acknowledge(
        self,
        client: AsyncClient,
        db: AsyncSession,
        test_user: User,
        test_token: str,
        super_admin_user: User,
        role_name: str,
    ):
        from fleetmule_core.rbac.carrier_role_service import assign_carrier_role

        carrier = await _make_client_with_dot(db, usdot=f"7730{role_name[:3]}")
        await _add_membership(db, test_user, carrier)
        await assign_carrier_role(
            db,
            user=test_user,
            carrier_id=carrier.id,
            role_name=role_name,
            actor=super_admin_user,
        )
        alert = await _make_alert_row(
            db, carrier, category="cdl", entity_type="driver", entity_id=1
        )

        response = await client.post(
            f"/api/v1/carriers/{carrier.id}/compliance/alerts/{alert.id}/acknowledge",
            headers={"Authorization": f"Bearer {test_token}"},
            json={"note": "handled"},
        )

        assert response.status_code == 200

    @pytest.mark.asyncio
    async def test_viewer_cannot_acknowledge(
        self,
        client: AsyncClient,
        db: AsyncSession,
        test_user: User,
        test_token: str,
        super_admin_user: User,
    ):
        from fleetmule_core.rbac.carrier_role_service import assign_carrier_role

        carrier = await _make_client_with_dot(db, usdot="7730view")
        await _add_membership(db, test_user, carrier)
        await assign_carrier_role(
            db,
            user=test_user,
            carrier_id=carrier.id,
            role_name="viewer",
            actor=super_admin_user,
        )
        alert = await _make_alert_row(
            db, carrier, category="cdl", entity_type="driver", entity_id=1
        )

        response = await client.post(
            f"/api/v1/carriers/{carrier.id}/compliance/alerts/{alert.id}/acknowledge",
            headers={"Authorization": f"Bearer {test_token}"},
            json={"note": "nope"},
        )

        assert response.status_code == 403


class TestGetBasicScoresIncludeAdjusted:
    """GET /compliance/basics?include_adjusted=true wires the DataQs overlay.

    Math is covered in fleetmule-core; this checks the HTTP flag, default-off
    contract, and that a resolved removal actually appears on the payload.
    """

    async def _seed_hos_removed(self, db: AsyncSession, carrier: Client) -> None:
        insp = await _make_inspection(
            db,
            carrier.id,
            carrier_usdot=carrier.usdot_number,
            report_number="RPT-ADJ-HTTP",
            inspection_date=datetime.now(UTC).date() - timedelta(days=60),
            level=1,
            raw_payload={
                "_sms_input": True,
                "insp_level_id": "1",
                "unique_id": "adj-http-1",
                "fatigued_viol": "1",
                "fatigued_insp": "true",
                "time_weight": "3",
            },
        )
        viol = await _make_violation(
            db,
            insp.id,
            violation_code="395.3",
            violation_type=ViolationType.driver,
            basic_category="HOS Compliance",
            severity=5,
        )
        await _make_dispute(
            db,
            carrier.id,
            violation=viol,
            status=DisputeStatus.resolved,
            resolution=DisputeResolution.removed,
        )

    def _fmcsa_patches(self):
        mock_carrier = MagicMock()
        mock_carrier.is_passenger_carrier = False
        mock_carrier.total_power_units = 10
        mock_carrier.mcs150_mileage = 0
        mock_carrier.basics = {}
        for attr in (
            "safety_rating",
            "safety_rating_date",
            "entity_status",
            "authority_status",
            "operation_classification",
            "total_drivers",
            "iss_score",
            "mcs150_date",
            "mcs150_outdated",
            "out_of_service_date",
            "driver_oos_rate_national_average",
            "vehicle_oos_rate_national_average",
            "inspections_total",
            "inspections_vehicle_oos_rate",
            "inspections_driver_oos_rate",
            "crashes_total",
            "crashes_fatal",
            "crashes_injury",
            "crashes_tow",
        ):
            setattr(mock_carrier, attr, None)

        mock_fmcsa = MagicMock()
        mock_fmcsa.get_carrier_by_dot = AsyncMock(return_value=mock_carrier)
        mock_fmcsa.parse_basics_array.return_value = []
        return (
            patch(
                "src.api.v1.endpoints.compliance.get_fmcsa_service",
                return_value=mock_fmcsa,
            ),
            patch(
                "fleetmule_core.integrations.fmcsa.fmcsa_sms_output_service.fetch_sms_output_scores",
                new_callable=AsyncMock,
                return_value=[],
            ),
        )

    @pytest.mark.asyncio
    async def test_default_omits_adjusted_fields(
        self,
        client: AsyncClient,
        db: AsyncSession,
        admin_user: User,
        admin_token: str,
    ):
        from src.api.v1.endpoints.compliance import _basics_cache

        carrier = await _make_client_with_dot(db, usdot="ADJHTTP1")
        await _add_carrier_owner_access(db, admin_user, carrier)
        await self._seed_hos_removed(db, carrier)
        _basics_cache.clear()

        fmcsa, sms = self._fmcsa_patches()
        with fmcsa, sms:
            response = await client.get(
                f"/api/v1/carriers/{carrier.id}/compliance/basics",
                headers={"Authorization": f"Bearer {admin_token}"},
            )

        assert response.status_code == 200
        hos = next(
            b
            for b in response.json()["basic_scores"]
            if b["category_key"] == "hos_compliance"
        )
        assert hos["measure"] == 5.0
        assert hos.get("adjusted_measure") is None
        assert hos.get("adjusted_delta_pct") is None

    @pytest.mark.asyncio
    async def test_flag_returns_adjusted_hos(
        self,
        client: AsyncClient,
        db: AsyncSession,
        admin_user: User,
        admin_token: str,
    ):
        from src.api.v1.endpoints.compliance import _basics_cache

        carrier = await _make_client_with_dot(db, usdot="ADJHTTP2")
        await _add_carrier_owner_access(db, admin_user, carrier)
        await self._seed_hos_removed(db, carrier)
        _basics_cache.clear()

        fmcsa, sms = self._fmcsa_patches()
        with fmcsa, sms:
            response = await client.get(
                f"/api/v1/carriers/{carrier.id}/compliance/basics",
                params={"include_adjusted": "true"},
                headers={"Authorization": f"Bearer {admin_token}"},
            )

        assert response.status_code == 200
        hos = next(
            b
            for b in response.json()["basic_scores"]
            if b["category_key"] == "hos_compliance"
        )
        assert hos["measure"] == 5.0
        assert hos["adjusted_measure"] == 0.0
        assert hos["adjusted_delta_pct"] == -100.0
        assert hos["dispute_adjusted_violation_count"] == 1

    @pytest.mark.asyncio
    async def test_default_survives_old_core_without_dispute_kwarg(
        self,
        client: AsyncClient,
        db: AsyncSession,
        admin_user: User,
        admin_token: str,
    ):
        """Merge-order guard: pinned core without the kwarg must not 502 /basics.

        Before the core pin bump, ``resolve_basic_scores`` has no
        ``include_dispute_adjustments`` parameter. Passing it unconditionally
        raised TypeError → 502 for every caller, including the default path.
        """
        from src.api.v1.endpoints.compliance import _basics_cache

        carrier = await _make_client_with_dot(db, usdot="ADJHTTP3")
        await _add_carrier_owner_access(db, admin_user, carrier)
        await self._seed_hos_removed(db, carrier)
        _basics_cache.clear()

        async def old_resolve_basic_scores(
            db,
            *,
            client_id,
            dot_number,
            qcmobile_basics,
            is_passenger_carrier,
            fmcsa_service,
            total_power_units,
            mcs150_mileage,
            sms_scores,
        ):
            return ([], "computed")

        fmcsa, sms = self._fmcsa_patches()
        with (
            fmcsa,
            sms,
            patch(
                "fleetmule_core.services.basic_scores_service.resolve_basic_scores",
                new=old_resolve_basic_scores,
            ),
        ):
            response = await client.get(
                f"/api/v1/carriers/{carrier.id}/compliance/basics",
                headers={"Authorization": f"Bearer {admin_token}"},
            )

        assert response.status_code == 200
        assert response.json()["basic_scores"] == []

    @pytest.mark.asyncio
    async def test_adjusted_flag_degrades_on_old_core_without_502(
        self,
        client: AsyncClient,
        db: AsyncSession,
        admin_user: User,
        admin_token: str,
    ):
        """Opt-in adjusted callers degrade gracefully until the core pin lands."""
        from src.api.v1.endpoints.compliance import _basics_cache

        carrier = await _make_client_with_dot(db, usdot="ADJHTTP4")
        await _add_carrier_owner_access(db, admin_user, carrier)
        _basics_cache.clear()

        async def old_resolve_basic_scores(
            db,
            *,
            client_id,
            dot_number,
            qcmobile_basics,
            is_passenger_carrier,
            fmcsa_service,
            total_power_units,
            mcs150_mileage,
            sms_scores,
        ):
            return ([], "computed")

        fmcsa, sms = self._fmcsa_patches()
        with (
            fmcsa,
            sms,
            patch(
                "fleetmule_core.services.basic_scores_service.resolve_basic_scores",
                new=old_resolve_basic_scores,
            ),
        ):
            response = await client.get(
                f"/api/v1/carriers/{carrier.id}/compliance/basics",
                params={"include_adjusted": "true"},
                headers={"Authorization": f"Bearer {admin_token}"},
            )

        assert response.status_code == 200
        assert response.json()["basic_scores"] == []

    @pytest.mark.asyncio
    async def test_predict_include_adjusted_returns_adjusted_hos(
        self,
        client: AsyncClient,
        db: AsyncSession,
        admin_user: User,
        admin_token: str,
    ):
        """POST /basics/predict?include_adjusted=true wires the same overlay."""
        carrier = await _make_client_with_dot(db, usdot="ADJHTTP5")
        await _add_carrier_owner_access(db, admin_user, carrier)
        await self._seed_hos_removed(db, carrier)

        response = await client.post(
            f"/api/v1/carriers/{carrier.id}/compliance/basics/predict",
            params={"months_ahead": 0, "include_adjusted": "true"},
            headers={"Authorization": f"Bearer {admin_token}"},
        )

        assert response.status_code == 200
        months = response.json()["months"]
        assert len(months) == 1
        hos = next(
            b for b in months[0]["basics"] if b["category_key"] == "hos_compliance"
        )
        assert hos["measure"] == 5.0
        assert hos["adjusted_measure"] == 0.0
        assert hos["adjusted_delta_pct"] == -100.0
        assert hos["dispute_adjusted_violation_count"] == 1


class TestBasicsMeasureHistoryEndpoint:
    """GET /compliance/basics/history — published SMS measures per month.

    Reads the persisted CarrierOK snapshot; the vendor is never called here,
    so ``enqueue_refresh_if_needed`` is patched out and the snapshot row is
    written directly.
    """

    SERVICE = "fleetmule_core.services.carrierok_sms_service"
    FALLBACK = (
        "fleetmule_core.integrations.searchmule.basics_history.fetch_basics_history"
    )

    @staticmethod
    def _history_payload(*rows: tuple[str, float]) -> dict:
        return {
            "dot_number": "3452424",
            "basic_history": [
                {
                    "snapshot_date": snapshot_date,
                    "basic_measure_unsafe_driving": measure,
                    "basic_measure_vehicle_maintence": 1.0,
                }
                for snapshot_date, measure in rows
            ],
        }

    @classmethod
    async def _store_snapshot(
        cls, db: AsyncSession, dot: str, payload: dict | None
    ) -> None:
        from fleetmule_core.models.carrierok import CarrierOkSmsSnapshotRecord

        record = CarrierOkSmsSnapshotRecord(dot_number=dot, raw_payload=payload)
        await record.save(db)

    @pytest.mark.asyncio
    async def test_returns_dense_window_oldest_first(
        self,
        client: AsyncClient,
        db: AsyncSession,
        admin_user: User,
        admin_token: str,
    ):
        """Every month in range is emitted — a skipped month keeps its slot."""
        carrier = await _make_client_with_dot(db, usdot="8810001")
        await _add_carrier_owner_access(db, admin_user, carrier)
        await self._store_snapshot(
            db,
            "8810001",
            self._history_payload(
                ("2026-06-30", 9.77),
                # 2026-07 missing upstream.
                ("2026-08-31", 6.81),
            ),
        )

        with (
            patch(f"{self.SERVICE}.is_carrierok_enabled", return_value=True),
            patch(f"{self.SERVICE}.enqueue_refresh_if_needed", new_callable=AsyncMock),
            patch(self.FALLBACK, new_callable=AsyncMock, return_value=None),
        ):
            response = await client.get(
                f"/api/v1/carriers/{carrier.id}/compliance/basics/history?months=3",
                headers={"Authorization": f"Bearer {admin_token}"},
            )

        assert response.status_code == 200
        body = response.json()
        assert body["available"] is True
        assert body["provenance"] == "published"
        assert body["source"] == "carrierok"
        assert body["carrier_id"] == carrier.id
        assert body["window_months"] == 3
        assert [p["period"] for p in body["points"]] == [
            "2026-06",
            "2026-07",
            "2026-08",
        ]
        assert body["points"][0]["snapshot_date"] == "2026-06-30"
        assert body["points"][0]["measures"]["unsafe_driving"] == 9.77
        assert body["points"][1]["snapshot_date"] is None
        assert body["points"][1]["measures"] == {}
        assert body["points"][2]["measures"]["vehicle_maintenance"] == 1.0

    @pytest.mark.asyncio
    async def test_defaults_to_twelve_months(
        self,
        client: AsyncClient,
        db: AsyncSession,
        admin_user: User,
        admin_token: str,
    ):
        carrier = await _make_client_with_dot(db, usdot="8810002")
        await _add_carrier_owner_access(db, admin_user, carrier)
        await self._store_snapshot(
            db,
            "8810002",
            self._history_payload(
                *[(f"2025-{month:02d}-28", float(month)) for month in range(1, 13)],
                ("2026-01-31", 13.0),
            ),
        )

        with (
            patch(f"{self.SERVICE}.is_carrierok_enabled", return_value=True),
            patch(f"{self.SERVICE}.enqueue_refresh_if_needed", new_callable=AsyncMock),
            patch(self.FALLBACK, new_callable=AsyncMock, return_value=None),
        ):
            response = await client.get(
                f"/api/v1/carriers/{carrier.id}/compliance/basics/history",
                headers={"Authorization": f"Bearer {admin_token}"},
            )

        assert response.status_code == 200
        body = response.json()
        assert body["window_months"] == 12
        # Window ends at the newest published month, not at today.
        assert [p["period"] for p in body["points"]][-1] == "2026-01"
        assert len(body["points"]) == 12

    @pytest.mark.asyncio
    async def test_no_snapshot_reports_unavailable_and_enqueues_refresh(
        self,
        client: AsyncClient,
        db: AsyncSession,
        admin_user: User,
        admin_token: str,
    ):
        carrier = await _make_client_with_dot(db, usdot="8810003")
        await _add_carrier_owner_access(db, admin_user, carrier)

        with (
            patch(f"{self.SERVICE}.is_carrierok_enabled", return_value=True),
            patch(
                f"{self.SERVICE}.enqueue_refresh_if_needed", new_callable=AsyncMock
            ) as enqueue,
            patch(self.FALLBACK, new_callable=AsyncMock, return_value=None),
        ):
            response = await client.get(
                f"/api/v1/carriers/{carrier.id}/compliance/basics/history",
                headers={"Authorization": f"Bearer {admin_token}"},
            )

        assert response.status_code == 200
        assert response.json() == {
            "carrier_id": carrier.id,
            "window_months": 12,
            "points": [],
            # Nobody answered: CarrierOK had no snapshot and the fallback is
            # stubbed to None, so there is no source to name.
            "source": None,
            "provenance": None,
            "available": False,
        }
        enqueue.assert_awaited_once()

    @pytest.mark.asyncio
    async def test_disabled_integration_reads_nothing(
        self,
        client: AsyncClient,
        db: AsyncSession,
        admin_user: User,
        admin_token: str,
    ):
        carrier = await _make_client_with_dot(db, usdot="8810004")
        await _add_carrier_owner_access(db, admin_user, carrier)
        await self._store_snapshot(
            db, "8810004", self._history_payload(("2026-08-31", 6.81))
        )

        with (
            patch(f"{self.SERVICE}.is_carrierok_enabled", return_value=False),
            patch(
                f"{self.SERVICE}.enqueue_refresh_if_needed", new_callable=AsyncMock
            ) as enqueue,
            patch(self.FALLBACK, new_callable=AsyncMock, return_value=None),
        ):
            response = await client.get(
                f"/api/v1/carriers/{carrier.id}/compliance/basics/history",
                headers={"Authorization": f"Bearer {admin_token}"},
            )

        assert response.status_code == 200
        assert response.json()["available"] is False
        assert response.json()["points"] == []
        enqueue.assert_not_called()

    @pytest.mark.asyncio
    async def test_carrier_without_dot_returns_400(
        self,
        client: AsyncClient,
        db: AsyncSession,
        admin_user: User,
        admin_token: str,
    ):
        """``usdot_number`` is NOT NULL, so "no DOT" is stored as an empty string."""
        carrier = Client(name="No DOT LLC", usdot_number="")
        await carrier.save(db)
        await _add_carrier_owner_access(db, admin_user, carrier)

        response = await client.get(
            f"/api/v1/carriers/{carrier.id}/compliance/basics/history",
            headers={"Authorization": f"Bearer {admin_token}"},
        )

        assert response.status_code == 400

    @pytest.mark.asyncio
    async def test_window_above_retention_is_rejected(
        self,
        client: AsyncClient,
        db: AsyncSession,
        admin_user: User,
        admin_token: str,
    ):
        carrier = await _make_client_with_dot(db, usdot="8810005")
        await _add_carrier_owner_access(db, admin_user, carrier)

        response = await client.get(
            f"/api/v1/carriers/{carrier.id}/compliance/basics/history?months=25",
            headers={"Authorization": f"Bearer {admin_token}"},
        )

        assert response.status_code == 422

    @pytest.mark.asyncio
    async def test_another_carriers_history_is_not_reachable(
        self,
        client: AsyncClient,
        db: AsyncSession,
        test_user: User,
        test_token: str,
    ):
        """Snapshots are keyed by DOT, not carrier — the route must still scope."""
        carrier = await _make_client_with_dot(db, usdot="8810006")
        await self._store_snapshot(
            db, "8810006", self._history_payload(("2026-08-31", 6.81))
        )

        response = await client.get(
            f"/api/v1/carriers/{carrier.id}/compliance/basics/history",
            headers={"Authorization": f"Bearer {test_token}"},
        )

        assert response.status_code == 403


class TestBasicsMeasureHistoryFallback:
    """SearchMule answers /basics/history only when CarrierOK has nothing.

    Same precedence as /basics/percentiles. The two series are never merged —
    they label months differently and derive measures differently — so these
    tests pin that exactly one source answers.
    """

    SERVICE = "fleetmule_core.services.carrierok_sms_service"
    FALLBACK = (
        "fleetmule_core.integrations.searchmule.basics_history.fetch_basics_history"
    )

    @staticmethod
    def _searchmule_result(*months: tuple[str, float]):
        from fleetmule_core.integrations.searchmule.basics_history import (
            BasicsHistoryMonth,
            BasicsHistoryResult,
        )

        return BasicsHistoryResult(
            dot="9910001",
            months=[
                BasicsHistoryMonth(period=period, measures={"unsafe_driving": measure})
                for period, measure in months
            ],
            methodology_version="3.21",
        )

    @pytest.mark.asyncio
    async def test_falls_back_when_carrierok_has_no_snapshot(
        self,
        client: AsyncClient,
        db: AsyncSession,
        admin_user: User,
        admin_token: str,
    ):
        carrier = await _make_client_with_dot(db, usdot="9910001")
        await _add_carrier_owner_access(db, admin_user, carrier)

        with (
            patch(f"{self.SERVICE}.is_carrierok_enabled", return_value=True),
            patch(f"{self.SERVICE}.enqueue_refresh_if_needed", new_callable=AsyncMock),
            patch(
                self.FALLBACK,
                new_callable=AsyncMock,
                return_value=self._searchmule_result(
                    ("2026-05", 5.22), ("2026-09", 17.52)
                ),
            ) as fetch,
        ):
            response = await client.get(
                f"/api/v1/carriers/{carrier.id}/compliance/basics/history?months=12",
                headers={"Authorization": f"Bearer {admin_token}"},
            )

        assert response.status_code == 200
        body = response.json()
        assert body["available"] is True
        assert body["source"] == "searchmule"
        assert body["provenance"] == "computed"
        # Sparse computed months are still densified into a real timeline.
        assert [p["period"] for p in body["points"]] == [
            "2026-05",
            "2026-06",
            "2026-07",
            "2026-08",
            "2026-09",
        ]
        assert body["points"][0]["measures"]["unsafe_driving"] == 5.22
        assert body["points"][1]["measures"] == {}
        # SearchMule dates to the month, never to a month-end.
        assert all(p["snapshot_date"] is None for p in body["points"])
        fetch.assert_awaited_once_with("9910001")

    @pytest.mark.asyncio
    async def test_carrierok_wins_and_fallback_is_never_called(
        self,
        client: AsyncClient,
        db: AsyncSession,
        admin_user: User,
        admin_token: str,
    ):
        from fleetmule_core.models.carrierok import CarrierOkSmsSnapshotRecord

        carrier = await _make_client_with_dot(db, usdot="9910002")
        await _add_carrier_owner_access(db, admin_user, carrier)
        record = CarrierOkSmsSnapshotRecord(
            dot_number="9910002",
            raw_payload={
                "dot_number": "9910002",
                "basic_history": [
                    {
                        "snapshot_date": "2026-08-31",
                        "basic_measure_unsafe_driving": 6.81,
                    }
                ],
            },
        )
        await record.save(db)

        with (
            patch(f"{self.SERVICE}.is_carrierok_enabled", return_value=True),
            patch(f"{self.SERVICE}.enqueue_refresh_if_needed", new_callable=AsyncMock),
            patch(self.FALLBACK, new_callable=AsyncMock) as fetch,
        ):
            response = await client.get(
                f"/api/v1/carriers/{carrier.id}/compliance/basics/history",
                headers={"Authorization": f"Bearer {admin_token}"},
            )

        assert response.status_code == 200
        body = response.json()
        assert body["provenance"] == "published"
        assert body["points"][-1]["measures"]["unsafe_driving"] == 6.81
        # Paying a second upstream for data we already have is the bug here.
        fetch.assert_not_called()

    @pytest.mark.asyncio
    async def test_fallback_runs_when_carrierok_is_disabled(
        self,
        client: AsyncClient,
        db: AsyncSession,
        admin_user: User,
        admin_token: str,
    ):
        carrier = await _make_client_with_dot(db, usdot="9910003")
        await _add_carrier_owner_access(db, admin_user, carrier)

        with (
            patch(f"{self.SERVICE}.is_carrierok_enabled", return_value=False),
            patch(
                f"{self.SERVICE}.enqueue_refresh_if_needed", new_callable=AsyncMock
            ) as enqueue,
            patch(
                self.FALLBACK,
                new_callable=AsyncMock,
                return_value=self._searchmule_result(("2026-09", 3.0)),
            ),
        ):
            response = await client.get(
                f"/api/v1/carriers/{carrier.id}/compliance/basics/history",
                headers={"Authorization": f"Bearer {admin_token}"},
            )

        assert response.status_code == 200
        assert response.json()["provenance"] == "computed"
        # Nothing to refresh when the integration is switched off.
        enqueue.assert_not_called()

    @pytest.mark.asyncio
    async def test_both_sources_empty_reports_unavailable(
        self,
        client: AsyncClient,
        db: AsyncSession,
        admin_user: User,
        admin_token: str,
    ):
        carrier = await _make_client_with_dot(db, usdot="9910004")
        await _add_carrier_owner_access(db, admin_user, carrier)

        with (
            patch(f"{self.SERVICE}.is_carrierok_enabled", return_value=True),
            patch(f"{self.SERVICE}.enqueue_refresh_if_needed", new_callable=AsyncMock),
            patch(
                self.FALLBACK,
                new_callable=AsyncMock,
                return_value=self._searchmule_result(),
            ),
        ):
            response = await client.get(
                f"/api/v1/carriers/{carrier.id}/compliance/basics/history",
                headers={"Authorization": f"Bearer {admin_token}"},
            )

        assert response.status_code == 200
        body = response.json()
        assert body["available"] is False
        assert body["provenance"] is None
        assert body["points"] == []
        # The fallback answered, with nothing — say which upstream that was,
        # the way /basics/percentiles does on its own unavailable path.
        assert body["source"] == "searchmule"

    @pytest.mark.asyncio
    async def test_upstream_failure_degrades_to_empty_not_500(
        self,
        client: AsyncClient,
        db: AsyncSession,
        admin_user: User,
        admin_token: str,
    ):
        """A dead SearchMule must not take the History tab down with it."""
        carrier = await _make_client_with_dot(db, usdot="9910005")
        await _add_carrier_owner_access(db, admin_user, carrier)

        with (
            patch(f"{self.SERVICE}.is_carrierok_enabled", return_value=True),
            patch(f"{self.SERVICE}.enqueue_refresh_if_needed", new_callable=AsyncMock),
            patch(
                self.FALLBACK,
                new_callable=AsyncMock,
                side_effect=RuntimeError("upstream down"),
            ),
        ):
            response = await client.get(
                f"/api/v1/carriers/{carrier.id}/compliance/basics/history",
                headers={"Authorization": f"Bearer {admin_token}"},
            )

        assert response.status_code == 200
        assert response.json()["available"] is False


_HAS_SMS_PROFILE = (
    importlib.util.find_spec("fleetmule_core.integrations.searchmule.sms_profile")
    is not None
)


@pytest.mark.skipif(
    not _HAS_SMS_PROFILE,
    reason="pinned fleetmule-core predates the SearchMule SMS profile client",
)
class TestBasicsTrajectoryEndpoint:
    """GET /compliance/basics/trajectory — SearchMule projected SMS measures."""

    FETCH = "fleetmule_core.integrations.searchmule.sms_profile.fetch_basics_trajectory"

    @staticmethod
    def _result(available: bool = True):
        from fleetmule_core.integrations.searchmule import (
            BasicsTrajectoryPoint,
            BasicsTrajectoryResult,
        )

        if not available:
            return BasicsTrajectoryResult(dot="9920001")
        return BasicsTrajectoryResult(
            dot="9920001",
            available=True,
            snapshot_date=date(2026, 8, 28),
            assumption="no new inspections or crashes",
            points=[
                BasicsTrajectoryPoint(
                    snapshot_date=date(2026, 8, 28),
                    measures={"unsafe_driving": 6.81, "hos_compliance": 0.87},
                ),
                BasicsTrajectoryPoint(
                    snapshot_date=date(2026, 9, 25),
                    measures={"unsafe_driving": 6.25, "hos_compliance": 0.88},
                ),
            ],
        )

    @pytest.mark.asyncio
    async def test_returns_current_then_projected_releases(
        self,
        client: AsyncClient,
        db: AsyncSession,
        admin_user: User,
        admin_token: str,
    ):
        carrier = await _make_client_with_dot(db, usdot="9920001")
        await _add_carrier_owner_access(db, admin_user, carrier)

        with patch(
            self.FETCH, new_callable=AsyncMock, return_value=self._result()
        ) as fetch:
            response = await client.get(
                f"/api/v1/carriers/{carrier.id}/compliance/basics/trajectory",
                headers={"Authorization": f"Bearer {admin_token}"},
            )

        assert response.status_code == 200
        fetch.assert_awaited_once_with("9920001")
        body = response.json()
        assert body["available"] is True
        assert body["source"] == "searchmule"
        assert body["snapshot_date"] == "2026-08-28"
        assert body["assumption"] == "no new inspections or crashes"
        assert [p["snapshot_date"] for p in body["points"]] == [
            "2026-08-28",
            "2026-09-25",
        ]
        assert [p["projected"] for p in body["points"]] == [False, True]
        assert body["points"][1]["measures"] == {
            "unsafe_driving": 6.25,
            "hos_compliance": 0.88,
        }

    @pytest.mark.asyncio
    async def test_no_profile_is_unavailable_not_an_error(
        self,
        client: AsyncClient,
        db: AsyncSession,
        admin_user: User,
        admin_token: str,
    ):
        carrier = await _make_client_with_dot(db, usdot="9920002")
        await _add_carrier_owner_access(db, admin_user, carrier)

        with patch(
            self.FETCH,
            new_callable=AsyncMock,
            return_value=self._result(available=False),
        ):
            response = await client.get(
                f"/api/v1/carriers/{carrier.id}/compliance/basics/trajectory",
                headers={"Authorization": f"Bearer {admin_token}"},
            )

        assert response.status_code == 200
        body = response.json()
        assert body["available"] is False
        assert body["points"] == []

    @pytest.mark.asyncio
    async def test_upstream_failure_is_503(
        self,
        client: AsyncClient,
        db: AsyncSession,
        admin_user: User,
        admin_token: str,
    ):
        """Distinct from "no trajectory", so the tab can offer a retry."""
        carrier = await _make_client_with_dot(db, usdot="9920003")
        await _add_carrier_owner_access(db, admin_user, carrier)

        with patch(self.FETCH, new_callable=AsyncMock, return_value=None):
            response = await client.get(
                f"/api/v1/carriers/{carrier.id}/compliance/basics/trajectory",
                headers={"Authorization": f"Bearer {admin_token}"},
            )

        assert response.status_code == 503

    @pytest.mark.asyncio
    async def test_another_carriers_trajectory_is_not_reachable(
        self,
        client: AsyncClient,
        db: AsyncSession,
        test_user: User,
        test_token: str,
    ):
        carrier = await _make_client_with_dot(db, usdot="9920005")

        with patch(self.FETCH, new_callable=AsyncMock) as fetch:
            response = await client.get(
                f"/api/v1/carriers/{carrier.id}/compliance/basics/trajectory",
                headers={"Authorization": f"Bearer {test_token}"},
            )

        assert response.status_code == 403
        fetch.assert_not_awaited()


class TestBasicsTrajectoryPinWindow:
    """Runs at any core pin — the window before the pin bump included."""

    @pytest.mark.asyncio
    async def test_core_without_the_client_is_503_not_500(
        self,
        client: AsyncClient,
        db: AsyncSession,
        admin_user: User,
        admin_token: str,
    ):
        """The tab's Retry state, rather than an unhandled ModuleNotFoundError."""
        carrier = await _make_client_with_dot(db, usdot="9920007")
        await _add_carrier_owner_access(db, admin_user, carrier)

        with patch(
            "src.api.v1.endpoints.compliance._sms_profile_available",
            return_value=False,
        ):
            response = await client.get(
                f"/api/v1/carriers/{carrier.id}/compliance/basics/trajectory",
                headers={"Authorization": f"Bearer {admin_token}"},
            )

        assert response.status_code == 503

    @pytest.mark.asyncio
    @pytest.mark.parametrize("usdot", ["", "   "])
    async def test_carrier_without_dot_is_400(
        self,
        client: AsyncClient,
        db: AsyncSession,
        admin_user: User,
        admin_token: str,
        usdot: str,
    ):
        """A whitespace-only DOT is "no DOT" (400), not an upstream failure (503)."""
        carrier = await _make_client_with_dot(db, usdot=f"99200{len(usdot) + 40}")
        await _add_carrier_owner_access(db, admin_user, carrier)
        # The column is NOT NULL; a blank DOT is what reaches the guard.
        carrier.usdot_number = usdot
        await carrier.save(db)

        with patch(
            "src.api.v1.endpoints.compliance._sms_profile_available"
        ) as available:
            response = await client.get(
                f"/api/v1/carriers/{carrier.id}/compliance/basics/trajectory",
                headers={"Authorization": f"Bearer {admin_token}"},
            )

        assert response.status_code == 400
        available.assert_not_called()

    @pytest.mark.asyncio
    async def test_predict_is_still_served_and_marked_deprecated(
        self,
        client: AsyncClient,
        db: AsyncSession,
        admin_user: User,
        admin_token: str,
    ):
        """Web main and the agents manifest still call it, so it stays for one
        release — marked deprecated so the next caller does not start."""
        from src.main import app

        operation = app.openapi()["paths"][
            "/api/v1/carriers/{client_id}/compliance/basics/predict"
        ]["post"]
        assert operation["deprecated"] is True
        assert operation["operationId"] == "predict_basic_scores"

        carrier = await _make_client_with_dot(db, usdot="9920006")
        await _add_carrier_owner_access(db, admin_user, carrier)

        response = await client.post(
            f"/api/v1/carriers/{carrier.id}/compliance/basics/predict",
            params={"months_ahead": 0},
            headers={"Authorization": f"Bearer {admin_token}"},
        )

        assert response.status_code == 200
