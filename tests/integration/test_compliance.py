"""
Integration tests for compliance endpoints:
- GET /inspections
- GET /inspections/{id}/violations
- GET /crashes
- GET /violations
- GET /sync-status
- POST /sync
"""
from datetime import UTC, date, datetime
from unittest.mock import AsyncMock, MagicMock, patch

import pytest
from httpx import AsyncClient
from sqlalchemy.ext.asyncio import AsyncSession

from src.db.models.client import Client, UserClientMembership
from src.db.models.fmcsa import (
    FmcsaCrash,
    FmcsaDataType,
    FmcsaInspection,
    FmcsaSyncLog,
    FmcsaSyncStatus,
    FmcsaViolation,
    ViolationType,
)
from src.db.models.user import User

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
    m = UserClientMembership(
        user_id=user.id,
        client_id=carrier.id,
        access_scope="full",
    )
    await m.save(db)


async def _make_inspection(db: AsyncSession, client_id: int, **kwargs) -> FmcsaInspection:
    defaults: dict = {
        "client_id": client_id,
        "carrier_usdot": "1234567",
        "report_number": "RPT-001",
        "inspection_date": date(2025, 1, 15),
        "total_violations_count": 2,
    }
    defaults.update(kwargs)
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


# ---------------------------------------------------------------------------
# GET /inspections
# ---------------------------------------------------------------------------


class TestGetInspectionsEndpoint:
    """Test GET /api/v1/clients/{client_id}/compliance/inspections"""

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
        await _add_membership(db, admin_user, carrier)

        response = await client.get(
            f"/api/v1/clients/{carrier.id}/compliance/inspections",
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
        await _add_membership(db, admin_user, carrier)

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
            f"/api/v1/clients/{carrier.id}/compliance/inspections",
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
        await _add_membership(db, admin_user, carrier)

        # Add inspection to other carrier
        await _make_inspection(db, other_carrier.id, report_number="OTHER-001")

        response = await client.get(
            f"/api/v1/clients/{carrier.id}/compliance/inspections",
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
        await _add_membership(db, admin_user, carrier)

        response = await client.get(
            f"/api/v1/clients/{carrier.id}/compliance/inspections",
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
        await _add_membership(db, admin_user, carrier)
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
            f"/api/v1/clients/{carrier.id}/compliance/inspections",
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
    """Test GET /api/v1/clients/{client_id}/compliance/inspections/{id}/violations"""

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
        await _add_membership(db, admin_user, carrier)
        insp = await _make_inspection(db, carrier.id)
        await _make_violation(db, insp.id, violation_code="393.9A")
        await _make_violation(db, insp.id, violation_code="395.8")

        response = await client.get(
            f"/api/v1/clients/{carrier.id}/compliance/inspections/{insp.id}/violations",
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
        await _add_membership(db, admin_user, carrier)
        insp = await _make_inspection(db, carrier.id)

        response = await client.get(
            f"/api/v1/clients/{carrier.id}/compliance/inspections/{insp.id}/violations",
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
        await _add_membership(db, admin_user, carrier)

        response = await client.get(
            f"/api/v1/clients/{carrier.id}/compliance/inspections/99999/violations",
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
        await _add_membership(db, admin_user, carrier)

        # Inspection belongs to other_carrier
        insp = await _make_inspection(db, other_carrier.id)
        await _make_violation(db, insp.id)

        response = await client.get(
            f"/api/v1/clients/{carrier.id}/compliance/inspections/{insp.id}/violations",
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
        await _add_membership(db, admin_user, carrier)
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
            f"/api/v1/clients/{carrier.id}/compliance/inspections/{insp.id}/violations",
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
    """Test GET /api/v1/clients/{client_id}/compliance/crashes"""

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
        await _add_membership(db, admin_user, carrier)

        response = await client.get(
            f"/api/v1/clients/{carrier.id}/compliance/crashes",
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
        await _add_membership(db, admin_user, carrier)

        c1 = await _make_crash(
            db, carrier.id, report_number="CRASH-A", crash_date=date(2024, 1, 1)
        )
        c2 = await _make_crash(
            db, carrier.id, report_number="CRASH-B", crash_date=date(2025, 6, 1)
        )

        response = await client.get(
            f"/api/v1/clients/{carrier.id}/compliance/crashes",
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
        await _add_membership(db, admin_user, carrier)

        response = await client.get(
            f"/api/v1/clients/{carrier.id}/compliance/crashes",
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
        await _add_membership(db, admin_user, carrier)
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
            f"/api/v1/clients/{carrier.id}/compliance/crashes",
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
    """Test GET /api/v1/clients/{client_id}/compliance/violations"""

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
        await _add_membership(db, admin_user, carrier)
        insp = await _make_inspection(db, carrier.id)
        await _make_violation(db, insp.id, violation_code="393.9A")
        await _make_violation(db, insp.id, violation_code="395.8")

        response = await client.get(
            f"/api/v1/clients/{carrier.id}/compliance/violations",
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
        await _add_membership(db, admin_user, carrier)

        insp1 = await _make_inspection(
            db, carrier.id, report_number="RPT-1"
        )
        insp2 = await _make_inspection(
            db, carrier.id, report_number="RPT-2"
        )
        v1 = await _make_violation(db, insp1.id, violation_code="393.9A")
        await _make_violation(db, insp2.id, violation_code="395.8")

        response = await client.get(
            f"/api/v1/clients/{carrier.id}/compliance/violations",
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
        await _add_membership(db, admin_user, carrier)

        other_insp = await _make_inspection(db, other_carrier.id)
        await _make_violation(db, other_insp.id)

        response = await client.get(
            f"/api/v1/clients/{carrier.id}/compliance/violations",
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
        await _add_membership(db, admin_user, carrier)

        response = await client.get(
            f"/api/v1/clients/{carrier.id}/compliance/violations",
            headers={"Authorization": f"Bearer {admin_token}"},
        )

        assert response.status_code == 200
        assert response.json() == []


# ---------------------------------------------------------------------------
# GET /sync-status
# ---------------------------------------------------------------------------


class TestGetSyncStatusEndpoint:
    """Test GET /api/v1/clients/{client_id}/compliance/sync-status"""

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
        await _add_membership(db, admin_user, carrier)

        response = await client.get(
            f"/api/v1/clients/{carrier.id}/compliance/sync-status",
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
        await _add_membership(db, admin_user, carrier)

        await _make_sync_log(db, carrier.id, FmcsaDataType.inspections)
        await _make_sync_log(db, carrier.id, FmcsaDataType.crashes)

        response = await client.get(
            f"/api/v1/clients/{carrier.id}/compliance/sync-status",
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
        await _add_membership(db, admin_user, carrier)
        await _make_sync_log(db, carrier.id, FmcsaDataType.violations)

        response = await client.get(
            f"/api/v1/clients/{carrier.id}/compliance/sync-status",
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
    """Test POST /api/v1/clients/{client_id}/compliance/sync"""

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
        await _add_membership(db, admin_user, carrier)

        response = await client.post(
            f"/api/v1/clients/{carrier.id}/compliance/sync",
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
        await _add_membership(db, admin_user, carrier)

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
                "src.api.v1.endpoints.compliance.fmcsa_service_instance",
                mock_fmcsa,
            ),
        ):
            response = await client.post(
                f"/api/v1/clients/{carrier.id}/compliance/sync",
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
            f"/api/v1/clients/{carrier.id}/compliance/sync",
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
        await _add_membership(db, admin_user, carrier)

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
                f"/api/v1/clients/{carrier.id}/compliance/sync",
                # refresh=False (default) — should detect recent sync
                headers={"Authorization": f"Bearer {admin_token}"},
            )

        assert response.status_code == 200
        data = response.json()
        assert data["status"] == "cached"
        assert len(data["sync_statuses"]) == 2
        # sync_all should NOT have been called
        mock_service.sync_all.assert_not_called()
