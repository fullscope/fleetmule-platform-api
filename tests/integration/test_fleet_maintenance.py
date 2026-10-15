"""
Integration tests for Fleet Maintenance endpoints.

Covers:
  - Work Orders (CRUD, status changes, complete, delete, status events)
  - DVIR Reports (list, create, get detail, update, items, defects by inspection)
  - DVIR Defects (list all, update status, create work order from defect)
  - PM Schedules (list, create, update, delete)
  - Maintenance Alerts (list, update, recompute)
  - Odometer Events (record, list history)
  - Service Types (list, create)
  - VIN Decode (mocked httpx call)
  - DVIR Template (get default checklist)

Routes registered at:
  Vehicle-scoped: /api/v1/carriers/{client_id}/vehicles/{vehicle_id}/...
  Client-scoped:  /api/v1/carriers/{client_id}/...
  Top-level:      /api/v1/vehicles/vehicles/vin-decode
"""

from datetime import UTC, datetime
from unittest.mock import AsyncMock, MagicMock, patch

import httpx
import pytest
from fleetmule_core.models.carrier import Carrier as Client
from fleetmule_core.models.carrier import UserClientMembership
from fleetmule_core.models.driver import Driver, Vehicle
from fleetmule_core.models.fleet_maintenance import (
    DVIRDefect,
    DVIRDefectCategory,
    DVIRDefectSeverity,
    DVIRDefectStatus,
    DVIRReport,
    DVIRStatus,
    MaintenanceAlert,
    MaintenanceAlertSeverity,
    MaintenanceAlertType,
    PMSchedule,
)
from fleetmule_core.models.user import User
from fleetmule_core.rbac.carrier_role_service import auto_assign_carrier_owner
from httpx import AsyncClient
from sqlalchemy.ext.asyncio import AsyncSession

# ---------------------------------------------------------------------------
# Helpers
# ---------------------------------------------------------------------------


async def _make_client(db: AsyncSession, usdot: str, name: str) -> Client:
    c = Client(name=name, usdot_number=usdot, driver_count=0, vehicle_count=0)
    await c.save(db)
    return c


async def _add_membership(db: AsyncSession, user: User, client: Client) -> None:
    m = UserClientMembership(user_id=user.id, client_id=client.id, access_scope="full")
    await m.save(db)
    await auto_assign_carrier_owner(db, user=user, carrier=client)


async def _make_vehicle(
    db: AsyncSession,
    client_id: int,
    unit_number: str = "UNIT-1",
    vin: str | None = None,
) -> Vehicle:
    v = Vehicle(
        client_id=client_id,
        unit_number=unit_number,
        type="tractor",
        status="active",
        vin=vin,
    )
    await v.save(db)
    return v


async def _make_driver(
    db: AsyncSession,
    client_id: int,
    first_name: str = "Jane",
    last_name: str = "Doe",
) -> Driver:
    d = Driver(
        client_id=client_id,
        first_name=first_name,
        last_name=last_name,
    )
    await d.save(db)
    return d


# ---------------------------------------------------------------------------
# TestServiceTypes
# ---------------------------------------------------------------------------


class TestServiceTypes:
    """GET/POST /api/v1/carriers/{client_id}/maintenance/service-types"""

    @pytest.mark.asyncio
    async def test_list_service_types_seeds_defaults(
        self,
        client: AsyncClient,
        db: AsyncSession,
        admin_user: User,
        admin_token: str,
    ):
        """Listing service types seeds the defaults if none exist, returning at least one."""
        tc = await _make_client(db, "ST100001", "ServiceTypes List")
        await _add_membership(db, admin_user, tc)

        response = await client.get(
            f"/api/v1/carriers/{tc.id}/maintenance/service-types",
            headers={"Authorization": f"Bearer {admin_token}"},
        )

        assert response.status_code == 200
        data = response.json()
        assert isinstance(data, list)
        assert len(data) > 0
        assert all("name" in st and "category" in st for st in data)

    @pytest.mark.asyncio
    async def test_create_service_type_happy_path(
        self,
        client: AsyncClient,
        db: AsyncSession,
        admin_user: User,
        admin_token: str,
    ):
        """Admin can create a custom service type."""
        tc = await _make_client(db, "ST200001", "ServiceTypes Create")
        await _add_membership(db, admin_user, tc)

        response = await client.post(
            f"/api/v1/carriers/{tc.id}/maintenance/service-types",
            headers={"Authorization": f"Bearer {admin_token}"},
            json={"name": "Custom Lube Job", "category": "repair", "is_active": True},
        )

        assert response.status_code == 200
        data = response.json()
        assert data["name"] == "Custom Lube Job"
        assert data["category"] == "repair"
        assert data["client_id"] == tc.id


# ---------------------------------------------------------------------------
# TestOdometerEvents
# ---------------------------------------------------------------------------


class TestOdometerEvents:
    """POST/GET /api/v1/carriers/{client_id}/vehicles/{vehicle_id}/odometer"""

    @pytest.mark.asyncio
    async def test_record_odometer_event_happy_path(
        self,
        client: AsyncClient,
        db: AsyncSession,
        admin_user: User,
        admin_token: str,
    ):
        """Admin records an odometer event and gets the created resource back."""
        tc = await _make_client(db, "OD100001", "Odometer Record")
        await _add_membership(db, admin_user, tc)
        vehicle = await _make_vehicle(db, tc.id, "ODO-V001")

        response = await client.post(
            f"/api/v1/carriers/{tc.id}/vehicles/{vehicle.id}/odometer",
            headers={"Authorization": f"Bearer {admin_token}"},
            json={"miles": 150000, "source": "manual"},
        )

        assert response.status_code == 200
        data = response.json()
        assert data["miles"] == 150000
        assert data["vehicle_id"] == vehicle.id
        assert data["source"] == "manual"

    @pytest.mark.asyncio
    async def test_list_odometer_history_happy_path(
        self,
        client: AsyncClient,
        db: AsyncSession,
        admin_user: User,
        admin_token: str,
    ):
        """Odometer history returns events in descending order for a vehicle."""
        tc = await _make_client(db, "OD200001", "Odometer List")
        await _add_membership(db, admin_user, tc)
        vehicle = await _make_vehicle(db, tc.id, "ODO-V002")

        # Record two odometer events via the endpoint
        await client.post(
            f"/api/v1/carriers/{tc.id}/vehicles/{vehicle.id}/odometer",
            headers={"Authorization": f"Bearer {admin_token}"},
            json={"miles": 100000, "source": "manual"},
        )
        await client.post(
            f"/api/v1/carriers/{tc.id}/vehicles/{vehicle.id}/odometer",
            headers={"Authorization": f"Bearer {admin_token}"},
            json={"miles": 110000, "source": "manual"},
        )

        response = await client.get(
            f"/api/v1/carriers/{tc.id}/vehicles/{vehicle.id}/odometer-history",
            headers={"Authorization": f"Bearer {admin_token}"},
        )

        assert response.status_code == 200
        data = response.json()
        assert isinstance(data, list)
        assert len(data) >= 2
        miles_values = [e["miles"] for e in data]
        assert 100000 in miles_values
        assert 110000 in miles_values


# ---------------------------------------------------------------------------
# TestPMSchedules
# ---------------------------------------------------------------------------


class TestPMSchedules:
    """GET/POST/PUT/DELETE /api/v1/carriers/{client_id}/vehicles/{vehicle_id}/pm-schedules"""

    @pytest.mark.asyncio
    async def test_list_pm_schedules_empty(
        self,
        client: AsyncClient,
        db: AsyncSession,
        admin_user: User,
        admin_token: str,
    ):
        """Listing PM schedules for a vehicle with none returns an empty list."""
        tc = await _make_client(db, "PM100001", "PM List Empty")
        await _add_membership(db, admin_user, tc)
        vehicle = await _make_vehicle(db, tc.id, "PM-V001")

        response = await client.get(
            f"/api/v1/carriers/{tc.id}/vehicles/{vehicle.id}/pm-schedules",
            headers={"Authorization": f"Bearer {admin_token}"},
        )

        assert response.status_code == 200
        assert response.json() == []

    @pytest.mark.asyncio
    async def test_create_pm_schedule_happy_path(
        self,
        client: AsyncClient,
        db: AsyncSession,
        admin_user: User,
        admin_token: str,
    ):
        """Admin can create a PM schedule for a vehicle."""
        tc = await _make_client(db, "PM200001", "PM Create")
        await _add_membership(db, admin_user, tc)
        vehicle = await _make_vehicle(db, tc.id, "PM-V002")

        response = await client.post(
            f"/api/v1/carriers/{tc.id}/vehicles/{vehicle.id}/pm-schedules",
            headers={"Authorization": f"Bearer {admin_token}"},
            json={
                "service_name": "Oil Change",
                "interval_miles": 25000,
                "interval_days": 90,
            },
        )

        assert response.status_code == 200
        data = response.json()
        assert data["service_name"] == "Oil Change"
        assert data["interval_miles"] == 25000
        assert data["vehicle_id"] == vehicle.id
        assert data["client_id"] == tc.id

    @pytest.mark.asyncio
    async def test_list_pm_schedules_with_data(
        self,
        client: AsyncClient,
        db: AsyncSession,
        admin_user: User,
        admin_token: str,
    ):
        """Listing PM schedules returns created schedules."""
        tc = await _make_client(db, "PM300001", "PM List With Data")
        await _add_membership(db, admin_user, tc)
        vehicle = await _make_vehicle(db, tc.id, "PM-V003")

        # Create a schedule
        await client.post(
            f"/api/v1/carriers/{tc.id}/vehicles/{vehicle.id}/pm-schedules",
            headers={"Authorization": f"Bearer {admin_token}"},
            json={"service_name": "Brake Inspection", "interval_miles": 50000},
        )

        response = await client.get(
            f"/api/v1/carriers/{tc.id}/vehicles/{vehicle.id}/pm-schedules",
            headers={"Authorization": f"Bearer {admin_token}"},
        )

        assert response.status_code == 200
        data = response.json()
        assert len(data) >= 1
        names = [s["service_name"] for s in data]
        assert "Brake Inspection" in names

    @pytest.mark.asyncio
    async def test_update_pm_schedule_happy_path(
        self,
        client: AsyncClient,
        db: AsyncSession,
        admin_user: User,
        admin_token: str,
    ):
        """Updating a PM schedule changes the specified fields."""
        tc = await _make_client(db, "PM400001", "PM Update")
        await _add_membership(db, admin_user, tc)
        vehicle = await _make_vehicle(db, tc.id, "PM-V004")

        # Create a schedule first
        create_resp = await client.post(
            f"/api/v1/carriers/{tc.id}/vehicles/{vehicle.id}/pm-schedules",
            headers={"Authorization": f"Bearer {admin_token}"},
            json={"service_name": "Oil Change", "interval_miles": 25000},
        )
        schedule_id = create_resp.json()["id"]

        response = await client.put(
            f"/api/v1/carriers/{tc.id}/vehicles/{vehicle.id}/pm-schedules/{schedule_id}",
            headers={"Authorization": f"Bearer {admin_token}"},
            json={"interval_miles": 30000, "interval_days": 120},
        )

        assert response.status_code == 200
        data = response.json()
        assert data["interval_miles"] == 30000
        assert data["interval_days"] == 120

    @pytest.mark.asyncio
    async def test_delete_pm_schedule_happy_path(
        self,
        client: AsyncClient,
        db: AsyncSession,
        admin_user: User,
        admin_token: str,
    ):
        """Deleting a PM schedule returns 204 No Content."""
        tc = await _make_client(db, "PM500001", "PM Delete")
        await _add_membership(db, admin_user, tc)
        vehicle = await _make_vehicle(db, tc.id, "PM-V005")

        # Create a schedule first
        create_resp = await client.post(
            f"/api/v1/carriers/{tc.id}/vehicles/{vehicle.id}/pm-schedules",
            headers={"Authorization": f"Bearer {admin_token}"},
            json={"service_name": "Tire Rotation", "interval_miles": 50000},
        )
        schedule_id = create_resp.json()["id"]

        response = await client.delete(
            f"/api/v1/carriers/{tc.id}/vehicles/{vehicle.id}/pm-schedules/{schedule_id}",
            headers={"Authorization": f"Bearer {admin_token}"},
        )

        assert response.status_code == 204

    @pytest.mark.asyncio
    async def test_get_pm_schedule_wrong_client_returns_404(
        self,
        client: AsyncClient,
        db: AsyncSession,
        admin_user: User,
        admin_token: str,
    ):
        """Accessing a PM schedule under the wrong client returns 404."""
        tc_a = await _make_client(db, "PM600001", "PM 404 A")
        tc_b = await _make_client(db, "PM600002", "PM 404 B")
        await _add_membership(db, admin_user, tc_a)
        await _add_membership(db, admin_user, tc_b)
        vehicle_a = await _make_vehicle(db, tc_a.id, "PM-404-VA")
        vehicle_b = await _make_vehicle(db, tc_b.id, "PM-404-VB")

        # Create schedule under client B
        create_resp = await client.post(
            f"/api/v1/carriers/{tc_b.id}/vehicles/{vehicle_b.id}/pm-schedules",
            headers={"Authorization": f"Bearer {admin_token}"},
            json={"service_name": "Transmission Service", "interval_miles": 100000},
        )
        schedule_id = create_resp.json()["id"]

        # Try to access under client A's vehicle
        response = await client.put(
            f"/api/v1/carriers/{tc_a.id}/vehicles/{vehicle_a.id}/pm-schedules/{schedule_id}",
            headers={"Authorization": f"Bearer {admin_token}"},
            json={"interval_miles": 999},
        )

        assert response.status_code == 404

    @pytest.mark.asyncio
    @pytest.mark.parametrize("method", ["put", "delete"])
    @pytest.mark.parametrize(
        ("path_vehicle", "detail"),
        [
            pytest.param(
                "sibling", "PM schedule not found on this vehicle", id="sibling_vehicle"
            ),
            pytest.param("deleted", "Vehicle not found", id="deleted_vehicle"),
        ],
    )
    async def test_pm_schedule_under_another_vehicle_returns_404(
        self,
        client: AsyncClient,
        db: AsyncSession,
        admin_user: User,
        admin_token: str,
        method: str,
        path_vehicle: str,
        detail: str,
    ):
        """The schedule is checked against the URL's vehicle, not only the carrier."""
        tc = await _make_client(db, "PM700001", "PM Wrong Vehicle")
        await _add_membership(db, admin_user, tc)
        owner = await _make_vehicle(db, tc.id, "PM-WV-OWNER")
        other = await _make_vehicle(db, tc.id, "PM-WV-OTHER")
        other_id = other.id
        if path_vehicle == "deleted":
            await other.delete(db)
        create_resp = await client.post(
            f"/api/v1/carriers/{tc.id}/vehicles/{owner.id}/pm-schedules",
            headers={"Authorization": f"Bearer {admin_token}"},
            json={"service_name": "Oil Change", "interval_miles": 25000},
        )
        schedule_id = create_resp.json()["id"]

        kwargs = {"json": {"interval_miles": 999}} if method == "put" else {}
        response = await client.request(
            method.upper(),
            f"/api/v1/carriers/{tc.id}/vehicles/{other_id}/pm-schedules/{schedule_id}",
            headers={"Authorization": f"Bearer {admin_token}"},
            **kwargs,
        )

        assert response.status_code == 404
        assert response.json()["detail"] == detail
        listed = await client.get(
            f"/api/v1/carriers/{tc.id}/vehicles/{owner.id}/pm-schedules",
            headers={"Authorization": f"Bearer {admin_token}"},
        )
        assert [(s["id"], s["interval_miles"]) for s in listed.json()] == [
            (schedule_id, 25000)
        ]

    @pytest.mark.asyncio
    async def test_pm_schedule_on_archived_vehicle_can_still_be_read_updated_and_deleted(
        self,
        client: AsyncClient,
        db: AsyncSession,
        admin_user: User,
        admin_token: str,
    ):
        """Only create refuses an archived vehicle. Listing serves the archived
        vehicle's page (ENG-891), and refusing update and delete would leave its
        schedules removable only by restoring the vehicle first."""
        tc = await _make_client(db, "PM800001", "PM Archived Vehicle")
        await _add_membership(db, admin_user, tc)
        vehicle = await _make_vehicle(db, tc.id, "PM-ARCHIVED")
        create_resp = await client.post(
            f"/api/v1/carriers/{tc.id}/vehicles/{vehicle.id}/pm-schedules",
            headers={"Authorization": f"Bearer {admin_token}"},
            json={"service_name": "Oil Change", "interval_miles": 25000},
        )
        schedule_id = create_resp.json()["id"]
        vehicle.archived_at = datetime.now(UTC)
        await vehicle.save(db)
        url = (
            f"/api/v1/carriers/{tc.id}/vehicles/{vehicle.id}/pm-schedules/{schedule_id}"
        )
        headers = {"Authorization": f"Bearer {admin_token}"}
        schedules = f"/api/v1/carriers/{tc.id}/vehicles/{vehicle.id}/pm-schedules"

        listed = await client.get(schedules, headers=headers)
        assert listed.status_code == 200, listed.text
        assert [s["id"] for s in listed.json()] == [schedule_id]
        created = await client.post(
            schedules,
            headers=headers,
            json={"service_name": "Tire Rotation", "interval_miles": 10000},
        )
        assert created.status_code == 400
        assert created.json()["detail"] == "Vehicle is archived"

        updated = await client.put(url, headers=headers, json={"interval_miles": 999})
        assert updated.status_code == 200, updated.text
        assert updated.json()["interval_miles"] == 999

        deleted = await client.delete(url, headers=headers)
        assert deleted.status_code == 204, deleted.text
        db.expire_all()
        assert await PMSchedule.find(db, schedule_id) is None


class TestArchivedVehicleHistoryIsReadable:
    """ENG-891: an archived vehicle's page lists its history; nothing new can
    be recorded against it."""

    _LISTS = (
        "odometer-history",
        "pm-schedules",
        "maintenance-records",
        "work-orders",
        "dvir",
        "dvir-defects",
    )

    @pytest.mark.asyncio
    @pytest.mark.parametrize("listing", _LISTS)
    async def test_listing_on_archived_vehicle_is_served(
        self,
        client: AsyncClient,
        db: AsyncSession,
        admin_user: User,
        admin_token: str,
        listing: str,
    ):
        tc = await _make_client(db, "ARH100001", "Archived History")
        await _add_membership(db, admin_user, tc)
        vehicle = await _make_vehicle(db, tc.id, "ARH-1")
        vehicle.archived_at = datetime.now(UTC)
        await vehicle.save(db)

        response = await client.get(
            f"/api/v1/carriers/{tc.id}/vehicles/{vehicle.id}/{listing}",
            headers={"Authorization": f"Bearer {admin_token}"},
        )

        assert response.status_code == 200, response.text

    @pytest.mark.asyncio
    async def test_recording_on_archived_vehicle_is_refused(
        self,
        client: AsyncClient,
        db: AsyncSession,
        admin_user: User,
        admin_token: str,
    ):
        tc = await _make_client(db, "ARH100002", "Archived History Writes")
        await _add_membership(db, admin_user, tc)
        vehicle = await _make_vehicle(db, tc.id, "ARH-2")
        vehicle.archived_at = datetime.now(UTC)
        await vehicle.save(db)

        response = await client.post(
            f"/api/v1/carriers/{tc.id}/vehicles/{vehicle.id}/odometer",
            headers={"Authorization": f"Bearer {admin_token}"},
            json={"miles": 1000},
        )

        assert response.status_code == 400
        assert response.json()["detail"] == "Vehicle is archived"


# ---------------------------------------------------------------------------
# TestWorkOrders
# ---------------------------------------------------------------------------


class TestWorkOrders:
    """Work Orders CRUD, status changes, complete, delete, status events"""

    @pytest.mark.asyncio
    async def test_create_work_order_happy_path(
        self,
        client: AsyncClient,
        db: AsyncSession,
        admin_user: User,
        admin_token: str,
    ):
        """Admin creates a work order for a vehicle."""
        tc = await _make_client(db, "WO100001", "WO Create")
        await _add_membership(db, admin_user, tc)
        vehicle = await _make_vehicle(db, tc.id, "WO-V001")

        response = await client.post(
            f"/api/v1/carriers/{tc.id}/vehicles/{vehicle.id}/work-orders",
            headers={"Authorization": f"Bearer {admin_token}"},
            json={
                "title": "Fix brake lights",
                "description": "Left rear brake light is out",
                "priority": "high",
                "estimated_cost": 150.00,
            },
        )

        assert response.status_code == 200
        data = response.json()
        assert data["title"] == "Fix brake lights"
        assert data["priority"] == "high"
        assert data["status"] == "open"
        assert data["vehicle_id"] == vehicle.id
        assert data["client_id"] == tc.id
        assert data["work_order_number"] is not None

    @pytest.mark.asyncio
    async def test_create_work_order_different_carriers_both_get_wo_000001(
        self,
        client: AsyncClient,
        db: AsyncSession,
        admin_user: User,
        admin_token: str,
    ):
        """Work order numbers are scoped per-carrier, not globally unique.

        Regression test for ENG-302: two different carriers each creating
        their first work order must both succeed and both be assigned
        WO-000001 -- previously this collided on a global unique constraint
        and 500'd for the second carrier.
        """
        tc_a = await _make_client(db, "WO900001", "WO Carrier A")
        tc_b = await _make_client(db, "WO900002", "WO Carrier B")
        await _add_membership(db, admin_user, tc_a)
        await _add_membership(db, admin_user, tc_b)
        vehicle_a = await _make_vehicle(db, tc_a.id, "WO-A001")
        vehicle_b = await _make_vehicle(db, tc_b.id, "WO-B001")

        response_a = await client.post(
            f"/api/v1/carriers/{tc_a.id}/vehicles/{vehicle_a.id}/work-orders",
            headers={"Authorization": f"Bearer {admin_token}"},
            json={"title": "Carrier A first work order", "priority": "medium"},
        )
        response_b = await client.post(
            f"/api/v1/carriers/{tc_b.id}/vehicles/{vehicle_b.id}/work-orders",
            headers={"Authorization": f"Bearer {admin_token}"},
            json={"title": "Carrier B first work order", "priority": "medium"},
        )

        assert response_a.status_code == 200
        assert response_b.status_code == 200
        data_a = response_a.json()
        data_b = response_b.json()
        assert data_a["work_order_number"] == "WO-000001"
        assert data_b["work_order_number"] == "WO-000001"
        assert data_a["client_id"] == tc_a.id
        assert data_b["client_id"] == tc_b.id

    @pytest.mark.asyncio
    async def test_list_work_orders_empty(
        self,
        client: AsyncClient,
        db: AsyncSession,
        admin_user: User,
        admin_token: str,
    ):
        """Listing work orders for a client with none returns empty paginated response."""
        tc = await _make_client(db, "WO200001", "WO List Empty")
        await _add_membership(db, admin_user, tc)

        response = await client.get(
            f"/api/v1/carriers/{tc.id}/work-orders",
            headers={"Authorization": f"Bearer {admin_token}"},
        )

        assert response.status_code == 200
        data = response.json()
        assert "items" in data
        assert data["total"] == 0
        assert data["items"] == []

    @pytest.mark.asyncio
    async def test_list_work_orders_with_data(
        self,
        client: AsyncClient,
        db: AsyncSession,
        admin_user: User,
        admin_token: str,
    ):
        """Listing work orders returns all work orders for the client."""
        tc = await _make_client(db, "WO300001", "WO List With Data")
        await _add_membership(db, admin_user, tc)
        vehicle = await _make_vehicle(db, tc.id, "WO-V003")

        await client.post(
            f"/api/v1/carriers/{tc.id}/vehicles/{vehicle.id}/work-orders",
            headers={"Authorization": f"Bearer {admin_token}"},
            json={"title": "Tire replacement", "priority": "medium"},
        )
        await client.post(
            f"/api/v1/carriers/{tc.id}/vehicles/{vehicle.id}/work-orders",
            headers={"Authorization": f"Bearer {admin_token}"},
            json={"title": "Oil change", "priority": "low"},
        )

        response = await client.get(
            f"/api/v1/carriers/{tc.id}/work-orders",
            headers={"Authorization": f"Bearer {admin_token}"},
        )

        assert response.status_code == 200
        data = response.json()
        assert data["total"] >= 2
        titles = [wo["title"] for wo in data["items"]]
        assert "Tire replacement" in titles
        assert "Oil change" in titles

    @pytest.mark.asyncio
    async def test_list_work_orders_filter_by_status(
        self,
        client: AsyncClient,
        db: AsyncSession,
        admin_user: User,
        admin_token: str,
    ):
        """Filtering by status returns only work orders with that status."""
        tc = await _make_client(db, "WO400001", "WO Filter Status")
        await _add_membership(db, admin_user, tc)
        vehicle = await _make_vehicle(db, tc.id, "WO-V004")

        # Create open work order
        create_resp = await client.post(
            f"/api/v1/carriers/{tc.id}/vehicles/{vehicle.id}/work-orders",
            headers={"Authorization": f"Bearer {admin_token}"},
            json={"title": "Open WO", "priority": "medium"},
        )
        wo_id = create_resp.json()["id"]

        # Change status to in_progress
        await client.post(
            f"/api/v1/carriers/{tc.id}/work-orders/{wo_id}/status",
            headers={"Authorization": f"Bearer {admin_token}"},
            json={"to_status": "in_progress"},
        )

        # Filter for open only — should not include in_progress
        response = await client.get(
            f"/api/v1/carriers/{tc.id}/work-orders",
            params={"status": "open"},
            headers={"Authorization": f"Bearer {admin_token}"},
        )

        assert response.status_code == 200
        data = response.json()
        for wo in data["items"]:
            assert wo["status"] == "open"

    @pytest.mark.asyncio
    async def test_list_work_orders_filter_by_priority(
        self,
        client: AsyncClient,
        db: AsyncSession,
        admin_user: User,
        admin_token: str,
    ):
        """Filtering by priority returns only work orders with that priority."""
        tc = await _make_client(db, "WO500001", "WO Filter Priority")
        await _add_membership(db, admin_user, tc)
        vehicle = await _make_vehicle(db, tc.id, "WO-V005")

        await client.post(
            f"/api/v1/carriers/{tc.id}/vehicles/{vehicle.id}/work-orders",
            headers={"Authorization": f"Bearer {admin_token}"},
            json={"title": "Critical WO", "priority": "critical"},
        )
        await client.post(
            f"/api/v1/carriers/{tc.id}/vehicles/{vehicle.id}/work-orders",
            headers={"Authorization": f"Bearer {admin_token}"},
            json={"title": "Low WO", "priority": "low"},
        )

        response = await client.get(
            f"/api/v1/carriers/{tc.id}/work-orders",
            params={"priority": "critical"},
            headers={"Authorization": f"Bearer {admin_token}"},
        )

        assert response.status_code == 200
        data = response.json()
        for wo in data["items"]:
            assert wo["priority"] == "critical"

    @pytest.mark.asyncio
    async def test_list_work_orders_filter_by_vehicle_id(
        self,
        client: AsyncClient,
        db: AsyncSession,
        admin_user: User,
        admin_token: str,
    ):
        """Filtering by vehicle_id returns only work orders for that vehicle."""
        tc = await _make_client(db, "WO600001", "WO Filter Vehicle")
        await _add_membership(db, admin_user, tc)
        vehicle_a = await _make_vehicle(db, tc.id, "WO-VA")
        vehicle_b = await _make_vehicle(db, tc.id, "WO-VB")

        await client.post(
            f"/api/v1/carriers/{tc.id}/vehicles/{vehicle_a.id}/work-orders",
            headers={"Authorization": f"Bearer {admin_token}"},
            json={"title": "WO for Vehicle A"},
        )
        await client.post(
            f"/api/v1/carriers/{tc.id}/vehicles/{vehicle_b.id}/work-orders",
            headers={"Authorization": f"Bearer {admin_token}"},
            json={"title": "WO for Vehicle B"},
        )

        response = await client.get(
            f"/api/v1/carriers/{tc.id}/work-orders",
            params={"vehicle_id": vehicle_a.id},
            headers={"Authorization": f"Bearer {admin_token}"},
        )

        assert response.status_code == 200
        data = response.json()
        for wo in data["items"]:
            assert wo["vehicle_id"] == vehicle_a.id

    @pytest.mark.asyncio
    async def test_get_work_order_detail_happy_path(
        self,
        client: AsyncClient,
        db: AsyncSession,
        admin_user: User,
        admin_token: str,
    ):
        """Fetching a work order by ID returns the full resource."""
        tc = await _make_client(db, "WO700001", "WO Get Detail")
        await _add_membership(db, admin_user, tc)
        vehicle = await _make_vehicle(db, tc.id, "WO-V007")

        create_resp = await client.post(
            f"/api/v1/carriers/{tc.id}/vehicles/{vehicle.id}/work-orders",
            headers={"Authorization": f"Bearer {admin_token}"},
            json={"title": "Detail WO", "priority": "high"},
        )
        wo_id = create_resp.json()["id"]

        response = await client.get(
            f"/api/v1/carriers/{tc.id}/work-orders/{wo_id}",
            headers={"Authorization": f"Bearer {admin_token}"},
        )

        assert response.status_code == 200
        data = response.json()
        assert data["id"] == wo_id
        assert data["title"] == "Detail WO"

    @pytest.mark.asyncio
    async def test_get_work_order_not_found_returns_404(
        self,
        client: AsyncClient,
        db: AsyncSession,
        admin_user: User,
        admin_token: str,
    ):
        """Fetching a non-existent work order returns 404."""
        tc = await _make_client(db, "WO700002", "WO Get 404")
        await _add_membership(db, admin_user, tc)

        response = await client.get(
            f"/api/v1/carriers/{tc.id}/work-orders/99999",
            headers={"Authorization": f"Bearer {admin_token}"},
        )

        assert response.status_code == 404

    @pytest.mark.asyncio
    async def test_update_work_order_happy_path(
        self,
        client: AsyncClient,
        db: AsyncSession,
        admin_user: User,
        admin_token: str,
    ):
        """Updating a work order changes the specified fields."""
        tc = await _make_client(db, "WO800001", "WO Update")
        await _add_membership(db, admin_user, tc)
        vehicle = await _make_vehicle(db, tc.id, "WO-V008")

        create_resp = await client.post(
            f"/api/v1/carriers/{tc.id}/vehicles/{vehicle.id}/work-orders",
            headers={"Authorization": f"Bearer {admin_token}"},
            json={"title": "Original Title", "priority": "low"},
        )
        wo_id = create_resp.json()["id"]

        response = await client.put(
            f"/api/v1/carriers/{tc.id}/work-orders/{wo_id}",
            headers={"Authorization": f"Bearer {admin_token}"},
            json={"title": "Updated Title", "estimated_cost": 500.00},
        )

        assert response.status_code == 200
        data = response.json()
        assert data["title"] == "Updated Title"
        assert data["estimated_cost"] == 500.00

    @pytest.mark.asyncio
    async def test_change_work_order_status_valid_transition(
        self,
        client: AsyncClient,
        db: AsyncSession,
        admin_user: User,
        admin_token: str,
    ):
        """Valid status transition open → in_progress succeeds."""
        tc = await _make_client(db, "WO900001", "WO Status Change")
        await _add_membership(db, admin_user, tc)
        vehicle = await _make_vehicle(db, tc.id, "WO-V009")

        create_resp = await client.post(
            f"/api/v1/carriers/{tc.id}/vehicles/{vehicle.id}/work-orders",
            headers={"Authorization": f"Bearer {admin_token}"},
            json={"title": "Status Change WO"},
        )
        wo_id = create_resp.json()["id"]

        response = await client.post(
            f"/api/v1/carriers/{tc.id}/work-orders/{wo_id}/status",
            headers={"Authorization": f"Bearer {admin_token}"},
            json={"to_status": "in_progress", "note": "Starting work"},
        )

        assert response.status_code == 200
        data = response.json()
        assert data["status"] == "in_progress"

    @pytest.mark.asyncio
    async def test_change_work_order_status_invalid_transition_returns_400(
        self,
        client: AsyncClient,
        db: AsyncSession,
        admin_user: User,
        admin_token: str,
    ):
        """Invalid status transition (open → completed) returns 400."""
        tc = await _make_client(db, "WO900002", "WO Invalid Status")
        await _add_membership(db, admin_user, tc)
        vehicle = await _make_vehicle(db, tc.id, "WO-V009B")

        create_resp = await client.post(
            f"/api/v1/carriers/{tc.id}/vehicles/{vehicle.id}/work-orders",
            headers={"Authorization": f"Bearer {admin_token}"},
            json={"title": "Invalid Transition WO"},
        )
        wo_id = create_resp.json()["id"]

        response = await client.post(
            f"/api/v1/carriers/{tc.id}/work-orders/{wo_id}/status",
            headers={"Authorization": f"Bearer {admin_token}"},
            json={"to_status": "completed"},
        )

        assert response.status_code == 400

    @pytest.mark.asyncio
    async def test_complete_work_order_happy_path(
        self,
        client: AsyncClient,
        db: AsyncSession,
        admin_user: User,
        admin_token: str,
    ):
        """Completing an in-progress work order sets it to completed."""
        tc = await _make_client(db, "WO950001", "WO Complete")
        await _add_membership(db, admin_user, tc)
        vehicle = await _make_vehicle(db, tc.id, "WO-V0950")

        create_resp = await client.post(
            f"/api/v1/carriers/{tc.id}/vehicles/{vehicle.id}/work-orders",
            headers={"Authorization": f"Bearer {admin_token}"},
            json={"title": "Complete WO"},
        )
        wo_id = create_resp.json()["id"]

        # Move to in_progress first
        await client.post(
            f"/api/v1/carriers/{tc.id}/work-orders/{wo_id}/status",
            headers={"Authorization": f"Bearer {admin_token}"},
            json={"to_status": "in_progress"},
        )

        response = await client.post(
            f"/api/v1/carriers/{tc.id}/work-orders/{wo_id}/complete",
            headers={"Authorization": f"Bearer {admin_token}"},
            json={"resolution_notes": "All fixed", "actual_cost": 200.00},
        )

        assert response.status_code == 200
        data = response.json()
        assert data["status"] == "completed"
        assert data["resolution_notes"] == "All fixed"

    @pytest.mark.asyncio
    async def test_complete_work_order_without_a_body(
        self,
        client: AsyncClient,
        db: AsyncSession,
        admin_user: User,
        admin_token: str,
    ):
        """Notes and cost are optional, so no body at all is a valid call."""
        tc = await _make_client(db, "WO950003", "WO Complete Bare")
        await _add_membership(db, admin_user, tc)
        vehicle = await _make_vehicle(db, tc.id, "WO-V0952")
        headers = {"Authorization": f"Bearer {admin_token}"}

        create_resp = await client.post(
            f"/api/v1/carriers/{tc.id}/vehicles/{vehicle.id}/work-orders",
            headers=headers,
            json={"title": "Complete WO bare"},
        )
        wo_id = create_resp.json()["id"]
        await client.post(
            f"/api/v1/carriers/{tc.id}/work-orders/{wo_id}/status",
            headers=headers,
            json={"to_status": "in_progress"},
        )

        response = await client.post(
            f"/api/v1/carriers/{tc.id}/work-orders/{wo_id}/complete",
            headers=headers,
        )

        assert response.status_code == 200, response.text
        assert response.json()["status"] == "completed"

    @pytest.mark.asyncio
    async def test_list_work_order_status_events(
        self,
        client: AsyncClient,
        db: AsyncSession,
        admin_user: User,
        admin_token: str,
    ):
        """Status events are recorded when status changes occur."""
        tc = await _make_client(db, "WO950002", "WO Status Events")
        await _add_membership(db, admin_user, tc)
        vehicle = await _make_vehicle(db, tc.id, "WO-V0951")

        create_resp = await client.post(
            f"/api/v1/carriers/{tc.id}/vehicles/{vehicle.id}/work-orders",
            headers={"Authorization": f"Bearer {admin_token}"},
            json={"title": "Status Events WO"},
        )
        wo_id = create_resp.json()["id"]

        # Trigger a status change
        await client.post(
            f"/api/v1/carriers/{tc.id}/work-orders/{wo_id}/status",
            headers={"Authorization": f"Bearer {admin_token}"},
            json={"to_status": "in_progress", "note": "Started"},
        )

        response = await client.get(
            f"/api/v1/carriers/{tc.id}/work-orders/{wo_id}/status-events",
            headers={"Authorization": f"Bearer {admin_token}"},
        )

        assert response.status_code == 200
        data = response.json()
        assert isinstance(data, list)
        assert len(data) >= 1
        event = data[0]
        assert "to_status" in event
        assert "changed_at" in event

    @pytest.mark.asyncio
    async def test_delete_work_order_happy_path(
        self,
        client: AsyncClient,
        db: AsyncSession,
        admin_user: User,
        admin_token: str,
    ):
        """Deleting a work order returns 204 and it's no longer accessible."""
        tc = await _make_client(db, "WO980001", "WO Delete")
        await _add_membership(db, admin_user, tc)
        vehicle = await _make_vehicle(db, tc.id, "WO-V098")

        create_resp = await client.post(
            f"/api/v1/carriers/{tc.id}/vehicles/{vehicle.id}/work-orders",
            headers={"Authorization": f"Bearer {admin_token}"},
            json={"title": "Delete WO"},
        )
        wo_id = create_resp.json()["id"]

        response = await client.delete(
            f"/api/v1/carriers/{tc.id}/work-orders/{wo_id}",
            headers={"Authorization": f"Bearer {admin_token}"},
        )
        assert response.status_code == 204

        # Verify it's gone
        get_response = await client.get(
            f"/api/v1/carriers/{tc.id}/work-orders/{wo_id}",
            headers={"Authorization": f"Bearer {admin_token}"},
        )
        assert get_response.status_code == 404

    @pytest.mark.asyncio
    async def test_list_vehicle_work_orders(
        self,
        client: AsyncClient,
        db: AsyncSession,
        admin_user: User,
        admin_token: str,
    ):
        """Vehicle-scoped work order listing returns only that vehicle's WOs."""
        tc = await _make_client(db, "WO990001", "WO Vehicle List")
        await _add_membership(db, admin_user, tc)
        vehicle = await _make_vehicle(db, tc.id, "WO-V099")

        await client.post(
            f"/api/v1/carriers/{tc.id}/vehicles/{vehicle.id}/work-orders",
            headers={"Authorization": f"Bearer {admin_token}"},
            json={"title": "Vehicle-specific WO"},
        )

        response = await client.get(
            f"/api/v1/carriers/{tc.id}/vehicles/{vehicle.id}/work-orders",
            headers={"Authorization": f"Bearer {admin_token}"},
        )

        assert response.status_code == 200
        data = response.json()
        assert isinstance(data, list)
        assert len(data) >= 1
        for wo in data:
            assert wo["vehicle_id"] == vehicle.id


# ---------------------------------------------------------------------------
# TestMaintenanceAlerts
# ---------------------------------------------------------------------------


class TestMaintenanceAlerts:
    """GET/PATCH /api/v1/carriers/{client_id}/maintenance-alerts"""

    @pytest.mark.asyncio
    async def test_list_maintenance_alerts_empty(
        self,
        client: AsyncClient,
        db: AsyncSession,
        admin_user: User,
        admin_token: str,
    ):
        """Listing alerts for a client with none returns an empty list."""
        tc = await _make_client(db, "MA100001", "Alerts Empty")
        await _add_membership(db, admin_user, tc)

        response = await client.get(
            f"/api/v1/carriers/{tc.id}/maintenance-alerts",
            headers={"Authorization": f"Bearer {admin_token}"},
        )

        assert response.status_code == 200
        assert response.json() == []

    @pytest.mark.asyncio
    async def test_list_maintenance_alerts_with_data(
        self,
        client: AsyncClient,
        db: AsyncSession,
        admin_user: User,
        admin_token: str,
    ):
        """Listing alerts returns alerts created for the client."""
        tc = await _make_client(db, "MA200001", "Alerts With Data")
        await _add_membership(db, admin_user, tc)

        # Insert an alert directly
        alert = MaintenanceAlert(
            client_id=tc.id,
            type=MaintenanceAlertType.pm_overdue,
            severity=MaintenanceAlertSeverity.warning,
            title="PM Overdue Alert",
            message="Brake inspection is overdue",
            dedupe_key="pm_overdue:1",
            is_read=False,
        )
        await alert.save(db)

        response = await client.get(
            f"/api/v1/carriers/{tc.id}/maintenance-alerts",
            headers={"Authorization": f"Bearer {admin_token}"},
        )

        assert response.status_code == 200
        data = response.json()
        assert len(data) >= 1
        titles = [a["title"] for a in data]
        assert "PM Overdue Alert" in titles

    @pytest.mark.asyncio
    async def test_list_maintenance_alerts_unread_only(
        self,
        client: AsyncClient,
        db: AsyncSession,
        admin_user: User,
        admin_token: str,
    ):
        """unread_only=true filters to only unread alerts."""
        tc = await _make_client(db, "MA300001", "Alerts Unread")
        await _add_membership(db, admin_user, tc)

        unread = MaintenanceAlert(
            client_id=tc.id,
            type=MaintenanceAlertType.pm_due_soon,
            severity=MaintenanceAlertSeverity.info,
            title="Unread Alert",
            dedupe_key="pm_due_soon:unread:1",
            is_read=False,
        )
        await unread.save(db)

        read_alert = MaintenanceAlert(
            client_id=tc.id,
            type=MaintenanceAlertType.pm_due_soon,
            severity=MaintenanceAlertSeverity.info,
            title="Read Alert",
            dedupe_key="pm_due_soon:read:1",
            is_read=True,
        )
        await read_alert.save(db)

        response = await client.get(
            f"/api/v1/carriers/{tc.id}/maintenance-alerts",
            params={"unread_only": True},
            headers={"Authorization": f"Bearer {admin_token}"},
        )

        assert response.status_code == 200
        data = response.json()
        for a in data:
            assert a["is_read"] is False

    @pytest.mark.asyncio
    async def test_list_maintenance_alerts_filter_by_type(
        self,
        client: AsyncClient,
        db: AsyncSession,
        admin_user: User,
        admin_token: str,
    ):
        """Filtering by type returns only alerts of that type."""
        tc = await _make_client(db, "MA400001", "Alerts By Type")
        await _add_membership(db, admin_user, tc)

        alert_pm = MaintenanceAlert(
            client_id=tc.id,
            type=MaintenanceAlertType.pm_overdue,
            severity=MaintenanceAlertSeverity.warning,
            title="PM Overdue",
            dedupe_key="pm_overdue:type:1",
            is_read=False,
        )
        await alert_pm.save(db)

        alert_wo = MaintenanceAlert(
            client_id=tc.id,
            type=MaintenanceAlertType.work_order_urgent,
            severity=MaintenanceAlertSeverity.critical,
            title="WO Urgent",
            dedupe_key="wo_urgent:type:1",
            is_read=False,
        )
        await alert_wo.save(db)

        response = await client.get(
            f"/api/v1/carriers/{tc.id}/maintenance-alerts",
            params={"type": "pm_overdue"},
            headers={"Authorization": f"Bearer {admin_token}"},
        )

        assert response.status_code == 200
        data = response.json()
        for a in data:
            assert a["type"] == "pm_overdue"

    @pytest.mark.asyncio
    async def test_update_maintenance_alert_mark_as_read(
        self,
        client: AsyncClient,
        db: AsyncSession,
        admin_user: User,
        admin_token: str,
    ):
        """Updating an alert to is_read=True marks it as read."""
        tc = await _make_client(db, "MA500001", "Alert Mark Read")
        await _add_membership(db, admin_user, tc)

        alert = MaintenanceAlert(
            client_id=tc.id,
            type=MaintenanceAlertType.pm_due_soon,
            severity=MaintenanceAlertSeverity.info,
            title="Mark as Read Alert",
            dedupe_key="mark_read:1",
            is_read=False,
        )
        await alert.save(db)

        response = await client.patch(
            f"/api/v1/carriers/{tc.id}/maintenance-alerts/{alert.id}",
            headers={"Authorization": f"Bearer {admin_token}"},
            json={"is_read": True},
        )

        assert response.status_code == 200
        data = response.json()
        assert data["is_read"] is True

    @pytest.mark.asyncio
    async def test_update_maintenance_alert_not_found_returns_404(
        self,
        client: AsyncClient,
        db: AsyncSession,
        admin_user: User,
        admin_token: str,
    ):
        """Updating a non-existent alert returns 404."""
        tc = await _make_client(db, "MA600001", "Alert 404")
        await _add_membership(db, admin_user, tc)

        response = await client.patch(
            f"/api/v1/carriers/{tc.id}/maintenance-alerts/99999",
            headers={"Authorization": f"Bearer {admin_token}"},
            json={"is_read": True},
        )

        assert response.status_code == 404

    @pytest.mark.asyncio
    async def test_recompute_maintenance_alerts(
        self,
        client: AsyncClient,
        db: AsyncSession,
        admin_user: User,
        admin_token: str,
    ):
        """Recompute endpoint returns a result without error."""
        tc = await _make_client(db, "MA700001", "Alert Recompute")
        await _add_membership(db, admin_user, tc)

        response = await client.post(
            f"/api/v1/carriers/{tc.id}/maintenance-alerts/recompute",
            headers={"Authorization": f"Bearer {admin_token}"},
        )

        assert response.status_code == 200


# ---------------------------------------------------------------------------
# TestDVIRReports
# ---------------------------------------------------------------------------


class TestDVIRReports:
    """DVIR Report CRUD endpoints"""

    @pytest.mark.asyncio
    async def test_list_dvir_reports_empty(
        self,
        client: AsyncClient,
        db: AsyncSession,
        admin_user: User,
        admin_token: str,
    ):
        """Listing DVIR reports for a client with none returns empty paginated result."""
        tc = await _make_client(db, "DV100001", "DVIR List Empty")
        await _add_membership(db, admin_user, tc)

        response = await client.get(
            f"/api/v1/carriers/{tc.id}/dvir",
            headers={"Authorization": f"Bearer {admin_token}"},
        )

        assert response.status_code == 200
        data = response.json()
        assert "items" in data
        assert data["total"] == 0

    @pytest.mark.asyncio
    async def test_create_dvir_report_happy_path(
        self,
        client: AsyncClient,
        db: AsyncSession,
        admin_user: User,
        admin_token: str,
    ):
        """Admin creates a DVIR report for a vehicle."""
        tc = await _make_client(db, "DV200001", "DVIR Create")
        await _add_membership(db, admin_user, tc)
        vehicle = await _make_vehicle(db, tc.id, "DV-V001")

        response = await client.post(
            f"/api/v1/carriers/{tc.id}/vehicles/{vehicle.id}/dvir",
            headers={"Authorization": f"Bearer {admin_token}"},
            json={
                "inspection_type": "pre_trip",
                "odometer": 125000,
                "location": "Yard A",
                "notes": "All systems checked",
                "items": [
                    {"item_key": "brakes", "item_label": "Brakes", "status": "ok"},
                    {"item_key": "lights", "item_label": "Lights", "status": "ok"},
                ],
            },
        )

        assert response.status_code == 200
        data = response.json()
        assert data["vehicle_id"] == vehicle.id
        assert data["client_id"] == tc.id
        assert data["inspection_type"] == "pre_trip"
        assert data["odometer"] == 125000
        assert data["location"] == "Yard A"

    @pytest.mark.asyncio
    async def test_create_dvir_report_with_defects(
        self,
        client: AsyncClient,
        db: AsyncSession,
        admin_user: User,
        admin_token: str,
    ):
        """Creating a DVIR with defective items creates associated defect records."""
        tc = await _make_client(db, "DV300001", "DVIR With Defects")
        await _add_membership(db, admin_user, tc)
        vehicle = await _make_vehicle(db, tc.id, "DV-V002")

        response = await client.post(
            f"/api/v1/carriers/{tc.id}/vehicles/{vehicle.id}/dvir",
            headers={"Authorization": f"Bearer {admin_token}"},
            json={
                "inspection_type": "post_trip",
                "items": [
                    {
                        "item_key": "brakes",
                        "item_label": "Brakes",
                        "status": "defect",
                        "comment": "Brakes feel spongy",
                    }
                ],
            },
        )

        assert response.status_code == 200
        data = response.json()
        assert data["vehicle_id"] == vehicle.id

    @pytest.mark.asyncio
    async def test_get_dvir_detail_happy_path(
        self,
        client: AsyncClient,
        db: AsyncSession,
        admin_user: User,
        admin_token: str,
    ):
        """Fetching a DVIR report by ID returns the full resource with enrichment."""
        tc = await _make_client(db, "DV400001", "DVIR Get Detail")
        await _add_membership(db, admin_user, tc)
        vehicle = await _make_vehicle(db, tc.id, "DV-V003")

        create_resp = await client.post(
            f"/api/v1/carriers/{tc.id}/vehicles/{vehicle.id}/dvir",
            headers={"Authorization": f"Bearer {admin_token}"},
            json={"inspection_type": "pre_trip", "notes": "All good"},
        )
        dvir_id = create_resp.json()["id"]

        response = await client.get(
            f"/api/v1/carriers/{tc.id}/dvir/{dvir_id}",
            headers={"Authorization": f"Bearer {admin_token}"},
        )

        assert response.status_code == 200
        data = response.json()
        assert data["id"] == dvir_id
        assert data["inspection_type"] == "pre_trip"
        assert "defect_count" in data

    @pytest.mark.asyncio
    async def test_get_dvir_report_not_found_returns_404(
        self,
        client: AsyncClient,
        db: AsyncSession,
        admin_user: User,
        admin_token: str,
    ):
        """Fetching a non-existent DVIR report returns 404."""
        tc = await _make_client(db, "DV400002", "DVIR 404")
        await _add_membership(db, admin_user, tc)

        response = await client.get(
            f"/api/v1/carriers/{tc.id}/dvir/99999",
            headers={"Authorization": f"Bearer {admin_token}"},
        )

        assert response.status_code == 404

    @pytest.mark.asyncio
    async def test_update_dvir_report_happy_path(
        self,
        client: AsyncClient,
        db: AsyncSession,
        admin_user: User,
        admin_token: str,
    ):
        """Updating a DVIR report changes the specified fields."""
        tc = await _make_client(db, "DV500001", "DVIR Update")
        await _add_membership(db, admin_user, tc)
        vehicle = await _make_vehicle(db, tc.id, "DV-V004")

        create_resp = await client.post(
            f"/api/v1/carriers/{tc.id}/vehicles/{vehicle.id}/dvir",
            headers={"Authorization": f"Bearer {admin_token}"},
            json={"inspection_type": "pre_trip"},
        )
        dvir_id = create_resp.json()["id"]

        response = await client.put(
            f"/api/v1/carriers/{tc.id}/dvir/{dvir_id}",
            headers={"Authorization": f"Bearer {admin_token}"},
            json={"mechanic_signature": "John Smith"},
        )

        assert response.status_code == 200
        data = response.json()
        assert data["mechanic_signature"] == "John Smith"

    @pytest.mark.asyncio
    async def test_list_dvir_reports_paginated(
        self,
        client: AsyncClient,
        db: AsyncSession,
        admin_user: User,
        admin_token: str,
    ):
        """Pagination correctly limits the result set."""
        tc = await _make_client(db, "DV600001", "DVIR Paginated")
        await _add_membership(db, admin_user, tc)
        vehicle = await _make_vehicle(db, tc.id, "DV-V005")

        for _ in range(4):
            await client.post(
                f"/api/v1/carriers/{tc.id}/vehicles/{vehicle.id}/dvir",
                headers={"Authorization": f"Bearer {admin_token}"},
                json={"inspection_type": "pre_trip"},
            )

        response = await client.get(
            f"/api/v1/carriers/{tc.id}/dvir",
            params={"size": 2, "page": 1},
            headers={"Authorization": f"Bearer {admin_token}"},
        )

        assert response.status_code == 200
        data = response.json()
        assert len(data["items"]) == 2
        assert data["total"] >= 4

    @pytest.mark.asyncio
    async def test_list_dvir_items_for_report(
        self,
        client: AsyncClient,
        db: AsyncSession,
        admin_user: User,
        admin_token: str,
    ):
        """Listing DVIR items for a report returns the checklist items."""
        tc = await _make_client(db, "DV700001", "DVIR Items")
        await _add_membership(db, admin_user, tc)
        vehicle = await _make_vehicle(db, tc.id, "DV-V006")

        create_resp = await client.post(
            f"/api/v1/carriers/{tc.id}/vehicles/{vehicle.id}/dvir",
            headers={"Authorization": f"Bearer {admin_token}"},
            json={
                "inspection_type": "pre_trip",
                "items": [
                    {"item_key": "brakes", "item_label": "Brakes", "status": "ok"},
                    {
                        "item_key": "tires",
                        "item_label": "Tires & Wheels",
                        "status": "ok",
                    },
                ],
            },
        )
        dvir_id = create_resp.json()["id"]

        response = await client.get(
            f"/api/v1/carriers/{tc.id}/dvir/{dvir_id}/items",
            headers={"Authorization": f"Bearer {admin_token}"},
        )

        assert response.status_code == 200
        data = response.json()
        assert isinstance(data, list)
        assert len(data) == 2
        keys = [item["item_key"] for item in data]
        assert "brakes" in keys
        assert "tires" in keys

    @pytest.mark.asyncio
    async def test_list_dvir_defects_by_inspection(
        self,
        client: AsyncClient,
        db: AsyncSession,
        admin_user: User,
        admin_token: str,
    ):
        """Listing defects for a specific DVIR report returns only that report's defects."""
        tc = await _make_client(db, "DV800001", "DVIR Defects By Inspection")
        await _add_membership(db, admin_user, tc)
        vehicle = await _make_vehicle(db, tc.id, "DV-V007")

        create_resp = await client.post(
            f"/api/v1/carriers/{tc.id}/vehicles/{vehicle.id}/dvir",
            headers={"Authorization": f"Bearer {admin_token}"},
            json={
                "inspection_type": "pre_trip",
                "items": [
                    {
                        "item_key": "lights",
                        "item_label": "Lights",
                        "status": "defect",
                        "comment": "Headlight out",
                    }
                ],
            },
        )
        dvir_id = create_resp.json()["id"]

        response = await client.get(
            f"/api/v1/carriers/{tc.id}/dvir/{dvir_id}/defects",
            headers={"Authorization": f"Bearer {admin_token}"},
        )

        assert response.status_code == 200
        data = response.json()
        assert isinstance(data, list)
        # Defects linked to lights item should appear
        for defect in data:
            assert defect["dvir_id"] == dvir_id

    @pytest.mark.asyncio
    async def test_list_vehicle_dvir_reports(
        self,
        client: AsyncClient,
        db: AsyncSession,
        admin_user: User,
        admin_token: str,
    ):
        """Vehicle-scoped DVIR listing returns only that vehicle's reports."""
        tc = await _make_client(db, "DV900001", "DVIR Vehicle List")
        await _add_membership(db, admin_user, tc)
        vehicle = await _make_vehicle(db, tc.id, "DV-V008")

        await client.post(
            f"/api/v1/carriers/{tc.id}/vehicles/{vehicle.id}/dvir",
            headers={"Authorization": f"Bearer {admin_token}"},
            json={"inspection_type": "post_trip"},
        )

        response = await client.get(
            f"/api/v1/carriers/{tc.id}/vehicles/{vehicle.id}/dvir",
            headers={"Authorization": f"Bearer {admin_token}"},
        )

        assert response.status_code == 200
        data = response.json()
        assert isinstance(data, list)
        assert len(data) >= 1
        for report in data:
            assert report["vehicle_id"] == vehicle.id

    @pytest.mark.asyncio
    async def test_create_dvir_with_driver_id_shows_driver_name_in_list_and_detail(
        self,
        client: AsyncClient,
        db: AsyncSession,
        admin_user: User,
        admin_token: str,
    ):
        """DVIR created with a driver_id returns driver_name in both list and detail."""
        tc = await _make_client(db, "DV950001", "DVIR Driver Name")
        await _add_membership(db, admin_user, tc)
        vehicle = await _make_vehicle(db, tc.id, "DV-V009")
        driver = await _make_driver(db, tc.id, first_name="Alice", last_name="Smith")

        create_resp = await client.post(
            f"/api/v1/carriers/{tc.id}/vehicles/{vehicle.id}/dvir",
            headers={"Authorization": f"Bearer {admin_token}"},
            json={
                "inspection_type": "pre_trip",
                "driver_id": driver.id,
                "notes": "Driver name enrichment test",
            },
        )
        assert create_resp.status_code == 200
        dvir_id = create_resp.json()["id"]

        # List endpoint must include driver_name
        list_resp = await client.get(
            f"/api/v1/carriers/{tc.id}/dvir",
            headers={"Authorization": f"Bearer {admin_token}"},
        )
        assert list_resp.status_code == 200
        items = list_resp.json()["items"]
        matching = [r for r in items if r["id"] == dvir_id]
        assert len(matching) == 1
        assert matching[0]["driver_name"] == "Alice Smith"

        # Detail endpoint must include driver_name
        detail_resp = await client.get(
            f"/api/v1/carriers/{tc.id}/dvir/{dvir_id}",
            headers={"Authorization": f"Bearer {admin_token}"},
        )
        assert detail_resp.status_code == 200
        assert detail_resp.json()["driver_name"] == "Alice Smith"

    @pytest.mark.asyncio
    async def test_cross_tenant_driver_id_resolves_driver_name_to_none(
        self,
        client: AsyncClient,
        db: AsyncSession,
        admin_user: User,
        admin_token: str,
    ):
        """A driver_id from another carrier must resolve to driver_name=None (not leak the name).

        Because create_dvir_report now validates driver ownership, we insert the
        DVIR record directly in the DB (bypassing the service) to test the read-path
        scoping independently of the write-path guard.
        """
        from fleetmule_core.models.fleet_maintenance import (
            DVIROverallCondition,
            DVIRStatus,
        )

        tc_a = await _make_client(db, "DV960001", "DVIR Cross-Tenant A")
        tc_b = await _make_client(db, "DV960002", "DVIR Cross-Tenant B")
        await _add_membership(db, admin_user, tc_a)
        await _add_membership(db, admin_user, tc_b)

        vehicle_a = await _make_vehicle(db, tc_a.id, "DV-CT-VA")
        # Driver belongs to carrier B — must NOT be visible when reading under carrier A.
        driver_b = await _make_driver(db, tc_b.id, first_name="Bob", last_name="Leak")

        from fleetmule_core.models.fleet_maintenance import DVIRReport

        # Insert the DVIR directly to bypass the write-path ownership guard
        # so we can test read-path scoping in isolation.
        dvir = DVIRReport(
            vehicle_id=vehicle_a.id,
            client_id=tc_a.id,
            driver_id=driver_b.id,  # cross-tenant FK
            inspection_type="pre_trip",
            overall_condition=DVIROverallCondition.ok,
            status=DVIRStatus.satisfactory,
        )
        db.add(dvir)
        await db.flush()

        # List endpoint must NOT leak driver_b's name
        list_resp = await client.get(
            f"/api/v1/carriers/{tc_a.id}/dvir",
            headers={"Authorization": f"Bearer {admin_token}"},
        )
        assert list_resp.status_code == 200
        items = list_resp.json()["items"]
        matching = [r for r in items if r["id"] == dvir.id]
        assert len(matching) == 1
        assert matching[0]["driver_name"] is None

        # Detail endpoint must NOT leak driver_b's name
        detail_resp = await client.get(
            f"/api/v1/carriers/{tc_a.id}/dvir/{dvir.id}",
            headers={"Authorization": f"Bearer {admin_token}"},
        )
        assert detail_resp.status_code == 200
        assert detail_resp.json()["driver_name"] is None


# ---------------------------------------------------------------------------
# TestDVIRDefects
# ---------------------------------------------------------------------------


class TestDVIRDefects:
    """DVIR Defect endpoints: list all, update status, create work order from defect"""

    @pytest.mark.asyncio
    async def test_list_dvir_defects_all(
        self,
        client: AsyncClient,
        db: AsyncSession,
        admin_user: User,
        admin_token: str,
    ):
        """Listing all DVIR defects for a client returns defects across all inspections."""
        tc = await _make_client(db, "DD100001", "DVIR Defects All")
        await _add_membership(db, admin_user, tc)
        vehicle = await _make_vehicle(db, tc.id, "DD-V001")

        # Create DVIR with a defective item to generate defects
        await client.post(
            f"/api/v1/carriers/{tc.id}/vehicles/{vehicle.id}/dvir",
            headers={"Authorization": f"Bearer {admin_token}"},
            json={
                "inspection_type": "pre_trip",
                "items": [
                    {
                        "item_key": "brakes",
                        "item_label": "Brakes",
                        "status": "defect",
                        "comment": "Worn pads",
                    }
                ],
            },
        )

        response = await client.get(
            f"/api/v1/carriers/{tc.id}/dvir-defects",
            headers={"Authorization": f"Bearer {admin_token}"},
        )

        assert response.status_code == 200
        data = response.json()
        assert isinstance(data, list)
        # At least one defect should exist
        assert len(data) >= 1
        for defect in data:
            assert defect["client_id"] == tc.id

    @pytest.mark.asyncio
    async def test_list_dvir_defects_filter_by_status(
        self,
        client: AsyncClient,
        db: AsyncSession,
        admin_user: User,
        admin_token: str,
    ):
        """Filtering defects by status returns only matching defects."""
        tc = await _make_client(db, "DD200001", "DVIR Defects Filter Status")
        await _add_membership(db, admin_user, tc)
        vehicle = await _make_vehicle(db, tc.id, "DD-V002")

        await client.post(
            f"/api/v1/carriers/{tc.id}/vehicles/{vehicle.id}/dvir",
            headers={"Authorization": f"Bearer {admin_token}"},
            json={
                "inspection_type": "pre_trip",
                "items": [
                    {
                        "item_key": "lights",
                        "item_label": "Lights",
                        "status": "defect",
                        "comment": "Taillight out",
                    }
                ],
            },
        )

        response = await client.get(
            f"/api/v1/carriers/{tc.id}/dvir-defects",
            params={"status": "open"},
            headers={"Authorization": f"Bearer {admin_token}"},
        )

        assert response.status_code == 200
        data = response.json()
        for defect in data:
            assert defect["status"] == "open"

    @pytest.mark.asyncio
    async def test_update_dvir_defect_status_valid_transition(
        self,
        client: AsyncClient,
        db: AsyncSession,
        admin_user: User,
        admin_token: str,
    ):
        """Valid defect status transition work_order_created → resolved succeeds.

        Note: creating a DVIR with a defective item auto-creates a work order
        and sets defect status to work_order_created (not open). So we test
        the work_order_created → resolved transition.
        """
        tc = await _make_client(db, "DD300001", "DVIR Defect Update Status")
        await _add_membership(db, admin_user, tc)
        vehicle = await _make_vehicle(db, tc.id, "DD-V003")

        # Create a DVIR with defect — service auto-creates WO, status → work_order_created
        await client.post(
            f"/api/v1/carriers/{tc.id}/vehicles/{vehicle.id}/dvir",
            headers={"Authorization": f"Bearer {admin_token}"},
            json={
                "inspection_type": "pre_trip",
                "items": [
                    {
                        "item_key": "tires",
                        "item_label": "Tires",
                        "status": "defect",
                        "comment": "Low tread",
                    }
                ],
            },
        )

        # Get the defect
        defects_resp = await client.get(
            f"/api/v1/carriers/{tc.id}/dvir-defects",
            headers={"Authorization": f"Bearer {admin_token}"},
        )
        defects = defects_resp.json()
        assert len(defects) >= 1
        defect_id = defects[0]["id"]
        # The defect is in work_order_created status after auto-WO creation
        assert defects[0]["status"] == "work_order_created"

        # Valid transition: work_order_created → resolved
        response = await client.patch(
            f"/api/v1/carriers/{tc.id}/dvir-defects/{defect_id}",
            headers={"Authorization": f"Bearer {admin_token}"},
            json={"status": "resolved"},
        )

        assert response.status_code == 200
        data = response.json()
        assert data["status"] == "resolved"

    @pytest.mark.asyncio
    async def test_update_dvir_defect_status_invalid_transition_returns_400(
        self,
        client: AsyncClient,
        db: AsyncSession,
        admin_user: User,
        admin_token: str,
    ):
        """Invalid defect status transition returns 400.

        After DVIR creation with a defective item, the defect is auto-promoted
        to work_order_created. Trying to transition work_order_created →
        acknowledged is invalid (not in the allowed list), so the endpoint
        must return 400.
        """
        tc = await _make_client(db, "DD400001", "DVIR Defect Invalid Transition")
        await _add_membership(db, admin_user, tc)
        vehicle = await _make_vehicle(db, tc.id, "DD-V004")

        await client.post(
            f"/api/v1/carriers/{tc.id}/vehicles/{vehicle.id}/dvir",
            headers={"Authorization": f"Bearer {admin_token}"},
            json={
                "inspection_type": "pre_trip",
                "items": [
                    {
                        "item_key": "mirrors",
                        "item_label": "Mirrors",
                        "status": "defect",
                        "comment": "Cracked",
                    }
                ],
            },
        )

        defects_resp = await client.get(
            f"/api/v1/carriers/{tc.id}/dvir-defects",
            headers={"Authorization": f"Bearer {admin_token}"},
        )
        defects = defects_resp.json()
        assert len(defects) >= 1
        defect_id = defects[0]["id"]
        # After auto-WO creation, status is work_order_created
        assert defects[0]["status"] == "work_order_created"

        # Invalid transition: work_order_created → acknowledged (not allowed)
        response = await client.patch(
            f"/api/v1/carriers/{tc.id}/dvir-defects/{defect_id}",
            headers={"Authorization": f"Bearer {admin_token}"},
            json={"status": "acknowledged"},
        )

        assert response.status_code == 400

    @pytest.mark.asyncio
    async def test_create_work_order_from_defect(
        self,
        client: AsyncClient,
        db: AsyncSession,
        admin_user: User,
        admin_token: str,
    ):
        """Creating a work order from a defect without an existing WO succeeds.

        We create the DVIRReport and DVIRDefect directly (bypassing fleet_service)
        so the defect starts in 'open' status with no work_order_id — the
        endpoint must then create a new work order and link it.
        """
        tc = await _make_client(db, "DD500001", "DVIR Defect To WO")
        await _add_membership(db, admin_user, tc)
        vehicle = await _make_vehicle(db, tc.id, "DD-V005")

        # Create DVIR report directly (no auto-WO path)
        dvir = DVIRReport(
            vehicle_id=vehicle.id,
            client_id=tc.id,
            inspection_type="pre_trip",
            status=DVIRStatus.defects_noted,
        )
        await dvir.save(db)

        # Create a defect directly with no work_order_id so the endpoint can create one
        defect = DVIRDefect(
            client_id=tc.id,
            dvir_id=dvir.id,
            vehicle_id=vehicle.id,
            category=DVIRDefectCategory.suspension,
            severity=DVIRDefectSeverity.major,
            description="Spring broken",
            requires_repair=True,
            status=DVIRDefectStatus.open,
        )
        await defect.save(db)

        response = await client.post(
            f"/api/v1/carriers/{tc.id}/dvir-defects/{defect.id}/create-work-order",
            headers={"Authorization": f"Bearer {admin_token}"},
        )

        assert response.status_code == 200
        data = response.json()
        assert data["client_id"] == tc.id
        assert "work_order_number" in data
        assert data["status"] == "open"

    @pytest.mark.asyncio
    async def test_update_dvir_defect_not_found_returns_404(
        self,
        client: AsyncClient,
        db: AsyncSession,
        admin_user: User,
        admin_token: str,
    ):
        """Updating a non-existent defect returns 404."""
        tc = await _make_client(db, "DD600001", "DVIR Defect 404")
        await _add_membership(db, admin_user, tc)

        response = await client.patch(
            f"/api/v1/carriers/{tc.id}/dvir-defects/99999",
            headers={"Authorization": f"Bearer {admin_token}"},
            json={"status": "acknowledged"},
        )

        assert response.status_code == 404

    @pytest.mark.asyncio
    async def test_list_vehicle_dvir_defects(
        self,
        client: AsyncClient,
        db: AsyncSession,
        admin_user: User,
        admin_token: str,
    ):
        """Vehicle-scoped DVIR defects listing returns only that vehicle's defects."""
        tc = await _make_client(db, "DD700001", "DVIR Vehicle Defects")
        await _add_membership(db, admin_user, tc)
        vehicle = await _make_vehicle(db, tc.id, "DD-V006")

        await client.post(
            f"/api/v1/carriers/{tc.id}/vehicles/{vehicle.id}/dvir",
            headers={"Authorization": f"Bearer {admin_token}"},
            json={
                "inspection_type": "pre_trip",
                "items": [
                    {
                        "item_key": "electrical",
                        "item_label": "Electrical",
                        "status": "defect",
                        "comment": "Fuse blown",
                    }
                ],
            },
        )

        response = await client.get(
            f"/api/v1/carriers/{tc.id}/vehicles/{vehicle.id}/dvir-defects",
            headers={"Authorization": f"Bearer {admin_token}"},
        )

        assert response.status_code == 200
        data = response.json()
        assert isinstance(data, list)
        for defect in data:
            assert defect["vehicle_id"] == vehicle.id


# ---------------------------------------------------------------------------
# TestDVIRTemplate
# ---------------------------------------------------------------------------


class TestDVIRTemplate:
    """GET /api/v1/carriers/{client_id}/dvir/templates"""

    @pytest.mark.asyncio
    async def test_get_dvir_template_returns_default_checklist(
        self,
        client: AsyncClient,
        db: AsyncSession,
        admin_user: User,
        admin_token: str,
    ):
        """DVIR template endpoint returns the default checklist items."""
        tc = await _make_client(db, "DT100001", "DVIR Template")
        await _add_membership(db, admin_user, tc)

        response = await client.get(
            f"/api/v1/carriers/{tc.id}/dvir/templates",
            headers={"Authorization": f"Bearer {admin_token}"},
        )

        assert response.status_code == 200
        data = response.json()
        assert "items" in data
        items = data["items"]
        assert len(items) > 0
        # Verify expected keys are present
        keys = [item["key"] for item in items]
        assert "brakes" in keys
        assert "lights" in keys
        assert "tires" in keys


# ---------------------------------------------------------------------------
# TestVINDecode
# ---------------------------------------------------------------------------


def _mock_vpic_client(payload: dict) -> AsyncMock:
    """An ``httpx.AsyncClient`` stand-in that answers with one vPIC payload.

    Patch it over ``fleet_maintenance.httpx.AsyncClient``. Its ``.get`` records
    the URL the endpoint built, which is how the VIN normalisation is checked.
    """
    response = MagicMock()
    response.raise_for_status = MagicMock()
    response.json.return_value = payload

    client = AsyncMock()
    client.get = AsyncMock(return_value=response)
    client.__aenter__ = AsyncMock(return_value=client)
    client.__aexit__ = AsyncMock(return_value=None)
    return client


class TestVINDecode:
    """GET /api/v1/vehicles/vehicles/vin-decode

    Note: the vin_router is mounted at prefix=/vehicles and the route path is
    /vehicles/vin-decode, so the effective URL is /api/v1/vehicles/vehicles/vin-decode.
    """

    @pytest.mark.asyncio
    async def test_vin_decode_happy_path(
        self,
        client: AsyncClient,
        db: AsyncSession,
        admin_user: User,
        admin_token: str,
    ):
        """VIN decode returns decoded vehicle information from mocked NHTSA response."""
        mock_client_instance = _mock_vpic_client(
            {
                "Results": [
                    {
                        "ErrorCode": "0",
                        "ErrorText": "",
                        "Make": "FORD",
                        "Model": "F-150",
                        "ModelYear": "2020",
                        "VehicleType": "TRUCK ",
                        "BodyClass": "Pickup",
                        "FuelTypePrimary": "Gasoline",
                        "GVWR": "Class 2E: 6,001 - 7,000 lb",
                        "EngineCylinders": "8",
                        "DisplacementL": "5.0",
                        "TransmissionStyle": "Automatic",
                        "PlantCountry": "UNITED STATES (USA)",
                    }
                ]
            }
        )

        with patch(
            "src.api.v1.endpoints.fleet_maintenance.httpx.AsyncClient",
            return_value=mock_client_instance,
        ):
            # Clear the VIN cache to avoid stale entries between tests
            import src.api.v1.endpoints.fleet_maintenance as fm_module

            fm_module._vin_cache.clear()

            response = await client.get(
                "/api/v1/vehicles/vehicles/vin-decode",
                params={"vin": "1FTFW1ET0EKE12345"},
                headers={"Authorization": f"Bearer {admin_token}"},
            )

        assert response.status_code == 200
        data = response.json()
        assert data["vin"] == "1FTFW1ET0EKE12345"
        assert data["make"] == "FORD"
        assert data["model"] == "F-150"
        # vPIC's ModelYear/BodyClass/FuelTypePrimary have to land on our own
        # field names — passing a vPIC key straight through drops it silently.
        assert data["year"] == 2020
        assert data["body_class"] == "Pickup"
        assert data["fuel_type"] == "Gasoline"
        assert data["gvwr"] == "Class 2E: 6,001 - 7,000 lb"

    @pytest.mark.asyncio
    async def test_vin_decode_invalid_vin_returns_400(
        self,
        client: AsyncClient,
        db: AsyncSession,
        admin_user: User,
        admin_token: str,
    ):
        """A VIN that decodes to nothing returns 400.

        The emptiness is the failure signal, not the codes — see
        ``test_vin_decode_accepts_check_digit_warning``.
        """
        mock_client_instance = _mock_vpic_client(
            {
                "Results": [
                    {
                        "ErrorCode": "1,7,400",
                        "ErrorText": (
                            "1 - Check Digit (9th position) does not calculate "
                            "properly; 7 - Manufacturer is not registered with NHTSA"
                        ),
                        "Make": "",
                        "Model": "",
                        "ModelYear": "",
                    }
                ]
            }
        )

        with patch(
            "src.api.v1.endpoints.fleet_maintenance.httpx.AsyncClient",
            return_value=mock_client_instance,
        ):
            import src.api.v1.endpoints.fleet_maintenance as fm_module

            fm_module._vin_cache.clear()

            response = await client.get(
                "/api/v1/vehicles/vehicles/vin-decode",
                params={"vin": "INVALIDVIN00000"},
                headers={"Authorization": f"Bearer {admin_token}"},
            )

        assert response.status_code == 400
        detail = response.json()["detail"]
        assert "could not be decoded" in detail
        # The upstream diagnosis names its data source; that stays in the log.
        assert "NHTSA" not in detail

    @pytest.mark.asyncio
    async def test_vin_decode_accepts_check_digit_warning(
        self,
        client: AsyncClient,
        db: AsyncSession,
        admin_user: User,
        admin_token: str,
    ):
        """A decoded vehicle is returned even when vPIC flags the check digit.

        Codes arrive comma-separated and accompany a full decode; a VIN read
        off a cab card trips them routinely.
        """
        mock_client_instance = _mock_vpic_client(
            {
                "Results": [
                    {
                        "ErrorCode": "1,4,14",
                        "ErrorText": (
                            "1 - Check Digit (9th position) does not calculate "
                            "properly; 4 - VIN corrected, error in one position only"
                        ),
                        "Make": "FREIGHTLINER",
                        "Model": "Cascadia",
                        "ModelYear": "2022",
                        "BodyClass": "Truck-Tractor",
                        "FuelTypePrimary": "Diesel",
                    }
                ]
            }
        )

        with patch(
            "src.api.v1.endpoints.fleet_maintenance.httpx.AsyncClient",
            return_value=mock_client_instance,
        ):
            import src.api.v1.endpoints.fleet_maintenance as fm_module

            fm_module._vin_cache.clear()

            response = await client.get(
                "/api/v1/vehicles/vehicles/vin-decode",
                params={"vin": "3AKJHHDR8NLSU9999"},
                headers={"Authorization": f"Bearer {admin_token}"},
            )

        assert response.status_code == 200
        data = response.json()
        assert data["make"] == "FREIGHTLINER"
        assert data["model"] == "Cascadia"
        assert data["year"] == 2022

    @pytest.mark.parametrize(
        "bad_vin",
        [
            "../../../vehicles/GetAllMakes",
            "1FTFW1ET0EKE12345?format=xml&x=",
            "1FTFW1ET0EKE12345EXTRA",
            "1FTFW1ET0EKE-2345",
            "1F",
        ],
    )
    @pytest.mark.asyncio
    async def test_vin_decode_rejects_a_vin_that_is_not_one(
        self,
        client: AsyncClient,
        db: AsyncSession,
        admin_user: User,
        admin_token: str,
        bad_vin: str,
    ):
        """The VIN lands in the upstream URL, and this route is an agent tool,
        so nothing reaches vPIC until the value looks like a VIN.
        """
        mock_client_instance = AsyncMock()
        mock_client_instance.get = AsyncMock()
        mock_client_instance.__aenter__ = AsyncMock(return_value=mock_client_instance)
        mock_client_instance.__aexit__ = AsyncMock(return_value=None)

        with patch(
            "src.api.v1.endpoints.fleet_maintenance.httpx.AsyncClient",
            return_value=mock_client_instance,
        ):
            import src.api.v1.endpoints.fleet_maintenance as fm_module

            fm_module._vin_cache.clear()

            response = await client.get(
                "/api/v1/vehicles/vehicles/vin-decode",
                params={"vin": bad_vin},
                headers={"Authorization": f"Bearer {admin_token}"},
            )

        assert response.status_code == 400
        mock_client_instance.get.assert_not_awaited()

    @pytest.mark.asyncio
    async def test_vin_decode_accepts_a_vin_written_in_groups(
        self,
        client: AsyncClient,
        db: AsyncSession,
        admin_user: User,
        admin_token: str,
    ):
        """Cards and scanners space the VIN out; the spaces are not part of it."""
        mock_client_instance = _mock_vpic_client(
            {
                "Results": [
                    {
                        "ErrorCode": "0",
                        "Make": "FORD",
                        "Model": "F-150",
                        "ModelYear": "2020",
                    }
                ]
            }
        )

        with patch(
            "src.api.v1.endpoints.fleet_maintenance.httpx.AsyncClient",
            return_value=mock_client_instance,
        ):
            import src.api.v1.endpoints.fleet_maintenance as fm_module

            fm_module._vin_cache.clear()

            response = await client.get(
                "/api/v1/vehicles/vehicles/vin-decode",
                params={"vin": "1ftf w1et 0eke 12345"},
                headers={"Authorization": f"Bearer {admin_token}"},
            )

        assert response.status_code == 200
        assert response.json()["vin"] == "1FTFW1ET0EKE12345"
        # The upstream call carries the collapsed VIN, not the spaced one.
        assert "1FTFW1ET0EKE12345" in mock_client_instance.get.call_args.args[0]

    @pytest.mark.asyncio
    async def test_vin_decode_drops_a_model_year_it_cannot_read(
        self,
        client: AsyncClient,
        db: AsyncSession,
        admin_user: User,
        admin_token: str,
    ):
        """vPIC's ModelYear is free text; only a plain year becomes a year."""
        mock_client_instance = _mock_vpic_client(
            {
                "Results": [
                    {
                        "ErrorCode": "0",
                        "Make": "FREIGHTLINER",
                        "Model": "Cascadia",
                        "ModelYear": "Not Applicable",
                    }
                ]
            }
        )

        with patch(
            "src.api.v1.endpoints.fleet_maintenance.httpx.AsyncClient",
            return_value=mock_client_instance,
        ):
            import src.api.v1.endpoints.fleet_maintenance as fm_module

            fm_module._vin_cache.clear()

            response = await client.get(
                "/api/v1/vehicles/vehicles/vin-decode",
                params={"vin": "3AKJHHDR8NLSU1111"},
                headers={"Authorization": f"Bearer {admin_token}"},
            )

        assert response.status_code == 200
        data = response.json()
        assert data["year"] is None
        assert data["make"] == "FREIGHTLINER"

    @pytest.mark.asyncio
    async def test_vin_decode_unreachable_service_returns_502(
        self,
        client: AsyncClient,
        db: AsyncSession,
        admin_user: User,
        admin_token: str,
    ):
        """vPIC being unreachable is a 502, and a connect error carries no
        message of its own for the log to fall back on.
        """
        mock_client_instance = AsyncMock()
        mock_client_instance.get = AsyncMock(
            side_effect=httpx.ConnectTimeout("", request=None)
        )
        mock_client_instance.__aenter__ = AsyncMock(return_value=mock_client_instance)
        mock_client_instance.__aexit__ = AsyncMock(return_value=None)

        with patch(
            "src.api.v1.endpoints.fleet_maintenance.httpx.AsyncClient",
            return_value=mock_client_instance,
        ):
            import src.api.v1.endpoints.fleet_maintenance as fm_module

            fm_module._vin_cache.clear()

            response = await client.get(
                "/api/v1/vehicles/vehicles/vin-decode",
                params={"vin": "3AKJHHDR8PSLK3917"},
                headers={"Authorization": f"Bearer {admin_token}"},
            )

        assert response.status_code == 502
        assert "unavailable" in response.json()["detail"]
        # A failure is not cached — the next attempt must try again.
        assert fm_module._vin_cache == {}

    @pytest.mark.asyncio
    async def test_vin_decode_empty_results_returns_502(
        self,
        client: AsyncClient,
        db: AsyncSession,
        admin_user: User,
        admin_token: str,
    ):
        """A response carrying no Results row is the service's problem, not the VIN's."""
        mock_client_instance = _mock_vpic_client({"Count": 0, "Results": []})

        with patch(
            "src.api.v1.endpoints.fleet_maintenance.httpx.AsyncClient",
            return_value=mock_client_instance,
        ):
            import src.api.v1.endpoints.fleet_maintenance as fm_module

            fm_module._vin_cache.clear()

            response = await client.get(
                "/api/v1/vehicles/vehicles/vin-decode",
                params={"vin": "1FTFW1ET0EKE54321"},
                headers={"Authorization": f"Bearer {admin_token}"},
            )

        assert response.status_code == 502

    def test_vin_decode_result_rejects_a_vpic_field_name(self):
        """The schema refuses vPIC's own key names rather than dropping them.

        ``model_year=`` was accepted and discarded for as long as this endpoint
        existed, so every decode answered with a null year.
        """
        import pydantic

        from src.schemas.fleet_maintenance import VINDecodeResult

        with pytest.raises(pydantic.ValidationError):
            VINDecodeResult(vin="1FTFW1ET0EKE12345", model_year="2020")

        assert VINDecodeResult(vin="1FTFW1ET0EKE12345", year=2020).year == 2020

    def test_vin_cache_drops_expired_entries_at_the_cap(self):
        """Nothing else removes an entry — a hit reads, and an expired one is
        overwritten rather than deleted — so the cap is what bounds the dict.
        """
        from datetime import timedelta

        import src.api.v1.endpoints.fleet_maintenance as fm_module
        from src.schemas.fleet_maintenance import VINDecodeResult

        fm_module._vin_cache.clear()
        now = datetime.now(UTC)
        stale_at = now - timedelta(seconds=fm_module._VIN_CACHE_TTL_SECONDS + 1)
        for i in range(10):
            key = f"STALE{i:012d}"
            fm_module._vin_cache[key] = (VINDecodeResult(vin=key), stale_at)
        fm_module._vin_cache["FRESH00000000000"] = (
            VINDecodeResult(vin="FRESH00000000000"),
            now,
        )

        fm_module._evict_expired_vins(now)

        assert list(fm_module._vin_cache) == ["FRESH00000000000"]
        fm_module._vin_cache.clear()

    def test_vin_cache_clears_when_nothing_has_expired(self):
        """A cache full of live entries still gives way at the cap; a lost
        entry costs one refetch.
        """
        import src.api.v1.endpoints.fleet_maintenance as fm_module
        from src.schemas.fleet_maintenance import VINDecodeResult

        fm_module._vin_cache.clear()
        now = datetime.now(UTC)
        for i in range(fm_module._VIN_CACHE_MAX_ENTRIES):
            key = f"FRESH{i:012d}"
            fm_module._vin_cache[key] = (VINDecodeResult(vin=key), now)

        fm_module._evict_expired_vins(now)

        assert fm_module._vin_cache == {}

    @pytest.mark.asyncio
    async def test_vin_decode_uses_cache(
        self,
        client: AsyncClient,
        db: AsyncSession,
        admin_user: User,
        admin_token: str,
    ):
        """A second call for the same VIN uses the cache and does not hit the API again."""
        mock_client_instance = _mock_vpic_client(
            {
                "Results": [
                    {
                        "ErrorCode": "0",
                        "ErrorText": "",
                        "Make": "CHEVROLET",
                        "Model": "SILVERADO",
                        "ModelYear": "2019",
                    }
                ]
            }
        )

        import src.api.v1.endpoints.fleet_maintenance as fm_module

        fm_module._vin_cache.clear()

        with patch(
            "src.api.v1.endpoints.fleet_maintenance.httpx.AsyncClient",
            return_value=mock_client_instance,
        ):
            # First call — hits mock
            resp1 = await client.get(
                "/api/v1/vehicles/vehicles/vin-decode",
                params={"vin": "CACHED12345678901"},
                headers={"Authorization": f"Bearer {admin_token}"},
            )
            # Second call — should use cache (no extra mock call needed)
            resp2 = await client.get(
                "/api/v1/vehicles/vehicles/vin-decode",
                params={"vin": "CACHED12345678901"},
                headers={"Authorization": f"Bearer {admin_token}"},
            )

        assert resp1.status_code == 200
        assert resp2.status_code == 200
        assert resp1.json()["make"] == resp2.json()["make"]
        # The mock should only be called once since second call is from cache
        assert mock_client_instance.get.call_count == 1


class TestVINDecodeTidyPath:
    """GET /api/v1/vehicles/vin-decode — the undoubled spelling.

    Both paths are real and neither may be dropped: the doubled one is what
    the pinned agent tool manifest calls, and this one is what a caller
    writing the URL by hand reaches for. It answered 404 from ENG-637 until
    ENG-643, which is what stopped the add-vehicle form filling Model.
    """

    @pytest.mark.asyncio
    async def test_tidy_path_decodes_a_vin(
        self,
        client: AsyncClient,
        db: AsyncSession,
        admin_user: User,
        admin_token: str,
    ):
        """The path fleetmule-platform-web calls answers, rather than 404s."""
        mock_client_instance = _mock_vpic_client(
            {
                "Results": [
                    {
                        "ErrorCode": "0",
                        "Make": "VOLVO TRUCK",
                        "Model": "VNL",
                        "ModelYear": "2019",
                        "BodyClass": "Truck-Tractor",
                    }
                ]
            }
        )

        import src.api.v1.endpoints.fleet_maintenance as fm_module

        fm_module._vin_cache.clear()

        with patch(
            "src.api.v1.endpoints.fleet_maintenance.httpx.AsyncClient",
            return_value=mock_client_instance,
        ):
            response = await client.get(
                "/api/v1/vehicles/vin-decode",
                params={"vin": "4V4NC9EG6KN898959"},
                headers={"Authorization": f"Bearer {admin_token}"},
            )

        assert response.status_code == 200
        data = response.json()
        # Model is the field the cab card cannot supply, so it is the one the
        # decode exists to fill.
        assert data["model"] == "VNL"
        assert data["make"] == "VOLVO TRUCK"
        assert data["year"] == 2019

    @pytest.mark.asyncio
    async def test_both_paths_return_the_same_body(
        self,
        client: AsyncClient,
        db: AsyncSession,
        admin_user: User,
        admin_token: str,
    ):
        """One handler, two spellings — a caller cannot tell them apart.

        Pins the alias to the route rather than to a copy of it: a second
        handler that drifted would pass a test written against either path
        alone.
        """
        mock_client_instance = _mock_vpic_client(
            {
                "Results": [
                    {
                        "ErrorCode": "0",
                        "Make": "VOLVO TRUCK",
                        "Model": "VNL",
                        "ModelYear": "2019",
                    }
                ]
            }
        )

        import src.api.v1.endpoints.fleet_maintenance as fm_module

        with patch(
            "src.api.v1.endpoints.fleet_maintenance.httpx.AsyncClient",
            return_value=mock_client_instance,
        ):
            fm_module._vin_cache.clear()
            tidy = await client.get(
                "/api/v1/vehicles/vin-decode",
                params={"vin": "4V4NC9EG6KN898959"},
                headers={"Authorization": f"Bearer {admin_token}"},
            )
            fm_module._vin_cache.clear()
            doubled = await client.get(
                "/api/v1/vehicles/vehicles/vin-decode",
                params={"vin": "4V4NC9EG6KN898959"},
                headers={"Authorization": f"Bearer {admin_token}"},
            )

        assert tidy.status_code == doubled.status_code == 200
        assert tidy.json() == doubled.json()

    @pytest.mark.asyncio
    async def test_tidy_path_still_requires_a_token(
        self,
        client: AsyncClient,
        db: AsyncSession,
    ):
        """The alias inherits the route's auth, not an exemption from it.

        Compared against the doubled path rather than asserted as a bare
        number: what matters is that the two agree, so the alias cannot
        become the softer door in.
        """
        params = {"vin": "4V4NC9EG6KN898959"}
        tidy = await client.get("/api/v1/vehicles/vin-decode", params=params)
        doubled = await client.get(
            "/api/v1/vehicles/vehicles/vin-decode", params=params
        )
        assert tidy.status_code == doubled.status_code == 401

    @pytest.mark.asyncio
    async def test_tidy_path_rejects_a_malformed_vin(
        self,
        client: AsyncClient,
        db: AsyncSession,
        admin_user: User,
        admin_token: str,
    ):
        """And its validation, so the alias cannot become a laxer door in.

        vPIC is patched and asserted unused rather than merely stubbed: the
        VIN is validated before it reaches the upstream URL, so "never called"
        is the property under test. Without the patch a regression here would
        put a real request to NHTSA in the default suite.
        """
        upstream = _mock_vpic_client({"Results": [{"ErrorCode": "0"}]})
        with patch(
            "src.api.v1.endpoints.fleet_maintenance.httpx.AsyncClient",
            return_value=upstream,
        ):
            response = await client.get(
                "/api/v1/vehicles/vin-decode",
                params={"vin": "not a vin!"},
                headers={"Authorization": f"Bearer {admin_token}"},
            )

        assert response.status_code == 400
        upstream.get.assert_not_called()

    def test_vin_decode_is_the_only_route_whose_path_repeats_a_segment(self):
        """No new mount may repeat its prefix the way this one does.

        The doubling came from mounting a router under `/vehicles` whose route
        path also starts `/vehicles`, and nothing failed when it happened — the
        route simply answered somewhere nobody was calling. This pins the whole
        class rather than the one instance: a second router mounted the same
        way fails here instead of in production.
        """
        from src.main import app

        def repeats_a_segment(path: str) -> bool:
            segments = [s for s in path.split("/") if s]
            return any(a == b for a, b in zip(segments, segments[1:], strict=False))

        doubled = sorted(
            {
                path
                for route in app.routes
                if (path := getattr(route, "path", "")) and repeats_a_segment(path)
            }
        )
        assert doubled == ["/api/v1/vehicles/vehicles/vin-decode"]

    def test_only_the_doubled_path_is_in_the_openapi_schema(self):
        """The manifest generator must see one route, not two tools for one call.

        fleetmule-agents builds its REST tools from the committed manifest and
        consumes it by pin, so the doubled path stays the schema'd one until
        that pin moves.
        """
        from src.main import app

        paths = app.openapi()["paths"]
        assert "/api/v1/vehicles/vehicles/vin-decode" in paths
        assert "/api/v1/vehicles/vin-decode" not in paths


class TestMaintenanceIdsBelongToCarrier:
    """PM schedules and records stored service_type_id and work_order_id as
    given, and their lists read the service type's name back by id alone, so
    another carrier's custom service-type names could be listed (ENG-993)."""

    @pytest.mark.asyncio
    @pytest.mark.parametrize(
        ("route", "field"),
        [
            ("pm-schedules", "service_type_id"),
            ("maintenance-records", "service_type_id"),
            ("maintenance-records", "work_order_id"),
        ],
    )
    async def test_another_carriers_id_is_not_found(
        self,
        client: AsyncClient,
        db: AsyncSession,
        admin_user: User,
        admin_token: str,
        route: str,
        field: str,
    ):
        from fleetmule_core.models.fleet_maintenance import (
            MaintenanceServiceType,
            WorkOrder,
        )

        ours = await _make_client(db, f"MID{route[:2]}{field[:2]}1", "Ours")
        theirs = await _make_client(db, f"MID{route[:2]}{field[:2]}2", "Theirs")
        await _add_membership(db, admin_user, ours)
        vehicle = await _make_vehicle(db, ours.id, "MID-1")
        their_vehicle = await _make_vehicle(db, theirs.id, "MID-2")
        if field == "service_type_id":
            row = MaintenanceServiceType(
                client_id=theirs.id, name="Secret Recipe Inspection"
            )
        else:
            row = WorkOrder(
                vehicle_id=their_vehicle.id,
                client_id=theirs.id,
                work_order_number="WO-THEIRS",
                title="Theirs",
            )
        await row.save(db)
        body = (
            {"service_name": "Oil", "interval_days": 90}
            if route == "pm-schedules"
            else {"performed_at": "2026-09-30T12:00:00Z"}
        )
        body[field] = row.id

        response = await client.post(
            f"/api/v1/carriers/{ours.id}/vehicles/{vehicle.id}/{route}",
            headers={"Authorization": f"Bearer {admin_token}"},
            json=body,
        )

        assert response.status_code == 404, response.text
        assert "Secret Recipe" not in response.text
