"""Fleet rules the 2026-10-13 production run found broken (A7 matrix).

Each class drives one route end to end:
  - typed PM schedules are created, another carrier's service type is refused
  - date-based PM schedules alert on their date, never as "N miles overdue"
  - a work order cannot be completed straight from open; deleting one frees
    its DVIR defect
  - archived drivers cannot be seated (plain assign and replace_current), and
    archiving a vehicle ends its seats
  - driver auto-match commits what it reports
"""

from datetime import UTC, datetime, timedelta
from unittest.mock import AsyncMock, MagicMock, patch

import pytest
from fleetmule_core.models.driver import (
    AssignmentRole,
    AssignmentStatus,
    DriverStatus,
    VehicleAssignment,
)
from fleetmule_core.models.fleet_maintenance import (
    DVIRDefect,
    DVIRDefectCategory,
    DVIRDefectSeverity,
    DVIRDefectStatus,
    DVIRReport,
    MaintenanceServiceType,
    WorkOrder,
)
from fleetmule_core.models.user import User
from httpx import AsyncClient
from sqlalchemy.ext.asyncio import AsyncSession
from sqlmodel import select

from tests.conftest import requires_a7_core
from tests.integration.test_fleet_maintenance import (
    _add_membership,
    _make_client,
    _make_driver,
    _make_vehicle,
)
from tests.integration.test_integrations import _make_carrier, _make_integration


def _auth(token: str) -> dict:
    return {"Authorization": f"Bearer {token}"}


async def _carrier_with_unit(db: AsyncSession, user: User, usdot: str):
    tc = await _make_client(db, usdot, f"Fleet rules {usdot}")
    await _add_membership(db, user, tc)
    vehicle = await _make_vehicle(db, tc.id, f"FR-{usdot[-3:]}")
    return tc, vehicle


class TestTypedPMSchedule:
    @pytest.mark.asyncio
    async def test_create_pm_schedule_with_own_service_type_returns_200(
        self, client: AsyncClient, db: AsyncSession, admin_user: User, admin_token: str
    ):
        tc, vehicle = await _carrier_with_unit(db, admin_user, "FR100001")
        types = (
            await client.get(
                f"/api/v1/carriers/{tc.id}/maintenance/service-types",
                headers=_auth(admin_token),
            )
        ).json()

        response = await client.post(
            f"/api/v1/carriers/{tc.id}/vehicles/{vehicle.id}/pm-schedules",
            headers=_auth(admin_token),
            json={
                "service_type_id": types[0]["id"],
                "service_name": "Oil",
                "interval_miles": 25000,
            },
        )

        assert response.status_code == 200, response.text
        assert response.json()["service_type_id"] == types[0]["id"]

    @requires_a7_core
    @pytest.mark.asyncio
    async def test_create_pm_schedule_with_another_carriers_type_returns_400(
        self, client: AsyncClient, db: AsyncSession, admin_user: User, admin_token: str
    ):
        tc, vehicle = await _carrier_with_unit(db, admin_user, "FR100002")
        other = await _make_client(db, "FR100003", "Other carrier")
        foreign = MaintenanceServiceType(client_id=other.id, name="Secret type")
        await foreign.save(db)

        response = await client.post(
            f"/api/v1/carriers/{tc.id}/vehicles/{vehicle.id}/pm-schedules",
            headers=_auth(admin_token),
            json={"service_type_id": foreign.id, "service_name": "x"},
        )

        assert response.status_code == 400
        assert "not found" in response.json()["detail"]

    @pytest.mark.asyncio
    async def test_create_pm_schedule_with_blank_name_returns_422(
        self, client: AsyncClient, db: AsyncSession, admin_user: User, admin_token: str
    ):
        tc, vehicle = await _carrier_with_unit(db, admin_user, "FR100004")
        response = await client.post(
            f"/api/v1/carriers/{tc.id}/vehicles/{vehicle.id}/pm-schedules",
            headers=_auth(admin_token),
            json={"service_name": "  ", "interval_days": 0},
        )
        assert response.status_code == 422


@requires_a7_core
class TestDateBasedPMAlerts:
    @pytest.mark.asyncio
    async def test_days_only_schedule_alerts_on_its_date(
        self, client: AsyncClient, db: AsyncSession, admin_user: User, admin_token: str
    ):
        tc, vehicle = await _carrier_with_unit(db, admin_user, "FR200001")
        vehicle.odometer_miles = 400_000
        await vehicle.save(db)
        due = (datetime.now(UTC) - timedelta(days=12)).date()

        created = await client.post(
            f"/api/v1/carriers/{tc.id}/vehicles/{vehicle.id}/pm-schedules",
            headers=_auth(admin_token),
            json={
                "service_name": "Annual",
                "interval_days": 365,
                "next_due_date": due.isoformat(),
            },
        )
        assert created.status_code == 200, created.text
        assert created.json()["status"] == "overdue"

        alerts = (
            await client.get(
                f"/api/v1/carriers/{tc.id}/maintenance-alerts",
                headers=_auth(admin_token),
            )
        ).json()
        assert len(alerts) == 1
        assert alerts[0]["message"] == f"Was due {due.isoformat()} (12 days overdue)"

    @pytest.mark.asyncio
    async def test_deleting_the_schedule_removes_its_alert(
        self, client: AsyncClient, db: AsyncSession, admin_user: User, admin_token: str
    ):
        tc, vehicle = await _carrier_with_unit(db, admin_user, "FR200002")
        vehicle.odometer_miles = 100_000
        await vehicle.save(db)
        pm = (
            await client.post(
                f"/api/v1/carriers/{tc.id}/vehicles/{vehicle.id}/pm-schedules",
                headers=_auth(admin_token),
                json={"service_name": "Oil", "next_due_miles": 99_000},
            )
        ).json()

        deleted = await client.delete(
            f"/api/v1/carriers/{tc.id}/vehicles/{vehicle.id}/pm-schedules/{pm['id']}",
            headers=_auth(admin_token),
        )

        assert deleted.status_code == 204
        alerts = (
            await client.get(
                f"/api/v1/carriers/{tc.id}/maintenance-alerts",
                headers=_auth(admin_token),
            )
        ).json()
        assert alerts == []


class TestWorkOrderRules:
    @requires_a7_core
    @pytest.mark.asyncio
    async def test_complete_an_open_work_order_returns_400(
        self, client: AsyncClient, db: AsyncSession, admin_user: User, admin_token: str
    ):
        tc, vehicle = await _carrier_with_unit(db, admin_user, "FR300001")
        wo = (
            await client.post(
                f"/api/v1/carriers/{tc.id}/vehicles/{vehicle.id}/work-orders",
                headers=_auth(admin_token),
                json={"title": "Brakes"},
            )
        ).json()

        response = await client.post(
            f"/api/v1/carriers/{tc.id}/work-orders/{wo['id']}/complete",
            headers=_auth(admin_token),
        )

        assert response.status_code == 400
        assert "open to completed" in response.json()["detail"]

    @pytest.mark.asyncio
    async def test_deleting_a_work_order_frees_its_defect(
        self, client: AsyncClient, db: AsyncSession, admin_user: User, admin_token: str
    ):
        tc, vehicle = await _carrier_with_unit(db, admin_user, "FR300002")
        wo = WorkOrder(
            vehicle_id=vehicle.id,
            client_id=tc.id,
            work_order_number="WO-000001",
            title="Brakes",
        )
        await wo.save(db)
        dvir = DVIRReport(vehicle_id=vehicle.id, client_id=tc.id)
        await dvir.save(db)
        defect = DVIRDefect(
            client_id=tc.id,
            dvir_id=dvir.id,
            vehicle_id=vehicle.id,
            category=DVIRDefectCategory.brakes,
            severity=DVIRDefectSeverity.major,
            description="Air leak",
            status=DVIRDefectStatus.work_order_created,
            work_order_id=wo.id,
        )
        await defect.save(db)

        response = await client.delete(
            f"/api/v1/carriers/{tc.id}/work-orders/{wo.id}",
            headers=_auth(admin_token),
        )

        assert response.status_code == 204
        await db.refresh(defect)
        assert defect.status == DVIRDefectStatus.acknowledged
        assert defect.work_order_id is None


@requires_a7_core
class TestSeatRules:
    @pytest.mark.asyncio
    @pytest.mark.parametrize("replace_current", [False, True])
    async def test_assign_an_archived_driver_returns_400(
        self,
        client: AsyncClient,
        db: AsyncSession,
        admin_user: User,
        admin_token: str,
        replace_current: bool,
    ):
        tc, vehicle = await _carrier_with_unit(
            db, admin_user, f"FR40000{int(replace_current)}"
        )
        driver = await _make_driver(db, tc.id)
        driver.status = DriverStatus.archived
        await driver.save(db)

        response = await client.post(
            f"/api/v1/carriers/{tc.id}/vehicles/{vehicle.id}/assign",
            params={"replace_current": str(replace_current).lower()},
            headers=_auth(admin_token),
            json={"driver_id": driver.id, "role": "primary"},
        )

        assert response.status_code == 400
        assert "cannot be assigned" in response.json()["detail"]

    @pytest.mark.asyncio
    async def test_new_primary_reports_the_displaced_incumbent(
        self, client: AsyncClient, db: AsyncSession, admin_user: User, admin_token: str
    ):
        tc, vehicle = await _carrier_with_unit(db, admin_user, "FR400003")
        first = await _make_driver(db, tc.id, first_name="First")
        second = await _make_driver(db, tc.id, first_name="Second")
        for d in (first, second):
            d.status = DriverStatus.active
            await d.save(db)
        url = f"/api/v1/carriers/{tc.id}/vehicles/{vehicle.id}/assign"
        await client.post(url, headers=_auth(admin_token), json={"driver_id": first.id})

        response = await client.post(
            url, headers=_auth(admin_token), json={"driver_id": second.id}
        )

        assert response.status_code == 200, response.text
        [ended] = response.json()["ended_assignments"]
        assert ended["driver_id"] == first.id
        assert ended["ended_by_user_id"] == admin_user.id

    @pytest.mark.asyncio
    async def test_archiving_a_vehicle_ends_its_seats(
        self, client: AsyncClient, db: AsyncSession, admin_user: User, admin_token: str
    ):
        tc, vehicle = await _carrier_with_unit(db, admin_user, "FR400004")
        driver = await _make_driver(db, tc.id)
        driver.status = DriverStatus.active
        await driver.save(db)
        seat = VehicleAssignment(
            vehicle_id=vehicle.id,
            driver_id=driver.id,
            client_id=tc.id,
            role=AssignmentRole.primary,
            status=AssignmentStatus.active,
            start_date=datetime.now(UTC),
        )
        await seat.save(db)

        response = await client.post(
            f"/api/v1/carriers/{tc.id}/vehicles/{vehicle.id}/archive",
            headers=_auth(admin_token),
        )

        assert response.status_code == 200, response.text
        rows = (
            await db.exec(
                select(VehicleAssignment).where(
                    VehicleAssignment.vehicle_id == vehicle.id
                )
            )
        ).all()
        assert [r.status for r in rows] == [AssignmentStatus.ended]


class TestAutoMatchCommits:
    @pytest.mark.asyncio
    async def test_auto_match_commits_what_it_reports(
        self, client: AsyncClient, db: AsyncSession, admin_user: User, admin_token: str
    ):
        carrier = await _make_carrier(db, admin_user, usdot="1700901")
        integration = await _make_integration(db, carrier)
        result = {"matched": 1, "unmatched": 0, "unmatched_names": []}

        with (
            patch("src.api.v1.endpoints.driver_mappings.safety_event_service") as svc,
            patch(
                "src.api.v1.endpoints.driver_mappings.get_samsara_service",
                return_value=MagicMock(),
            ),
            patch.object(db, "commit", wraps=db.commit) as commit,
        ):
            svc.auto_match_drivers = AsyncMock(return_value=result)
            response = await client.post(
                f"/api/v1/carriers/{carrier.id}/integrations/"
                f"{integration.id}/driver-mappings/auto-match",
                headers=_auth(admin_token),
            )

        assert response.status_code == 200, response.text
        assert commit.await_count >= 1
