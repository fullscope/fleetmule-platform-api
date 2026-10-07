"""
Integration tests for VehiclePermit CRUD endpoints.
"""

from datetime import UTC, datetime

import pytest
from fleetmule_core.models.carrier import Carrier as Client
from fleetmule_core.models.carrier import UserClientMembership
from fleetmule_core.models.driver import Vehicle
from fleetmule_core.models.permit import PermitStatus, PermitType, VehiclePermit
from fleetmule_core.models.user import SystemRoleEnum, User
from fleetmule_core.rbac.carrier_role_service import (
    assign_carrier_role,
    auto_assign_carrier_owner,
)
from httpx import AsyncClient
from sqlmodel import select
from sqlmodel.ext.asyncio.session import AsyncSession

from src.core.security import create_access_token, get_password_hash

# ---------------------------------------------------------------------------
# Helpers
# ---------------------------------------------------------------------------


async def _create_carrier(
    db: AsyncSession,
    user: User,
    usdot: str = "7111111",
) -> Client:
    """Create a carrier and give *user* carrier_owner membership."""
    carrier = Client(
        name="Permit Test Carrier",
        usdot_number=usdot,
        driver_count=5,
        vehicle_count=3,
    )
    await carrier.save(db)
    membership = UserClientMembership(
        user_id=user.id,
        client_id=carrier.id,
        access_scope="full",
    )
    await membership.save(db)
    await auto_assign_carrier_owner(db, user=user, carrier=carrier)
    return carrier


async def _create_vehicle(
    db: AsyncSession,
    client_id: int,
    unit_number: str = "T-100",
) -> Vehicle:
    """Create and return a Vehicle fixture."""
    vehicle = Vehicle(
        client_id=client_id,
        unit_number=unit_number,
        vin="1HGCM82633A123456",
    )
    await vehicle.save(db)
    return vehicle


async def _create_permit(
    db: AsyncSession,
    client_id: int,
    vehicle_id: int,
    *,
    permit_type: PermitType = PermitType.oregon,
    status: PermitStatus = PermitStatus.pending,
    state_code: str | None = "OR",
) -> VehiclePermit:
    """Persist and return a VehiclePermit fixture."""
    permit = VehiclePermit(
        client_id=client_id,
        vehicle_id=vehicle_id,
        permit_type=permit_type,
        status=status,
        state_code=state_code,
    )
    await permit.save(db)
    return permit


def _token_for(user: User) -> str:
    from datetime import timedelta

    return create_access_token(
        token_version=0, subject=user.id, expires_delta=timedelta(hours=24)
    )


# ===========================================================================
# LIST  GET /api/v1/carriers/{client_id}/permits/
# ===========================================================================


class TestPermitListEndpoint:
    """GET /api/v1/carriers/{client_id}/permits/"""

    @pytest.mark.asyncio
    async def test_list_permits_empty(
        self,
        client: AsyncClient,
        db: AsyncSession,
        admin_user: User,
        admin_token: str,
    ):
        """Returns empty list for carrier with no permits."""
        carrier = await _create_carrier(db, admin_user, "7100001")
        response = await client.get(
            f"/api/v1/carriers/{carrier.id}/permits/",
            headers={"Authorization": f"Bearer {admin_token}"},
        )
        assert response.status_code == 200
        assert response.json()["items"] == []

    @pytest.mark.asyncio
    async def test_list_permits_returns_permits(
        self,
        client: AsyncClient,
        db: AsyncSession,
        admin_user: User,
        admin_token: str,
    ):
        """Creates a permit, verifies it appears in the list."""
        carrier = await _create_carrier(db, admin_user, "7100002")
        vehicle = await _create_vehicle(db, carrier.id, "T-200")
        await _create_permit(db, carrier.id, vehicle.id, permit_type=PermitType.oregon)

        response = await client.get(
            f"/api/v1/carriers/{carrier.id}/permits/",
            headers={"Authorization": f"Bearer {admin_token}"},
        )
        assert response.status_code == 200
        data = response.json()
        assert len(data["items"]) == 1
        assert data["items"][0]["permit_type"] == "oregon"

    @pytest.mark.asyncio
    async def test_list_permits_filter_by_status(
        self,
        client: AsyncClient,
        db: AsyncSession,
        admin_user: User,
        admin_token: str,
    ):
        """Filter with ?status=pending returns only pending permits."""
        carrier = await _create_carrier(db, admin_user, "7100003")
        vehicle = await _create_vehicle(db, carrier.id, "T-300")
        await _create_permit(db, carrier.id, vehicle.id, status=PermitStatus.pending)
        await _create_permit(
            db,
            carrier.id,
            vehicle.id,
            permit_type=PermitType.new_mexico,
            status=PermitStatus.completed,
        )

        response = await client.get(
            f"/api/v1/carriers/{carrier.id}/permits/?status=pending",
            headers={"Authorization": f"Bearer {admin_token}"},
        )
        assert response.status_code == 200
        data = response.json()
        assert len(data["items"]) == 1
        assert data["items"][0]["status"] == "pending"


# ===========================================================================
# CREATE  POST /api/v1/carriers/{client_id}/permits/vehicles/{vehicle_id}
# ===========================================================================


class TestPermitCreateEndpoint:
    """POST /api/v1/carriers/{client_id}/permits/vehicles/{vehicle_id}"""

    @pytest.mark.asyncio
    async def test_create_permit(
        self,
        client: AsyncClient,
        db: AsyncSession,
        admin_user: User,
        admin_token: str,
    ):
        """Creates a permit, verifies 201 response with correct fields."""
        carrier = await _create_carrier(db, admin_user, "7200001")
        vehicle = await _create_vehicle(db, carrier.id, "T-400")

        payload = {
            "permit_type": "oregon",
            "state_code": "OR",
            "notes": "Test permit",
        }
        response = await client.post(
            f"/api/v1/carriers/{carrier.id}/permits/vehicles/{vehicle.id}",
            headers={"Authorization": f"Bearer {admin_token}"},
            json=payload,
        )
        assert response.status_code == 201
        data = response.json()
        assert data["permit_type"] == "oregon"
        assert data["state_code"] == "OR"
        assert data["notes"] == "Test permit"
        # Non-IRP permits are auto-triggered to automation on creation
        assert data["status"] == "triggered"
        assert data["client_id"] == carrier.id
        assert data["vehicle_id"] == vehicle.id
        assert data["id"] is not None

    @pytest.mark.asyncio
    async def test_create_permit_ignores_a_vehicle_id_in_the_body(
        self,
        client: AsyncClient,
        db: AsyncSession,
        admin_user: User,
        admin_token: str,
    ):
        """A body still sending ``vehicle_id`` is accepted, and the path's is used."""
        carrier = await _create_carrier(db, admin_user, "7200005")
        vehicle = await _create_vehicle(db, carrier.id, "T-403")
        other_vehicle = await _create_vehicle(db, carrier.id, "T-404")

        response = await client.post(
            f"/api/v1/carriers/{carrier.id}/permits/vehicles/{vehicle.id}",
            headers={"Authorization": f"Bearer {admin_token}"},
            json={"vehicle_id": other_vehicle.id, "permit_type": "oregon"},
        )

        assert response.status_code == 201
        assert response.json()["vehicle_id"] == vehicle.id

    @pytest.mark.asyncio
    async def test_create_permit_requires_manage_permission(
        self,
        client: AsyncClient,
        db: AsyncSession,
        admin_user: User,
    ):
        """User with only viewer carrier role gets 403 when trying to create a permit."""
        carrier = await _create_carrier(db, admin_user, "7200002")
        vehicle = await _create_vehicle(db, carrier.id, "T-401")

        # Create a user with viewer role (has permits.view but NOT permits.manage)
        viewer_user = User(
            email="viewer_permit@example.com",
            first_name="Viewer",
            last_name="User",
            hashed_password=get_password_hash("viewer_pass"),
            role=SystemRoleEnum.user,
            is_active=True,
        )
        await viewer_user.save(db)
        membership = UserClientMembership(
            user_id=viewer_user.id,
            client_id=carrier.id,
            access_scope="full",
        )
        await membership.save(db)
        await assign_carrier_role(
            db,
            user=viewer_user,
            carrier_id=carrier.id,
            role_name="viewer",
            actor=admin_user,
        )
        viewer_token = _token_for(viewer_user)

        response = await client.post(
            f"/api/v1/carriers/{carrier.id}/permits/vehicles/{vehicle.id}",
            headers={"Authorization": f"Bearer {viewer_token}"},
            json={"vehicle_id": vehicle.id, "permit_type": "oregon"},
        )
        assert response.status_code == 403

    @pytest.mark.asyncio
    async def test_create_permit_refuses_another_carriers_vehicle(
        self,
        client: AsyncClient,
        db: AsyncSession,
        admin_user: User,
        admin_token: str,
        monkeypatch,
    ):
        """Another carrier's vehicle id is a 404, with no permit and no portal run."""
        carrier = await _create_carrier(db, admin_user, "7200003")
        other = Client(name="Other Carrier", usdot_number="7200004")
        await other.save(db)
        foreign_vehicle = await _create_vehicle(db, other.id, "T-402")

        dispatched: list = []
        import src.workers.celery_app as celery_mod

        monkeypatch.setattr(
            celery_mod.app, "send_task", lambda *a, **kw: dispatched.append(a)
        )

        response = await client.post(
            f"/api/v1/carriers/{carrier.id}/permits/vehicles/{foreign_vehicle.id}",
            headers={"Authorization": f"Bearer {admin_token}"},
            json={"permit_type": "oregon"},
        )

        assert response.status_code == 404
        assert response.json()["detail"] == "Vehicle not found"
        rows = await db.execute(
            select(VehiclePermit).where(VehiclePermit.vehicle_id == foreign_vehicle.id)
        )
        assert rows.scalars().all() == []
        assert dispatched == []

    @pytest.mark.asyncio
    async def test_create_permit_refuses_an_archived_vehicle(
        self,
        client: AsyncClient,
        db: AsyncSession,
        admin_user: User,
        admin_token: str,
        monkeypatch,
    ):
        """An archived vehicle is a 400, with no permit and no portal run."""
        carrier = await _create_carrier(db, admin_user, "7200006")
        vehicle = await _create_vehicle(db, carrier.id, "T-405")
        vehicle.archived_at = datetime.now(UTC)
        await vehicle.save(db)

        dispatched: list = []
        import src.workers.celery_app as celery_mod

        monkeypatch.setattr(
            celery_mod.app, "send_task", lambda *a, **kw: dispatched.append(a)
        )

        response = await client.post(
            f"/api/v1/carriers/{carrier.id}/permits/vehicles/{vehicle.id}",
            headers={"Authorization": f"Bearer {admin_token}"},
            json={"permit_type": "oregon"},
        )

        assert response.status_code == 400
        assert response.json()["detail"] == "Vehicle is archived"
        rows = await db.execute(
            select(VehiclePermit).where(VehiclePermit.vehicle_id == vehicle.id)
        )
        assert rows.scalars().all() == []
        assert dispatched == []


# ===========================================================================
# UPDATE  PATCH /api/v1/carriers/{client_id}/permits/{permit_id}
# ===========================================================================


class TestPermitUpdateEndpoint:
    """PATCH /api/v1/carriers/{client_id}/permits/{permit_id}"""

    @pytest.mark.asyncio
    async def test_update_permit_status(
        self,
        client: AsyncClient,
        db: AsyncSession,
        admin_user: User,
        admin_token: str,
    ):
        """PATCH to update status returns 200 with updated fields."""
        carrier = await _create_carrier(db, admin_user, "7300001")
        vehicle = await _create_vehicle(db, carrier.id, "T-500")
        permit = await _create_permit(
            db, carrier.id, vehicle.id, status=PermitStatus.pending
        )

        response = await client.patch(
            f"/api/v1/carriers/{carrier.id}/permits/{permit.id}",
            headers={"Authorization": f"Bearer {admin_token}"},
            json={"status": "completed", "permit_number": "OR-2024-00123"},
        )
        assert response.status_code == 200
        data = response.json()
        assert data["status"] == "completed"
        assert data["permit_number"] == "OR-2024-00123"

    @pytest.mark.asyncio
    async def test_update_permit_not_found(
        self,
        client: AsyncClient,
        db: AsyncSession,
        admin_user: User,
        admin_token: str,
    ):
        """PATCH on non-existent permit_id returns 404."""
        carrier = await _create_carrier(db, admin_user, "7300002")
        response = await client.patch(
            f"/api/v1/carriers/{carrier.id}/permits/99999",
            headers={"Authorization": f"Bearer {admin_token}"},
            json={"status": "completed"},
        )
        assert response.status_code == 404


# ===========================================================================
# BY VEHICLE  GET /api/v1/carriers/{client_id}/permits/vehicles/{vehicle_id}
# ===========================================================================


class TestPermitsByVehicleEndpoint:
    """GET /api/v1/carriers/{client_id}/permits/vehicles/{vehicle_id}"""

    @pytest.mark.asyncio
    async def test_list_permits_by_vehicle(
        self,
        client: AsyncClient,
        db: AsyncSession,
        admin_user: User,
        admin_token: str,
    ):
        """Creates permits for 2 vehicles, verifies correct filtering by vehicle."""
        carrier = await _create_carrier(db, admin_user, "7400001")
        vehicle_a = await _create_vehicle(db, carrier.id, "T-600")
        vehicle_b = await _create_vehicle(db, carrier.id, "T-601")

        # Create 2 permits for vehicle A, 1 for vehicle B
        await _create_permit(
            db, carrier.id, vehicle_a.id, permit_type=PermitType.oregon
        )
        await _create_permit(
            db, carrier.id, vehicle_a.id, permit_type=PermitType.new_mexico
        )
        await _create_permit(
            db, carrier.id, vehicle_b.id, permit_type=PermitType.new_york
        )

        response = await client.get(
            f"/api/v1/carriers/{carrier.id}/permits/vehicles/{vehicle_a.id}",
            headers={"Authorization": f"Bearer {admin_token}"},
        )
        assert response.status_code == 200
        data = response.json()
        assert len(data["items"]) == 2
        types = {p["permit_type"] for p in data["items"]}
        assert types == {"oregon", "new_mexico"}

        # vehicle B should have exactly 1
        response_b = await client.get(
            f"/api/v1/carriers/{carrier.id}/permits/vehicles/{vehicle_b.id}",
            headers={"Authorization": f"Bearer {admin_token}"},
        )
        assert response_b.status_code == 200
        assert len(response_b.json()["items"]) == 1
        assert response_b.json()["items"][0]["permit_type"] == "new_york"


# ===========================================================================
# FAILED  GET /api/v1/carriers/{client_id}/permits/failed
# ===========================================================================


class TestListFailedPermits:
    """GET /api/v1/carriers/{client_id}/permits/failed"""

    @pytest.mark.asyncio
    async def test_list_failed_permits_empty(
        self,
        client: AsyncClient,
        db: AsyncSession,
        admin_user: User,
        admin_token: str,
    ):
        """Returns empty list when carrier has no failed permits."""
        carrier = await _create_carrier(db, admin_user, "8100001")
        vehicle = await _create_vehicle(db, carrier.id, "T-800")
        await _create_permit(db, carrier.id, vehicle.id, status=PermitStatus.pending)
        await _create_permit(db, carrier.id, vehicle.id, status=PermitStatus.completed)

        response = await client.get(
            f"/api/v1/carriers/{carrier.id}/permits/failed",
            headers={"Authorization": f"Bearer {admin_token}"},
        )
        assert response.status_code == 200
        assert response.json()["items"] == []

    @pytest.mark.asyncio
    async def test_list_failed_permits_returns_only_failed(
        self,
        client: AsyncClient,
        db: AsyncSession,
        admin_user: User,
        admin_token: str,
    ):
        """Creates permits with different statuses; only failed ones are returned."""
        carrier = await _create_carrier(db, admin_user, "8100002")
        vehicle = await _create_vehicle(db, carrier.id, "T-801")

        failed_a = await _create_permit(
            db,
            carrier.id,
            vehicle.id,
            permit_type=PermitType.oregon,
            status=PermitStatus.failed,
        )
        failed_b = await _create_permit(
            db,
            carrier.id,
            vehicle.id,
            permit_type=PermitType.new_mexico,
            status=PermitStatus.failed,
        )
        await _create_permit(
            db,
            carrier.id,
            vehicle.id,
            permit_type=PermitType.new_york,
            status=PermitStatus.completed,
        )
        await _create_permit(
            db,
            carrier.id,
            vehicle.id,
            permit_type=PermitType.oregon,
            status=PermitStatus.pending,
        )

        response = await client.get(
            f"/api/v1/carriers/{carrier.id}/permits/failed",
            headers={"Authorization": f"Bearer {admin_token}"},
        )
        assert response.status_code == 200
        data = response.json()
        assert len(data["items"]) == 2
        returned_ids = {item["id"] for item in data["items"]}
        assert returned_ids == {failed_a.id, failed_b.id}
        for item in data["items"]:
            assert item["status"] == "failed"


# ===========================================================================
# RETRY  POST /api/v1/carriers/{client_id}/permits/{permit_id}/retry
# ===========================================================================


class TestRetryPermit:
    """POST /api/v1/carriers/{client_id}/permits/{permit_id}/retry"""

    @pytest.mark.asyncio
    async def test_retry_failed_permit(
        self,
        client: AsyncClient,
        db: AsyncSession,
        admin_user: User,
        admin_token: str,
        monkeypatch,
    ):
        """Retrying a failed permit changes its status to triggered."""
        carrier = await _create_carrier(db, admin_user, "8200001")
        vehicle = await _create_vehicle(db, carrier.id, "T-900")
        permit = await _create_permit(
            db, carrier.id, vehicle.id, status=PermitStatus.failed
        )
        # Patch celery send_task to avoid real dispatch
        dispatched: list = []

        def fake_send_task(name, args=None, **kwargs):
            dispatched.append({"name": name, "args": args})

        import src.workers.celery_app as celery_mod

        monkeypatch.setattr(celery_mod.app, "send_task", fake_send_task)

        response = await client.post(
            f"/api/v1/carriers/{carrier.id}/permits/{permit.id}/retry",
            headers={"Authorization": f"Bearer {admin_token}"},
        )
        assert response.status_code == 200
        data = response.json()
        assert data["status"] == "triggered"
        assert data["error_message"] is None
        assert data["id"] == permit.id

        # Verify Celery task was dispatched
        assert len(dispatched) == 1
        assert "permit_automation" in dispatched[0]["name"]
        assert dispatched[0]["args"] == [permit.id]

    @pytest.mark.asyncio
    async def test_retry_non_failed_permit_returns_400(
        self,
        client: AsyncClient,
        db: AsyncSession,
        admin_user: User,
        admin_token: str,
    ):
        """Retrying a permit that is not failed returns HTTP 400."""
        carrier = await _create_carrier(db, admin_user, "8200002")
        vehicle = await _create_vehicle(db, carrier.id, "T-901")
        permit = await _create_permit(
            db, carrier.id, vehicle.id, status=PermitStatus.pending
        )

        response = await client.post(
            f"/api/v1/carriers/{carrier.id}/permits/{permit.id}/retry",
            headers={"Authorization": f"Bearer {admin_token}"},
        )
        assert response.status_code == 400
        assert "Only failed permits can be retried" in response.json()["detail"]


# ===========================================================================
# SUMMARY  GET /api/v1/carriers/{client_id}/permits/summary
# ===========================================================================


class TestPermitsSummary:
    """GET /api/v1/carriers/{client_id}/permits/summary"""

    def test_summary_has_a_field_for_every_status(self):
        """A status with no field is counted by the query, then dropped.

        The totals then silently disagree with the permit list, which is how
        `synced` went unreported. Adding a PermitStatus member means adding a
        field here.
        """
        from fleetmule_core.models.permit import PermitStatus

        from src.schemas.permit import PermitsSummary

        assert {s.value for s in PermitStatus} == set(PermitsSummary.model_fields)

    @pytest.mark.asyncio
    async def test_permits_summary_empty(
        self,
        client: AsyncClient,
        db: AsyncSession,
        admin_user: User,
        admin_token: str,
    ):
        """Returns all-zero summary when carrier has no permits."""
        carrier = await _create_carrier(db, admin_user, "8300001")

        response = await client.get(
            f"/api/v1/carriers/{carrier.id}/permits/summary",
            headers={"Authorization": f"Bearer {admin_token}"},
        )
        assert response.status_code == 200
        data = response.json()
        assert data["pending"] == 0
        assert data["triggered"] == 0
        assert data["in_progress"] == 0
        assert data["completed"] == 0
        assert data["failed"] == 0
        assert data["expired"] == 0

    @pytest.mark.asyncio
    async def test_permits_summary_counts_by_status(
        self,
        client: AsyncClient,
        db: AsyncSession,
        admin_user: User,
        admin_token: str,
    ):
        """Creates permits with different statuses and verifies the summary counts."""
        carrier = await _create_carrier(db, admin_user, "8300002")
        vehicle = await _create_vehicle(db, carrier.id, "T-1000")

        # Create permits: 2 pending, 1 failed, 1 completed, 1 triggered
        await _create_permit(
            db,
            carrier.id,
            vehicle.id,
            permit_type=PermitType.oregon,
            status=PermitStatus.pending,
        )
        await _create_permit(
            db,
            carrier.id,
            vehicle.id,
            permit_type=PermitType.new_mexico,
            status=PermitStatus.pending,
        )
        await _create_permit(
            db,
            carrier.id,
            vehicle.id,
            permit_type=PermitType.new_york,
            status=PermitStatus.failed,
        )
        await _create_permit(
            db,
            carrier.id,
            vehicle.id,
            permit_type=PermitType.oregon,
            status=PermitStatus.completed,
        )
        await _create_permit(
            db,
            carrier.id,
            vehicle.id,
            permit_type=PermitType.new_mexico,
            status=PermitStatus.triggered,
        )

        response = await client.get(
            f"/api/v1/carriers/{carrier.id}/permits/summary",
            headers={"Authorization": f"Bearer {admin_token}"},
        )
        assert response.status_code == 200
        data = response.json()
        assert data["pending"] == 2
        assert data["failed"] == 1
        assert data["completed"] == 1
        assert data["triggered"] == 1
        assert data["in_progress"] == 0
        assert data["expired"] == 0
