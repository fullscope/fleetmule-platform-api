"""
Integration tests for permit renewal endpoints.
"""

from datetime import UTC, datetime, timedelta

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
from sqlmodel.ext.asyncio.session import AsyncSession

from src.core.security import create_access_token, get_password_hash

# ---------------------------------------------------------------------------
# Helpers
# ---------------------------------------------------------------------------


async def _create_carrier(
    db: AsyncSession,
    user: User,
    usdot: str = "9111111",
) -> Client:
    """Create a carrier and give *user* carrier_owner membership."""
    carrier = Client(
        name="Renewal Test Carrier",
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
    unit_number: str = "R-100",
) -> Vehicle:
    """Create and return a Vehicle fixture."""
    vehicle = Vehicle(
        client_id=client_id,
        unit_number=unit_number,
        vin="1RENEWAL2633A12345",
    )
    await vehicle.save(db)
    return vehicle


async def _create_permit(
    db: AsyncSession,
    client_id: int,
    vehicle_id: int,
    *,
    permit_type: PermitType = PermitType.oregon,
    status: PermitStatus = PermitStatus.completed,
    renewal_due_at: datetime | None = None,
    auto_renew: bool = False,
    state_code: str | None = "OR",
) -> VehiclePermit:
    """Persist and return a VehiclePermit fixture."""
    permit = VehiclePermit(
        client_id=client_id,
        vehicle_id=vehicle_id,
        permit_type=permit_type,
        status=status,
        state_code=state_code,
        renewal_due_at=renewal_due_at,
        auto_renew=auto_renew,
    )
    await permit.save(db)
    return permit


async def _create_viewer_user(
    db: AsyncSession,
    carrier: Client,
    actor: User,
    email: str = "viewer_renewal@example.com",
) -> tuple[User, str]:
    """Create a viewer-role user on the carrier. Returns (user, token)."""
    viewer = User(
        email=email,
        first_name="Viewer",
        last_name="User",
        hashed_password=get_password_hash("viewer_pass"),
        role=SystemRoleEnum.user,
        is_active=True,
    )
    await viewer.save(db)
    membership = UserClientMembership(
        user_id=viewer.id,
        client_id=carrier.id,
        access_scope="full",
    )
    await membership.save(db)
    await assign_carrier_role(
        db,
        user=viewer,
        carrier_id=carrier.id,
        role_name="viewer",
        actor=actor,
    )
    token = create_access_token(subject=viewer.id, expires_delta=timedelta(hours=24))
    return viewer, token


# ===========================================================================
# GET /upcoming-renewals
# ===========================================================================


class TestListUpcomingRenewals:
    """GET /api/v1/carriers/{client_id}/permits/upcoming-renewals"""

    @pytest.mark.asyncio
    async def test_list_upcoming_renewals_returns_permits_within_window(
        self,
        client: AsyncClient,
        db: AsyncSession,
        admin_user: User,
        admin_token: str,
    ):
        """Returns permits whose renewal_due_at is within 30 days."""
        carrier = await _create_carrier(db, admin_user, "9100001")
        vehicle = await _create_vehicle(db, carrier.id, "R-200")

        permit = await _create_permit(
            db,
            carrier.id,
            vehicle.id,
            renewal_due_at=datetime.now(UTC) + timedelta(days=10),
            status=PermitStatus.completed,
        )

        response = await client.get(
            f"/api/v1/carriers/{carrier.id}/permits/upcoming-renewals",
            headers={"Authorization": f"Bearer {admin_token}"},
        )
        assert response.status_code == 200
        data = response.json()
        assert isinstance(data, list)
        ids = [p["id"] for p in data]
        assert permit.id in ids

    @pytest.mark.asyncio
    async def test_list_upcoming_renewals_excludes_permits_outside_window(
        self,
        client: AsyncClient,
        db: AsyncSession,
        admin_user: User,
        admin_token: str,
    ):
        """Permits due more than days_ahead in the future are not returned."""
        carrier = await _create_carrier(db, admin_user, "9100002")
        vehicle = await _create_vehicle(db, carrier.id, "R-201")

        far_permit = await _create_permit(
            db,
            carrier.id,
            vehicle.id,
            renewal_due_at=datetime.now(UTC) + timedelta(days=60),
            status=PermitStatus.completed,
        )

        response = await client.get(
            f"/api/v1/carriers/{carrier.id}/permits/upcoming-renewals",
            headers={"Authorization": f"Bearer {admin_token}"},
        )
        assert response.status_code == 200
        ids = [p["id"] for p in response.json()]
        assert far_permit.id not in ids

    @pytest.mark.asyncio
    async def test_list_upcoming_renewals_respects_custom_days_ahead(
        self,
        client: AsyncClient,
        db: AsyncSession,
        admin_user: User,
        admin_token: str,
    ):
        """?days_ahead param changes the window for filtering."""
        carrier = await _create_carrier(db, admin_user, "9100003")
        vehicle = await _create_vehicle(db, carrier.id, "R-202")

        # Due in 5 days — within 7-day window but within 30-day default
        near_permit = await _create_permit(
            db,
            carrier.id,
            vehicle.id,
            renewal_due_at=datetime.now(UTC) + timedelta(days=5),
            status=PermitStatus.completed,
        )
        # Due in 20 days — outside 7-day window
        far_permit = await _create_permit(
            db,
            carrier.id,
            vehicle.id,
            permit_type=PermitType.new_mexico,
            renewal_due_at=datetime.now(UTC) + timedelta(days=20),
            status=PermitStatus.completed,
        )

        response = await client.get(
            f"/api/v1/carriers/{carrier.id}/permits/upcoming-renewals?days_ahead=7",
            headers={"Authorization": f"Bearer {admin_token}"},
        )
        assert response.status_code == 200
        ids = [p["id"] for p in response.json()]
        assert near_permit.id in ids
        assert far_permit.id not in ids

    @pytest.mark.asyncio
    async def test_list_upcoming_renewals_viewer_can_read(
        self,
        client: AsyncClient,
        db: AsyncSession,
        admin_user: User,
        admin_token: str,
    ):
        """A viewer-role user has permits.view and must receive 200."""
        carrier = await _create_carrier(db, admin_user, "9100004")
        _viewer, viewer_token = await _create_viewer_user(
            db, carrier, admin_user, email="viewer_renew_read@example.com"
        )

        response = await client.get(
            f"/api/v1/carriers/{carrier.id}/permits/upcoming-renewals",
            headers={"Authorization": f"Bearer {viewer_token}"},
        )
        assert response.status_code == 200

    @pytest.mark.asyncio
    async def test_list_upcoming_renewals_empty_when_no_permits_due(
        self,
        client: AsyncClient,
        db: AsyncSession,
        admin_user: User,
        admin_token: str,
    ):
        """Returns empty list when carrier has no permits due for renewal."""
        carrier = await _create_carrier(db, admin_user, "9100005")

        response = await client.get(
            f"/api/v1/carriers/{carrier.id}/permits/upcoming-renewals",
            headers={"Authorization": f"Bearer {admin_token}"},
        )
        assert response.status_code == 200
        assert response.json() == []


# ===========================================================================
# POST /{permit_id}/renew
# ===========================================================================


class TestRenewPermit:
    """POST /api/v1/carriers/{client_id}/permits/{permit_id}/renew"""

    @pytest.mark.asyncio
    async def test_renew_permit_creates_new_permit(
        self,
        client: AsyncClient,
        db: AsyncSession,
        admin_user: User,
        admin_token: str,
        monkeypatch,
    ):
        """Renewing a completed permit creates a new triggered permit."""
        carrier = await _create_carrier(db, admin_user, "9200001")
        vehicle = await _create_vehicle(db, carrier.id, "R-300")
        permit = await _create_permit(
            db, carrier.id, vehicle.id, status=PermitStatus.completed
        )

        dispatched: list = []

        def fake_send_task(name, args=None, queue=None, **kwargs):
            dispatched.append({"name": name, "args": args})

        import src.workers.celery_app as celery_mod

        monkeypatch.setattr(celery_mod.app, "send_task", fake_send_task)

        response = await client.post(
            f"/api/v1/carriers/{carrier.id}/permits/{permit.id}/renew",
            headers={"Authorization": f"Bearer {admin_token}"},
        )
        assert response.status_code == 202
        data = response.json()
        assert data["status"] == "triggered"
        assert data["renewed_from_id"] == permit.id
        assert data["id"] != permit.id
        assert data["permit_type"] == permit.permit_type
        assert data["client_id"] == carrier.id

    @pytest.mark.asyncio
    async def test_renew_permit_dispatches_celery_task(
        self,
        client: AsyncClient,
        db: AsyncSession,
        admin_user: User,
        admin_token: str,
        monkeypatch,
    ):
        """POST /renew must dispatch run_permit_automation for the new permit."""
        carrier = await _create_carrier(db, admin_user, "9200002")
        vehicle = await _create_vehicle(db, carrier.id, "R-301")
        permit = await _create_permit(
            db, carrier.id, vehicle.id, status=PermitStatus.completed
        )

        dispatched: list = []

        def fake_send_task(name, args=None, queue=None, **kwargs):
            dispatched.append({"name": name, "args": args})

        import src.workers.celery_app as celery_mod

        monkeypatch.setattr(celery_mod.app, "send_task", fake_send_task)

        response = await client.post(
            f"/api/v1/carriers/{carrier.id}/permits/{permit.id}/renew",
            headers={"Authorization": f"Bearer {admin_token}"},
        )
        assert response.status_code == 202
        new_permit_id = response.json()["id"]

        assert len(dispatched) == 1
        assert "permit_automation" in dispatched[0]["name"]
        assert dispatched[0]["args"] == [new_permit_id]

    @pytest.mark.asyncio
    async def test_renew_permit_works_for_expired_permits(
        self,
        client: AsyncClient,
        db: AsyncSession,
        admin_user: User,
        admin_token: str,
        monkeypatch,
    ):
        """Expired permits can also be renewed (status=expired is valid)."""
        carrier = await _create_carrier(db, admin_user, "9200003")
        vehicle = await _create_vehicle(db, carrier.id, "R-302")
        permit = await _create_permit(
            db, carrier.id, vehicle.id, status=PermitStatus.expired
        )

        def fake_send_task(name, args=None, queue=None, **kwargs):
            pass

        import src.workers.celery_app as celery_mod

        monkeypatch.setattr(celery_mod.app, "send_task", fake_send_task)

        response = await client.post(
            f"/api/v1/carriers/{carrier.id}/permits/{permit.id}/renew",
            headers={"Authorization": f"Bearer {admin_token}"},
        )
        assert response.status_code == 202

    @pytest.mark.asyncio
    async def test_renew_permit_403_for_viewer(
        self,
        client: AsyncClient,
        db: AsyncSession,
        admin_user: User,
        admin_token: str,
    ):
        """A viewer-role user does not have permits.manage — must get 403."""
        carrier = await _create_carrier(db, admin_user, "9200004")
        vehicle = await _create_vehicle(db, carrier.id, "R-303")
        permit = await _create_permit(
            db, carrier.id, vehicle.id, status=PermitStatus.completed
        )
        _viewer, viewer_token = await _create_viewer_user(
            db, carrier, admin_user, email="viewer_renew_403@example.com"
        )

        response = await client.post(
            f"/api/v1/carriers/{carrier.id}/permits/{permit.id}/renew",
            headers={"Authorization": f"Bearer {viewer_token}"},
        )
        assert response.status_code == 403

    @pytest.mark.asyncio
    async def test_renew_permit_404_for_nonexistent_permit(
        self,
        client: AsyncClient,
        db: AsyncSession,
        admin_user: User,
        admin_token: str,
    ):
        """POST /renew on a non-existent permit_id returns 404."""
        carrier = await _create_carrier(db, admin_user, "9200005")

        response = await client.post(
            f"/api/v1/carriers/{carrier.id}/permits/99999/renew",
            headers={"Authorization": f"Bearer {admin_token}"},
        )
        assert response.status_code == 404

    @pytest.mark.asyncio
    async def test_renew_permit_400_for_pending_permit(
        self,
        client: AsyncClient,
        db: AsyncSession,
        admin_user: User,
        admin_token: str,
    ):
        """Renewing a pending permit (not completed/expired) returns 400."""
        carrier = await _create_carrier(db, admin_user, "9200006")
        vehicle = await _create_vehicle(db, carrier.id, "R-304")
        permit = await _create_permit(
            db, carrier.id, vehicle.id, status=PermitStatus.pending
        )

        response = await client.post(
            f"/api/v1/carriers/{carrier.id}/permits/{permit.id}/renew",
            headers={"Authorization": f"Bearer {admin_token}"},
        )
        assert response.status_code == 400
        assert "completed or expired" in response.json()["detail"]


# ===========================================================================
# PATCH /{permit_id} — toggle auto_renew
# ===========================================================================


class TestPatchPermitAutoRenew:
    """PATCH /api/v1/carriers/{client_id}/permits/{permit_id} — auto_renew field"""

    @pytest.mark.asyncio
    async def test_patch_permit_can_enable_auto_renew(
        self,
        client: AsyncClient,
        db: AsyncSession,
        admin_user: User,
        admin_token: str,
    ):
        """PATCH with auto_renew=True persists the toggle."""
        carrier = await _create_carrier(db, admin_user, "9300001")
        vehicle = await _create_vehicle(db, carrier.id, "R-400")
        permit = await _create_permit(
            db, carrier.id, vehicle.id, auto_renew=False
        )

        response = await client.patch(
            f"/api/v1/carriers/{carrier.id}/permits/{permit.id}",
            headers={"Authorization": f"Bearer {admin_token}"},
            json={"auto_renew": True},
        )
        assert response.status_code == 200
        assert response.json()["auto_renew"] is True

    @pytest.mark.asyncio
    async def test_patch_permit_can_disable_auto_renew(
        self,
        client: AsyncClient,
        db: AsyncSession,
        admin_user: User,
        admin_token: str,
    ):
        """PATCH with auto_renew=False persists the toggle."""
        carrier = await _create_carrier(db, admin_user, "9300002")
        vehicle = await _create_vehicle(db, carrier.id, "R-401")
        permit = await _create_permit(
            db, carrier.id, vehicle.id, auto_renew=True
        )

        response = await client.patch(
            f"/api/v1/carriers/{carrier.id}/permits/{permit.id}",
            headers={"Authorization": f"Bearer {admin_token}"},
            json={"auto_renew": False},
        )
        assert response.status_code == 200
        assert response.json()["auto_renew"] is False

    @pytest.mark.asyncio
    async def test_patch_permit_auto_renew_returned_in_read_schema(
        self,
        client: AsyncClient,
        db: AsyncSession,
        admin_user: User,
        admin_token: str,
    ):
        """VehiclePermitRead must include auto_renew, renewed_from_id, renewal_triggered_at."""
        carrier = await _create_carrier(db, admin_user, "9300003")
        vehicle = await _create_vehicle(db, carrier.id, "R-402")
        permit = await _create_permit(db, carrier.id, vehicle.id)

        response = await client.get(
            f"/api/v1/carriers/{carrier.id}/permits/",
            headers={"Authorization": f"Bearer {admin_token}"},
        )
        assert response.status_code == 200
        items = response.json()["items"]
        assert len(items) >= 1
        item = next(p for p in items if p["id"] == permit.id)
        assert "auto_renew" in item
        assert "renewed_from_id" in item
        assert "renewal_triggered_at" in item
