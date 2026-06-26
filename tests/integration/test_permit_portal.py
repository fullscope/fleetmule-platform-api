"""
Integration tests for portal interaction endpoints.

Covers portal metadata, carrier permit config CRUD, portal action dispatching,
and permission gates.
"""

from __future__ import annotations

import pytest
from fleetmule_core.models.carrier import Carrier as Client
from fleetmule_core.models.carrier import UserClientMembership
from fleetmule_core.models.carrier_permit_config import CarrierPermitConfig
from fleetmule_core.models.credential import ClientCredential
from fleetmule_core.models.driver import Vehicle
from fleetmule_core.models.permit import PermitType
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
    usdot: str = "9100000",
) -> Client:
    """Create a carrier and give *user* carrier_owner membership."""
    carrier = Client(
        name="Portal Test Carrier",
        usdot_number=usdot,
        driver_count=0,
        vehicle_count=0,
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


async def _create_fleet_manager(
    db: AsyncSession,
    carrier: Client,
    actor: User,
    email: str = "fleet_mgr@example.com",
) -> tuple[User, str]:
    """Create a fleet_manager user for the given carrier.

    fleet_manager has permits.view + permits.manage but NOT permits.credentials.
    """
    user = User(
        email=email,
        first_name="Fleet",
        last_name="Manager",
        hashed_password=get_password_hash("fleet_pass_123"),
        role=SystemRoleEnum.user,
        is_active=True,
    )
    await user.save(db)
    membership = UserClientMembership(
        user_id=user.id,
        client_id=carrier.id,
        access_scope="full",
    )
    await membership.save(db)
    await assign_carrier_role(
        db, user=user, carrier_id=carrier.id, role_name="fleet_manager", actor=actor
    )
    from datetime import timedelta

    token = create_access_token(subject=user.id, expires_delta=timedelta(hours=24))
    return user, token


async def _create_viewer(
    db: AsyncSession,
    carrier: Client,
    actor: User,
    email: str = "viewer@example.com",
) -> tuple[User, str]:
    """Create a viewer user — has permits.view only (no manage, no credentials)."""
    user = User(
        email=email,
        first_name="Viewer",
        last_name="User",
        hashed_password=get_password_hash("viewer_pass_123"),
        role=SystemRoleEnum.user,
        is_active=True,
    )
    await user.save(db)
    membership = UserClientMembership(
        user_id=user.id,
        client_id=carrier.id,
        access_scope="full",
    )
    await membership.save(db)
    await assign_carrier_role(
        db, user=user, carrier_id=carrier.id, role_name="viewer", actor=actor
    )
    from datetime import timedelta

    token = create_access_token(subject=user.id, expires_delta=timedelta(hours=24))
    return user, token


# ===========================================================================
# GET /portals — list all portals
# ===========================================================================


class TestListPortalsEndpoint:
    """GET /api/v1/carriers/{client_id}/permits/portals"""

    @pytest.mark.asyncio
    async def test_list_portals_returns_all(
        self,
        client: AsyncClient,
        db: AsyncSession,
        admin_user: User,
        admin_token: str,
    ):
        """Returns a list containing at least Kentucky and Oregon portals."""
        carrier = await _create_carrier(db, admin_user, "9100001")
        response = await client.get(
            f"/api/v1/carriers/{carrier.id}/permits/portals",
            headers={"Authorization": f"Bearer {admin_token}"},
        )
        assert response.status_code == 200
        data = response.json()
        assert isinstance(data, list)
        assert len(data) >= 2

        permit_types = [p["permit_type"] for p in data]
        assert "kentucky" in permit_types
        assert "oregon" in permit_types

    @pytest.mark.asyncio
    async def test_list_portals_kentucky_has_capabilities(
        self,
        client: AsyncClient,
        db: AsyncSession,
        admin_user: User,
        admin_token: str,
    ):
        """Kentucky portal is investigated and has sync_inventory capability."""
        carrier = await _create_carrier(db, admin_user, "9100002")
        response = await client.get(
            f"/api/v1/carriers/{carrier.id}/permits/portals",
            headers={"Authorization": f"Bearer {admin_token}"},
        )
        assert response.status_code == 200
        data = response.json()
        kentucky = next((p for p in data if p["permit_type"] == "kentucky"), None)
        assert kentucky is not None
        assert kentucky["investigated"] is True
        assert "sync_inventory" in kentucky["capabilities"]
        assert "list_vehicles" in kentucky["capabilities"]
        assert kentucky["access_mode"] == "hybrid"

    @pytest.mark.asyncio
    async def test_list_portals_requires_auth(
        self,
        client: AsyncClient,
        db: AsyncSession,
        admin_user: User,
    ):
        """Unauthenticated request returns 401."""
        carrier = await _create_carrier(db, admin_user, "9100003")
        response = await client.get(
            f"/api/v1/carriers/{carrier.id}/permits/portals",
        )
        assert response.status_code == 401

    @pytest.mark.asyncio
    async def test_list_portals_viewer_can_access(
        self,
        client: AsyncClient,
        db: AsyncSession,
        admin_user: User,
        admin_token: str,
    ):
        """viewer role has permits.view — can access portals list."""
        carrier = await _create_carrier(db, admin_user, "9100004")
        _viewer, viewer_token = await _create_viewer(
            db, carrier, admin_user, "viewer_portals@example.com"
        )
        response = await client.get(
            f"/api/v1/carriers/{carrier.id}/permits/portals",
            headers={"Authorization": f"Bearer {viewer_token}"},
        )
        assert response.status_code == 200


# ===========================================================================
# GET /portals/{permit_type}/capabilities — single portal capabilities
# ===========================================================================


class TestGetPortalCapabilitiesEndpoint:
    """GET /api/v1/carriers/{client_id}/permits/portals/{permit_type}/capabilities"""

    @pytest.mark.asyncio
    async def test_get_kentucky_capabilities(
        self,
        client: AsyncClient,
        db: AsyncSession,
        admin_user: User,
        admin_token: str,
    ):
        """Returns Kentucky portal info with full capability list."""
        carrier = await _create_carrier(db, admin_user, "9200001")
        response = await client.get(
            f"/api/v1/carriers/{carrier.id}/permits/portals/kentucky/capabilities",
            headers={"Authorization": f"Bearer {admin_token}"},
        )
        assert response.status_code == 200
        data = response.json()
        assert data["permit_type"] == "kentucky"
        assert data["name"] == "Kentucky KYU"
        assert data["investigated"] is True
        assert "sync_inventory" in data["capabilities"]
        assert "add_vehicle" in data["capabilities"]
        assert "remove_vehicle" in data["capabilities"]
        assert "export_csv" in data["capabilities"]
        assert "export_pdf" in data["capabilities"]

    @pytest.mark.asyncio
    async def test_get_oregon_capabilities(
        self,
        client: AsyncClient,
        db: AsyncSession,
        admin_user: User,
        admin_token: str,
    ):
        """Oregon is investigated — returns its capabilities."""
        carrier = await _create_carrier(db, admin_user, "9200002")
        response = await client.get(
            f"/api/v1/carriers/{carrier.id}/permits/portals/oregon/capabilities",
            headers={"Authorization": f"Bearer {admin_token}"},
        )
        assert response.status_code == 200
        data = response.json()
        assert data["permit_type"] == "oregon"
        assert data["investigated"] is True
        assert set(data["capabilities"]) == {
            "authenticate",
            "add_vehicle",
            "list_vehicles",
            "get_document",
        }

    @pytest.mark.asyncio
    async def test_get_capabilities_requires_permits_view(
        self,
        client: AsyncClient,
        db: AsyncSession,
        admin_user: User,
        admin_token: str,
    ):
        """A user without carrier membership gets 403/404 (no access to carrier)."""
        carrier = await _create_carrier(db, admin_user, "9200003")

        # Create user with no carrier membership
        no_access_user = User(
            email="no_access_portal@example.com",
            first_name="No",
            last_name="Access",
            hashed_password=get_password_hash("no_pass"),
            role=SystemRoleEnum.user,
            is_active=True,
        )
        await no_access_user.save(db)
        from datetime import timedelta

        no_access_token = create_access_token(
            subject=no_access_user.id, expires_delta=timedelta(hours=24)
        )

        response = await client.get(
            f"/api/v1/carriers/{carrier.id}/permits/portals/kentucky/capabilities",
            headers={"Authorization": f"Bearer {no_access_token}"},
        )
        # No carrier membership → ClientDep raises 403 or 404
        assert response.status_code in (403, 404)


# ===========================================================================
# GET /config — list permit configs
# ===========================================================================


class TestListPermitConfigsEndpoint:
    """GET /api/v1/carriers/{client_id}/permits/config"""

    @pytest.mark.asyncio
    async def test_list_configs_empty(
        self,
        client: AsyncClient,
        db: AsyncSession,
        admin_user: User,
        admin_token: str,
    ):
        """Returns empty list when carrier has no permit configs."""
        carrier = await _create_carrier(db, admin_user, "9300001")
        response = await client.get(
            f"/api/v1/carriers/{carrier.id}/permits/config",
            headers={"Authorization": f"Bearer {admin_token}"},
        )
        assert response.status_code == 200
        assert response.json() == []

    @pytest.mark.asyncio
    async def test_list_configs_returns_configs(
        self,
        client: AsyncClient,
        db: AsyncSession,
        admin_user: User,
        admin_token: str,
    ):
        """Returns configs for this carrier only."""
        carrier = await _create_carrier(db, admin_user, "9300002")
        config = CarrierPermitConfig(
            client_id=carrier.id,
            permit_type=PermitType.kentucky,
            is_active=True,
            auto_sync=False,
            sync_interval_minutes=60,
            config_data={},
        )
        await config.save(db)

        response = await client.get(
            f"/api/v1/carriers/{carrier.id}/permits/config",
            headers={"Authorization": f"Bearer {admin_token}"},
        )
        assert response.status_code == 200
        data = response.json()
        assert len(data) == 1
        assert data[0]["permit_type"] == "kentucky"
        assert data[0]["client_id"] == carrier.id

    @pytest.mark.asyncio
    async def test_list_configs_requires_credentials_permission(
        self,
        client: AsyncClient,
        db: AsyncSession,
        admin_user: User,
        admin_token: str,
    ):
        """fleet_manager has no permits.credentials → 403 on GET /config."""
        carrier = await _create_carrier(db, admin_user, "9300003")
        _fm, fm_token = await _create_fleet_manager(
            db, carrier, admin_user, "fm_cfg_list@example.com"
        )
        response = await client.get(
            f"/api/v1/carriers/{carrier.id}/permits/config",
            headers={"Authorization": f"Bearer {fm_token}"},
        )
        assert response.status_code == 403


# ===========================================================================
# POST /config — create permit config
# ===========================================================================


class TestCreatePermitConfigEndpoint:
    """POST /api/v1/carriers/{client_id}/permits/config"""

    @pytest.mark.asyncio
    async def test_create_config_success(
        self,
        client: AsyncClient,
        db: AsyncSession,
        admin_user: User,
        admin_token: str,
    ):
        """Creates a CarrierPermitConfig, returns 201 with correct fields."""
        carrier = await _create_carrier(db, admin_user, "9400001")
        payload = {
            "permit_type": "kentucky",
            "is_active": True,
            "auto_sync": True,
            "sync_interval_minutes": 120,
            "config_data": {"kyu": "741231"},
        }
        response = await client.post(
            f"/api/v1/carriers/{carrier.id}/permits/config",
            headers={"Authorization": f"Bearer {admin_token}"},
            json=payload,
        )
        assert response.status_code == 201
        data = response.json()
        assert data["permit_type"] == "kentucky"
        assert data["client_id"] == carrier.id
        assert data["is_active"] is True
        assert data["auto_sync"] is True
        assert data["sync_interval_minutes"] == 120
        assert data["config_data"] == {"kyu": "741231"}
        assert data["id"] is not None

    @pytest.mark.asyncio
    async def test_create_config_duplicate_returns_409(
        self,
        client: AsyncClient,
        db: AsyncSession,
        admin_user: User,
        admin_token: str,
    ):
        """Creating a duplicate (same carrier + permit_type) returns 409."""
        carrier = await _create_carrier(db, admin_user, "9400002")
        payload = {"permit_type": "kentucky", "config_data": {}}

        # First create succeeds
        r1 = await client.post(
            f"/api/v1/carriers/{carrier.id}/permits/config",
            headers={"Authorization": f"Bearer {admin_token}"},
            json=payload,
        )
        assert r1.status_code == 201

        # Second create with same permit_type must fail
        r2 = await client.post(
            f"/api/v1/carriers/{carrier.id}/permits/config",
            headers={"Authorization": f"Bearer {admin_token}"},
            json=payload,
        )
        assert r2.status_code == 409
        assert "already exists" in r2.json()["detail"]

    @pytest.mark.asyncio
    async def test_create_config_requires_credentials_permission(
        self,
        client: AsyncClient,
        db: AsyncSession,
        admin_user: User,
        admin_token: str,
    ):
        """fleet_manager has no permits.credentials → 403 on POST /config."""
        carrier = await _create_carrier(db, admin_user, "9400003")
        _fm, fm_token = await _create_fleet_manager(
            db, carrier, admin_user, "fm_cfg_create@example.com"
        )
        response = await client.post(
            f"/api/v1/carriers/{carrier.id}/permits/config",
            headers={"Authorization": f"Bearer {fm_token}"},
            json={"permit_type": "kentucky", "config_data": {}},
        )
        assert response.status_code == 403


# ===========================================================================
# PATCH /config/{config_id} — update permit config
# ===========================================================================


class TestUpdatePermitConfigEndpoint:
    """PATCH /api/v1/carriers/{client_id}/permits/config/{config_id}"""

    @pytest.mark.asyncio
    async def test_update_config_partial(
        self,
        client: AsyncClient,
        db: AsyncSession,
        admin_user: User,
        admin_token: str,
    ):
        """PATCH updates only the provided fields."""
        carrier = await _create_carrier(db, admin_user, "9500001")
        config = CarrierPermitConfig(
            client_id=carrier.id,
            permit_type=PermitType.kentucky,
            is_active=True,
            auto_sync=False,
            sync_interval_minutes=60,
            config_data={},
        )
        await config.save(db)

        response = await client.patch(
            f"/api/v1/carriers/{carrier.id}/permits/config/{config.id}",
            headers={"Authorization": f"Bearer {admin_token}"},
            json={"auto_sync": True, "sync_interval_minutes": 30},
        )
        assert response.status_code == 200
        data = response.json()
        assert data["auto_sync"] is True
        assert data["sync_interval_minutes"] == 30
        assert data["is_active"] is True  # unchanged

    @pytest.mark.asyncio
    async def test_update_config_not_found(
        self,
        client: AsyncClient,
        db: AsyncSession,
        admin_user: User,
        admin_token: str,
    ):
        """PATCH on non-existent config_id returns 404."""
        carrier = await _create_carrier(db, admin_user, "9500002")
        response = await client.patch(
            f"/api/v1/carriers/{carrier.id}/permits/config/99999",
            headers={"Authorization": f"Bearer {admin_token}"},
            json={"auto_sync": True},
        )
        assert response.status_code == 404

    @pytest.mark.asyncio
    async def test_update_config_wrong_carrier_returns_404(
        self,
        client: AsyncClient,
        db: AsyncSession,
        admin_user: User,
        admin_token: str,
    ):
        """PATCH on a config belonging to a different carrier returns 404."""
        carrier_a = await _create_carrier(db, admin_user, "9500003")
        carrier_b = await _create_carrier(db, admin_user, "9500004")

        config_b = CarrierPermitConfig(
            client_id=carrier_b.id,
            permit_type=PermitType.kentucky,
            is_active=True,
            auto_sync=False,
            sync_interval_minutes=60,
            config_data={},
        )
        await config_b.save(db)

        # Try to update carrier_b's config via carrier_a's URL
        response = await client.patch(
            f"/api/v1/carriers/{carrier_a.id}/permits/config/{config_b.id}",
            headers={"Authorization": f"Bearer {admin_token}"},
            json={"auto_sync": True},
        )
        assert response.status_code == 404


# ===========================================================================
# DELETE /config/{config_id} — delete permit config (Bug #5 fix)
# ===========================================================================


class TestDeletePermitConfigEndpoint:
    """DELETE /api/v1/carriers/{client_id}/permits/config/{config_id}"""

    @pytest.mark.asyncio
    async def test_delete_config_success(
        self,
        client: AsyncClient,
        db: AsyncSession,
        admin_user: User,
        admin_token: str,
    ):
        """Create → delete → GET list returns empty (config removed)."""
        carrier = await _create_carrier(db, admin_user, "9550001")
        config = CarrierPermitConfig(
            client_id=carrier.id,
            permit_type=PermitType.kentucky,
            is_active=True,
            auto_sync=False,
            sync_interval_minutes=60,
            config_data={},
        )
        await config.save(db)
        config_id = config.id

        # DELETE returns 204 No Content
        response = await client.delete(
            f"/api/v1/carriers/{carrier.id}/permits/config/{config_id}",
            headers={"Authorization": f"Bearer {admin_token}"},
        )
        assert response.status_code == 204

        # Subsequent GET /config shows no configs
        list_resp = await client.get(
            f"/api/v1/carriers/{carrier.id}/permits/config",
            headers={"Authorization": f"Bearer {admin_token}"},
        )
        assert list_resp.status_code == 200
        assert list_resp.json() == []

    @pytest.mark.asyncio
    async def test_delete_config_not_found_returns_404(
        self,
        client: AsyncClient,
        db: AsyncSession,
        admin_user: User,
        admin_token: str,
    ):
        """DELETE on a non-existent config_id returns 404."""
        carrier = await _create_carrier(db, admin_user, "9550002")
        response = await client.delete(
            f"/api/v1/carriers/{carrier.id}/permits/config/99999",
            headers={"Authorization": f"Bearer {admin_token}"},
        )
        assert response.status_code == 404

    @pytest.mark.asyncio
    async def test_delete_config_wrong_carrier_returns_404(
        self,
        client: AsyncClient,
        db: AsyncSession,
        admin_user: User,
        admin_token: str,
    ):
        """Cannot delete another carrier's config — returns 404 (tenant isolation)."""
        carrier_a = await _create_carrier(db, admin_user, "9550003")
        carrier_b = await _create_carrier(db, admin_user, "9550004")

        config_b = CarrierPermitConfig(
            client_id=carrier_b.id,
            permit_type=PermitType.kentucky,
            is_active=True,
            auto_sync=False,
            sync_interval_minutes=60,
            config_data={},
        )
        await config_b.save(db)

        # Attempt to delete carrier_b's config using carrier_a's URL
        response = await client.delete(
            f"/api/v1/carriers/{carrier_a.id}/permits/config/{config_b.id}",
            headers={"Authorization": f"Bearer {admin_token}"},
        )
        assert response.status_code == 404

    @pytest.mark.asyncio
    async def test_delete_config_requires_credentials_permission(
        self,
        client: AsyncClient,
        db: AsyncSession,
        admin_user: User,
        admin_token: str,
    ):
        """fleet_manager has no permits.credentials → 403 on DELETE /config/{id}."""
        carrier = await _create_carrier(db, admin_user, "9550005")
        config = CarrierPermitConfig(
            client_id=carrier.id,
            permit_type=PermitType.kentucky,
            is_active=True,
            auto_sync=False,
            sync_interval_minutes=60,
            config_data={},
        )
        await config.save(db)
        _fm, fm_token = await _create_fleet_manager(
            db, carrier, admin_user, "fm_cfg_delete@example.com"
        )
        response = await client.delete(
            f"/api/v1/carriers/{carrier.id}/permits/config/{config.id}",
            headers={"Authorization": f"Bearer {fm_token}"},
        )
        assert response.status_code == 403

    @pytest.mark.asyncio
    async def test_delete_config_second_delete_returns_404(
        self,
        client: AsyncClient,
        db: AsyncSession,
        admin_user: User,
        admin_token: str,
    ):
        """Deleting an already-deleted config returns 404 (idempotent safety)."""
        carrier = await _create_carrier(db, admin_user, "9550006")
        config = CarrierPermitConfig(
            client_id=carrier.id,
            permit_type=PermitType.kentucky,
            is_active=True,
            auto_sync=False,
            sync_interval_minutes=60,
            config_data={},
        )
        await config.save(db)

        # First delete succeeds
        r1 = await client.delete(
            f"/api/v1/carriers/{carrier.id}/permits/config/{config.id}",
            headers={"Authorization": f"Bearer {admin_token}"},
        )
        assert r1.status_code == 204

        # Second delete returns 404
        r2 = await client.delete(
            f"/api/v1/carriers/{carrier.id}/permits/config/{config.id}",
            headers={"Authorization": f"Bearer {admin_token}"},
        )
        assert r2.status_code == 404


# ===========================================================================
# POST /portal/sync — trigger inventory sync
# ===========================================================================


class TestTriggerSyncEndpoint:
    """POST /api/v1/carriers/{client_id}/permits/portal/sync"""

    @pytest.mark.asyncio
    async def test_trigger_sync_kentucky_dispatches_task(
        self,
        client: AsyncClient,
        db: AsyncSession,
        admin_user: User,
        admin_token: str,
        monkeypatch,
    ):
        """POSTing sync for Kentucky returns 202 with task_id and dispatched status."""
        carrier = await _create_carrier(db, admin_user, "9600001")

        dispatched: list = []

        def fake_send_task(name, args=None, **kwargs):
            dispatched.append({"name": name, "args": args})

            class FakeTask:
                id = "fake-task-id-001"

            return FakeTask()

        import src.workers.celery_app as celery_mod

        monkeypatch.setattr(celery_mod.app, "send_task", fake_send_task)

        response = await client.post(
            f"/api/v1/carriers/{carrier.id}/permits/portal/sync?permit_type=kentucky",
            headers={"Authorization": f"Bearer {admin_token}"},
        )
        assert response.status_code == 202
        data = response.json()
        assert data["status"] == "dispatched"
        assert data["task_id"] == "fake-task-id-001"
        assert "started" in data["message"].lower()

        assert len(dispatched) == 1
        assert "permit_sync" in dispatched[0]["name"]
        assert dispatched[0]["args"][0] == carrier.id
        assert dispatched[0]["args"][1] == "kentucky"

    @pytest.mark.asyncio
    async def test_trigger_sync_oregon_returns_404(
        self,
        client: AsyncClient,
        db: AsyncSession,
        admin_user: User,
        admin_token: str,
    ):
        """Oregon portal has no SYNC_INVENTORY capability → 404."""
        carrier = await _create_carrier(db, admin_user, "9600002")
        response = await client.post(
            f"/api/v1/carriers/{carrier.id}/permits/portal/sync?permit_type=oregon",
            headers={"Authorization": f"Bearer {admin_token}"},
        )
        assert response.status_code == 404
        detail = response.json()["detail"]
        assert "Oregon" in detail
        assert "does not support" in detail

    @pytest.mark.asyncio
    async def test_trigger_sync_requires_manage_permission(
        self,
        client: AsyncClient,
        db: AsyncSession,
        admin_user: User,
        admin_token: str,
    ):
        """viewer has only permits.view → 403 on POST /portal/sync."""
        carrier = await _create_carrier(db, admin_user, "9600003")
        _viewer, viewer_token = await _create_viewer(
            db, carrier, admin_user, "viewer_sync@example.com"
        )
        response = await client.post(
            f"/api/v1/carriers/{carrier.id}/permits/portal/sync?permit_type=kentucky",
            headers={"Authorization": f"Bearer {viewer_token}"},
        )
        assert response.status_code == 403

    @pytest.mark.asyncio
    async def test_trigger_sync_fleet_manager_can_dispatch(
        self,
        client: AsyncClient,
        db: AsyncSession,
        admin_user: User,
        admin_token: str,
        monkeypatch,
    ):
        """fleet_manager has permits.manage → can trigger sync."""
        carrier = await _create_carrier(db, admin_user, "9600004")
        _fm, fm_token = await _create_fleet_manager(
            db, carrier, admin_user, "fm_sync@example.com"
        )

        def fake_send_task(name, args=None, **kwargs):
            class FakeTask:
                id = "fm-task-id"

            return FakeTask()

        import src.workers.celery_app as celery_mod

        monkeypatch.setattr(celery_mod.app, "send_task", fake_send_task)

        response = await client.post(
            f"/api/v1/carriers/{carrier.id}/permits/portal/sync?permit_type=kentucky",
            headers={"Authorization": f"Bearer {fm_token}"},
        )
        assert response.status_code == 202


# ===========================================================================
# POST /portal/add-vehicle — dispatch add-vehicle task
# ===========================================================================


class TestAddVehicleToPortalEndpoint:
    """POST /api/v1/carriers/{client_id}/permits/portal/add-vehicle"""

    @pytest.mark.asyncio
    async def test_add_vehicle_kentucky_dispatches_task(
        self,
        client: AsyncClient,
        db: AsyncSession,
        admin_user: User,
        admin_token: str,
        monkeypatch,
    ):
        """POSTing add-vehicle for Kentucky returns 202."""
        carrier = await _create_carrier(db, admin_user, "9700001")

        dispatched: list = []

        def fake_send_task(name, args=None, **kwargs):
            dispatched.append({"name": name, "args": args})

            class FakeTask:
                id = "fake-add-vehicle-task"

            return FakeTask()

        import src.workers.celery_app as celery_mod

        monkeypatch.setattr(celery_mod.app, "send_task", fake_send_task)

        payload = {"vehicle_id": 42}
        response = await client.post(
            f"/api/v1/carriers/{carrier.id}/permits/portal/add-vehicle?permit_type=kentucky",
            headers={"Authorization": f"Bearer {admin_token}"},
            json=payload,
        )
        assert response.status_code == 202
        data = response.json()
        assert data["status"] == "dispatched"
        assert len(dispatched) == 1

    @pytest.mark.asyncio
    async def test_add_vehicle_uninvestigated_portal_returns_404(
        self,
        client: AsyncClient,
        db: AsyncSession,
        admin_user: User,
        admin_token: str,
    ):
        """Uninvestigated portal (IRP) has no ADD_VEHICLE capability → 404."""
        carrier = await _create_carrier(db, admin_user, "9700002")
        response = await client.post(
            f"/api/v1/carriers/{carrier.id}/permits/portal/add-vehicle?permit_type=irp",
            headers={"Authorization": f"Bearer {admin_token}"},
            json={"vehicle_id": 1},
        )
        assert response.status_code == 404

    @pytest.mark.asyncio
    async def test_add_vehicle_requires_manage_permission(
        self,
        client: AsyncClient,
        db: AsyncSession,
        admin_user: User,
        admin_token: str,
    ):
        """viewer has no permits.manage → 403 on add-vehicle."""
        carrier = await _create_carrier(db, admin_user, "9700003")
        _viewer, viewer_token = await _create_viewer(
            db, carrier, admin_user, "viewer_add@example.com"
        )
        response = await client.post(
            f"/api/v1/carriers/{carrier.id}/permits/portal/add-vehicle?permit_type=kentucky",
            headers={"Authorization": f"Bearer {viewer_token}"},
            json={"vehicle_id": 1},
        )
        assert response.status_code == 403


# ===========================================================================
# POST /portal/remove-vehicle — dispatch remove-vehicle task
# ===========================================================================


class TestRemoveVehicleFromPortalEndpoint:
    """POST /api/v1/carriers/{client_id}/permits/portal/remove-vehicle"""

    @pytest.mark.asyncio
    async def test_remove_vehicle_kentucky_dispatches_task(
        self,
        client: AsyncClient,
        db: AsyncSession,
        admin_user: User,
        admin_token: str,
        monkeypatch,
    ):
        """POSTing remove-vehicle for Kentucky returns 202."""
        carrier = await _create_carrier(db, admin_user, "9800001")

        dispatched: list = []

        def fake_send_task(name, args=None, **kwargs):
            dispatched.append({"name": name, "args": args})

            class FakeTask:
                id = "fake-remove-task"

            return FakeTask()

        import src.workers.celery_app as celery_mod

        monkeypatch.setattr(celery_mod.app, "send_task", fake_send_task)

        payload = {
            "vin": "1HGCM82633A123456",
            "portal_vehicle_guid": "abc-123-guid",
        }
        response = await client.post(
            f"/api/v1/carriers/{carrier.id}/permits/portal/remove-vehicle?permit_type=kentucky",
            headers={"Authorization": f"Bearer {admin_token}"},
            json=payload,
        )
        assert response.status_code == 202
        data = response.json()
        assert data["status"] == "dispatched"

    @pytest.mark.asyncio
    async def test_remove_vehicle_oregon_returns_404(
        self,
        client: AsyncClient,
        db: AsyncSession,
        admin_user: User,
        admin_token: str,
    ):
        """Oregon has no REMOVE_VEHICLE capability → 404."""
        carrier = await _create_carrier(db, admin_user, "9800002")
        response = await client.post(
            f"/api/v1/carriers/{carrier.id}/permits/portal/remove-vehicle?permit_type=oregon",
            headers={"Authorization": f"Bearer {admin_token}"},
            json={"vin": "1HGCM82633A123456", "portal_vehicle_guid": "guid-1"},
        )
        assert response.status_code == 404

    @pytest.mark.asyncio
    async def test_remove_vehicle_requires_manage_permission(
        self,
        client: AsyncClient,
        db: AsyncSession,
        admin_user: User,
        admin_token: str,
    ):
        """viewer has no permits.manage → 403 on remove-vehicle."""
        carrier = await _create_carrier(db, admin_user, "9800003")
        _viewer, viewer_token = await _create_viewer(
            db, carrier, admin_user, "viewer_remove@example.com"
        )
        response = await client.post(
            f"/api/v1/carriers/{carrier.id}/permits/portal/remove-vehicle?permit_type=kentucky",
            headers={"Authorization": f"Bearer {viewer_token}"},
            json={"vin": "1HGCM82633A123456", "portal_vehicle_guid": "guid"},
        )
        assert response.status_code == 403


# ===========================================================================
# POST /portal/credentials/verify — dispatch credential verification
# ===========================================================================


class TestVerifyPortalCredentialsEndpoint:
    """POST /api/v1/carriers/{client_id}/permits/portal/credentials/verify"""

    @pytest.mark.asyncio
    async def test_verify_credentials_kentucky_dispatches_task(
        self,
        client: AsyncClient,
        db: AsyncSession,
        admin_user: User,
        admin_token: str,
        monkeypatch,
    ):
        """Returns 202 and dispatches a verify task for Kentucky."""
        carrier = await _create_carrier(db, admin_user, "9900001")
        # The verify endpoint validates config + credential up-front (fast-fail
        # 422) before dispatching, so an active config must exist.
        credential = ClientCredential(
            client_id=carrier.id,
            portal_name="kentucky_permit_portal",
            username="testuser",
            password="testpass",
        )
        await credential.save(db)
        config = CarrierPermitConfig(
            client_id=carrier.id,
            permit_type="kentucky",
            credential_id=credential.id,
            is_active=True,
            config_data={},
        )
        await config.save(db)

        dispatched: list = []

        def fake_send_task(name, args=None, **kwargs):
            dispatched.append({"name": name, "args": args})

            class FakeTask:
                id = "fake-verify-task"

            return FakeTask()

        import src.workers.celery_app as celery_mod

        monkeypatch.setattr(celery_mod.app, "send_task", fake_send_task)

        response = await client.post(
            f"/api/v1/carriers/{carrier.id}/permits/portal/credentials/verify?permit_type=kentucky",
            headers={"Authorization": f"Bearer {admin_token}"},
        )
        assert response.status_code == 202
        data = response.json()
        assert data["status"] == "dispatched"
        assert len(dispatched) == 1

    @pytest.mark.asyncio
    async def test_verify_credentials_uninvestigated_portal_returns_404(
        self,
        client: AsyncClient,
        db: AsyncSession,
        admin_user: User,
        admin_token: str,
    ):
        """Uninvestigated portal (IRP) has no AUTHENTICATE capability → 404."""
        carrier = await _create_carrier(db, admin_user, "9900002")
        response = await client.post(
            f"/api/v1/carriers/{carrier.id}/permits/portal/credentials/verify?permit_type=irp",
            headers={"Authorization": f"Bearer {admin_token}"},
        )
        assert response.status_code == 404

    @pytest.mark.asyncio
    async def test_verify_credentials_requires_credentials_permission(
        self,
        client: AsyncClient,
        db: AsyncSession,
        admin_user: User,
        admin_token: str,
    ):
        """fleet_manager has no permits.credentials → 403 on verify."""
        carrier = await _create_carrier(db, admin_user, "9900003")
        _fm, fm_token = await _create_fleet_manager(
            db, carrier, admin_user, "fm_verify@example.com"
        )
        response = await client.post(
            f"/api/v1/carriers/{carrier.id}/permits/portal/credentials/verify?permit_type=kentucky",
            headers={"Authorization": f"Bearer {fm_token}"},
        )
        assert response.status_code == 403

    @pytest.mark.asyncio
    async def test_verify_credentials_viewer_gets_403(
        self,
        client: AsyncClient,
        db: AsyncSession,
        admin_user: User,
        admin_token: str,
    ):
        """viewer has no permits.credentials → 403 on verify."""
        carrier = await _create_carrier(db, admin_user, "9900004")
        _viewer, viewer_token = await _create_viewer(
            db, carrier, admin_user, "viewer_verify@example.com"
        )
        response = await client.post(
            f"/api/v1/carriers/{carrier.id}/permits/portal/credentials/verify?permit_type=kentucky",
            headers={"Authorization": f"Bearer {viewer_token}"},
        )
        assert response.status_code == 403


# ===========================================================================
# GET /portal/inventory — live portal vehicle list
# ===========================================================================


class TestPortalInventoryEndpoint:
    """GET /api/v1/carriers/{client_id}/permits/portal/inventory"""

    @pytest.mark.asyncio
    async def test_inventory_uninvestigated_portal_returns_404(
        self,
        client: AsyncClient,
        db: AsyncSession,
        admin_user: User,
        admin_token: str,
    ):
        """Uninvestigated portal (IRP) has no LIST_VEHICLES capability → 404."""
        carrier = await _create_carrier(db, admin_user, "9910001")
        response = await client.get(
            f"/api/v1/carriers/{carrier.id}/permits/portal/inventory?permit_type=irp",
            headers={"Authorization": f"Bearer {admin_token}"},
        )
        assert response.status_code == 404
        assert "not yet investigated" in response.json()["detail"]

    @pytest.mark.asyncio
    async def test_inventory_no_config_returns_422(
        self,
        client: AsyncClient,
        db: AsyncSession,
        admin_user: User,
        admin_token: str,
    ):
        """Kentucky with no config → 422."""
        carrier = await _create_carrier(db, admin_user, "9910002")
        response = await client.get(
            f"/api/v1/carriers/{carrier.id}/permits/portal/inventory?permit_type=kentucky",
            headers={"Authorization": f"Bearer {admin_token}"},
        )
        assert response.status_code == 422
        assert "No active permit config" in response.json()["detail"]

    @pytest.mark.asyncio
    async def test_inventory_requires_auth(
        self,
        client: AsyncClient,
        db: AsyncSession,
        admin_user: User,
    ):
        """Unauthenticated request → 401."""
        carrier = await _create_carrier(db, admin_user, "9910003")
        response = await client.get(
            f"/api/v1/carriers/{carrier.id}/permits/portal/inventory",
        )
        assert response.status_code == 401

    @pytest.mark.asyncio
    async def test_inventory_viewer_can_access(
        self,
        client: AsyncClient,
        db: AsyncSession,
        admin_user: User,
        admin_token: str,
    ):
        """viewer has permits.view → can access inventory (gets 422 from no config)."""
        carrier = await _create_carrier(db, admin_user, "9910004")
        _viewer, viewer_token = await _create_viewer(
            db, carrier, admin_user, "viewer_inv@example.com"
        )
        response = await client.get(
            f"/api/v1/carriers/{carrier.id}/permits/portal/inventory?permit_type=kentucky",
            headers={"Authorization": f"Bearer {viewer_token}"},
        )
        # 422 (no config), not 403 — proves permission check passed
        assert response.status_code == 422


# ===========================================================================
# GET /portal/export/csv — download CSV from portal
# ===========================================================================


class TestExportCsvEndpoint:
    """GET /api/v1/carriers/{client_id}/permits/portal/export/csv"""

    @pytest.mark.asyncio
    async def test_export_csv_oregon_returns_404(
        self,
        client: AsyncClient,
        db: AsyncSession,
        admin_user: User,
        admin_token: str,
    ):
        """Oregon has no EXPORT_CSV capability → 404."""
        carrier = await _create_carrier(db, admin_user, "9920001")
        response = await client.get(
            f"/api/v1/carriers/{carrier.id}/permits/portal/export/csv?permit_type=oregon",
            headers={"Authorization": f"Bearer {admin_token}"},
        )
        assert response.status_code == 404

    @pytest.mark.asyncio
    async def test_export_csv_no_config_returns_422(
        self,
        client: AsyncClient,
        db: AsyncSession,
        admin_user: User,
        admin_token: str,
    ):
        """Kentucky with no config → 422."""
        carrier = await _create_carrier(db, admin_user, "9920002")
        response = await client.get(
            f"/api/v1/carriers/{carrier.id}/permits/portal/export/csv?permit_type=kentucky",
            headers={"Authorization": f"Bearer {admin_token}"},
        )
        assert response.status_code == 422

    @pytest.mark.asyncio
    async def test_export_csv_requires_auth(
        self,
        client: AsyncClient,
        db: AsyncSession,
        admin_user: User,
    ):
        """Unauthenticated request → 401."""
        carrier = await _create_carrier(db, admin_user, "9920003")
        response = await client.get(
            f"/api/v1/carriers/{carrier.id}/permits/portal/export/csv",
        )
        assert response.status_code == 401


# ===========================================================================
# GET /portal/export/pdf — download PDF from portal
# ===========================================================================


class TestExportPdfEndpoint:
    """GET /api/v1/carriers/{client_id}/permits/portal/export/pdf"""

    @pytest.mark.asyncio
    async def test_export_pdf_oregon_returns_404(
        self,
        client: AsyncClient,
        db: AsyncSession,
        admin_user: User,
        admin_token: str,
    ):
        """Oregon has no EXPORT_PDF capability → 404."""
        carrier = await _create_carrier(db, admin_user, "9930001")
        response = await client.get(
            f"/api/v1/carriers/{carrier.id}/permits/portal/export/pdf?permit_type=oregon",
            headers={"Authorization": f"Bearer {admin_token}"},
        )
        assert response.status_code == 404

    @pytest.mark.asyncio
    async def test_export_pdf_no_config_returns_422(
        self,
        client: AsyncClient,
        db: AsyncSession,
        admin_user: User,
        admin_token: str,
    ):
        """Kentucky with no config → 422."""
        carrier = await _create_carrier(db, admin_user, "9930002")
        response = await client.get(
            f"/api/v1/carriers/{carrier.id}/permits/portal/export/pdf?permit_type=kentucky",
            headers={"Authorization": f"Bearer {admin_token}"},
        )
        assert response.status_code == 422

    @pytest.mark.asyncio
    async def test_export_pdf_requires_auth(
        self,
        client: AsyncClient,
        db: AsyncSession,
        admin_user: User,
    ):
        """Unauthenticated request → 401."""
        carrier = await _create_carrier(db, admin_user, "9930003")
        response = await client.get(
            f"/api/v1/carriers/{carrier.id}/permits/portal/export/pdf",
        )
        assert response.status_code == 401


# ===========================================================================
# POST /portal/get-document — browser portal document retrieval
# ===========================================================================


async def _create_nm_vehicle_and_config(
    db: AsyncSession,
    carrier: Client,
) -> tuple[Vehicle, ClientCredential, CarrierPermitConfig]:
    """Create a Vehicle, credential, and active NM config for the given carrier."""
    vehicle = Vehicle(
        client_id=carrier.id,
        vin="TEST1234567890123",
        unit_number="01",
        year=2020,
        make="Freightliner",
        model="Cascadia",
    )
    await vehicle.save(db)

    credential = ClientCredential(
        client_id=carrier.id,
        portal_name="new_mexico_permit_portal",
        username="testuser",
        password="testpass",
        totp_secret="TESTSECRET",
    )
    await credential.save(db)

    config = CarrierPermitConfig(
        client_id=carrier.id,
        permit_type="new_mexico",
        credential_id=credential.id,
        is_active=True,
        config_data={},
    )
    await config.save(db)

    return vehicle, credential, config


class TestGetPermitDocumentBrowserEndpoint:
    """POST /api/v1/carriers/{client_id}/permits/portal/get-document (browser portals)"""

    @pytest.mark.asyncio
    async def test_get_document_browser_portal_dispatches_task(
        self,
        client: AsyncClient,
        db: AsyncSession,
        admin_user: User,
        admin_token: str,
        monkeypatch,
    ):
        """For new_mexico (browser portal) with valid vehicle + config, returns 202
        with task_id and status=='dispatched'."""
        carrier = await _create_carrier(db, admin_user, "9940001")
        vehicle, _cred, _config = await _create_nm_vehicle_and_config(db, carrier)

        dispatched: list = []

        def fake_send_task(name, args=None, **kwargs):
            dispatched.append({"name": name, "args": args})

            class FakeTask:
                id = "test-task-123"

            return FakeTask()

        import src.workers.celery_app as celery_mod

        monkeypatch.setattr(celery_mod.app, "send_task", fake_send_task)

        response = await client.post(
            f"/api/v1/carriers/{carrier.id}/permits/portal/get-document"
            "?permit_type=new_mexico",
            headers={"Authorization": f"Bearer {admin_token}"},
            json={"vehicle_id": vehicle.id},
        )
        assert response.status_code == 202
        data = response.json()
        assert data["task_id"] == "test-task-123"
        assert data["status"] == "dispatched"
        assert len(dispatched) == 1

    @pytest.mark.asyncio
    async def test_get_document_browser_portal_vehicle_not_found_returns_404(
        self,
        client: AsyncClient,
        db: AsyncSession,
        admin_user: User,
        admin_token: str,
    ):
        """Nonexistent vehicle_id → 404."""
        carrier = await _create_carrier(db, admin_user, "9940002")

        response = await client.post(
            f"/api/v1/carriers/{carrier.id}/permits/portal/get-document"
            "?permit_type=new_mexico",
            headers={"Authorization": f"Bearer {admin_token}"},
            json={"vehicle_id": 999999},
        )
        assert response.status_code == 404

    @pytest.mark.asyncio
    async def test_get_document_browser_portal_vehicle_no_vin_returns_422(
        self,
        client: AsyncClient,
        db: AsyncSession,
        admin_user: User,
        admin_token: str,
    ):
        """Vehicle with vin=None → 422."""
        carrier = await _create_carrier(db, admin_user, "9940003")

        # Create a vehicle with no VIN
        vehicle = Vehicle(
            client_id=carrier.id,
            vin=None,
            unit_number="02",
        )
        await vehicle.save(db)

        response = await client.post(
            f"/api/v1/carriers/{carrier.id}/permits/portal/get-document"
            "?permit_type=new_mexico",
            headers={"Authorization": f"Bearer {admin_token}"},
            json={"vehicle_id": vehicle.id},
        )
        assert response.status_code == 422

    @pytest.mark.asyncio
    async def test_get_document_browser_portal_missing_fields_returns_422(
        self,
        client: AsyncClient,
        db: AsyncSession,
        admin_user: User,
        admin_token: str,
    ):
        """Vehicle missing portal-required fields (NM needs model) -> 422."""
        carrier = await _create_carrier(db, admin_user, "9940006")

        # Vehicle has VIN, year, make — but no model (required for NM).
        vehicle = Vehicle(
            client_id=carrier.id,
            vin="MISSING_MODEL_VIN01",
            unit_number="03",
            year=2020,
            make="Freightliner",
        )
        await vehicle.save(db)

        # Need an active NM config so the endpoint reaches the field check
        # (otherwise it returns 404 for missing config).
        credential = ClientCredential(
            client_id=carrier.id,
            portal_name="new_mexico_permit_portal",
            username="testuser",
            password="testpass",
        )
        await credential.save(db)
        config = CarrierPermitConfig(
            client_id=carrier.id,
            permit_type="new_mexico",
            credential_id=credential.id,
            is_active=True,
            config_data={},
        )
        await config.save(db)

        response = await client.post(
            f"/api/v1/carriers/{carrier.id}/permits/portal/get-document"
            "?permit_type=new_mexico",
            headers={"Authorization": f"Bearer {admin_token}"},
            json={"vehicle_id": vehicle.id},
        )
        assert response.status_code == 422
        assert "model" in response.json()["detail"]

    @pytest.mark.asyncio
    async def test_get_document_requires_manage_permission(
        self,
        client: AsyncClient,
        db: AsyncSession,
        admin_user: User,
        admin_token: str,
    ):
        """viewer role (no permits.manage) → 403."""
        carrier = await _create_carrier(db, admin_user, "9940004")
        _viewer, viewer_token = await _create_viewer(
            db, carrier, admin_user, "viewer_getdoc@example.com"
        )

        response = await client.post(
            f"/api/v1/carriers/{carrier.id}/permits/portal/get-document"
            "?permit_type=new_mexico",
            headers={"Authorization": f"Bearer {viewer_token}"},
            json={"vehicle_id": 1},
        )
        assert response.status_code == 403


# ===========================================================================
# POST /portal/pay-past-due-fee — pay a CA CTC past-due compliance fee
# ===========================================================================


class TestPayPastDueFeeEndpoint:
    """POST /api/v1/carriers/{client_id}/permits/portal/pay-past-due-fee"""

    @pytest.mark.asyncio
    async def test_pay_past_due_fee_california_ctc_dispatches_task(
        self,
        client: AsyncClient,
        db: AsyncSession,
        admin_user: User,
        admin_token: str,
        monkeypatch,
    ):
        """For california_ctc with a valid vehicle, returns 202 and dispatches
        the pay_ctc_past_due_fee task with (carrier_id, vehicle_id, user_id)."""
        carrier = await _create_carrier(db, admin_user, "9960001")
        vehicle = Vehicle(
            client_id=carrier.id,
            vin="CT5VIN12345678901",
            unit_number="01",
        )
        await vehicle.save(db)

        dispatched: list = []

        def fake_send_task(name, args=None, **kwargs):
            dispatched.append({"name": name, "args": args})

            class FakeTask:
                id = "fake-pay-fee-task"

            return FakeTask()

        import src.workers.celery_app as celery_mod

        monkeypatch.setattr(celery_mod.app, "send_task", fake_send_task)

        response = await client.post(
            f"/api/v1/carriers/{carrier.id}/permits/portal/pay-past-due-fee"
            "?permit_type=california_ctc",
            headers={"Authorization": f"Bearer {admin_token}"},
            json={"vehicle_id": vehicle.id},
        )
        assert response.status_code == 202
        data = response.json()
        assert data["task_id"] == "fake-pay-fee-task"
        assert data["status"] == "dispatched"
        assert len(dispatched) == 1
        assert (
            dispatched[0]["name"]
            == "src.workers.tasks.permit_automation.pay_ctc_past_due_fee"
        )
        assert dispatched[0]["args"] == [carrier.id, vehicle.id, admin_user.id]

    @pytest.mark.asyncio
    async def test_pay_past_due_fee_defaults_to_california_ctc(
        self,
        client: AsyncClient,
        db: AsyncSession,
        admin_user: User,
        admin_token: str,
        monkeypatch,
    ):
        """permit_type defaults to california_ctc when the query param is omitted."""
        carrier = await _create_carrier(db, admin_user, "9960002")
        vehicle = Vehicle(
            client_id=carrier.id,
            vin="CTSVIN98765432101",
            unit_number="02",
        )
        await vehicle.save(db)

        dispatched: list = []

        def fake_send_task(name, args=None, **kwargs):
            dispatched.append({"name": name, "args": args})

            class FakeTask:
                id = "fake-pay-fee-default"

            return FakeTask()

        import src.workers.celery_app as celery_mod

        monkeypatch.setattr(celery_mod.app, "send_task", fake_send_task)

        response = await client.post(
            f"/api/v1/carriers/{carrier.id}/permits/portal/pay-past-due-fee",
            headers={"Authorization": f"Bearer {admin_token}"},
            json={"vehicle_id": vehicle.id},
        )
        assert response.status_code == 202
        assert len(dispatched) == 1

    @pytest.mark.asyncio
    async def test_pay_past_due_fee_non_california_portal_returns_404(
        self,
        client: AsyncClient,
        db: AsyncSession,
        admin_user: User,
        admin_token: str,
    ):
        """Past-due fee payment is CA-CTC-only — other portals return 404."""
        carrier = await _create_carrier(db, admin_user, "9960003")
        vehicle = Vehicle(
            client_id=carrier.id,
            vin="KYVIN111122223333",
            unit_number="03",
        )
        await vehicle.save(db)

        response = await client.post(
            f"/api/v1/carriers/{carrier.id}/permits/portal/pay-past-due-fee"
            "?permit_type=kentucky",
            headers={"Authorization": f"Bearer {admin_token}"},
            json={"vehicle_id": vehicle.id},
        )
        assert response.status_code == 404

    @pytest.mark.asyncio
    async def test_pay_past_due_fee_vehicle_not_found_returns_404(
        self,
        client: AsyncClient,
        db: AsyncSession,
        admin_user: User,
        admin_token: str,
    ):
        """Nonexistent vehicle_id → 404."""
        carrier = await _create_carrier(db, admin_user, "9960004")

        response = await client.post(
            f"/api/v1/carriers/{carrier.id}/permits/portal/pay-past-due-fee"
            "?permit_type=california_ctc",
            headers={"Authorization": f"Bearer {admin_token}"},
            json={"vehicle_id": 999999},
        )
        assert response.status_code == 404

    @pytest.mark.asyncio
    async def test_pay_past_due_fee_vehicle_wrong_carrier_returns_404(
        self,
        client: AsyncClient,
        db: AsyncSession,
        admin_user: User,
        admin_token: str,
    ):
        """A vehicle belonging to a different carrier → 404 (tenant isolation)."""
        carrier = await _create_carrier(db, admin_user, "9960005")
        other_carrier = await _create_carrier(db, admin_user, "9960055")
        other_vehicle = Vehicle(
            client_id=other_carrier.id,
            vin="OTHRVIN1234567890",
            unit_number="01",
        )
        await other_vehicle.save(db)

        response = await client.post(
            f"/api/v1/carriers/{carrier.id}/permits/portal/pay-past-due-fee"
            "?permit_type=california_ctc",
            headers={"Authorization": f"Bearer {admin_token}"},
            json={"vehicle_id": other_vehicle.id},
        )
        assert response.status_code == 404

    @pytest.mark.asyncio
    async def test_pay_past_due_fee_vehicle_no_vin_returns_422(
        self,
        client: AsyncClient,
        db: AsyncSession,
        admin_user: User,
        admin_token: str,
    ):
        """Vehicle with vin=None → 422 (cannot pay a CTC fee without a VIN)."""
        carrier = await _create_carrier(db, admin_user, "9960006")
        vehicle = Vehicle(
            client_id=carrier.id,
            vin=None,
            unit_number="04",
        )
        await vehicle.save(db)

        response = await client.post(
            f"/api/v1/carriers/{carrier.id}/permits/portal/pay-past-due-fee"
            "?permit_type=california_ctc",
            headers={"Authorization": f"Bearer {admin_token}"},
            json={"vehicle_id": vehicle.id},
        )
        assert response.status_code == 422

    @pytest.mark.asyncio
    async def test_pay_past_due_fee_requires_manage_permission(
        self,
        client: AsyncClient,
        db: AsyncSession,
        admin_user: User,
        admin_token: str,
    ):
        """viewer role (no permits.manage) → 403."""
        carrier = await _create_carrier(db, admin_user, "9960007")
        _viewer, viewer_token = await _create_viewer(
            db, carrier, admin_user, "viewer_payfee@example.com"
        )

        response = await client.post(
            f"/api/v1/carriers/{carrier.id}/permits/portal/pay-past-due-fee"
            "?permit_type=california_ctc",
            headers={"Authorization": f"Bearer {viewer_token}"},
            json={"vehicle_id": 1},
        )
        assert response.status_code == 403

    @pytest.mark.asyncio
    async def test_pay_past_due_fee_requires_auth(
        self,
        client: AsyncClient,
        db: AsyncSession,
        admin_user: User,
    ):
        """No auth header → 401."""
        carrier = await _create_carrier(db, admin_user, "9960008")

        response = await client.post(
            f"/api/v1/carriers/{carrier.id}/permits/portal/pay-past-due-fee"
            "?permit_type=california_ctc",
            json={"vehicle_id": 1},
        )
        assert response.status_code == 401


# ===========================================================================
# GET /portal/task/{task_id} — permit task status
# ===========================================================================


class TestGetPermitTaskStatusEndpoint:
    """GET /api/v1/carriers/{client_id}/permits/portal/task/{task_id}"""

    @pytest.mark.asyncio
    async def test_get_task_status_returns_pending(
        self,
        client: AsyncClient,
        db: AsyncSession,
        admin_user: User,
        admin_token: str,
        monkeypatch,
    ):
        """PENDING task with no args (just dispatched) → 200 with status PENDING,
        result null."""
        carrier = await _create_carrier(db, admin_user, "9950001")

        from unittest.mock import MagicMock

        mock_result = MagicMock()
        mock_result.status = "PENDING"
        mock_result.args = None
        mock_result.ready.return_value = False

        import src.workers.celery_app as celery_mod

        monkeypatch.setattr(celery_mod.app, "AsyncResult", lambda task_id: mock_result)

        response = await client.get(
            f"/api/v1/carriers/{carrier.id}/permits/portal/task/some-task-uuid",
            headers={"Authorization": f"Bearer {admin_token}"},
        )
        assert response.status_code == 200
        data = response.json()
        assert data["status"] == "PENDING"
        assert data["result"] is None

    @pytest.mark.asyncio
    async def test_get_task_status_wrong_carrier_returns_404(
        self,
        client: AsyncClient,
        db: AsyncSession,
        admin_user: User,
        admin_token: str,
        monkeypatch,
    ):
        """Task args[0] is a different carrier_id → 404."""
        carrier = await _create_carrier(db, admin_user, "9950002")

        from unittest.mock import MagicMock

        mock_result = MagicMock()
        mock_result.status = "SUCCESS"
        mock_result.args = [999]  # Different carrier ID
        mock_result.ready.return_value = True
        mock_result.successful.return_value = True
        mock_result.result = {"document_id": 42}

        import src.workers.celery_app as celery_mod

        monkeypatch.setattr(celery_mod.app, "AsyncResult", lambda task_id: mock_result)

        response = await client.get(
            f"/api/v1/carriers/{carrier.id}/permits/portal/task/another-task-uuid",
            headers={"Authorization": f"Bearer {admin_token}"},
        )
        assert response.status_code == 404

    @pytest.mark.asyncio
    async def test_get_task_status_requires_auth(
        self,
        client: AsyncClient,
        db: AsyncSession,
        admin_user: User,
    ):
        """No auth header → 401."""
        carrier = await _create_carrier(db, admin_user, "9950003")

        response = await client.get(
            f"/api/v1/carriers/{carrier.id}/permits/portal/task/some-task-uuid",
        )
        assert response.status_code == 401
