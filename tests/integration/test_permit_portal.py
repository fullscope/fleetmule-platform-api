"""
Integration tests for portal interaction endpoints.

Covers portal metadata, carrier permit config CRUD, portal action dispatching,
and permission gates.
"""

from __future__ import annotations

from datetime import UTC, datetime, timedelta

import pytest
from fleetmule_core.models.carrier import Carrier as Client
from fleetmule_core.models.carrier import UserClientMembership
from fleetmule_core.models.carrier_permit_config import CarrierPermitConfig
from fleetmule_core.models.credential import ClientCredential
from fleetmule_core.models.driver import Vehicle, VehicleType
from fleetmule_core.models.permit import (
    PermitFetchStatus,
    PermitInventoryFetch,
    PermitPortalVehicle,
    PermitStatus,
    PermitType,
    VehiclePermit,
)
from fleetmule_core.models.user import SystemRoleEnum, User
from fleetmule_core.rbac.carrier_role_service import (
    assign_carrier_role,
    auto_assign_carrier_owner,
)
from httpx import AsyncClient
from sqlmodel import select
from sqlmodel.ext.asyncio.session import AsyncSession

from src.api.v1.endpoints import permit_portal as permit_portal_endpoint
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
            "remove_vehicle",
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
    async def test_create_config_survives_a_failed_sweep_provision(
        self,
        client: AsyncClient,
        db: AsyncSession,
        admin_user: User,
        admin_token: str,
        monkeypatch,
    ):
        """A failed sweep provision is logged, not turned into a 500.

        The config is already committed by the time the sweep row is seeded,
        so a failure there must not lose the carrier the thing it asked for.
        The trap is the recovery itself: ``db.rollback()`` expires every
        in-session object regardless of ``expire_on_commit=False``, so reading
        ``config`` afterwards raises MissingGreenlet and 500s the request that
        the fallback exists to keep alive.
        """
        carrier = await _create_carrier(db, admin_user, "9400012")
        # Read before the request: the endpoint's own rollback expires every
        # object in this session, ``carrier`` included, and re-reading one here
        # would fail the test on the very trap it is checking the endpoint for.
        carrier_id = carrier.id

        async def _boom(*args, **kwargs):
            raise RuntimeError("scheduled_tasks unavailable")

        monkeypatch.setattr(
            permit_portal_endpoint, "ensure_permit_inventory_fetch_task", _boom
        )

        response = await client.post(
            f"/api/v1/carriers/{carrier_id}/permits/config",
            headers={"Authorization": f"Bearer {admin_token}"},
            json={"permit_type": "kentucky", "config_data": {"kyu": "741232"}},
        )

        assert response.status_code == 201
        data = response.json()
        assert data["permit_type"] == "kentucky"
        assert data["client_id"] == carrier_id
        assert data["config_data"] == {"kyu": "741232"}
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


class TestCreatePermitConfigCredentialOwnership:
    """Create linked any credential id, as update already refused (ENG-993)."""

    @pytest.mark.asyncio
    @pytest.mark.parametrize(("owner", "expected"), [("other", 422), ("same", 201)])
    async def test_credential_must_be_the_carriers(
        self,
        client: AsyncClient,
        db: AsyncSession,
        admin_user: User,
        admin_token: str,
        owner: str,
        expected: int,
    ):
        carrier = await _create_carrier(db, admin_user, "9400201")
        other = Client(name="Other Permit Co", usdot_number="9400202")
        await other.save(db)
        cred = ClientCredential(
            client_id=carrier.id if owner == "same" else other.id,
            portal_name="kentucky_permit_portal",
            username="u",
            password="p",
        )
        await cred.save(db)

        response = await client.post(
            f"/api/v1/carriers/{carrier.id}/permits/config",
            headers={"Authorization": f"Bearer {admin_token}"},
            json={"permit_type": "kentucky", "credential_id": cred.id},
        )

        assert response.status_code == expected, response.text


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

    @pytest.mark.asyncio
    async def test_update_config_credential_change_resets_verified(
        self,
        client: AsyncClient,
        db: AsyncSession,
        admin_user: User,
        admin_token: str,
    ):
        """Linking a different credential resets credential_verified to False."""
        carrier = await _create_carrier(db, admin_user, "9500005")
        cred_a = ClientCredential(
            client_id=carrier.id,
            portal_name="kentucky_permit_portal",
            username="user_a",
            password="pass_a",
        )
        await cred_a.save(db)
        cred_b = ClientCredential(
            client_id=carrier.id,
            portal_name="kentucky_permit_portal",
            username="user_b",
            password="pass_b",
        )
        await cred_b.save(db)
        config = CarrierPermitConfig(
            client_id=carrier.id,
            permit_type=PermitType.kentucky,
            credential_id=cred_a.id,
            credential_verified=True,
            is_active=True,
            config_data={},
        )
        await config.save(db)

        response = await client.patch(
            f"/api/v1/carriers/{carrier.id}/permits/config/{config.id}",
            headers={"Authorization": f"Bearer {admin_token}"},
            json={"credential_id": cred_b.id},
        )
        assert response.status_code == 200
        data = response.json()
        assert data["credential_id"] == cred_b.id
        assert data["credential_verified"] is False

    @pytest.mark.asyncio
    async def test_update_config_non_credential_change_keeps_verified(
        self,
        client: AsyncClient,
        db: AsyncSession,
        admin_user: User,
        admin_token: str,
    ):
        """Updating unrelated fields must NOT reset credential_verified."""
        carrier = await _create_carrier(db, admin_user, "9500006")
        cred = ClientCredential(
            client_id=carrier.id,
            portal_name="kentucky_permit_portal",
            username="user_keep",
            password="pass_keep",
        )
        await cred.save(db)
        config = CarrierPermitConfig(
            client_id=carrier.id,
            permit_type=PermitType.kentucky,
            credential_id=cred.id,
            credential_verified=True,
            is_active=True,
            config_data={},
        )
        await config.save(db)

        response = await client.patch(
            f"/api/v1/carriers/{carrier.id}/permits/config/{config.id}",
            headers={"Authorization": f"Bearer {admin_token}"},
            json={"auto_sync": True},
        )
        assert response.status_code == 200
        data = response.json()
        assert data["credential_verified"] is True
        assert data["auto_sync"] is True


# ===========================================================================
# PATCH /credentials/{id} — editing a linked credential's login secrets resets
# credential_verified on every permit config that uses it
# ===========================================================================


class TestCredentialSecretChangeResetsVerification:
    """PATCH /api/v1/carriers/{client_id}/credentials/{credential_id}"""

    async def _setup(
        self, db: AsyncSession, admin_user: User, usdot: str
    ) -> tuple[Client, ClientCredential, CarrierPermitConfig]:
        carrier = await _create_carrier(db, admin_user, usdot)
        cred = ClientCredential(
            client_id=carrier.id,
            portal_name="kentucky_permit_portal",
            username="user_sec",
            password="old_pass",
            notes="original note",
        )
        await cred.save(db)
        config = CarrierPermitConfig(
            client_id=carrier.id,
            permit_type=PermitType.kentucky,
            credential_id=cred.id,
            credential_verified=True,
            is_active=True,
            config_data={},
        )
        await config.save(db)
        return carrier, cred, config

    async def _config_verified(
        self, client: AsyncClient, carrier: Client, config_id: int, token: str
    ) -> bool:
        resp = await client.get(
            f"/api/v1/carriers/{carrier.id}/permits/config",
            headers={"Authorization": f"Bearer {token}"},
        )
        assert resp.status_code == 200
        cfg = next(c for c in resp.json() if c["id"] == config_id)
        return cfg["credential_verified"]

    @pytest.mark.asyncio
    async def test_password_change_resets_linked_config(
        self,
        client: AsyncClient,
        db: AsyncSession,
        admin_user: User,
        admin_token: str,
    ):
        """Changing the password unverifies every config using the credential."""
        carrier, cred, config = await self._setup(db, admin_user, "9500007")

        response = await client.patch(
            f"/api/v1/carriers/{carrier.id}/credentials/{cred.id}",
            headers={"Authorization": f"Bearer {admin_token}"},
            json={"password": "new_pass"},
        )
        assert response.status_code == 200
        assert (
            await self._config_verified(client, carrier, config.id, admin_token)
            is False
        )

    @pytest.mark.asyncio
    async def test_secondary_identifier_change_resets_linked_config(
        self,
        client: AsyncClient,
        db: AsyncSession,
        admin_user: User,
        admin_token: str,
    ):
        """secondary_identifier is a login secret (NY OSCAR Tax ID) → resets."""
        carrier, cred, config = await self._setup(db, admin_user, "9500011")

        response = await client.patch(
            f"/api/v1/carriers/{carrier.id}/credentials/{cred.id}",
            headers={"Authorization": f"Bearer {admin_token}"},
            json={"secondary_identifier": "12-3456789"},
        )
        assert response.status_code == 200
        assert response.json()["secondary_identifier"] == "12-3456789"
        assert (
            await self._config_verified(client, carrier, config.id, admin_token)
            is False
        )

    @pytest.mark.asyncio
    async def test_username_change_resets_linked_config(
        self,
        client: AsyncClient,
        db: AsyncSession,
        admin_user: User,
        admin_token: str,
    ):
        """Changing the username also unverifies the linked config."""
        carrier, cred, config = await self._setup(db, admin_user, "9500012")

        response = await client.patch(
            f"/api/v1/carriers/{carrier.id}/credentials/{cred.id}",
            headers={"Authorization": f"Bearer {admin_token}"},
            json={"username": "brand_new_user"},
        )
        assert response.status_code == 200
        assert (
            await self._config_verified(client, carrier, config.id, admin_token)
            is False
        )

    @pytest.mark.asyncio
    async def test_same_value_password_write_keeps_verified(
        self,
        client: AsyncClient,
        db: AsyncSession,
        admin_user: User,
        admin_token: str,
    ):
        """Re-writing the SAME password value is not a change → stays verified."""
        carrier, cred, config = await self._setup(db, admin_user, "9500013")

        response = await client.patch(
            f"/api/v1/carriers/{carrier.id}/credentials/{cred.id}",
            headers={"Authorization": f"Bearer {admin_token}"},
            json={"password": "old_pass"},  # identical to the fixture value
        )
        assert response.status_code == 200
        assert (
            await self._config_verified(client, carrier, config.id, admin_token) is True
        )

    @pytest.mark.asyncio
    async def test_non_secret_change_keeps_verified(
        self,
        client: AsyncClient,
        db: AsyncSession,
        admin_user: User,
        admin_token: str,
    ):
        """Editing a non-secret field (notes) must NOT reset verification."""
        carrier, cred, config = await self._setup(db, admin_user, "9500008")

        response = await client.patch(
            f"/api/v1/carriers/{carrier.id}/credentials/{cred.id}",
            headers={"Authorization": f"Bearer {admin_token}"},
            json={"notes": "just a different note"},
        )
        assert response.status_code == 200
        assert (
            await self._config_verified(client, carrier, config.id, admin_token) is True
        )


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
        # A caller that repeats only the first clause tells the user the whole
        # portal is unsupported. Oregon can list its vehicles, so the message
        # says which call does that.
        assert "vehicles can still be listed" in detail
        assert "inventory fetch" in detail

    @pytest.mark.asyncio
    async def test_trigger_sync_uninvestigated_portal_is_not_offered_a_listing(
        self,
        client: AsyncClient,
        db: AsyncSession,
        admin_user: User,
        admin_token: str,
    ):
        """A portal with no listing either must not be pointed at one — the
        fetch would 404 in turn, and the caller would relay a suggestion that
        cannot work."""
        carrier = await _create_carrier(db, admin_user, "9600009")
        response = await client.post(
            f"/api/v1/carriers/{carrier.id}/permits/portal/sync?permit_type=irp",
            headers={"Authorization": f"Bearer {admin_token}"},
        )
        assert response.status_code == 404
        detail = response.json()["detail"]
        assert "not yet investigated" in detail
        assert "vehicles can still be listed" not in detail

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
        # A real vehicle: the endpoint resolves and tenant-checks it on the
        # request path (like remove-vehicle does), so a fabricated id is a 404
        # rather than a dispatch the worker later discards.
        vehicle = Vehicle(
            client_id=carrier.id,
            unit_number="4201",
            vin="1FUJGLDR8CLBP8834",
            type=VehicleType.tractor,
        )
        await vehicle.save(db)

        dispatched: list = []

        def fake_send_task(name, args=None, **kwargs):
            dispatched.append({"name": name, "args": args})

            class FakeTask:
                id = "fake-add-vehicle-task"

            return FakeTask()

        import src.workers.celery_app as celery_mod

        monkeypatch.setattr(celery_mod.app, "send_task", fake_send_task)

        payload = {"vehicle_id": vehicle.id}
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
    async def test_add_vehicle_for_another_carriers_vehicle_is_404(
        self,
        client: AsyncClient,
        db: AsyncSession,
        admin_user: User,
        admin_token: str,
        monkeypatch,
    ):
        """Tenant check on the request path, not in the worker: a foreign id
        must never reach a dispatched enrollment."""
        carrier = await _create_carrier(db, admin_user, "9700002")
        other = await _create_carrier(db, admin_user, "9700003")
        foreign = Vehicle(
            client_id=other.id,
            unit_number="7",
            vin="1FUJGLDR8CLBP8835",
            type=VehicleType.tractor,
        )
        await foreign.save(db)

        dispatched: list = []
        import src.workers.celery_app as celery_mod

        monkeypatch.setattr(
            celery_mod.app, "send_task", lambda *a, **k: dispatched.append(a)
        )

        response = await client.post(
            f"/api/v1/carriers/{carrier.id}/permits/portal/add-vehicle?permit_type=kentucky",
            headers={"Authorization": f"Bearer {admin_token}"},
            json={"vehicle_id": foreign.id},
        )

        assert response.status_code == 404
        assert dispatched == []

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
    async def test_permit_type_is_required(
        self,
        client: AsyncClient,
        db: AsyncSession,
        admin_user: User,
        admin_token: str,
        monkeypatch,
    ):
        """Omitting the state must be refused, not defaulted.

        This route reaches an irreversible, non-refundable cancellation, and a
        carrier can hold permits in several states. A default would answer
        "which state" for a caller that never said — cancelling a real permit
        somewhere nobody named. A 422 is recoverable; the cancellation is not.
        The agent manifest reads ``required`` from this signature, so the
        assertion also pins what the model is allowed to omit.
        """
        carrier = await _create_carrier(db, admin_user, "9800040")

        dispatched: list = []

        def fake_send_task(name, args=None, **kwargs):
            dispatched.append({"name": name, "args": args})

            class FakeTask:
                id = "should-not-be-reached"

            return FakeTask()

        import src.workers.celery_app as celery_mod

        monkeypatch.setattr(celery_mod.app, "send_task", fake_send_task)

        response = await client.post(
            f"/api/v1/carriers/{carrier.id}/permits/portal/remove-vehicle",
            headers={"Authorization": f"Bearer {admin_token}"},
            json={"vin": "1HGCM82633A123456", "portal_vehicle_guid": "abc-123-guid"},
        )

        assert response.status_code == 422
        assert dispatched == []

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
    async def test_remove_vehicle_oregon_dispatches_task(
        self,
        client: AsyncClient,
        db: AsyncSession,
        admin_user: User,
        admin_token: str,
        monkeypatch,
    ):
        """Oregon cancels enrollments — the portal GUID is its unit number."""
        carrier = await _create_carrier(db, admin_user, "9800002")

        dispatched: list = []

        def fake_send_task(name, args=None, **kwargs):
            dispatched.append({"name": name, "args": args})

            class FakeTask:
                id = "fake-or-remove-task"

            return FakeTask()

        import src.workers.celery_app as celery_mod

        monkeypatch.setattr(celery_mod.app, "send_task", fake_send_task)

        response = await client.post(
            f"/api/v1/carriers/{carrier.id}/permits/portal/remove-vehicle?permit_type=oregon",
            headers={"Authorization": f"Bearer {admin_token}"},
            json={"vin": "3AKJHHDR8LSLH1860", "portal_vehicle_guid": "51860"},
        )
        assert response.status_code == 202
        assert dispatched[0]["args"][1] == "oregon"
        assert dispatched[0]["args"][3] == "51860"

    @pytest.mark.asyncio
    async def test_remove_vehicle_new_mexico_dispatches_task(
        self,
        client: AsyncClient,
        db: AsyncSession,
        admin_user: User,
        admin_token: str,
        monkeypatch,
    ):
        """New Mexico cancels weight-distance permits — the portal GUID is its
        unit number."""
        carrier = await _create_carrier(db, admin_user, "9800003")

        dispatched: list = []

        def fake_send_task(name, args=None, **kwargs):
            dispatched.append({"name": name, "args": args})

            class FakeTask:
                id = "fake-nm-remove-task"

            return FakeTask()

        import src.workers.celery_app as celery_mod

        monkeypatch.setattr(celery_mod.app, "send_task", fake_send_task)

        response = await client.post(
            f"/api/v1/carriers/{carrier.id}/permits/portal/remove-vehicle?permit_type=new_mexico",
            headers={"Authorization": f"Bearer {admin_token}"},
            json={"vin": "3AKJHHDR4NSMX8204", "portal_vehicle_guid": "0002"},
        )
        assert response.status_code == 202
        assert dispatched[0]["args"][1] == "new_mexico"
        assert dispatched[0]["args"][3] == "0002"

    @pytest.mark.asyncio
    async def test_remove_vehicle_new_york_returns_503_and_dispatches_nothing(
        self,
        client: AsyncClient,
        db: AsyncSession,
        admin_user: User,
        admin_token: str,
        monkeypatch,
    ):
        """OSCAR's automation only runs headed, and the worker image has no display.

        Dispatching anyway burns a worker slot until the soft time limit and
        then reports a failure that reads like the portal's fault — the one
        message that must not be sent about a cancellation whose outcome
        nobody knows. 503 says the portal supports this and we cannot run it,
        which is the true statement.
        """
        carrier = await _create_carrier(db, admin_user, "9800004")

        dispatched: list = []

        def fake_send_task(name, args=None, **kwargs):
            dispatched.append({"name": name, "args": args})

            class FakeTask:
                id = "fake-ny-remove-task"

            return FakeTask()

        import src.workers.celery_app as celery_mod

        monkeypatch.setattr(celery_mod.app, "send_task", fake_send_task)

        response = await client.post(
            f"/api/v1/carriers/{carrier.id}/permits/portal/remove-vehicle?permit_type=new_york",
            headers={"Authorization": f"Bearer {admin_token}"},
            json={"vin": "1FUJGLDR5CLBP8834"},
        )
        assert response.status_code == 503
        assert dispatched == []

    @pytest.mark.asyncio
    async def test_a_second_cancellation_for_the_same_vehicle_is_refused(
        self,
        client: AsyncClient,
        db: AsyncSession,
        admin_user: User,
        admin_token: str,
        monkeypatch,
    ):
        """A double-click must not put two cancellations on the same vehicle.

        The second job may reach the portal after the first has cancelled —
        or after the carrier has bought the permit again.
        """
        carrier = await _create_carrier(db, admin_user, "9800020")

        dispatched: list = []

        def fake_send_task(name, args=None, **kwargs):
            dispatched.append({"name": name, "args": args})

            class FakeTask:
                id = "fake-dupe-task"

            return FakeTask()

        import src.workers.celery_app as celery_mod

        monkeypatch.setattr(celery_mod.app, "send_task", fake_send_task)

        claimed: set[str] = set()

        async def fake_claim(client_id, permit_type, vin):
            key = f"{client_id}:{permit_type.value}:{vin}"
            if key in claimed:
                return False
            claimed.add(key)
            return True

        import src.api.v1.endpoints.permit_portal as endpoint_mod

        monkeypatch.setattr(endpoint_mod, "_claim_cancellation", fake_claim)

        url = (
            f"/api/v1/carriers/{carrier.id}/permits/portal/remove-vehicle"
            "?permit_type=new_mexico"
        )
        headers = {"Authorization": f"Bearer {admin_token}"}
        body = {"vin": "3AKJHHDR4NSMX8204", "portal_vehicle_guid": "0002"}

        first = await client.post(url, headers=headers, json=body)
        second = await client.post(url, headers=headers, json=body)

        assert first.status_code == 202
        assert second.status_code == 409
        assert len(dispatched) == 1

    @pytest.mark.asyncio
    async def test_a_cancellation_for_a_different_vehicle_is_not_blocked(
        self,
        client: AsyncClient,
        db: AsyncSession,
        admin_user: User,
        admin_token: str,
        monkeypatch,
    ):
        """The claim is per vehicle and state, not per carrier."""
        carrier = await _create_carrier(db, admin_user, "9800021")

        dispatched: list = []

        def fake_send_task(name, args=None, **kwargs):
            dispatched.append({"name": name, "args": args})

            class FakeTask:
                id = "fake-other-task"

            return FakeTask()

        import src.workers.celery_app as celery_mod

        monkeypatch.setattr(celery_mod.app, "send_task", fake_send_task)

        claimed: set[str] = set()

        async def fake_claim(client_id, permit_type, vin):
            key = f"{client_id}:{permit_type.value}:{vin}"
            if key in claimed:
                return False
            claimed.add(key)
            return True

        import src.api.v1.endpoints.permit_portal as endpoint_mod

        monkeypatch.setattr(endpoint_mod, "_claim_cancellation", fake_claim)

        url = (
            f"/api/v1/carriers/{carrier.id}/permits/portal/remove-vehicle"
            "?permit_type=new_mexico"
        )
        headers = {"Authorization": f"Bearer {admin_token}"}

        first = await client.post(
            url, headers=headers, json={"vin": "3AKJHHDR4NSMX8204"}
        )
        second = await client.post(
            url, headers=headers, json={"vin": "1FUJGLDR5CLBP8834"}
        )

        assert first.status_code == 202
        assert second.status_code == 202
        assert len(dispatched) == 2

    @pytest.mark.asyncio
    async def test_the_claim_grants_when_redis_is_unavailable(self, monkeypatch):
        """A Redis outage must not take permit cancellation down with it."""
        from src.api.v1.endpoints.permit_portal import _claim_cancellation

        class _Boom:
            @staticmethod
            def from_url(url):
                raise ConnectionError("redis unreachable")

        import redis.asyncio as redis_asyncio

        monkeypatch.setattr(redis_asyncio, "Redis", _Boom)

        from src.settings.settings import get_settings

        settings = get_settings()
        monkeypatch.setattr(settings, "REDIS_URL", "redis://unreachable:6379/0")

        assert await _claim_cancellation(1, PermitType.new_mexico, "VIN") is True

    @pytest.mark.asyncio
    async def test_remove_vehicle_unsupported_portal_returns_404(
        self,
        client: AsyncClient,
        db: AsyncSession,
        admin_user: User,
        admin_token: str,
    ):
        """A permit type with no portal automation at all → 404."""
        carrier = await _create_carrier(db, admin_user, "9800014")
        response = await client.post(
            f"/api/v1/carriers/{carrier.id}/permits/portal/remove-vehicle?permit_type=lease_agreement",
            headers={"Authorization": f"Bearer {admin_token}"},
            json={"vin": "1HGCM82633A123456", "portal_vehicle_guid": "guid-1"},
        )
        assert response.status_code == 404

    @pytest.mark.asyncio
    async def test_remove_vehicle_california_returns_404(
        self,
        client: AsyncClient,
        db: AsyncSession,
        admin_user: User,
        admin_token: str,
    ):
        """CTC has no cancel implementation, so it must not accept the job."""
        carrier = await _create_carrier(db, admin_user, "9800020")
        response = await client.post(
            f"/api/v1/carriers/{carrier.id}/permits/portal/remove-vehicle?permit_type=california_ctc",
            headers={"Authorization": f"Bearer {admin_token}"},
            json={"vin": "1HGCM82633A123456"},
        )
        assert response.status_code == 404

    @pytest.mark.asyncio
    async def test_remove_vehicle_kentucky_reuses_the_synced_portal_id(
        self,
        client: AsyncClient,
        db: AsyncSession,
        admin_user: User,
        admin_token: str,
        monkeypatch,
    ):
        """The inventory sync already stored KYU's id — don't ask for it again.

        Making the caller re-fetch inventory to hand back a value we hold is
        the same avoidable round-trip the VIN resolution removes.
        """
        carrier = await _create_carrier(db, admin_user, "9800022")
        vehicle = Vehicle(
            client_id=carrier.id,
            unit_number="6623",
            vin="3AKJHHDR4NSMX8204",
            vehicle_type=VehicleType.tractor,
        )
        await vehicle.save(db)
        permit = VehiclePermit(
            client_id=carrier.id,
            vehicle_id=vehicle.id,
            permit_type=PermitType.kentucky,
            status=PermitStatus.synced,
            portal_vehicle_guid="ky-guid-9f2c",
        )
        await permit.save(db)

        dispatched: list = []

        def fake_send_task(name, args=None, **kwargs):
            dispatched.append({"name": name, "args": args})

            class FakeTask:
                id = "fake-ky-remove-task"

            return FakeTask()

        import src.workers.celery_app as celery_mod

        monkeypatch.setattr(celery_mod.app, "send_task", fake_send_task)

        response = await client.post(
            f"/api/v1/carriers/{carrier.id}/permits/portal/remove-vehicle?permit_type=kentucky",
            headers={"Authorization": f"Bearer {admin_token}"},
            json={"vehicle_id": vehicle.id},
        )
        assert response.status_code == 202
        assert dispatched[0]["args"][3] == "ky-guid-9f2c"

    @pytest.mark.asyncio
    async def test_remove_vehicle_kentucky_skips_a_blank_stored_id(
        self,
        client: AsyncClient,
        db: AsyncSession,
        admin_user: User,
        admin_token: str,
        monkeypatch,
    ):
        """A blank id must not outrank the sibling row holding the real one."""
        carrier = await _create_carrier(db, admin_user, "9800025")
        vehicle = Vehicle(
            client_id=carrier.id,
            unit_number="6623",
            vin="3AKJHHDR4NSMX8204",
            vehicle_type=VehicleType.tractor,
        )
        await vehicle.save(db)
        # The blank row syncs later, so ordering alone would pick it.
        real = VehiclePermit(
            client_id=carrier.id,
            vehicle_id=vehicle.id,
            permit_type=PermitType.kentucky,
            status=PermitStatus.synced,
            portal_vehicle_guid="ky-guid-real",
            last_synced_at=datetime(2026, 8, 1, tzinfo=UTC),
        )
        await real.save(db)
        blank = VehiclePermit(
            client_id=carrier.id,
            vehicle_id=vehicle.id,
            permit_type=PermitType.kentucky,
            status=PermitStatus.synced,
            portal_vehicle_guid="",
            last_synced_at=datetime(2026, 8, 10, tzinfo=UTC),
        )
        await blank.save(db)

        dispatched: list = []

        def fake_send_task(name, args=None, **kwargs):
            dispatched.append({"name": name, "args": args})

            class FakeTask:
                id = "fake-ky-blank-task"

            return FakeTask()

        import src.workers.celery_app as celery_mod

        monkeypatch.setattr(celery_mod.app, "send_task", fake_send_task)

        response = await client.post(
            f"/api/v1/carriers/{carrier.id}/permits/portal/remove-vehicle?permit_type=kentucky",
            headers={"Authorization": f"Bearer {admin_token}"},
            json={"vehicle_id": vehicle.id},
        )
        assert response.status_code == 202
        assert dispatched[0]["args"][3] == "ky-guid-real"

    @pytest.mark.asyncio
    async def test_remove_vehicle_kentucky_does_not_borrow_another_carriers_id(
        self,
        client: AsyncClient,
        db: AsyncSession,
        admin_user: User,
        admin_token: str,
    ):
        """A VIN can repeat across tenants; the stored id must not cross over."""
        carrier = await _create_carrier(db, admin_user, "9800023")
        other = await _create_carrier(db, admin_user, "9800024")
        shared_vin = "3AKJHHDR4NSMX8204"

        other_vehicle = Vehicle(
            client_id=other.id,
            unit_number="1111",
            vin=shared_vin,
            vehicle_type=VehicleType.tractor,
        )
        await other_vehicle.save(db)
        other_permit = VehiclePermit(
            client_id=other.id,
            vehicle_id=other_vehicle.id,
            permit_type=PermitType.kentucky,
            status=PermitStatus.synced,
            portal_vehicle_guid="other-carrier-guid",
        )
        await other_permit.save(db)

        response = await client.post(
            f"/api/v1/carriers/{carrier.id}/permits/portal/remove-vehicle?permit_type=kentucky",
            headers={"Authorization": f"Bearer {admin_token}"},
            json={"vin": shared_vin},
        )
        assert response.status_code == 422

    @pytest.mark.asyncio
    async def test_remove_vehicle_kentucky_without_portal_guid_is_rejected(
        self,
        client: AsyncClient,
        db: AsyncSession,
        admin_user: User,
        admin_token: str,
        monkeypatch,
    ):
        """KYU matches on its own id, so a VIN alone cannot select a vehicle.

        Refused up front rather than dispatched — the job would otherwise run
        for minutes and fail with nothing for the user to act on.
        """
        carrier = await _create_carrier(db, admin_user, "9800021")
        vehicle = Vehicle(
            client_id=carrier.id,
            unit_number="6623",
            vin="3AKJHHDR4NSMX8204",
            vehicle_type=VehicleType.tractor,
        )
        await vehicle.save(db)

        dispatched: list = []

        def fake_send_task(name, args=None, **kwargs):
            dispatched.append({"name": name, "args": args})

            class FakeTask:
                id = "should-not-happen"

            return FakeTask()

        import src.workers.celery_app as celery_mod

        monkeypatch.setattr(celery_mod.app, "send_task", fake_send_task)

        response = await client.post(
            f"/api/v1/carriers/{carrier.id}/permits/portal/remove-vehicle?permit_type=kentucky",
            headers={"Authorization": f"Bearer {admin_token}"},
            json={"vehicle_id": vehicle.id},
        )
        assert response.status_code == 422
        assert "inventory" in response.json()["detail"].lower()
        assert dispatched == []

    @pytest.mark.asyncio
    async def test_remove_vehicle_accepts_a_vehicle_id_and_resolves_the_vin(
        self,
        client: AsyncClient,
        db: AsyncSession,
        admin_user: User,
        admin_token: str,
        monkeypatch,
    ):
        """vehicle_id alone is enough — the VIN comes off the fleet record.

        Requiring the portal GUID would force the caller through an inventory
        scan first, which is what made cancellation unreachable for Molly.
        """
        carrier = await _create_carrier(db, admin_user, "9800015")
        vehicle = Vehicle(
            client_id=carrier.id,
            unit_number="6623",
            vin="3AKJHHDR4NSMX8204",
            vehicle_type=VehicleType.tractor,
        )
        await vehicle.save(db)

        dispatched: list = []

        def fake_send_task(name, args=None, **kwargs):
            dispatched.append({"name": name, "args": args})

            class FakeTask:
                id = "fake-vid-remove-task"

            return FakeTask()

        import src.workers.celery_app as celery_mod

        monkeypatch.setattr(celery_mod.app, "send_task", fake_send_task)

        response = await client.post(
            f"/api/v1/carriers/{carrier.id}/permits/portal/remove-vehicle?permit_type=new_mexico",
            headers={"Authorization": f"Bearer {admin_token}"},
            json={"vehicle_id": vehicle.id},
        )
        assert response.status_code == 202
        assert dispatched[0]["args"][2] == "3AKJHHDR4NSMX8204"
        assert dispatched[0]["args"][3] == ""

    @pytest.mark.asyncio
    async def test_remove_vehicle_rejects_a_vehicle_from_another_carrier(
        self,
        client: AsyncClient,
        db: AsyncSession,
        admin_user: User,
        admin_token: str,
        monkeypatch,
    ):
        """A vehicle_id from another tenant must 404 before anything dispatches."""
        carrier = await _create_carrier(db, admin_user, "9800016")
        other = await _create_carrier(db, admin_user, "9800017")
        foreign = Vehicle(
            client_id=other.id,
            unit_number="9999",
            vin="1HGCM82633A123456",
            vehicle_type=VehicleType.tractor,
        )
        await foreign.save(db)

        dispatched: list = []

        def fake_send_task(name, args=None, **kwargs):
            dispatched.append({"name": name, "args": args})

            class FakeTask:
                id = "should-not-happen"

            return FakeTask()

        import src.workers.celery_app as celery_mod

        monkeypatch.setattr(celery_mod.app, "send_task", fake_send_task)

        response = await client.post(
            f"/api/v1/carriers/{carrier.id}/permits/portal/remove-vehicle?permit_type=new_mexico",
            headers={"Authorization": f"Bearer {admin_token}"},
            json={"vehicle_id": foreign.id},
        )
        assert response.status_code == 404
        # Cancellation is irreversible — it must not reach the queue at all.
        assert dispatched == []

    @pytest.mark.asyncio
    async def test_remove_vehicle_without_any_identifier_is_rejected(
        self,
        client: AsyncClient,
        db: AsyncSession,
        admin_user: User,
        admin_token: str,
    ):
        """Neither vehicle_id nor vin → 422, not a job against an empty VIN."""
        carrier = await _create_carrier(db, admin_user, "9800018")
        response = await client.post(
            f"/api/v1/carriers/{carrier.id}/permits/portal/remove-vehicle?permit_type=new_mexico",
            headers={"Authorization": f"Bearer {admin_token}"},
            json={"portal_vehicle_guid": "0002"},
        )
        assert response.status_code == 422

    @pytest.mark.asyncio
    async def test_remove_vehicle_for_a_vehicle_with_no_vin_is_rejected(
        self,
        client: AsyncClient,
        db: AsyncSession,
        admin_user: User,
        admin_token: str,
    ):
        """A vehicle without a VIN cannot be matched on any portal."""
        carrier = await _create_carrier(db, admin_user, "9800019")
        vehicle = Vehicle(
            client_id=carrier.id,
            unit_number="0001",
            vin=None,
            vehicle_type=VehicleType.tractor,
        )
        await vehicle.save(db)

        response = await client.post(
            f"/api/v1/carriers/{carrier.id}/permits/portal/remove-vehicle?permit_type=new_mexico",
            headers={"Authorization": f"Bearer {admin_token}"},
            json={"vehicle_id": vehicle.id},
        )
        assert response.status_code == 422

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

    @pytest.mark.asyncio
    async def test_success_result_never_leaks_internal_failure_fields(
        self,
        client: AsyncClient,
        db: AsyncSession,
        admin_user: User,
        admin_token: str,
        monkeypatch,
    ):
        """PERM-LEAK-02 acceptance: a SUCCESS Celery result carrying
        ``failure.suggested_action``, ``evidence`` (with a presigned S3 URL
        carrying AWS STS credentials), and a top-level ``s3_key`` comes back
        with none of those keys — only the catalogue's public failure view
        and the allowlisted success keys.

        This is the exact shape from the audit's trace 01a064d599d5256d
        6737871985c8e030: the task completed (``SUCCESS``) with
        ``result["success"] is False`` inside it (an application-level
        failure, not a Celery-level one), and the raw ``failure`` dict is
        what used to reach the web app AND the AI agent verbatim.
        """
        carrier = await _create_carrier(db, admin_user, "9950004")

        from unittest.mock import MagicMock

        leaked_result = {
            "success": False,
            "error": "kyid_setup_required",
            "message": "The KYID risk check may be blocking automated logins.",
            "s3_key": "clients/67/vehicle/4090/Permit/kentucky_permit.pdf",
            "failure": {
                "title": "Kentucky login failed",
                "detail": "technical detail nobody should see",
                "category": "kyid_setup_required",
                "suggested_action": (
                    "The KYID risk check may be blocking automated logins."
                ),
                "portal_issue": None,
                "portal_name": None,
                "retry_eligible": False,
                "evidence": {
                    "screenshot_url": (
                        "https://fleetmule-platform-documents-production"
                        ".s3.amazonaws.com/clients/67/vehicle/4090/failure.png"
                        "?AWSAccessKeyId=ASIAEXAMPLE"
                        "&x-amz-security-token=FQoGZXIvYXdzExampleToken"
                        "&Signature=abc123%3D"
                    ),
                    "s3_key": "clients/67/vehicle/4090/Permit/failure.png",
                    "linear_issue": "ENG-4090",
                    "linear_issue_url": "https://linear.app/fleetmule/issue/ENG-4090",
                    "page_url": "https://secure.kentucky.gov/kyu/login",
                    "raw_error": 'TimeoutError: waiting for locator("#totpCode")',
                },
            },
        }

        mock_result = MagicMock()
        mock_result.status = "SUCCESS"
        mock_result.name = (
            "src.workers.tasks.permit_automation.get_permit_document_browser"
        )
        mock_result.args = [carrier.id, "kentucky", 4090, admin_user.id]
        mock_result.ready.return_value = True
        mock_result.successful.return_value = True
        mock_result.result = leaked_result

        import src.workers.celery_app as celery_mod

        monkeypatch.setattr(celery_mod.app, "AsyncResult", lambda task_id: mock_result)

        response = await client.get(
            f"/api/v1/carriers/{carrier.id}/permits/portal/task/leaked-task-uuid",
            headers={"Authorization": f"Bearer {admin_token}"},
        )
        assert response.status_code == 200
        body = response.json()
        raw_text = response.text

        for banned in (
            "suggested_action",
            "evidence",
            "screenshot_url",
            "s3_key",
            "linear_issue",
            "linear_issue_url",
            "page_url",
            "raw_error",
            "AWSAccessKeyId",
            "x-amz-security-token",
            "Signature",
            "detail",
            "technical detail",
            "risk check",
            "automated",
        ):
            assert banned not in raw_text, f"{banned!r} leaked into response body"

        result = body["result"]
        assert result["failure"]["category"] == "kyid_setup_required"
        assert (
            result["failure"]["title"] == "Kentucky KYID account needs one-time setup"
        )
        assert set(result["failure"].keys()) == {
            "title",
            "category",
            "portal_issue",
            "portal_name",
            "retry_eligible",
            "can_proceed_payment",
            "user_message",
        }
        assert result["failure"]["user_message"]
        assert "s3_key" not in result


# ===========================================================================
# Inventory fetch (full portal pull + saved snapshot)
# POST/GET /portal/inventory/fetch[...]  and  GET /portal/inventory/vehicles
# ===========================================================================


async def _create_active_kentucky_config(
    db: AsyncSession, carrier: Client
) -> tuple[ClientCredential, CarrierPermitConfig]:
    """Active Kentucky permit config + linked credential (fetch pre-reqs)."""
    credential = ClientCredential(
        client_id=carrier.id,
        portal_name="kentucky_permit_portal",
        username="ky_user",
        password="ky_pass",
    )
    await credential.save(db)
    config = CarrierPermitConfig(
        client_id=carrier.id,
        permit_type=PermitType.kentucky,
        credential_id=credential.id,
        is_active=True,
        config_data={},
    )
    await config.save(db)
    return credential, config


def _patch_send_task(monkeypatch, dispatched: list, task_id: str = "fetch-task-1"):
    """Stub celery send_task, recording dispatch args and returning a fake id."""

    def fake_send_task(name, args=None, **kwargs):
        dispatched.append({"name": name, "args": args, "kwargs": kwargs})

        class FakeTask:
            id = task_id

        return FakeTask()

    import src.workers.celery_app as celery_mod

    monkeypatch.setattr(celery_mod.app, "send_task", fake_send_task)


class TestStartInventoryFetchEndpoint:
    """POST /api/v1/carriers/{client_id}/permits/portal/inventory/fetch"""

    @pytest.mark.asyncio
    async def test_start_fetch_creates_job_and_dispatches(
        self,
        client: AsyncClient,
        db: AsyncSession,
        admin_user: User,
        admin_token: str,
        monkeypatch,
    ):
        """202 with a pending job row, task dispatched with the job id + carrier."""
        carrier = await _create_carrier(db, admin_user, "9930001")
        await _create_active_kentucky_config(db, carrier)

        dispatched: list = []
        _patch_send_task(monkeypatch, dispatched, task_id="fetch-task-abc")

        response = await client.post(
            f"/api/v1/carriers/{carrier.id}/permits/portal/inventory/fetch"
            "?permit_type=kentucky",
            headers={"Authorization": f"Bearer {admin_token}"},
            json={"notify_on_complete": True},
        )
        assert response.status_code == 202
        data = response.json()
        assert data["status"] == "pending"
        assert data["permit_type"] == "kentucky"
        assert data["notify_on_complete"] is True
        assert data["requested_by"] == admin_user.id
        assert data["celery_task_id"] == "fetch-task-abc"
        fetch_id = data["id"]

        # Task dispatched with [fetch_id, carrier_id, permit_type, user_id].
        assert len(dispatched) == 1
        assert "fetch_full_inventory" in dispatched[0]["name"]
        assert dispatched[0]["args"][0] == fetch_id
        assert dispatched[0]["args"][1] == carrier.id
        assert dispatched[0]["args"][2] == "kentucky"
        assert dispatched[0]["args"][3] == admin_user.id

        # Job persisted with the correlated task id.
        row = await db.get(PermitInventoryFetch, fetch_id)
        assert row is not None
        assert row.status == PermitFetchStatus.pending
        assert row.celery_task_id == "fetch-task-abc"

    @pytest.mark.asyncio
    async def test_start_fetch_defaults_notify_off(
        self,
        client: AsyncClient,
        db: AsyncSession,
        admin_user: User,
        admin_token: str,
        monkeypatch,
    ):
        """An empty body defaults notify_on_complete to False."""
        carrier = await _create_carrier(db, admin_user, "9930002")
        await _create_active_kentucky_config(db, carrier)
        _patch_send_task(monkeypatch, [])

        response = await client.post(
            f"/api/v1/carriers/{carrier.id}/permits/portal/inventory/fetch"
            "?permit_type=kentucky",
            headers={"Authorization": f"Bearer {admin_token}"},
            json={},
        )
        assert response.status_code == 202
        assert response.json()["notify_on_complete"] is False

    @pytest.mark.asyncio
    async def test_start_fetch_accepts_no_body_at_all(
        self,
        client: AsyncClient,
        db: AsyncSession,
        admin_user: User,
        admin_token: str,
        monkeypatch,
    ):
        """A bare POST — no body, not an empty object — starts the fetch.

        This is what the agent surface sends: every field on the body is
        optional, so the tool schema generated from this route lists no
        required body field and the caller sends none. Required, the body made
        that a 422 and put the fetch out of reach from chat entirely.
        """
        carrier = await _create_carrier(db, admin_user, "9930012")
        await _create_active_kentucky_config(db, carrier)
        _patch_send_task(monkeypatch, [])

        response = await client.post(
            f"/api/v1/carriers/{carrier.id}/permits/portal/inventory/fetch"
            "?permit_type=kentucky",
            headers={"Authorization": f"Bearer {admin_token}"},
        )
        assert response.status_code == 202
        assert response.json()["notify_on_complete"] is False

    @pytest.mark.asyncio
    async def test_start_fetch_allowed_on_a_portal_that_cannot_reconcile(
        self,
        client: AsyncClient,
        db: AsyncSession,
        admin_user: User,
        admin_token: str,
        monkeypatch,
    ):
        """Listing a portal and reconciling one are separately gated.

        Oregon can list its vehicles and cannot reconcile, so the same carrier
        gets a 202 here and a 404 from trigger_sync. Reading the second as a
        verdict on the first is what told a user Oregon was unsupported.
        """
        carrier = await _create_carrier(db, admin_user, "9930013")
        credential = ClientCredential(
            client_id=carrier.id,
            portal_name="oregon_permit_portal",
            username="or_user",
            password="or_pass",
        )
        await credential.save(db)
        config = CarrierPermitConfig(
            client_id=carrier.id,
            permit_type=PermitType.oregon,
            credential_id=credential.id,
            is_active=True,
            config_data={},
        )
        await config.save(db)
        _patch_send_task(monkeypatch, [])

        started = await client.post(
            f"/api/v1/carriers/{carrier.id}/permits/portal/inventory/fetch"
            "?permit_type=oregon",
            headers={"Authorization": f"Bearer {admin_token}"},
        )
        assert started.status_code == 202
        assert started.json()["permit_type"] == "oregon"

        reconcile = await client.post(
            f"/api/v1/carriers/{carrier.id}/permits/portal/sync?permit_type=oregon",
            headers={"Authorization": f"Bearer {admin_token}"},
        )
        assert reconcile.status_code == 404

    @pytest.mark.asyncio
    async def test_start_fetch_uninvestigated_portal_returns_404(
        self,
        client: AsyncClient,
        db: AsyncSession,
        admin_user: User,
        admin_token: str,
    ):
        """IRP has no LIST_VEHICLES capability → 404 (not yet investigated)."""
        carrier = await _create_carrier(db, admin_user, "9930003")
        response = await client.post(
            f"/api/v1/carriers/{carrier.id}/permits/portal/inventory/fetch"
            "?permit_type=irp",
            headers={"Authorization": f"Bearer {admin_token}"},
            json={},
        )
        assert response.status_code == 404
        assert "not yet investigated" in response.json()["detail"]

    @pytest.mark.asyncio
    async def test_start_fetch_no_config_returns_422(
        self,
        client: AsyncClient,
        db: AsyncSession,
        admin_user: User,
        admin_token: str,
    ):
        """Kentucky with no active config → 422."""
        carrier = await _create_carrier(db, admin_user, "9930004")
        response = await client.post(
            f"/api/v1/carriers/{carrier.id}/permits/portal/inventory/fetch"
            "?permit_type=kentucky",
            headers={"Authorization": f"Bearer {admin_token}"},
            json={},
        )
        assert response.status_code == 422
        assert "No active permit config" in response.json()["detail"]

    @pytest.mark.asyncio
    async def test_start_fetch_duplicate_in_progress_returns_409(
        self,
        client: AsyncClient,
        db: AsyncSession,
        admin_user: User,
        admin_token: str,
        monkeypatch,
    ):
        """A second fetch while one is in progress for the portal → 409."""
        carrier = await _create_carrier(db, admin_user, "9930005")
        await _create_active_kentucky_config(db, carrier)
        # Pre-existing in-progress run for the same portal.
        existing = PermitInventoryFetch(
            client_id=carrier.id,
            permit_type=PermitType.kentucky,
            status=PermitFetchStatus.in_progress,
        )
        await existing.save(db)
        _patch_send_task(monkeypatch, [])

        response = await client.post(
            f"/api/v1/carriers/{carrier.id}/permits/portal/inventory/fetch"
            "?permit_type=kentucky",
            headers={"Authorization": f"Bearer {admin_token}"},
            json={},
        )
        assert response.status_code == 409
        assert "already in progress" in response.json()["detail"]

    @pytest.mark.asyncio
    async def test_start_fetch_reclaims_run_no_worker_ever_started(
        self,
        client: AsyncClient,
        db: AsyncSession,
        admin_user: User,
        admin_token: str,
        monkeypatch,
    ):
        """A run left ``pending`` by a worker that never claimed it is closed,
        not allowed to 409 the portal forever."""
        carrier = await _create_carrier(db, admin_user, "9930009")
        await _create_active_kentucky_config(db, carrier)
        stranded = PermitInventoryFetch(
            client_id=carrier.id,
            permit_type=PermitType.kentucky,
            status=PermitFetchStatus.pending,
            created_at=datetime.now(UTC) - timedelta(hours=3),
        )
        await stranded.save(db)
        _patch_send_task(monkeypatch, [])

        response = await client.post(
            f"/api/v1/carriers/{carrier.id}/permits/portal/inventory/fetch"
            "?permit_type=kentucky",
            headers={"Authorization": f"Bearer {admin_token}"},
            json={},
        )
        assert response.status_code == 202

        await db.refresh(stranded)
        assert stranded.status == PermitFetchStatus.failed
        assert stranded.failure_summary["category"] == "worker_unavailable"
        # Flagged so a late delivery of the original task bails instead of
        # racing the run we just started.
        assert stranded.cancel_requested is True

    @pytest.mark.asyncio
    async def test_start_fetch_reclaims_run_stuck_cancelling(
        self,
        client: AsyncClient,
        db: AsyncSession,
        admin_user: User,
        admin_token: str,
        monkeypatch,
    ):
        """A cancel no worker ever acknowledged closes as cancelled, and the
        next fetch goes through."""
        carrier = await _create_carrier(db, admin_user, "9930010")
        await _create_active_kentucky_config(db, carrier)
        stuck = PermitInventoryFetch(
            client_id=carrier.id,
            permit_type=PermitType.kentucky,
            status=PermitFetchStatus.pending,
            cancel_requested=True,
            created_at=datetime.now(UTC) - timedelta(hours=3),
            updated_at=datetime.now(UTC) - timedelta(hours=3),
        )
        await stuck.save(db)
        _patch_send_task(monkeypatch, [])

        response = await client.post(
            f"/api/v1/carriers/{carrier.id}/permits/portal/inventory/fetch"
            "?permit_type=kentucky",
            headers={"Authorization": f"Bearer {admin_token}"},
            json={},
        )
        assert response.status_code == 202

        await db.refresh(stuck)
        assert stuck.status == PermitFetchStatus.cancelled
        # Cancelled on request — never dressed up as a failure.
        assert stuck.error_message is None

    @pytest.mark.asyncio
    async def test_start_fetch_allows_new_run_after_terminal_state(
        self,
        client: AsyncClient,
        db: AsyncSession,
        admin_user: User,
        admin_token: str,
        monkeypatch,
    ):
        """A prior completed run older than the cooldown does not block a fresh
        fetch (no 409, no 429)."""
        carrier = await _create_carrier(db, admin_user, "9930006")
        await _create_active_kentucky_config(db, carrier)
        done = PermitInventoryFetch(
            client_id=carrier.id,
            permit_type=PermitType.kentucky,
            status=PermitFetchStatus.completed,
            # Started well outside the 10-minute cooldown window.
            started_at=datetime.now(UTC) - timedelta(minutes=20),
        )
        await done.save(db)
        _patch_send_task(monkeypatch, [])

        response = await client.post(
            f"/api/v1/carriers/{carrier.id}/permits/portal/inventory/fetch"
            "?permit_type=kentucky",
            headers={"Authorization": f"Bearer {admin_token}"},
            json={},
        )
        assert response.status_code == 202

    @pytest.mark.asyncio
    async def test_start_fetch_within_cooldown_returns_429(
        self,
        client: AsyncClient,
        db: AsyncSession,
        admin_user: User,
        admin_token: str,
        monkeypatch,
    ):
        """A completed run started less than 10 minutes ago throttles the next
        fetch with 429 (too many requests) and a Retry-After header."""
        carrier = await _create_carrier(db, admin_user, "9930008")
        await _create_active_kentucky_config(db, carrier)
        recent = PermitInventoryFetch(
            client_id=carrier.id,
            permit_type=PermitType.kentucky,
            status=PermitFetchStatus.completed,
            # Finished 2 minutes ago — still inside the cooldown window.
            started_at=datetime.now(UTC) - timedelta(minutes=2),
        )
        await recent.save(db)
        dispatched: list = []
        _patch_send_task(monkeypatch, dispatched)

        response = await client.post(
            f"/api/v1/carriers/{carrier.id}/permits/portal/inventory/fetch"
            "?permit_type=kentucky",
            headers={"Authorization": f"Bearer {admin_token}"},
            json={},
        )
        assert response.status_code == 429
        assert "Too many requests" in response.json()["detail"]
        assert "Retry-After" in response.headers
        # Throttled before any worker task was dispatched.
        assert dispatched == []

    @pytest.mark.asyncio
    async def test_start_fetch_requires_manage_permission(
        self,
        client: AsyncClient,
        db: AsyncSession,
        admin_user: User,
        admin_token: str,
    ):
        """viewer has only permits.view → 403 on start fetch."""
        carrier = await _create_carrier(db, admin_user, "9930007")
        await _create_active_kentucky_config(db, carrier)
        _viewer, viewer_token = await _create_viewer(
            db, carrier, admin_user, "viewer_fetch@example.com"
        )
        response = await client.post(
            f"/api/v1/carriers/{carrier.id}/permits/portal/inventory/fetch"
            "?permit_type=kentucky",
            headers={"Authorization": f"Bearer {viewer_token}"},
            json={},
        )
        assert response.status_code == 403


class TestGetLatestInventoryFetchEndpoint:
    """GET /api/v1/carriers/{client_id}/permits/portal/inventory/fetch/latest"""

    @pytest.mark.asyncio
    async def test_latest_returns_null_when_none(
        self,
        client: AsyncClient,
        db: AsyncSession,
        admin_user: User,
        admin_token: str,
    ):
        """No fetch ever run → null body."""
        carrier = await _create_carrier(db, admin_user, "9931001")
        response = await client.get(
            f"/api/v1/carriers/{carrier.id}/permits/portal/inventory/fetch/latest"
            "?permit_type=kentucky",
            headers={"Authorization": f"Bearer {admin_token}"},
        )
        assert response.status_code == 200
        assert response.json() is None

    @pytest.mark.asyncio
    async def test_latest_returns_most_recent_run(
        self,
        client: AsyncClient,
        db: AsyncSession,
        admin_user: User,
        admin_token: str,
    ):
        """Returns the newest run for the portal (highest id)."""
        carrier = await _create_carrier(db, admin_user, "9931002")
        older = PermitInventoryFetch(
            client_id=carrier.id,
            permit_type=PermitType.kentucky,
            status=PermitFetchStatus.completed,
        )
        await older.save(db)
        newer = PermitInventoryFetch(
            client_id=carrier.id,
            permit_type=PermitType.kentucky,
            status=PermitFetchStatus.in_progress,
        )
        await newer.save(db)

        response = await client.get(
            f"/api/v1/carriers/{carrier.id}/permits/portal/inventory/fetch/latest"
            "?permit_type=kentucky",
            headers={"Authorization": f"Bearer {admin_token}"},
        )
        assert response.status_code == 200
        data = response.json()
        assert data["id"] == newer.id
        assert data["status"] == "in_progress"

    @pytest.mark.asyncio
    async def test_latest_is_scoped_per_permit_type(
        self,
        client: AsyncClient,
        db: AsyncSession,
        admin_user: User,
        admin_token: str,
    ):
        """A run for another portal is not returned for kentucky."""
        carrier = await _create_carrier(db, admin_user, "9931003")
        oregon_run = PermitInventoryFetch(
            client_id=carrier.id,
            permit_type=PermitType.oregon,
            status=PermitFetchStatus.completed,
        )
        await oregon_run.save(db)

        response = await client.get(
            f"/api/v1/carriers/{carrier.id}/permits/portal/inventory/fetch/latest"
            "?permit_type=kentucky",
            headers={"Authorization": f"Bearer {admin_token}"},
        )
        assert response.status_code == 200
        assert response.json() is None

    @pytest.mark.asyncio
    async def test_latest_viewer_can_access(
        self,
        client: AsyncClient,
        db: AsyncSession,
        admin_user: User,
        admin_token: str,
    ):
        """viewer has permits.view → 200 (not 403)."""
        carrier = await _create_carrier(db, admin_user, "9931004")
        _viewer, viewer_token = await _create_viewer(
            db, carrier, admin_user, "viewer_latest@example.com"
        )
        response = await client.get(
            f"/api/v1/carriers/{carrier.id}/permits/portal/inventory/fetch/latest"
            "?permit_type=kentucky",
            headers={"Authorization": f"Bearer {viewer_token}"},
        )
        assert response.status_code == 200


class TestGetInventoryFetchEndpoint:
    """GET /api/v1/carriers/{client_id}/permits/portal/inventory/fetch/{fetch_id}"""

    @pytest.mark.asyncio
    async def test_get_fetch_returns_job(
        self,
        client: AsyncClient,
        db: AsyncSession,
        admin_user: User,
        admin_token: str,
    ):
        carrier = await _create_carrier(db, admin_user, "9932001")
        fetch = PermitInventoryFetch(
            client_id=carrier.id,
            permit_type=PermitType.kentucky,
            status=PermitFetchStatus.in_progress,
            total_count=10,
            processed_count=4,
            matched_count=3,
            document_count=2,
        )
        await fetch.save(db)

        response = await client.get(
            f"/api/v1/carriers/{carrier.id}/permits/portal/inventory/fetch/{fetch.id}",
            headers={"Authorization": f"Bearer {admin_token}"},
        )
        assert response.status_code == 200
        data = response.json()
        assert data["id"] == fetch.id
        assert data["total_count"] == 10
        assert data["processed_count"] == 4
        assert data["matched_count"] == 3
        assert data["document_count"] == 2

    @pytest.mark.asyncio
    async def test_get_fetch_not_found_returns_404(
        self,
        client: AsyncClient,
        db: AsyncSession,
        admin_user: User,
        admin_token: str,
    ):
        carrier = await _create_carrier(db, admin_user, "9932002")
        response = await client.get(
            f"/api/v1/carriers/{carrier.id}/permits/portal/inventory/fetch/999999",
            headers={"Authorization": f"Bearer {admin_token}"},
        )
        assert response.status_code == 404

    @pytest.mark.asyncio
    async def test_get_fetch_wrong_carrier_returns_404(
        self,
        client: AsyncClient,
        db: AsyncSession,
        admin_user: User,
        admin_token: str,
    ):
        """A fetch belonging to another carrier is not visible → 404."""
        carrier_a = await _create_carrier(db, admin_user, "9932003")
        carrier_b = await _create_carrier(db, admin_user, "9932004")
        fetch = PermitInventoryFetch(
            client_id=carrier_b.id,
            permit_type=PermitType.kentucky,
            status=PermitFetchStatus.completed,
        )
        await fetch.save(db)

        response = await client.get(
            f"/api/v1/carriers/{carrier_a.id}/permits/portal/inventory/fetch/{fetch.id}",
            headers={"Authorization": f"Bearer {admin_token}"},
        )
        assert response.status_code == 404


class TestCancelInventoryFetchEndpoint:
    """POST /portal/inventory/fetch/{fetch_id}/cancel"""

    @pytest.mark.asyncio
    async def test_cancel_sets_cancel_requested_flag(
        self,
        client: AsyncClient,
        db: AsyncSession,
        admin_user: User,
        admin_token: str,
        monkeypatch,
    ):
        """Cancelling an in-progress fetch flips cancel_requested to True."""
        carrier = await _create_carrier(db, admin_user, "9933001")
        fetch = PermitInventoryFetch(
            client_id=carrier.id,
            permit_type=PermitType.kentucky,
            status=PermitFetchStatus.in_progress,
            celery_task_id="task-to-revoke",
        )
        await fetch.save(db)

        # Stub the best-effort celery revoke so no broker is contacted.
        revoked: list = []
        import src.workers.celery_app as celery_mod

        monkeypatch.setattr(
            celery_mod.app.control,
            "revoke",
            lambda task_id, **kw: revoked.append(task_id),
        )

        response = await client.post(
            f"/api/v1/carriers/{carrier.id}/permits/portal/inventory/fetch/{fetch.id}"
            "/cancel",
            headers={"Authorization": f"Bearer {admin_token}"},
        )
        assert response.status_code == 200
        assert response.json()["cancel_requested"] is True
        await db.refresh(fetch)
        assert fetch.cancel_requested is True
        assert revoked == ["task-to-revoke"]

    @pytest.mark.asyncio
    async def test_cancel_queued_run_closes_it_immediately(
        self,
        client: AsyncClient,
        db: AsyncSession,
        admin_user: User,
        admin_token: str,
        monkeypatch,
    ):
        """Cancelling a still-queued run closes it here, not via the worker.

        The revoke below means the task never executes — and the task is the
        only thing that would have written a terminal status — so leaving the
        row ``pending`` stranded it at "Queued…" forever and 409'd every later
        fetch for the portal.
        """
        carrier = await _create_carrier(db, admin_user, "9933006")
        fetch = PermitInventoryFetch(
            client_id=carrier.id,
            permit_type=PermitType.new_mexico,
            status=PermitFetchStatus.pending,
            celery_task_id="queued-task",
        )
        await fetch.save(db)

        revoked: list = []
        import src.workers.celery_app as celery_mod

        monkeypatch.setattr(
            celery_mod.app.control,
            "revoke",
            lambda task_id, **kw: revoked.append(task_id),
        )

        response = await client.post(
            f"/api/v1/carriers/{carrier.id}/permits/portal/inventory/fetch/{fetch.id}"
            "/cancel",
            headers={"Authorization": f"Bearer {admin_token}"},
        )
        assert response.status_code == 200
        body = response.json()
        assert body["status"] == "cancelled"
        # The flag still matters: a worker that already reserved the task (and
        # so escaped the revoke) reads it and bails before hitting the portal.
        assert body["cancel_requested"] is True
        assert body["completed_at"] is not None
        assert revoked == ["queued-task"]
        await db.refresh(fetch)
        assert fetch.status == PermitFetchStatus.cancelled

    @pytest.mark.asyncio
    async def test_cancel_running_run_closes_it_immediately(
        self,
        client: AsyncClient,
        db: AsyncSession,
        admin_user: User,
        admin_token: str,
        monkeypatch,
    ):
        """A run a worker is executing is closed in the request, not left
        "Cancelling…" until the worker winds its browser session down.

        The flag still goes out so the worker stops and rewrites the same
        cancelled state with whatever units it managed to persist.
        """
        carrier = await _create_carrier(db, admin_user, "9933007")
        _credential, config = await _create_active_kentucky_config(db, carrier)
        config.last_sync_status = "failed"
        config.last_sync_error = "Portal login failed: TOTP code input not found"
        await config.save(db)
        fetch = PermitInventoryFetch(
            client_id=carrier.id,
            permit_type=PermitType.kentucky,
            status=PermitFetchStatus.in_progress,
            started_at=datetime.now(UTC),
        )
        await fetch.save(db)

        import src.workers.celery_app as celery_mod

        monkeypatch.setattr(
            celery_mod.app.control, "revoke", lambda task_id, **kw: None
        )

        response = await client.post(
            f"/api/v1/carriers/{carrier.id}/permits/portal/inventory/fetch/{fetch.id}"
            "/cancel",
            headers={"Authorization": f"Bearer {admin_token}"},
        )
        assert response.status_code == 200
        body = response.json()
        assert body["status"] == "cancelled"
        assert body["cancel_requested"] is True
        assert body["completed_at"] is not None

        # The portal card's sync banner is part of "back to normal" — the error
        # the operator was cancelling out of must not survive the cancel.
        await db.refresh(config)
        assert config.last_sync_status == "cancelled"
        assert config.last_sync_error is None

    @pytest.mark.asyncio
    async def test_cancelled_portal_accepts_a_new_fetch_right_away(
        self,
        client: AsyncClient,
        db: AsyncSession,
        admin_user: User,
        admin_token: str,
        monkeypatch,
    ):
        """Cancel → start is not throttled: cancelling is how the operator frees
        the portal up, so the 10-minute window must not stand in the way."""
        carrier = await _create_carrier(db, admin_user, "9933008")
        await _create_active_kentucky_config(db, carrier)
        fetch = PermitInventoryFetch(
            client_id=carrier.id,
            permit_type=PermitType.kentucky,
            status=PermitFetchStatus.in_progress,
            started_at=datetime.now(UTC),
        )
        await fetch.save(db)

        import src.workers.celery_app as celery_mod

        monkeypatch.setattr(
            celery_mod.app.control, "revoke", lambda task_id, **kw: None
        )
        _patch_send_task(monkeypatch, [])

        cancel = await client.post(
            f"/api/v1/carriers/{carrier.id}/permits/portal/inventory/fetch/{fetch.id}"
            "/cancel",
            headers={"Authorization": f"Bearer {admin_token}"},
        )
        assert cancel.status_code == 200

        restart = await client.post(
            f"/api/v1/carriers/{carrier.id}/permits/portal/inventory/fetch"
            "?permit_type=kentucky",
            headers={"Authorization": f"Bearer {admin_token}"},
            json={},
        )
        assert restart.status_code == 202
        assert restart.json()["status"] == "pending"

    @pytest.mark.asyncio
    async def test_cancel_new_york_clears_stale_error_message(
        self,
        client: AsyncClient,
        db: AsyncSession,
        admin_user: User,
        admin_token: str,
        monkeypatch,
    ):
        """Cancelling a NY fetch closes it as cancelled and drops any leftover
        error_message from an earlier run on the reused row."""
        carrier = await _create_carrier(db, admin_user, "9933005")
        fetch = PermitInventoryFetch(
            client_id=carrier.id,
            permit_type=PermitType.new_york,
            status=PermitFetchStatus.in_progress,
            error_message="OSCAR rejected the request: stale message",
        )
        await fetch.save(db)

        import src.workers.celery_app as celery_mod

        monkeypatch.setattr(
            celery_mod.app.control, "revoke", lambda task_id, **kw: None
        )

        response = await client.post(
            f"/api/v1/carriers/{carrier.id}/permits/portal/inventory/fetch/{fetch.id}"
            "/cancel",
            headers={"Authorization": f"Bearer {admin_token}"},
        )
        assert response.status_code == 200
        body = response.json()
        assert body["status"] == "cancelled"
        assert body["error_message"] is None
        await db.refresh(fetch)
        assert fetch.status == PermitFetchStatus.cancelled
        assert fetch.error_message is None

    @pytest.mark.asyncio
    async def test_cancel_terminal_run_is_noop(
        self,
        client: AsyncClient,
        db: AsyncSession,
        admin_user: User,
        admin_token: str,
    ):
        """Cancelling an already-completed run leaves cancel_requested False."""
        carrier = await _create_carrier(db, admin_user, "9933002")
        fetch = PermitInventoryFetch(
            client_id=carrier.id,
            permit_type=PermitType.kentucky,
            status=PermitFetchStatus.completed,
        )
        await fetch.save(db)

        response = await client.post(
            f"/api/v1/carriers/{carrier.id}/permits/portal/inventory/fetch/{fetch.id}"
            "/cancel",
            headers={"Authorization": f"Bearer {admin_token}"},
        )
        assert response.status_code == 200
        assert response.json()["cancel_requested"] is False

    @pytest.mark.asyncio
    async def test_cancel_not_found_returns_404(
        self,
        client: AsyncClient,
        db: AsyncSession,
        admin_user: User,
        admin_token: str,
    ):
        carrier = await _create_carrier(db, admin_user, "9933003")
        response = await client.post(
            f"/api/v1/carriers/{carrier.id}/permits/portal/inventory/fetch/999999"
            "/cancel",
            headers={"Authorization": f"Bearer {admin_token}"},
        )
        assert response.status_code == 404

    @pytest.mark.asyncio
    async def test_cancel_requires_manage_permission(
        self,
        client: AsyncClient,
        db: AsyncSession,
        admin_user: User,
        admin_token: str,
    ):
        """viewer has only permits.view → 403 on cancel."""
        carrier = await _create_carrier(db, admin_user, "9933004")
        fetch = PermitInventoryFetch(
            client_id=carrier.id,
            permit_type=PermitType.kentucky,
            status=PermitFetchStatus.in_progress,
        )
        await fetch.save(db)
        _viewer, viewer_token = await _create_viewer(
            db, carrier, admin_user, "viewer_cancel@example.com"
        )
        response = await client.post(
            f"/api/v1/carriers/{carrier.id}/permits/portal/inventory/fetch/{fetch.id}"
            "/cancel",
            headers={"Authorization": f"Bearer {viewer_token}"},
        )
        assert response.status_code == 403


class TestGetInventorySnapshotEndpoint:
    """GET /api/v1/carriers/{client_id}/permits/portal/inventory/vehicles"""

    @pytest.mark.asyncio
    async def test_snapshot_empty_returns_no_fetch_and_no_vehicles(
        self,
        client: AsyncClient,
        db: AsyncSession,
        admin_user: User,
        admin_token: str,
    ):
        carrier = await _create_carrier(db, admin_user, "9934001")
        response = await client.get(
            f"/api/v1/carriers/{carrier.id}/permits/portal/inventory/vehicles"
            "?permit_type=kentucky",
            headers={"Authorization": f"Bearer {admin_token}"},
        )
        assert response.status_code == 200
        data = response.json()
        assert data["fetch"] is None
        assert data["vehicles"] == []

    @pytest.mark.asyncio
    async def test_snapshot_returns_latest_and_vehicles_unmatched_first(
        self,
        client: AsyncClient,
        db: AsyncSession,
        admin_user: User,
        admin_token: str,
    ):
        """Snapshot returns the latest run + its units, unmatched sorted first."""
        carrier = await _create_carrier(db, admin_user, "9934002")
        # A match is re-checked against the live fleet, so it needs a real
        # in-service vehicle behind it.
        vehicle = Vehicle(
            client_id=carrier.id, vin="1HGCM82633A123456", unit_number="T-1"
        )
        await vehicle.save(db)
        fetch = PermitInventoryFetch(
            client_id=carrier.id,
            permit_type=PermitType.kentucky,
            status=PermitFetchStatus.completed,
            total_count=2,
            matched_count=1,
        )
        await fetch.save(db)
        matched = PermitPortalVehicle(
            fetch_id=fetch.id,
            client_id=carrier.id,
            permit_type=PermitType.kentucky,
            vin="1HGCM82633A123456",
            unit_number="T-1",
            is_matched=True,
            matched_vehicle_id=vehicle.id,
        )
        await matched.save(db)
        unmatched = PermitPortalVehicle(
            fetch_id=fetch.id,
            client_id=carrier.id,
            permit_type=PermitType.kentucky,
            vin="2FMDK3GC4BB222222",
            unit_number="T-2",
            is_matched=False,
        )
        await unmatched.save(db)

        response = await client.get(
            f"/api/v1/carriers/{carrier.id}/permits/portal/inventory/vehicles"
            "?permit_type=kentucky",
            headers={"Authorization": f"Bearer {admin_token}"},
        )
        assert response.status_code == 200
        data = response.json()
        assert data["fetch"]["id"] == fetch.id
        assert len(data["vehicles"]) == 2
        # Unmatched (is_matched=False) sorts first.
        assert data["vehicles"][0]["is_matched"] is False
        assert data["vehicles"][0]["vin"] == "2FMDK3GC4BB222222"
        assert data["vehicles"][1]["is_matched"] is True
        assert data["vehicles"][1]["matched_vehicle_id"] == vehicle.id

    @pytest.mark.asyncio
    async def test_snapshot_matched_unit_reflects_fleet_unit_number(
        self,
        client: AsyncClient,
        db: AsyncSession,
        admin_user: User,
        admin_token: str,
    ):
        """A VIN-matched unit reports the fleet vehicle's own unit number."""
        carrier = await _create_carrier(db, admin_user, "9934004")
        vehicle = Vehicle(
            client_id=carrier.id,
            vin="1HGCM82633A123456",
            unit_number="FLEET-99",
            year=2020,
            make="Freightliner",
            model="Cascadia",
        )
        await vehicle.save(db)
        fetch = PermitInventoryFetch(
            client_id=carrier.id,
            permit_type=PermitType.kentucky,
            status=PermitFetchStatus.completed,
            total_count=1,
            matched_count=1,
        )
        await fetch.save(db)
        matched = PermitPortalVehicle(
            fetch_id=fetch.id,
            client_id=carrier.id,
            permit_type=PermitType.kentucky,
            vin="1HGCM82633A123456",
            unit_number="PORTAL-01",
            is_matched=True,
            matched_vehicle_id=vehicle.id,
        )
        await matched.save(db)

        response = await client.get(
            f"/api/v1/carriers/{carrier.id}/permits/portal/inventory/vehicles"
            "?permit_type=kentucky",
            headers={"Authorization": f"Bearer {admin_token}"},
        )
        assert response.status_code == 200
        data = response.json()
        assert len(data["vehicles"]) == 1
        unit = data["vehicles"][0]
        assert unit["matched_vehicle_id"] == vehicle.id
        # Portal-reported unit number is preserved, fleet unit number added.
        assert unit["unit_number"] == "PORTAL-01"
        assert unit["matched_unit_number"] == "FLEET-99"

    @pytest.mark.asyncio
    async def test_snapshot_counts_fleet_tractors_missing_from_portal(
        self,
        client: AsyncClient,
        db: AsyncSession,
        admin_user: User,
        admin_token: str,
    ):
        """Reverse view counts active fleet tractors absent from the portal.

        Trailers are excluded; archived tractors are excluded; a tractor already
        matched in the snapshot is not counted as missing.
        """
        carrier = await _create_carrier(db, admin_user, "9934005")
        matched_tractor = Vehicle(
            client_id=carrier.id,
            vin="1HGCM82633A123456",
            unit_number="T-MATCHED",
            type=VehicleType.tractor,
        )
        await matched_tractor.save(db)
        # In fleet but not in the portal snapshot → counts as missing.
        missing_tractor = Vehicle(
            client_id=carrier.id,
            vin="2FMDK3GC4BB222222",
            unit_number="T-MISSING",
            type=VehicleType.tractor,
        )
        await missing_tractor.save(db)
        # A trailer that is also absent — must NOT be counted.
        await Vehicle(
            client_id=carrier.id,
            vin="3TRAILERVIN000001",
            unit_number="TR-1",
            type=VehicleType.trailer,
        ).save(db)
        # An archived tractor — must NOT be counted (not in the active fleet).
        archived_tractor = Vehicle(
            client_id=carrier.id,
            vin="4ARCHIVEDVIN00001",
            unit_number="T-ARCHIVED",
            type=VehicleType.tractor,
        )
        await archived_tractor.save(db)
        archived_tractor.archived_at = datetime.now(UTC)
        await archived_tractor.save(db)

        fetch = PermitInventoryFetch(
            client_id=carrier.id,
            permit_type=PermitType.kentucky,
            status=PermitFetchStatus.completed,
            total_count=1,
            matched_count=1,
        )
        await fetch.save(db)
        await PermitPortalVehicle(
            fetch_id=fetch.id,
            client_id=carrier.id,
            permit_type=PermitType.kentucky,
            vin="1HGCM82633A123456",
            unit_number="PORTAL-01",
            is_matched=True,
            matched_vehicle_id=matched_tractor.id,
        ).save(db)

        response = await client.get(
            f"/api/v1/carriers/{carrier.id}/permits/portal/inventory/vehicles"
            "?permit_type=kentucky",
            headers={"Authorization": f"Bearer {admin_token}"},
        )
        assert response.status_code == 200
        data = response.json()
        # 2 active tractors (matched + missing); trailer & archived excluded.
        assert data["fleet_tractors_total"] == 2
        # Only the unmatched active tractor is missing from the portal.
        assert data["fleet_tractors_missing"] == 1

    @pytest.mark.asyncio
    async def test_snapshot_footer_counts_reconcile_with_the_live_fleet(
        self,
        client: AsyncClient,
        db: AsyncSession,
        admin_user: User,
        admin_token: str,
    ):
        """ "N in fleet" minus trailers equals the fleet tractors on the portal.

        The screen read "12 in fleet" beside "70 of 79 fleet tractors not in
        portal" (9 on portal): matches were trusted as stored at fetch time
        while the reverse count is live, trailers counted on one side only, and
        two portal rows could both claim one truck.
        """
        carrier = await _create_carrier(db, admin_user, "9934006")
        tractor = Vehicle(
            client_id=carrier.id,
            vin="1HGCM82633A123456",
            unit_number="T-1",
            type=VehicleType.tractor,
        )
        await tractor.save(db)
        trailer = Vehicle(
            client_id=carrier.id,
            vin="3TRAILERVIN000001",
            unit_number="TR-1",
            type=VehicleType.trailer,
        )
        await trailer.save(db)
        # Matched when the portal was fetched, parked since.
        parked = Vehicle(
            client_id=carrier.id,
            vin="5PARKEDVIN0000001",
            unit_number="T-2",
            type=VehicleType.tractor,
        )
        await parked.save(db)

        fetch = PermitInventoryFetch(
            client_id=carrier.id,
            permit_type=PermitType.kentucky,
            status=PermitFetchStatus.completed,
            total_count=4,
            matched_count=4,
        )
        await fetch.save(db)
        rows = [
            ("1HGCM82633A123456", "T-1", tractor.id),
            # Same truck again, claimed through the unit-number fallback.
            ("9OTHERVIN00000001", "T-1", tractor.id),
            ("3TRAILERVIN000001", "TR-1", trailer.id),
            ("5PARKEDVIN0000001", "T-2", parked.id),
        ]
        for vin, unit, vid in rows:
            await PermitPortalVehicle(
                fetch_id=fetch.id,
                client_id=carrier.id,
                permit_type=PermitType.kentucky,
                vin=vin,
                unit_number=unit,
                is_matched=True,
                matched_vehicle_id=vid,
            ).save(db)
        parked.status = "inactive"
        await parked.save(db)

        response = await client.get(
            f"/api/v1/carriers/{carrier.id}/permits/portal/inventory/vehicles"
            "?permit_type=kentucky",
            headers={"Authorization": f"Bearer {admin_token}"},
        )
        assert response.status_code == 200
        data = response.json()
        by_vin = {v["vin"]: v for v in data["vehicles"]}

        assert by_vin["1HGCM82633A123456"]["is_matched"] is True
        assert by_vin["1HGCM82633A123456"]["matched_vehicle_type"] == "tractor"
        assert by_vin["9OTHERVIN00000001"]["is_matched"] is False
        assert by_vin["9OTHERVIN00000001"]["matched_vehicle_id"] is None
        assert by_vin["3TRAILERVIN000001"]["matched_vehicle_type"] == "trailer"
        assert by_vin["5PARKEDVIN0000001"]["is_matched"] is False
        # Lapsed matches sort with the unmatched.
        assert [v["is_matched"] for v in data["vehicles"]] == [False, False, True, True]

        matched = [v for v in data["vehicles"] if v["is_matched"]]
        tractors_on_portal = [
            v for v in matched if v["matched_vehicle_type"] == "tractor"
        ]
        assert data["fleet_tractors_total"] == 1
        assert len(tractors_on_portal) == (
            data["fleet_tractors_total"] - data["fleet_tractors_missing"]
        )

    @pytest.mark.asyncio
    async def test_snapshot_viewer_can_access(
        self,
        client: AsyncClient,
        db: AsyncSession,
        admin_user: User,
        admin_token: str,
    ):
        carrier = await _create_carrier(db, admin_user, "9934003")
        _viewer, viewer_token = await _create_viewer(
            db, carrier, admin_user, "viewer_snapshot@example.com"
        )
        response = await client.get(
            f"/api/v1/carriers/{carrier.id}/permits/portal/inventory/vehicles"
            "?permit_type=kentucky",
            headers={"Authorization": f"Bearer {viewer_token}"},
        )
        assert response.status_code == 200


async def _create_ny_config(db: AsyncSession, carrier_id: int) -> None:
    """Active New York permit config + credential (required to start a fetch)."""
    credential = ClientCredential(
        client_id=carrier_id,
        portal_name="new_york_oscar",
        username="3452424",
        password="pw",
        secondary_identifier="1234567890",
    )
    await credential.save(db)
    config = CarrierPermitConfig(
        client_id=carrier_id,
        permit_type=PermitType.new_york,
        credential_id=credential.id,
        is_active=True,
        config_data={},
    )
    await config.save(db)


class TestStartInventoryFetchNewYork:
    """POST /portal/inventory/fetch routes NY through the two-phase HUT flow."""

    @pytest.mark.asyncio
    async def test_new_york_dispatches_request_hut_task(
        self,
        client: AsyncClient,
        db: AsyncSession,
        admin_user: User,
        admin_token: str,
        monkeypatch,
    ):
        carrier = await _create_carrier(db, admin_user, "9700001")
        await _create_ny_config(db, carrier.id)

        dispatched: list = []

        def fake_send_task(name, args=None, **kwargs):
            dispatched.append({"name": name, "args": args})

            class FakeTask:
                id = "hut-task-1"

            return FakeTask()

        import src.workers.celery_app as celery_mod

        monkeypatch.setattr(celery_mod.app, "send_task", fake_send_task)

        response = await client.post(
            f"/api/v1/carriers/{carrier.id}/permits/portal/inventory/fetch"
            "?permit_type=new_york",
            json={"notify_on_complete": False},
            headers={"Authorization": f"Bearer {admin_token}"},
        )
        assert response.status_code == 202
        data = response.json()
        assert data["status"] == "pending"

        assert len(dispatched) == 1
        assert dispatched[0]["name"].endswith("permit_sync.request_hut_vehicle_list")
        # args = [fetch_id, carrier_id, user_id] (no permit_type — NY-specific task)
        assert dispatched[0]["args"][0] == data["id"]
        assert dispatched[0]["args"][1] == carrier.id

    @pytest.mark.asyncio
    async def test_repeat_fetch_reuses_single_record(
        self,
        client: AsyncClient,
        db: AsyncSession,
        admin_user: User,
        admin_token: str,
        monkeypatch,
    ):
        """NY keeps one fetch record per carrier — re-running reuses the row."""
        carrier = await _create_carrier(db, admin_user, "9700003")
        await _create_ny_config(db, carrier.id)

        class FakeTask:
            id = "t"

        import src.workers.celery_app as celery_mod

        monkeypatch.setattr(celery_mod.app, "send_task", lambda *a, **k: FakeTask())

        url = (
            f"/api/v1/carriers/{carrier.id}/permits/portal/inventory/fetch"
            "?permit_type=new_york"
        )
        headers = {"Authorization": f"Bearer {admin_token}"}

        first = await client.post(
            url, json={"notify_on_complete": False}, headers=headers
        )
        assert first.status_code == 202
        first_id = first.json()["id"]

        # Simulate the first run finishing (and outside the 10-minute cooldown)
        # so the second request isn't a 409 or a 429.
        prior = await db.get(PermitInventoryFetch, first_id)
        prior.status = PermitFetchStatus.completed
        prior.started_at = datetime.now(UTC) - timedelta(minutes=20)
        await prior.save(db)

        second = await client.post(
            url, json={"notify_on_complete": False}, headers=headers
        )
        assert second.status_code == 202
        # Same row reused (no accumulating history rows for NY).
        assert second.json()["id"] == first_id

        rows = (
            (
                await db.execute(
                    select(PermitInventoryFetch).where(
                        PermitInventoryFetch.client_id == carrier.id,
                        PermitInventoryFetch.permit_type == PermitType.new_york,
                    )
                )
            )
            .scalars()
            .all()
        )
        assert len(rows) == 1

    @pytest.mark.asyncio
    async def test_second_request_while_in_progress_returns_409(
        self,
        client: AsyncClient,
        db: AsyncSession,
        admin_user: User,
        admin_token: str,
        monkeypatch,
    ):
        carrier = await _create_carrier(db, admin_user, "9700002")
        await _create_ny_config(db, carrier.id)
        # An earlier fetch is still in_progress, waiting for the OSCAR email.
        existing = PermitInventoryFetch(
            client_id=carrier.id,
            permit_type=PermitType.new_york,
            status=PermitFetchStatus.in_progress,
        )
        await existing.save(db)

        import src.workers.celery_app as celery_mod

        monkeypatch.setattr(celery_mod.app, "send_task", lambda *a, **k: None)

        response = await client.post(
            f"/api/v1/carriers/{carrier.id}/permits/portal/inventory/fetch"
            "?permit_type=new_york",
            json={"notify_on_complete": False},
            headers={"Authorization": f"Bearer {admin_token}"},
        )
        assert response.status_code == 409


# ===========================================================================
# POST /portal/retries, GET /portal/retries, POST /portal/retries/{id}/cancel
#
# B2/B4 (docs/tickets/permit-monitoring-2-api-pr503-fixes.md): scheduling a
# retry can enroll a vehicle and drive a checkout with a decrypted card, so
# these endpoints get their own RBAC coverage plus the server-side
# eligibility gate on POST — a direct API call must not be able to schedule
# an unattended re-run of a failure that may already have submitted payment.
# ===========================================================================


def _mock_task_result(
    *,
    carrier_id: int,
    vehicle_id: int | None = None,
    permit_type: str = "oregon",
    user_id: int = 1,
    ready: bool = True,
    successful: bool = True,
    result: dict | None = None,
    args: list | None = None,
):
    """Build a fake Celery ``AsyncResult`` for schedule_permit_retry's lookup.

    Mirrors the ``AsyncResult`` shape ``TestGetPermitTaskStatusEndpoint``
    already stubs out (same underlying attributes:
    ``.args``/``.ready()``/``.successful()``/``.result``), since
    ``schedule_permit_retry`` re-fetches the task the same way
    ``get_permit_task_status`` does.

    Defaults ``args`` to the REAL 4-tuple shape
    ``get_permit_document_browser`` tasks carry —
    ``[client_id, permit_type_value, vehicle_id, user_id]`` — so the
    vehicle/permit_type binding check in ``schedule_permit_retry`` is
    meaningfully exercised by every test that doesn't override ``args``
    explicitly, not just the carrier-ownership check.
    """
    from unittest.mock import MagicMock

    mock_result = MagicMock()
    mock_result.args = (
        args if args is not None else [carrier_id, permit_type, vehicle_id, user_id]
    )
    mock_result.ready.return_value = ready
    mock_result.successful.return_value = successful
    mock_result.result = result
    mock_result.status = "SUCCESS" if successful else "FAILURE"
    return mock_result


def _patch_async_result(monkeypatch, mock_result) -> None:
    import src.workers.celery_app as celery_mod

    monkeypatch.setattr(celery_mod.app, "AsyncResult", lambda task_id: mock_result)


def _eligible_failure_result(category: str = "portal_unavailable") -> dict:
    """A task result the worker itself marked retry-eligible."""
    return {
        "success": False,
        "error": category,
        "message": "The portal did not respond.",
        "failure": {
            "title": "The Oregon portal did not respond",
            "category": category,
            "portal_issue": "The Oregon portal is having issues right now",
            "portal_name": "Oregon Trucking Online",
            "retry_eligible": True,
            "evidence": {},
        },
    }


class TestSchedulePermitRetryEndpoint:
    """POST /api/v1/carriers/{client_id}/permits/portal/retries"""

    @pytest.mark.asyncio
    async def test_schedule_retry_eligible_task_result_succeeds(
        self,
        client: AsyncClient,
        db: AsyncSession,
        admin_user: User,
        admin_token: str,
        monkeypatch,
    ):
        """The worker's own retry_eligible=True on the referenced task_id,
        plus a category the defense-in-depth table also allows → 201."""
        carrier = await _create_carrier(db, admin_user, "9950001")
        vehicle = Vehicle(client_id=carrier.id, unit_number="RETRY-01")
        await vehicle.save(db)
        _patch_async_result(
            monkeypatch,
            _mock_task_result(
                carrier_id=carrier.id,
                vehicle_id=vehicle.id,
                result=_eligible_failure_result("portal_unavailable"),
            ),
        )

        response = await client.post(
            f"/api/v1/carriers/{carrier.id}/permits/portal/retries",
            headers={"Authorization": f"Bearer {admin_token}"},
            json={
                "vehicle_id": vehicle.id,
                "permit_type": "oregon",
                "task_id": "task-eligible-1",
                "delay_minutes": 30,
            },
        )
        assert response.status_code == 201
        data = response.json()
        assert data["vehicle_id"] == vehicle.id
        assert data["permit_type"] == "oregon"
        assert data["status"] == "pending"
        # Bookkeeping fields are derived from the task's own failure summary,
        # not trusted from the (absent, here) client-supplied hint fields.
        assert data["source_failure_category"] == "portal_unavailable"

    @pytest.mark.asyncio
    async def test_schedule_retry_spoofed_category_with_ineligible_task_result_returns_422(
        self,
        client: AsyncClient,
        db: AsyncSession,
        admin_user: User,
        admin_token: str,
        monkeypatch,
    ):
        """A client-supplied failure_category is never trusted: even a
        plausible-looking ``portal_unavailable`` hint cannot buy a retry when
        the actual task this refers to was not retry-eligible."""
        carrier = await _create_carrier(db, admin_user, "9950002")
        vehicle = Vehicle(client_id=carrier.id, unit_number="RETRY-02")
        await vehicle.save(db)
        ineligible_result = {
            "success": False,
            "error": "login_failed",
            "message": "Invalid credentials.",
            "failure": {
                "title": "Login failed",
                "category": "login_failed",
                "portal_issue": None,
                "retry_eligible": False,
                "evidence": {},
            },
        }
        _patch_async_result(
            monkeypatch,
            _mock_task_result(
                carrier_id=carrier.id, vehicle_id=vehicle.id, result=ineligible_result
            ),
        )

        response = await client.post(
            f"/api/v1/carriers/{carrier.id}/permits/portal/retries",
            headers={"Authorization": f"Bearer {admin_token}"},
            json={
                "vehicle_id": vehicle.id,
                "permit_type": "oregon",
                "task_id": "task-spoofed-1",
                # Spoofed legacy hint fields — must have no effect.
                "failure_category": "portal_unavailable",
                "failure_title": "The Oregon portal did not respond",
            },
        )
        assert response.status_code == 422
        assert "not eligible" in response.json()["detail"].lower()

        from fleetmule_core.models.permit import PermitRetryJob

        rows = (
            (
                await db.execute(
                    select(PermitRetryJob).where(
                        PermitRetryJob.client_id == carrier.id,
                        PermitRetryJob.vehicle_id == vehicle.id,
                    )
                )
            )
            .scalars()
            .all()
        )
        assert rows == []

    @pytest.mark.asyncio
    async def test_schedule_retry_payment_failure_returns_422_even_with_in_set_category(
        self,
        client: AsyncClient,
        db: AsyncSession,
        admin_user: User,
        admin_token: str,
        monkeypatch,
    ):
        """B4d: a payment-operation failure (retry_offer=False, so the worker
        computed retry_eligible=False) is rejected even though its category
        (portal_unavailable) is in the defense-in-depth allow-list — the
        category table cannot encode the operation-scoped rule, only the
        per-run task verdict can."""
        carrier = await _create_carrier(db, admin_user, "9950013")
        vehicle = Vehicle(client_id=carrier.id, unit_number="RETRY-13")
        await vehicle.save(db)
        payment_result = {
            "success": False,
            "error": "portal_unavailable",
            "message": "The portal did not respond.",
            "failure": {
                "title": "California CTC payment could not be completed",
                "category": "portal_unavailable",
                "portal_issue": "The California CTC portal is having issues right now",
                # retry_offer=False on the payment task forces this False
                # regardless of the (otherwise in-set) category.
                "retry_eligible": False,
                "evidence": {},
            },
        }
        _patch_async_result(
            monkeypatch,
            _mock_task_result(
                carrier_id=carrier.id,
                vehicle_id=vehicle.id,
                permit_type="california_ctc",
                result=payment_result,
            ),
        )

        response = await client.post(
            f"/api/v1/carriers/{carrier.id}/permits/portal/retries",
            headers={"Authorization": f"Bearer {admin_token}"},
            json={
                "vehicle_id": vehicle.id,
                "permit_type": "california_ctc",
                "task_id": "task-payment-1",
            },
        )
        assert response.status_code == 422

    @pytest.mark.asyncio
    async def test_schedule_retry_checkout_class_category_returns_422(
        self,
        client: AsyncClient,
        db: AsyncSession,
        admin_user: User,
        admin_token: str,
        monkeypatch,
    ):
        """B4a/B4b: even if the task result claimed retry_eligible=True, the
        defense-in-depth category check independently rejects mid-checkout /
        automation_interrupted categories."""
        carrier = await _create_carrier(db, admin_user, "9950003")
        vehicle = Vehicle(client_id=carrier.id, unit_number="RETRY-03")
        await vehicle.save(db)
        _patch_async_result(
            monkeypatch,
            _mock_task_result(
                carrier_id=carrier.id,
                vehicle_id=vehicle.id,
                result=_eligible_failure_result("cart_checkout_failed"),
            ),
        )

        response = await client.post(
            f"/api/v1/carriers/{carrier.id}/permits/portal/retries",
            headers={"Authorization": f"Bearer {admin_token}"},
            json={
                "vehicle_id": vehicle.id,
                "permit_type": "oregon",
                "task_id": "task-checkout-1",
            },
        )
        assert response.status_code == 422

    @pytest.mark.asyncio
    async def test_schedule_retry_expired_or_missing_task_result_returns_422(
        self,
        client: AsyncClient,
        db: AsyncSession,
        admin_user: User,
        admin_token: str,
        monkeypatch,
    ):
        """An unknown/expired task_id (result backend TTL) → 422, not a
        silent "eligible" default."""
        carrier = await _create_carrier(db, admin_user, "9950004")
        vehicle = Vehicle(client_id=carrier.id, unit_number="RETRY-04")
        await vehicle.save(db)
        _patch_async_result(
            monkeypatch,
            _mock_task_result(carrier_id=carrier.id, ready=False, result=None),
        )

        response = await client.post(
            f"/api/v1/carriers/{carrier.id}/permits/portal/retries",
            headers={"Authorization": f"Bearer {admin_token}"},
            json={
                "vehicle_id": vehicle.id,
                "permit_type": "oregon",
                "task_id": "task-expired-1",
            },
        )
        assert response.status_code == 422

    @pytest.mark.asyncio
    async def test_schedule_retry_task_owned_by_different_carrier_returns_422(
        self,
        client: AsyncClient,
        db: AsyncSession,
        admin_user: User,
        admin_token: str,
        monkeypatch,
    ):
        carrier = await _create_carrier(db, admin_user, "9950014")
        vehicle = Vehicle(client_id=carrier.id, unit_number="RETRY-14")
        await vehicle.save(db)
        _patch_async_result(
            monkeypatch,
            _mock_task_result(
                carrier_id=carrier.id,
                args=[999999],  # a different carrier's task
                result=_eligible_failure_result(),
            ),
        )

        response = await client.post(
            f"/api/v1/carriers/{carrier.id}/permits/portal/retries",
            headers={"Authorization": f"Bearer {admin_token}"},
            json={
                "vehicle_id": vehicle.id,
                "permit_type": "oregon",
                "task_id": "task-other-carrier-1",
            },
        )
        assert response.status_code == 422

    @pytest.mark.asyncio
    async def test_schedule_retry_task_for_a_different_vehicle_returns_422(
        self,
        client: AsyncClient,
        db: AsyncSession,
        admin_user: User,
        admin_token: str,
        monkeypatch,
    ):
        """Review round 3: an eligible task_id for vehicle A cannot be
        presented alongside a retry request for vehicle B. Without this
        binding check, a carrier user could pair a genuinely eligible
        task_id with a *different* vehicle whose own failure was mid-
        checkout/payment-adjacent — the double-charge path this whole gate
        exists to prevent."""
        carrier = await _create_carrier(db, admin_user, "9950016")
        vehicle_a = Vehicle(client_id=carrier.id, unit_number="RETRY-16A")
        await vehicle_a.save(db)
        vehicle_b = Vehicle(client_id=carrier.id, unit_number="RETRY-16B")
        await vehicle_b.save(db)
        # The mocked task is genuinely eligible — but it is vehicle A's task.
        _patch_async_result(
            monkeypatch,
            _mock_task_result(
                carrier_id=carrier.id,
                vehicle_id=vehicle_a.id,
                permit_type="oregon",
                result=_eligible_failure_result(),
            ),
        )

        response = await client.post(
            f"/api/v1/carriers/{carrier.id}/permits/portal/retries",
            headers={"Authorization": f"Bearer {admin_token}"},
            json={
                # ...but the request asks to retry vehicle B.
                "vehicle_id": vehicle_b.id,
                "permit_type": "oregon",
                "task_id": "task-for-vehicle-a",
            },
        )
        assert response.status_code == 422
        assert "not eligible" in response.json()["detail"].lower()

        from fleetmule_core.models.permit import PermitRetryJob

        rows = (
            (
                await db.execute(
                    select(PermitRetryJob).where(
                        PermitRetryJob.client_id == carrier.id,
                    )
                )
            )
            .scalars()
            .all()
        )
        assert rows == []

    @pytest.mark.asyncio
    async def test_schedule_retry_unstructured_task_failure_returns_422(
        self,
        client: AsyncClient,
        db: AsyncSession,
        admin_user: User,
        admin_token: str,
        monkeypatch,
    ):
        """The task raised instead of returning a structured result — no
        failure summary to trust, so no retry can be offered."""
        carrier = await _create_carrier(db, admin_user, "9950015")
        vehicle = Vehicle(client_id=carrier.id, unit_number="RETRY-15")
        await vehicle.save(db)
        _patch_async_result(
            monkeypatch,
            _mock_task_result(
                carrier_id=carrier.id,
                vehicle_id=vehicle.id,
                successful=False,
                result=None,
            ),
        )

        response = await client.post(
            f"/api/v1/carriers/{carrier.id}/permits/portal/retries",
            headers={"Authorization": f"Bearer {admin_token}"},
            json={
                "vehicle_id": vehicle.id,
                "permit_type": "oregon",
                "task_id": "task-crashed-1",
            },
        )
        assert response.status_code == 422

    @pytest.mark.asyncio
    async def test_schedule_retry_vehicle_not_found_returns_404(
        self,
        client: AsyncClient,
        db: AsyncSession,
        admin_user: User,
        admin_token: str,
    ):
        carrier = await _create_carrier(db, admin_user, "9950005")
        response = await client.post(
            f"/api/v1/carriers/{carrier.id}/permits/portal/retries",
            headers={"Authorization": f"Bearer {admin_token}"},
            json={
                "vehicle_id": 999999,
                "permit_type": "oregon",
                "task_id": "task-no-vehicle-1",
            },
        )
        assert response.status_code == 404

    @pytest.mark.asyncio
    async def test_schedule_retry_viewer_gets_403(
        self,
        client: AsyncClient,
        db: AsyncSession,
        admin_user: User,
        admin_token: str,
    ):
        """viewer has permits.view only, not permits.manage → 403."""
        carrier = await _create_carrier(db, admin_user, "9950006")
        vehicle = Vehicle(client_id=carrier.id, unit_number="RETRY-06")
        await vehicle.save(db)
        _viewer, viewer_token = await _create_viewer(
            db, carrier, admin_user, "viewer_retry_schedule@example.com"
        )

        response = await client.post(
            f"/api/v1/carriers/{carrier.id}/permits/portal/retries",
            headers={"Authorization": f"Bearer {viewer_token}"},
            json={
                "vehicle_id": vehicle.id,
                "permit_type": "oregon",
                "task_id": "task-viewer-1",
            },
        )
        assert response.status_code == 403

    @pytest.mark.asyncio
    async def test_schedule_retry_fleet_manager_can_schedule(
        self,
        client: AsyncClient,
        db: AsyncSession,
        admin_user: User,
        admin_token: str,
        monkeypatch,
    ):
        """fleet_manager has permits.manage → can schedule a retry."""
        carrier = await _create_carrier(db, admin_user, "9950007")
        vehicle = Vehicle(client_id=carrier.id, unit_number="RETRY-07")
        await vehicle.save(db)
        _fm, fm_token = await _create_fleet_manager(
            db, carrier, admin_user, "fm_retry_schedule@example.com"
        )
        _patch_async_result(
            monkeypatch,
            _mock_task_result(
                carrier_id=carrier.id,
                vehicle_id=vehicle.id,
                result=_eligible_failure_result(),
            ),
        )

        response = await client.post(
            f"/api/v1/carriers/{carrier.id}/permits/portal/retries",
            headers={"Authorization": f"Bearer {fm_token}"},
            json={
                "vehicle_id": vehicle.id,
                "permit_type": "oregon",
                "task_id": "task-fm-1",
            },
        )
        assert response.status_code == 201


class TestListPermitRetriesEndpoint:
    """GET /api/v1/carriers/{client_id}/permits/portal/retries"""

    @pytest.mark.asyncio
    async def test_list_retries_viewer_can_access(
        self,
        client: AsyncClient,
        db: AsyncSession,
        admin_user: User,
        admin_token: str,
    ):
        """viewer has permits.view → can list scheduled retries (200)."""
        carrier = await _create_carrier(db, admin_user, "9950008")
        _viewer, viewer_token = await _create_viewer(
            db, carrier, admin_user, "viewer_retry_list@example.com"
        )

        response = await client.get(
            f"/api/v1/carriers/{carrier.id}/permits/portal/retries",
            headers={"Authorization": f"Bearer {viewer_token}"},
        )
        assert response.status_code == 200
        assert response.json() == []

    @pytest.mark.asyncio
    async def test_list_retries_no_carrier_membership_returns_403_or_404(
        self,
        client: AsyncClient,
        db: AsyncSession,
        admin_user: User,
        admin_token: str,
    ):
        carrier = await _create_carrier(db, admin_user, "9950009")
        no_access_user = User(
            email="no_access_retry_list@example.com",
            first_name="No",
            last_name="Access",
            hashed_password=get_password_hash("no_pass"),
            role=SystemRoleEnum.user,
            is_active=True,
        )
        await no_access_user.save(db)
        no_access_token = create_access_token(
            subject=no_access_user.id, expires_delta=timedelta(hours=24)
        )

        response = await client.get(
            f"/api/v1/carriers/{carrier.id}/permits/portal/retries",
            headers={"Authorization": f"Bearer {no_access_token}"},
        )
        assert response.status_code in (403, 404)


class TestCancelPermitRetryEndpoint:
    """POST /api/v1/carriers/{client_id}/permits/portal/retries/{job_id}/cancel"""

    async def _schedule_job(
        self,
        client: AsyncClient,
        carrier: Client,
        vehicle: Vehicle,
        token: str,
        monkeypatch,
    ) -> int:
        _patch_async_result(
            monkeypatch,
            _mock_task_result(
                carrier_id=carrier.id,
                vehicle_id=vehicle.id,
                result=_eligible_failure_result(),
            ),
        )
        response = await client.post(
            f"/api/v1/carriers/{carrier.id}/permits/portal/retries",
            headers={"Authorization": f"Bearer {token}"},
            json={
                "vehicle_id": vehicle.id,
                "permit_type": "oregon",
                "task_id": f"task-for-cancel-{vehicle.id}",
            },
        )
        assert response.status_code == 201
        return response.json()["id"]

    @pytest.mark.asyncio
    async def test_cancel_retry_fleet_manager_can_cancel(
        self,
        client: AsyncClient,
        db: AsyncSession,
        admin_user: User,
        admin_token: str,
        monkeypatch,
    ):
        carrier = await _create_carrier(db, admin_user, "9950010")
        vehicle = Vehicle(client_id=carrier.id, unit_number="RETRY-10")
        await vehicle.save(db)
        _fm, fm_token = await _create_fleet_manager(
            db, carrier, admin_user, "fm_retry_cancel@example.com"
        )
        job_id = await self._schedule_job(
            client, carrier, vehicle, fm_token, monkeypatch
        )

        response = await client.post(
            f"/api/v1/carriers/{carrier.id}/permits/portal/retries/{job_id}/cancel",
            headers={"Authorization": f"Bearer {fm_token}"},
        )
        assert response.status_code == 200
        assert response.json()["status"] == "cancelled"

    @pytest.mark.asyncio
    async def test_cancel_retry_viewer_gets_403(
        self,
        client: AsyncClient,
        db: AsyncSession,
        admin_user: User,
        admin_token: str,
        monkeypatch,
    ):
        """viewer has permits.view only, not permits.manage → 403."""
        carrier = await _create_carrier(db, admin_user, "9950011")
        vehicle = Vehicle(client_id=carrier.id, unit_number="RETRY-11")
        await vehicle.save(db)
        job_id = await self._schedule_job(
            client, carrier, vehicle, admin_token, monkeypatch
        )
        _viewer, viewer_token = await _create_viewer(
            db, carrier, admin_user, "viewer_retry_cancel@example.com"
        )

        response = await client.post(
            f"/api/v1/carriers/{carrier.id}/permits/portal/retries/{job_id}/cancel",
            headers={"Authorization": f"Bearer {viewer_token}"},
        )
        assert response.status_code == 403

    @pytest.mark.asyncio
    async def test_cancel_retry_not_found_returns_404(
        self,
        client: AsyncClient,
        db: AsyncSession,
        admin_user: User,
        admin_token: str,
    ):
        carrier = await _create_carrier(db, admin_user, "9950012")
        response = await client.post(
            f"/api/v1/carriers/{carrier.id}/permits/portal/retries/999999/cancel",
            headers={"Authorization": f"Bearer {admin_token}"},
        )
        assert response.status_code == 404


class TestOpaqueFailurePayloadNamesItsUncertainty:
    """A task that died unclassified recorded nothing about what the portal did.

    Both the web UI and Molly read this payload and act on it, so anything it
    asserts is acted on as fact. Telling the reader "nothing was changed, try
    again" after a cancellation that may already have landed is how a
    re-bought permit gets cancelled a second time.
    """

    CANCEL = "src.workers.tasks.permit_sync.remove_vehicle_from_portal"
    ACQUIRE = "src.workers.tasks.permit_sync.get_permit_document_browser"

    def test_a_dead_cancellation_says_the_outcome_is_unknown(self):
        """PERM-LEAK-02: the payload is the public failure view — no
        ``suggested_action``/``detail``/``evidence``, only the catalogue
        shape (``title``/``category``/``portal_issue``/``portal_name``/
        ``retry_eligible``/``can_proceed_payment``/``user_message``)."""
        from src.api.v1.endpoints.permit_portal import _opaque_task_failure
        from src.services.permit_failure_public import CANCELLATION_UNKNOWN_CATEGORY

        payload = _opaque_task_failure(self.CANCEL)

        assert "unknown" in payload["message"].lower()
        assert payload["failure"]["category"] == CANCELLATION_UNKNOWN_CATEGORY
        assert "state portal" in payload["failure"]["user_message"].lower()
        assert payload["failure"]["retry_eligible"] is False
        assert set(payload["failure"].keys()) == {
            "title",
            "category",
            "portal_issue",
            "portal_name",
            "retry_eligible",
            "can_proceed_payment",
            "user_message",
        }

    def test_an_unnamed_task_gets_the_cautious_branch(self):
        """A payload that cannot tell which task it describes promises nothing."""
        from src.api.v1.endpoints.permit_portal import _opaque_task_failure
        from src.services.permit_failure_public import CANCELLATION_UNKNOWN_CATEGORY

        payload = _opaque_task_failure(None)
        assert "unknown" in payload["message"].lower()
        assert payload["failure"]["category"] == CANCELLATION_UNKNOWN_CATEGORY

    def test_no_branch_claims_nothing_was_charged(self):
        """The claim is unbacked on both: an unclassified death recorded nothing.

        The retry endpoint next door already refuses post-checkout retries
        because a payment may have been submitted — this payload cannot
        promise the opposite.
        """
        from src.api.v1.endpoints.permit_portal import _opaque_task_failure

        for name in (self.CANCEL, self.ACQUIRE, None):
            payload = _opaque_task_failure(name)
            text = " ".join(
                [payload["message"], payload["failure"]["user_message"]]
            ).lower()
            assert "nothing was charged" not in text
            assert "no changes were made" not in text
