"""
Integration tests for BotAllowedDM CRUD endpoints.

Endpoints under test:
  GET    /api/v1/carriers/{client_id}/bot-dms/
  POST   /api/v1/carriers/{client_id}/bot-dms/
  PATCH  /api/v1/carriers/{client_id}/bot-dms/{dm_id}
  DELETE /api/v1/carriers/{client_id}/bot-dms/{dm_id}
"""

import pytest
from fleetmule_core.models.bot_allowed_dm import BotAllowedDM
from fleetmule_core.models.carrier import Carrier as Client
from fleetmule_core.models.carrier import UserClientMembership
from fleetmule_core.models.user import User
from httpx import AsyncClient
from sqlalchemy.ext.asyncio import AsyncSession

# ---------------------------------------------------------------------------
# Helpers
# ---------------------------------------------------------------------------


async def _make_client_with_membership(
    db: AsyncSession,
    user: User,
    name: str = "Test Fleet Co",
    usdot: str = "9900001",
) -> Client:
    fleet_client = Client(
        name=name,
        usdot_number=usdot,
        driver_count=1,
        vehicle_count=1,
    )
    await fleet_client.save(db)
    membership = UserClientMembership(
        user_id=user.id,
        client_id=fleet_client.id,
        access_scope="full",
    )
    await membership.save(db)
    return fleet_client


async def _make_bot_dm(
    db: AsyncSession,
    client_id: int,
    user_id: int,
    telegram_user_id: str = "111222333",
    display_name: str | None = "Test Driver",
    is_active: bool = True,
) -> BotAllowedDM:
    dm = BotAllowedDM(
        telegram_user_id=telegram_user_id,
        display_name=display_name,
        client_id=client_id,
        added_by_user_id=user_id,
        is_active=is_active,
    )
    await dm.save(db)
    return dm


# ===========================================================================
# GET /api/v1/carriers/{client_id}/bot-dms/
# ===========================================================================


class TestListBotDms:
    """Test GET /api/v1/carriers/{client_id}/bot-dms/"""

    @pytest.mark.asyncio
    async def test_empty_list(
        self,
        client: AsyncClient,
        db: AsyncSession,
        admin_user: User,
        admin_token: str,
    ):
        """Returns empty list when no DMs are whitelisted."""
        fleet_client = await _make_client_with_membership(
            db, admin_user, usdot="9910001"
        )

        response = await client.get(
            f"/api/v1/carriers/{fleet_client.id}/bot-dms/",
            headers={"Authorization": f"Bearer {admin_token}"},
        )

        assert response.status_code == 200
        data = response.json()
        assert isinstance(data, list)
        assert len(data) == 0

    @pytest.mark.asyncio
    async def test_returns_existing_dms(
        self,
        client: AsyncClient,
        db: AsyncSession,
        admin_user: User,
        admin_token: str,
    ):
        """Returns DMs belonging to the client."""
        fleet_client = await _make_client_with_membership(
            db, admin_user, usdot="9910002"
        )
        await _make_bot_dm(
            db,
            client_id=fleet_client.id,
            user_id=admin_user.id,
            telegram_user_id="555666777",
            display_name="John Driver",
        )

        response = await client.get(
            f"/api/v1/carriers/{fleet_client.id}/bot-dms/",
            headers={"Authorization": f"Bearer {admin_token}"},
        )

        assert response.status_code == 200
        data = response.json()
        assert len(data) == 1
        assert data[0]["telegram_user_id"] == "555666777"
        assert data[0]["display_name"] == "John Driver"
        assert data[0]["client_id"] == fleet_client.id
        assert data[0]["is_active"] is True

    @pytest.mark.asyncio
    async def test_list_unauthorized(
        self,
        client: AsyncClient,
        db: AsyncSession,
        admin_user: User,
    ):
        """Request without auth token returns 401."""
        fleet_client = await _make_client_with_membership(
            db, admin_user, usdot="9910003"
        )

        response = await client.get(
            f"/api/v1/carriers/{fleet_client.id}/bot-dms/",
        )

        assert response.status_code == 401


# ===========================================================================
# POST /api/v1/carriers/{client_id}/bot-dms/
# ===========================================================================


class TestCreateBotDm:
    """Test POST /api/v1/carriers/{client_id}/bot-dms/"""

    @pytest.mark.asyncio
    async def test_create_success(
        self,
        client: AsyncClient,
        db: AsyncSession,
        admin_user: User,
        admin_token: str,
    ):
        """Creates a new DM whitelist entry."""
        fleet_client = await _make_client_with_membership(
            db, admin_user, usdot="9920001"
        )

        response = await client.post(
            f"/api/v1/carriers/{fleet_client.id}/bot-dms/",
            headers={"Authorization": f"Bearer {admin_token}"},
            json={
                "telegram_user_id": "123456789",
                "display_name": "New Driver",
            },
        )

        assert response.status_code == 201
        data = response.json()
        assert data["telegram_user_id"] == "123456789"
        assert data["display_name"] == "New Driver"
        assert data["client_id"] == fleet_client.id
        assert data["is_active"] is True
        assert data["id"] is not None
        assert data["added_by_user_id"] == admin_user.id

    @pytest.mark.asyncio
    async def test_create_success_without_display_name(
        self,
        client: AsyncClient,
        db: AsyncSession,
        admin_user: User,
        admin_token: str,
    ):
        """Creates a DM entry with no display_name — field is optional."""
        fleet_client = await _make_client_with_membership(
            db, admin_user, usdot="9920002"
        )

        response = await client.post(
            f"/api/v1/carriers/{fleet_client.id}/bot-dms/",
            headers={"Authorization": f"Bearer {admin_token}"},
            json={"telegram_user_id": "987654321"},
        )

        assert response.status_code == 201
        data = response.json()
        assert data["telegram_user_id"] == "987654321"
        assert data["display_name"] is None

    @pytest.mark.asyncio
    async def test_duplicate_returns_409(
        self,
        client: AsyncClient,
        db: AsyncSession,
        admin_user: User,
        admin_token: str,
    ):
        """Attempting to add the same telegram_user_id returns 409."""
        fleet_client = await _make_client_with_membership(
            db, admin_user, usdot="9920003"
        )
        await _make_bot_dm(
            db,
            client_id=fleet_client.id,
            user_id=admin_user.id,
            telegram_user_id="111000111",
        )

        response = await client.post(
            f"/api/v1/carriers/{fleet_client.id}/bot-dms/",
            headers={"Authorization": f"Bearer {admin_token}"},
            json={"telegram_user_id": "111000111"},
        )

        assert response.status_code == 409

    @pytest.mark.asyncio
    async def test_create_unauthorized(
        self,
        client: AsyncClient,
        db: AsyncSession,
        admin_user: User,
    ):
        """Request without auth token returns 401."""
        fleet_client = await _make_client_with_membership(
            db, admin_user, usdot="9920004"
        )

        response = await client.post(
            f"/api/v1/carriers/{fleet_client.id}/bot-dms/",
            json={"telegram_user_id": "000111000"},
        )

        assert response.status_code == 401

    @pytest.mark.asyncio
    async def test_create_forbidden_for_manager(
        self,
        client: AsyncClient,
        db: AsyncSession,
        admin_user: User,
        test_user: User,
        test_token: str,
    ):
        """A manager (no clients.edit permission) receives 403."""
        fleet_client = await _make_client_with_membership(
            db, admin_user, usdot="9920005"
        )
        # Give the manager a membership so ClientDep resolves before the
        # permission check fires.
        membership = UserClientMembership(
            user_id=test_user.id,
            client_id=fleet_client.id,
            access_scope="full",
        )
        await membership.save(db)

        response = await client.post(
            f"/api/v1/carriers/{fleet_client.id}/bot-dms/",
            headers={"Authorization": f"Bearer {test_token}"},
            json={"telegram_user_id": "333444555"},
        )

        assert response.status_code == 403


# ===========================================================================
# PATCH /api/v1/carriers/{client_id}/bot-dms/{dm_id}
# ===========================================================================


class TestUpdateBotDm:
    """Test PATCH /api/v1/carriers/{client_id}/bot-dms/{dm_id}"""

    @pytest.mark.asyncio
    async def test_update_name(
        self,
        client: AsyncClient,
        db: AsyncSession,
        admin_user: User,
        admin_token: str,
    ):
        """PATCH updates the display_name of the DM entry."""
        fleet_client = await _make_client_with_membership(
            db, admin_user, usdot="9930001"
        )
        dm = await _make_bot_dm(
            db,
            client_id=fleet_client.id,
            user_id=admin_user.id,
            telegram_user_id="777888999",
            display_name="Old Name",
        )

        response = await client.patch(
            f"/api/v1/carriers/{fleet_client.id}/bot-dms/{dm.id}",
            headers={"Authorization": f"Bearer {admin_token}"},
            json={"display_name": "New Name"},
        )

        assert response.status_code == 200
        data = response.json()
        assert data["id"] == dm.id
        assert data["display_name"] == "New Name"
        assert data["is_active"] is True

    @pytest.mark.asyncio
    async def test_update_is_active(
        self,
        client: AsyncClient,
        db: AsyncSession,
        admin_user: User,
        admin_token: str,
    ):
        """PATCH can deactivate a DM entry."""
        fleet_client = await _make_client_with_membership(
            db, admin_user, usdot="9930002"
        )
        dm = await _make_bot_dm(
            db,
            client_id=fleet_client.id,
            user_id=admin_user.id,
            telegram_user_id="444555666",
        )

        response = await client.patch(
            f"/api/v1/carriers/{fleet_client.id}/bot-dms/{dm.id}",
            headers={"Authorization": f"Bearer {admin_token}"},
            json={"is_active": False},
        )

        assert response.status_code == 200
        data = response.json()
        assert data["is_active"] is False

    @pytest.mark.asyncio
    async def test_not_found(
        self,
        client: AsyncClient,
        db: AsyncSession,
        admin_user: User,
        admin_token: str,
    ):
        """404 for nonexistent dm_id."""
        fleet_client = await _make_client_with_membership(
            db, admin_user, usdot="9930003"
        )

        response = await client.patch(
            f"/api/v1/carriers/{fleet_client.id}/bot-dms/99999",
            headers={"Authorization": f"Bearer {admin_token}"},
            json={"display_name": "Ghost"},
        )

        assert response.status_code == 404

    @pytest.mark.asyncio
    async def test_cross_tenant_not_found(
        self,
        client: AsyncClient,
        db: AsyncSession,
        admin_user: User,
        admin_token: str,
    ):
        """DM belonging to another client returns 404 (tenant isolation)."""
        fleet_client_a = await _make_client_with_membership(
            db, admin_user, name="Carrier A", usdot="9930004"
        )
        fleet_client_b = await _make_client_with_membership(
            db, admin_user, name="Carrier B", usdot="9930005"
        )
        dm_b = await _make_bot_dm(
            db,
            client_id=fleet_client_b.id,
            user_id=admin_user.id,
            telegram_user_id="999000999",
        )

        # Try to update dm_b via fleet_client_a's route
        response = await client.patch(
            f"/api/v1/carriers/{fleet_client_a.id}/bot-dms/{dm_b.id}",
            headers={"Authorization": f"Bearer {admin_token}"},
            json={"display_name": "Cross-Tenant Attack"},
        )

        assert response.status_code == 404


# ===========================================================================
# DELETE /api/v1/carriers/{client_id}/bot-dms/{dm_id}
# ===========================================================================


class TestDeleteBotDm:
    """Test DELETE /api/v1/carriers/{client_id}/bot-dms/{dm_id}"""

    @pytest.mark.asyncio
    async def test_delete_success(
        self,
        client: AsyncClient,
        db: AsyncSession,
        admin_user: User,
        admin_token: str,
    ):
        """DELETE removes the DM entry, returns 204."""
        fleet_client = await _make_client_with_membership(
            db, admin_user, usdot="9940001"
        )
        dm = await _make_bot_dm(
            db,
            client_id=fleet_client.id,
            user_id=admin_user.id,
            telegram_user_id="100200300",
        )

        response = await client.delete(
            f"/api/v1/carriers/{fleet_client.id}/bot-dms/{dm.id}",
            headers={"Authorization": f"Bearer {admin_token}"},
        )

        assert response.status_code == 204

        # Verify the entry is gone
        list_response = await client.get(
            f"/api/v1/carriers/{fleet_client.id}/bot-dms/",
            headers={"Authorization": f"Bearer {admin_token}"},
        )
        assert list_response.status_code == 200
        assert len(list_response.json()) == 0

    @pytest.mark.asyncio
    async def test_not_found(
        self,
        client: AsyncClient,
        db: AsyncSession,
        admin_user: User,
        admin_token: str,
    ):
        """404 for nonexistent dm_id."""
        fleet_client = await _make_client_with_membership(
            db, admin_user, usdot="9940002"
        )

        response = await client.delete(
            f"/api/v1/carriers/{fleet_client.id}/bot-dms/99999",
            headers={"Authorization": f"Bearer {admin_token}"},
        )

        assert response.status_code == 404

    @pytest.mark.asyncio
    async def test_delete_cross_tenant_not_found(
        self,
        client: AsyncClient,
        db: AsyncSession,
        admin_user: User,
        admin_token: str,
    ):
        """DM from another client returns 404 on delete (tenant isolation)."""
        fleet_client_a = await _make_client_with_membership(
            db, admin_user, name="Carrier A", usdot="9940003"
        )
        fleet_client_b = await _make_client_with_membership(
            db, admin_user, name="Carrier B", usdot="9940004"
        )
        dm_b = await _make_bot_dm(
            db,
            client_id=fleet_client_b.id,
            user_id=admin_user.id,
            telegram_user_id="400500600",
        )

        # Try to delete dm_b via fleet_client_a's route
        response = await client.delete(
            f"/api/v1/carriers/{fleet_client_a.id}/bot-dms/{dm_b.id}",
            headers={"Authorization": f"Bearer {admin_token}"},
        )

        assert response.status_code == 404
