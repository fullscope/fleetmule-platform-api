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
from fleetmule_core.rbac.carrier_role_service import auto_assign_carrier_owner
from httpx import AsyncClient
from sqlalchemy.ext.asyncio import AsyncSession

# ---------------------------------------------------------------------------
# Helper: create a Client + UserClientMembership for the given user
# ---------------------------------------------------------------------------


async def _make_client_with_membership(
    db: AsyncSession,
    user: User,
    name: str = "Test Fleet Co",
    usdot: str = "1234567",
) -> Client:
    fleet_client = Client(
        name=name,
        usdot_number=usdot,
        driver_count=5,
        vehicle_count=3,
    )
    await fleet_client.save(db)
    membership = UserClientMembership(
        user_id=user.id,
        client_id=fleet_client.id,
        access_scope="full",
    )
    await membership.save(db)
    await auto_assign_carrier_owner(db, user=user, carrier=fleet_client)
    return fleet_client


# ---------------------------------------------------------------------------
# Helper: create a BotAllowedDM directly in the DB
# ---------------------------------------------------------------------------


async def _make_bot_dm(
    db: AsyncSession,
    client_id: int,
    user_id: int,
    telegram_user_id: str = "123456789",
    display_name: str | None = "Test User",
) -> BotAllowedDM:
    dm = BotAllowedDM(
        client_id=client_id,
        added_by_user_id=user_id,
        telegram_user_id=telegram_user_id,
        display_name=display_name,
    )
    await dm.save(db)
    return dm


# ===========================================================================
# GET /api/v1/carriers/{client_id}/bot-dms/
# ===========================================================================


class TestBotDmsList:
    """Test GET /api/v1/carriers/{client_id}/bot-dms/"""

    @pytest.mark.asyncio
    async def test_list_empty(
        self,
        client: AsyncClient,
        db: AsyncSession,
        admin_user: User,
        admin_token: str,
    ):
        """No DM users exist yet — returns an empty list."""
        fleet_client = await _make_client_with_membership(
            db, admin_user, usdot="5100001"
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
    async def test_list_returns_dms(
        self,
        client: AsyncClient,
        db: AsyncSession,
        admin_user: User,
        admin_token: str,
    ):
        """DM users exist — returns correct count with expected fields."""
        fleet_client = await _make_client_with_membership(
            db, admin_user, usdot="5100002"
        )
        await _make_bot_dm(
            db,
            client_id=fleet_client.id,
            user_id=admin_user.id,
            telegram_user_id="111222333",
            display_name="Driver Alice",
        )
        await _make_bot_dm(
            db,
            client_id=fleet_client.id,
            user_id=admin_user.id,
            telegram_user_id="444555666",
            display_name="Driver Bob",
        )

        response = await client.get(
            f"/api/v1/carriers/{fleet_client.id}/bot-dms/",
            headers={"Authorization": f"Bearer {admin_token}"},
        )

        assert response.status_code == 200
        data = response.json()
        assert len(data) == 2
        telegram_ids = {item["telegram_user_id"] for item in data}
        assert "111222333" in telegram_ids
        assert "444555666" in telegram_ids
        # Each item should expose the correct client_id
        for item in data:
            assert item["client_id"] == fleet_client.id

    @pytest.mark.asyncio
    async def test_list_scoped_to_client(
        self,
        client: AsyncClient,
        db: AsyncSession,
        admin_user: User,
        admin_token: str,
    ):
        """DMs belonging to another carrier must not appear in the listing."""
        fleet_client_a = await _make_client_with_membership(
            db, admin_user, name="Carrier A", usdot="5100003"
        )
        fleet_client_b = await _make_client_with_membership(
            db, admin_user, name="Carrier B", usdot="5100004"
        )
        # DM for carrier A
        await _make_bot_dm(
            db,
            client_id=fleet_client_a.id,
            user_id=admin_user.id,
            telegram_user_id="777888999",
            display_name="Carrier A User",
        )
        # DM for carrier B (should NOT appear when listing carrier A)
        await _make_bot_dm(
            db,
            client_id=fleet_client_b.id,
            user_id=admin_user.id,
            telegram_user_id="000111222",
            display_name="Carrier B User",
        )

        response = await client.get(
            f"/api/v1/carriers/{fleet_client_a.id}/bot-dms/",
            headers={"Authorization": f"Bearer {admin_token}"},
        )

        assert response.status_code == 200
        data = response.json()
        assert len(data) == 1
        assert data[0]["telegram_user_id"] == "777888999"

    @pytest.mark.asyncio
    async def test_list_unauthenticated_returns_401(
        self,
        client: AsyncClient,
        db: AsyncSession,
        admin_user: User,
    ):
        """Request without auth token must return 401."""
        fleet_client = await _make_client_with_membership(
            db, admin_user, usdot="5100005"
        )

        response = await client.get(
            f"/api/v1/carriers/{fleet_client.id}/bot-dms/",
        )

        assert response.status_code == 401


# ===========================================================================
# POST /api/v1/carriers/{client_id}/bot-dms/
# ===========================================================================


class TestBotDmsCreate:
    """Test POST /api/v1/carriers/{client_id}/bot-dms/"""

    @pytest.mark.asyncio
    async def test_create_dm(
        self,
        client: AsyncClient,
        db: AsyncSession,
        admin_user: User,
        admin_token: str,
    ):
        """Admin creates a new DM user — responds 201 with correct fields."""
        fleet_client = await _make_client_with_membership(
            db, admin_user, usdot="5200001"
        )

        response = await client.post(
            f"/api/v1/carriers/{fleet_client.id}/bot-dms/",
            headers={"Authorization": f"Bearer {admin_token}"},
            json={
                "telegram_user_id": "987654321",
                "display_name": "New Driver",
            },
        )

        assert response.status_code == 201
        data = response.json()
        assert data["telegram_user_id"] == "987654321"
        assert data["display_name"] == "New Driver"
        assert data["client_id"] == fleet_client.id
        assert data["added_by_user_id"] == admin_user.id
        assert data["is_active"] is True
        assert data["id"] is not None

    @pytest.mark.asyncio
    async def test_create_duplicate_returns_409(
        self,
        client: AsyncClient,
        db: AsyncSession,
        admin_user: User,
        admin_token: str,
    ):
        """Adding the same telegram_user_id twice for the same client returns 409."""
        fleet_client = await _make_client_with_membership(
            db, admin_user, usdot="5200002"
        )
        # First create via the DB helper
        await _make_bot_dm(
            db,
            client_id=fleet_client.id,
            user_id=admin_user.id,
            telegram_user_id="555666777",
        )

        # Attempt a second add via the API with the same telegram_user_id
        response = await client.post(
            f"/api/v1/carriers/{fleet_client.id}/bot-dms/",
            headers={"Authorization": f"Bearer {admin_token}"},
            json={"telegram_user_id": "555666777", "display_name": "Duplicate"},
        )

        assert response.status_code == 409

    @pytest.mark.asyncio
    async def test_create_unauthenticated_returns_401(
        self,
        client: AsyncClient,
        db: AsyncSession,
        admin_user: User,
    ):
        """Request without auth token must return 401."""
        fleet_client = await _make_client_with_membership(
            db, admin_user, usdot="5200003"
        )

        response = await client.post(
            f"/api/v1/carriers/{fleet_client.id}/bot-dms/",
            json={"telegram_user_id": "noauth123"},
        )

        assert response.status_code == 401


# ===========================================================================
# PATCH /api/v1/carriers/{client_id}/bot-dms/{dm_id}
# ===========================================================================


class TestBotDmsUpdate:
    """Test PATCH /api/v1/carriers/{client_id}/bot-dms/{dm_id}"""

    @pytest.mark.asyncio
    async def test_update_display_name(
        self,
        client: AsyncClient,
        db: AsyncSession,
        admin_user: User,
        admin_token: str,
    ):
        """Admin updates display_name — responds 200 with updated name."""
        fleet_client = await _make_client_with_membership(
            db, admin_user, usdot="5300001"
        )
        dm = await _make_bot_dm(
            db,
            client_id=fleet_client.id,
            user_id=admin_user.id,
            telegram_user_id="100200300",
            display_name="Old Name",
        )

        response = await client.patch(
            f"/api/v1/carriers/{fleet_client.id}/bot-dms/{dm.id}",
            headers={"Authorization": f"Bearer {admin_token}"},
            json={"display_name": "Updated Name"},
        )

        assert response.status_code == 200
        data = response.json()
        assert data["id"] == dm.id
        assert data["display_name"] == "Updated Name"
        assert data["is_active"] is True

    @pytest.mark.asyncio
    async def test_update_deactivate(
        self,
        client: AsyncClient,
        db: AsyncSession,
        admin_user: User,
        admin_token: str,
    ):
        """Admin sets is_active=false — responds 200 with is_active=False."""
        fleet_client = await _make_client_with_membership(
            db, admin_user, usdot="5300002"
        )
        dm = await _make_bot_dm(
            db,
            client_id=fleet_client.id,
            user_id=admin_user.id,
            telegram_user_id="400500600",
            display_name="Active User",
        )

        response = await client.patch(
            f"/api/v1/carriers/{fleet_client.id}/bot-dms/{dm.id}",
            headers={"Authorization": f"Bearer {admin_token}"},
            json={"is_active": False},
        )

        assert response.status_code == 200
        data = response.json()
        assert data["id"] == dm.id
        assert data["is_active"] is False
        assert data["display_name"] == "Active User"

    @pytest.mark.asyncio
    async def test_update_not_found_returns_404(
        self,
        client: AsyncClient,
        db: AsyncSession,
        admin_user: User,
        admin_token: str,
    ):
        """Patching a nonexistent dm_id returns 404."""
        fleet_client = await _make_client_with_membership(
            db, admin_user, usdot="5300003"
        )

        response = await client.patch(
            f"/api/v1/carriers/{fleet_client.id}/bot-dms/99999",
            headers={"Authorization": f"Bearer {admin_token}"},
            json={"display_name": "Ghost"},
        )

        assert response.status_code == 404

    @pytest.mark.asyncio
    async def test_update_wrong_client_returns_404(
        self,
        client: AsyncClient,
        db: AsyncSession,
        admin_user: User,
        admin_token: str,
    ):
        """Patching a DM that belongs to a different carrier returns 404."""
        fleet_client_a = await _make_client_with_membership(
            db, admin_user, name="Carrier A", usdot="5300004"
        )
        fleet_client_b = await _make_client_with_membership(
            db, admin_user, name="Carrier B", usdot="5300005"
        )
        # DM belongs to carrier B
        dm = await _make_bot_dm(
            db,
            client_id=fleet_client_b.id,
            user_id=admin_user.id,
            telegram_user_id="700800900",
            display_name="B's User",
        )

        # Attempt to update it via carrier A's URL
        response = await client.patch(
            f"/api/v1/carriers/{fleet_client_a.id}/bot-dms/{dm.id}",
            headers={"Authorization": f"Bearer {admin_token}"},
            json={"display_name": "Hijacked"},
        )

        assert response.status_code == 404


# ===========================================================================
# DELETE /api/v1/carriers/{client_id}/bot-dms/{dm_id}
# ===========================================================================


class TestBotDmsDelete:
    """Test DELETE /api/v1/carriers/{client_id}/bot-dms/{dm_id}"""

    @pytest.mark.asyncio
    async def test_delete_dm(
        self,
        client: AsyncClient,
        db: AsyncSession,
        admin_user: User,
        admin_token: str,
    ):
        """Admin deletes a DM user — responds 204, subsequent list returns empty."""
        fleet_client = await _make_client_with_membership(
            db, admin_user, usdot="5400001"
        )
        dm = await _make_bot_dm(
            db,
            client_id=fleet_client.id,
            user_id=admin_user.id,
            telegram_user_id="111333555",
            display_name="To Be Deleted",
        )

        response = await client.delete(
            f"/api/v1/carriers/{fleet_client.id}/bot-dms/{dm.id}",
            headers={"Authorization": f"Bearer {admin_token}"},
        )

        assert response.status_code == 204

        # Verify the DM is gone from the listing
        list_response = await client.get(
            f"/api/v1/carriers/{fleet_client.id}/bot-dms/",
            headers={"Authorization": f"Bearer {admin_token}"},
        )
        assert list_response.status_code == 200
        assert len(list_response.json()) == 0

    @pytest.mark.asyncio
    async def test_delete_not_found_returns_404(
        self,
        client: AsyncClient,
        db: AsyncSession,
        admin_user: User,
        admin_token: str,
    ):
        """Deleting a nonexistent dm_id returns 404."""
        fleet_client = await _make_client_with_membership(
            db, admin_user, usdot="5400002"
        )

        response = await client.delete(
            f"/api/v1/carriers/{fleet_client.id}/bot-dms/99999",
            headers={"Authorization": f"Bearer {admin_token}"},
        )

        assert response.status_code == 404

    @pytest.mark.asyncio
    async def test_delete_wrong_client_returns_404(
        self,
        client: AsyncClient,
        db: AsyncSession,
        admin_user: User,
        admin_token: str,
    ):
        """Deleting a DM that belongs to a different carrier returns 404."""
        fleet_client_a = await _make_client_with_membership(
            db, admin_user, name="Carrier A", usdot="5400003"
        )
        fleet_client_b = await _make_client_with_membership(
            db, admin_user, name="Carrier B", usdot="5400004"
        )
        # DM belongs to carrier B
        dm = await _make_bot_dm(
            db,
            client_id=fleet_client_b.id,
            user_id=admin_user.id,
            telegram_user_id="222444666",
            display_name="B's User",
        )

        # Attempt to delete it via carrier A's URL
        response = await client.delete(
            f"/api/v1/carriers/{fleet_client_a.id}/bot-dms/{dm.id}",
            headers={"Authorization": f"Bearer {admin_token}"},
        )

        assert response.status_code == 404
