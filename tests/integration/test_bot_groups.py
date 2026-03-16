"""
Integration tests for BotAllowedGroup CRUD endpoints and bot-internal check.

Endpoints under test:
  GET    /api/v1/clients/{client_id}/bot-groups/
  POST   /api/v1/clients/{client_id}/bot-groups/
  PATCH  /api/v1/clients/{client_id}/bot-groups/{group_id}
  DELETE /api/v1/clients/{client_id}/bot-groups/{group_id}
  GET    /api/v1/bot/groups/check?telegram_group_id=X
"""

import os

import pytest
from httpx import AsyncClient
from sqlalchemy.ext.asyncio import AsyncSession

from src.db.models.bot_allowed_group import BotAllowedGroup
from src.db.models.client import Client, UserClientMembership
from src.db.models.user import User

# A stable test value for the bot API key – set before the test session starts.
TEST_BOT_API_KEY = "test-bot-api-key-secret"


@pytest.fixture(autouse=True)
def set_bot_api_key(test_settings):
    """Ensure BOT_API_KEY is populated in test settings for every test."""
    original = test_settings.BOT_API_KEY
    test_settings.BOT_API_KEY = TEST_BOT_API_KEY
    yield
    test_settings.BOT_API_KEY = original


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
    return fleet_client


# ---------------------------------------------------------------------------
# Helper: create a BotAllowedGroup directly in the DB
# ---------------------------------------------------------------------------


async def _make_bot_group(
    db: AsyncSession,
    client_id: int,
    user_id: int,
    telegram_group_id: str = "-100123456789",
    title: str = "Test Group",
    is_active: bool = True,
) -> BotAllowedGroup:
    group = BotAllowedGroup(
        telegram_group_id=telegram_group_id,
        telegram_group_title=title,
        client_id=client_id,
        added_by_user_id=user_id,
        is_active=is_active,
    )
    await group.save(db)
    return group


# ===========================================================================
# GET /api/v1/clients/{client_id}/bot-groups/
# ===========================================================================


class TestBotGroupsListEndpoint:
    """Test GET /api/v1/clients/{client_id}/bot-groups/"""

    @pytest.mark.asyncio
    async def test_list_empty(
        self,
        client: AsyncClient,
        db: AsyncSession,
        admin_user: User,
        admin_token: str,
    ):
        """No groups exist yet — returns an empty list."""
        fleet_client = await _make_client_with_membership(
            db, admin_user, usdot="1000001"
        )

        response = await client.get(
            f"/api/v1/clients/{fleet_client.id}/bot-groups/",
            headers={"Authorization": f"Bearer {admin_token}"},
        )

        assert response.status_code == 200
        data = response.json()
        assert isinstance(data, list)
        assert len(data) == 0

    @pytest.mark.asyncio
    async def test_list_with_data(
        self,
        client: AsyncClient,
        db: AsyncSession,
        admin_user: User,
        admin_token: str,
    ):
        """A group exists — it should appear in the listing."""
        fleet_client = await _make_client_with_membership(
            db, admin_user, usdot="1000002"
        )
        await _make_bot_group(
            db,
            client_id=fleet_client.id,
            user_id=admin_user.id,
            telegram_group_id="-100111222333",
            title="My Drivers Group",
        )

        response = await client.get(
            f"/api/v1/clients/{fleet_client.id}/bot-groups/",
            headers={"Authorization": f"Bearer {admin_token}"},
        )

        assert response.status_code == 200
        data = response.json()
        assert len(data) == 1
        assert data[0]["telegram_group_id"] == "-100111222333"
        assert data[0]["telegram_group_title"] == "My Drivers Group"
        assert data[0]["client_id"] == fleet_client.id

    @pytest.mark.asyncio
    async def test_list_unauthorized(
        self,
        client: AsyncClient,
        db: AsyncSession,
        admin_user: User,
    ):
        """Request without auth token must return 401."""
        fleet_client = await _make_client_with_membership(
            db, admin_user, usdot="1000003"
        )

        response = await client.get(
            f"/api/v1/clients/{fleet_client.id}/bot-groups/",
        )

        assert response.status_code == 401


# ===========================================================================
# POST /api/v1/clients/{client_id}/bot-groups/
# ===========================================================================


class TestBotGroupsAddEndpoint:
    """Test POST /api/v1/clients/{client_id}/bot-groups/"""

    @pytest.mark.asyncio
    async def test_add_group_success(
        self,
        client: AsyncClient,
        db: AsyncSession,
        admin_user: User,
        admin_token: str,
    ):
        """Admin adds a new group — responds 201 with group data."""
        fleet_client = await _make_client_with_membership(
            db, admin_user, usdot="2000001"
        )

        response = await client.post(
            f"/api/v1/clients/{fleet_client.id}/bot-groups/",
            headers={"Authorization": f"Bearer {admin_token}"},
            json={
                "telegram_group_id": "-100999888777",
                "telegram_group_title": "Dispatch Chat",
            },
        )

        assert response.status_code == 201
        data = response.json()
        assert data["telegram_group_id"] == "-100999888777"
        assert data["telegram_group_title"] == "Dispatch Chat"
        assert data["client_id"] == fleet_client.id
        assert data["is_active"] is True
        assert data["id"] is not None

    @pytest.mark.asyncio
    async def test_add_group_duplicate(
        self,
        client: AsyncClient,
        db: AsyncSession,
        admin_user: User,
        admin_token: str,
    ):
        """Adding the same telegram_group_id twice for the same client returns 409."""
        fleet_client = await _make_client_with_membership(
            db, admin_user, usdot="2000002"
        )
        # First create via the DB helper
        await _make_bot_group(
            db,
            client_id=fleet_client.id,
            user_id=admin_user.id,
            telegram_group_id="-100duplicate",
        )

        # Then attempt a second add via the API
        response = await client.post(
            f"/api/v1/clients/{fleet_client.id}/bot-groups/",
            headers={"Authorization": f"Bearer {admin_token}"},
            json={"telegram_group_id": "-100duplicate"},
        )

        assert response.status_code == 409

    @pytest.mark.asyncio
    async def test_add_group_unauthorized(
        self,
        client: AsyncClient,
        db: AsyncSession,
        admin_user: User,
    ):
        """Request without auth token must return 401."""
        fleet_client = await _make_client_with_membership(
            db, admin_user, usdot="2000003"
        )

        response = await client.post(
            f"/api/v1/clients/{fleet_client.id}/bot-groups/",
            json={"telegram_group_id": "-100noauth"},
        )

        assert response.status_code == 401

    @pytest.mark.asyncio
    async def test_add_group_forbidden_for_manager(
        self,
        client: AsyncClient,
        db: AsyncSession,
        admin_user: User,
        test_user: User,
        test_token: str,
    ):
        """A manager (no CLIENTS_EDIT permission) receives 403."""
        fleet_client = await _make_client_with_membership(
            db, admin_user, usdot="2000004"
        )
        # Give the manager a membership so ClientDep doesn't block them at the
        # tenant-isolation layer before the permission check fires.
        membership = UserClientMembership(
            user_id=test_user.id,
            client_id=fleet_client.id,
            access_scope="full",
        )
        await membership.save(db)

        response = await client.post(
            f"/api/v1/clients/{fleet_client.id}/bot-groups/",
            headers={"Authorization": f"Bearer {test_token}"},
            json={"telegram_group_id": "-100forbidden"},
        )

        assert response.status_code == 403


# ===========================================================================
# PATCH /api/v1/clients/{client_id}/bot-groups/{group_id}
# ===========================================================================


class TestBotGroupsUpdateEndpoint:
    """Test PATCH /api/v1/clients/{client_id}/bot-groups/{group_id}"""

    @pytest.mark.asyncio
    async def test_update_group_success(
        self,
        client: AsyncClient,
        db: AsyncSession,
        admin_user: User,
        admin_token: str,
    ):
        """Admin patches is_active to False — responds 200 with updated data."""
        fleet_client = await _make_client_with_membership(
            db, admin_user, usdot="3000001"
        )
        group = await _make_bot_group(
            db,
            client_id=fleet_client.id,
            user_id=admin_user.id,
            telegram_group_id="-100update1",
        )

        response = await client.patch(
            f"/api/v1/clients/{fleet_client.id}/bot-groups/{group.id}",
            headers={"Authorization": f"Bearer {admin_token}"},
            json={"is_active": False},
        )

        assert response.status_code == 200
        data = response.json()
        assert data["id"] == group.id
        assert data["is_active"] is False

    @pytest.mark.asyncio
    async def test_update_group_title(
        self,
        client: AsyncClient,
        db: AsyncSession,
        admin_user: User,
        admin_token: str,
    ):
        """Admin updates the group title — title changes, is_active unchanged."""
        fleet_client = await _make_client_with_membership(
            db, admin_user, usdot="3000002"
        )
        group = await _make_bot_group(
            db,
            client_id=fleet_client.id,
            user_id=admin_user.id,
            telegram_group_id="-100update2",
            title="Old Title",
        )

        response = await client.patch(
            f"/api/v1/clients/{fleet_client.id}/bot-groups/{group.id}",
            headers={"Authorization": f"Bearer {admin_token}"},
            json={"telegram_group_title": "New Title"},
        )

        assert response.status_code == 200
        data = response.json()
        assert data["telegram_group_title"] == "New Title"
        assert data["is_active"] is True

    @pytest.mark.asyncio
    async def test_update_group_not_found(
        self,
        client: AsyncClient,
        db: AsyncSession,
        admin_user: User,
        admin_token: str,
    ):
        """Patching a nonexistent group_id returns 404."""
        fleet_client = await _make_client_with_membership(
            db, admin_user, usdot="3000003"
        )

        response = await client.patch(
            f"/api/v1/clients/{fleet_client.id}/bot-groups/99999",
            headers={"Authorization": f"Bearer {admin_token}"},
            json={"is_active": False},
        )

        assert response.status_code == 404


# ===========================================================================
# DELETE /api/v1/clients/{client_id}/bot-groups/{group_id}
# ===========================================================================


class TestBotGroupsDeleteEndpoint:
    """Test DELETE /api/v1/clients/{client_id}/bot-groups/{group_id}"""

    @pytest.mark.asyncio
    async def test_delete_group_success(
        self,
        client: AsyncClient,
        db: AsyncSession,
        admin_user: User,
        admin_token: str,
    ):
        """Admin deletes a group — responds 204, subsequent GET returns empty list."""
        fleet_client = await _make_client_with_membership(
            db, admin_user, usdot="4000001"
        )
        group = await _make_bot_group(
            db,
            client_id=fleet_client.id,
            user_id=admin_user.id,
            telegram_group_id="-100delete1",
        )

        response = await client.delete(
            f"/api/v1/clients/{fleet_client.id}/bot-groups/{group.id}",
            headers={"Authorization": f"Bearer {admin_token}"},
        )

        assert response.status_code == 204

        # Verify the group is gone
        list_response = await client.get(
            f"/api/v1/clients/{fleet_client.id}/bot-groups/",
            headers={"Authorization": f"Bearer {admin_token}"},
        )
        assert list_response.status_code == 200
        assert len(list_response.json()) == 0

    @pytest.mark.asyncio
    async def test_delete_group_not_found(
        self,
        client: AsyncClient,
        db: AsyncSession,
        admin_user: User,
        admin_token: str,
    ):
        """Deleting a nonexistent group_id returns 404."""
        fleet_client = await _make_client_with_membership(
            db, admin_user, usdot="4000002"
        )

        response = await client.delete(
            f"/api/v1/clients/{fleet_client.id}/bot-groups/99999",
            headers={"Authorization": f"Bearer {admin_token}"},
        )

        assert response.status_code == 404


# ===========================================================================
# GET /api/v1/bot/groups/check?telegram_group_id=X
# ===========================================================================


class TestBotGroupCheckEndpoint:
    """Test GET /api/v1/bot/groups/check (bot-internal, X-Bot-Api-Key auth)"""

    @pytest.mark.asyncio
    async def test_check_allowed_group(
        self,
        client: AsyncClient,
        db: AsyncSession,
        admin_user: User,
    ):
        """Active group in DB → {allowed: true, client_id: N}."""
        fleet_client = await _make_client_with_membership(
            db, admin_user, usdot="5000001"
        )
        await _make_bot_group(
            db,
            client_id=fleet_client.id,
            user_id=admin_user.id,
            telegram_group_id="-100allowed",
            is_active=True,
        )

        response = await client.get(
            "/api/v1/bot/groups/check",
            headers={"X-Bot-Api-Key": TEST_BOT_API_KEY},
            params={"telegram_group_id": "-100allowed"},
        )

        assert response.status_code == 200
        data = response.json()
        assert data["allowed"] is True
        assert data["client_id"] == fleet_client.id

    @pytest.mark.asyncio
    async def test_check_disallowed_group(
        self,
        client: AsyncClient,
    ):
        """Group not in DB → {allowed: false, client_id: null}."""
        response = await client.get(
            "/api/v1/bot/groups/check",
            headers={"X-Bot-Api-Key": TEST_BOT_API_KEY},
            params={"telegram_group_id": "-100notexist"},
        )

        assert response.status_code == 200
        data = response.json()
        assert data["allowed"] is False
        assert data["client_id"] is None

    @pytest.mark.asyncio
    async def test_check_inactive_group(
        self,
        client: AsyncClient,
        db: AsyncSession,
        admin_user: User,
    ):
        """Group exists but is_active=False → {allowed: false, client_id: null}."""
        fleet_client = await _make_client_with_membership(
            db, admin_user, usdot="5000002"
        )
        await _make_bot_group(
            db,
            client_id=fleet_client.id,
            user_id=admin_user.id,
            telegram_group_id="-100inactive",
            is_active=False,
        )

        response = await client.get(
            "/api/v1/bot/groups/check",
            headers={"X-Bot-Api-Key": TEST_BOT_API_KEY},
            params={"telegram_group_id": "-100inactive"},
        )

        assert response.status_code == 200
        data = response.json()
        assert data["allowed"] is False
        assert data["client_id"] is None

    @pytest.mark.asyncio
    async def test_check_no_api_key(
        self,
        client: AsyncClient,
    ):
        """Missing X-Bot-Api-Key header → 401."""
        response = await client.get(
            "/api/v1/bot/groups/check",
            params={"telegram_group_id": "-100whatever"},
        )

        assert response.status_code == 401

    @pytest.mark.asyncio
    async def test_check_wrong_api_key(
        self,
        client: AsyncClient,
    ):
        """Wrong X-Bot-Api-Key value → 401."""
        response = await client.get(
            "/api/v1/bot/groups/check",
            headers={"X-Bot-Api-Key": "wrong-key"},
            params={"telegram_group_id": "-100whatever"},
        )

        assert response.status_code == 401
