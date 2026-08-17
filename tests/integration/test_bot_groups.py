"""
Integration tests for BotAllowedGroup CRUD endpoints.

Endpoints under test:
  GET    /api/v1/carriers/{client_id}/bot-groups/
  POST   /api/v1/carriers/{client_id}/bot-groups/
  PATCH  /api/v1/carriers/{client_id}/bot-groups/{group_id}
  DELETE /api/v1/carriers/{client_id}/bot-groups/{group_id}

The bot-internal GET /api/v1/bot/groups/check endpoint was retired in
favour of GET /api/v1/admin/bot/groups/check (signed JWT, surface=tgbot).
Tests for the new endpoint live in tests/integration/test_admin_bot.py.
"""

import pytest
from fleetmule_core.models.bot_allowed_group import BotAllowedGroup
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
# GET /api/v1/carriers/{client_id}/bot-groups/
# ===========================================================================


class TestBotGroupsListEndpoint:
    """Test GET /api/v1/carriers/{client_id}/bot-groups/"""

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
            f"/api/v1/carriers/{fleet_client.id}/bot-groups/",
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
            f"/api/v1/carriers/{fleet_client.id}/bot-groups/",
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
            f"/api/v1/carriers/{fleet_client.id}/bot-groups/",
        )

        assert response.status_code == 401


# ===========================================================================
# POST /api/v1/carriers/{client_id}/bot-groups/
# ===========================================================================


class TestBotGroupsAddEndpoint:
    """Test POST /api/v1/carriers/{client_id}/bot-groups/"""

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
            f"/api/v1/carriers/{fleet_client.id}/bot-groups/",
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
            f"/api/v1/carriers/{fleet_client.id}/bot-groups/",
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
            f"/api/v1/carriers/{fleet_client.id}/bot-groups/",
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
            f"/api/v1/carriers/{fleet_client.id}/bot-groups/",
            headers={"Authorization": f"Bearer {test_token}"},
            json={"telegram_group_id": "-100forbidden"},
        )

        assert response.status_code == 403


# ===========================================================================
# PATCH /api/v1/carriers/{client_id}/bot-groups/{group_id}
# ===========================================================================


class TestBotGroupsUpdateEndpoint:
    """Test PATCH /api/v1/carriers/{client_id}/bot-groups/{group_id}"""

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
            f"/api/v1/carriers/{fleet_client.id}/bot-groups/{group.id}",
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
            f"/api/v1/carriers/{fleet_client.id}/bot-groups/{group.id}",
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
            f"/api/v1/carriers/{fleet_client.id}/bot-groups/99999",
            headers={"Authorization": f"Bearer {admin_token}"},
            json={"is_active": False},
        )

        assert response.status_code == 404


# ===========================================================================
# DELETE /api/v1/carriers/{client_id}/bot-groups/{group_id}
# ===========================================================================


class TestBotGroupsDeleteEndpoint:
    """Test DELETE /api/v1/carriers/{client_id}/bot-groups/{group_id}"""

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
            f"/api/v1/carriers/{fleet_client.id}/bot-groups/{group.id}",
            headers={"Authorization": f"Bearer {admin_token}"},
        )

        assert response.status_code == 204

        # Verify the group is gone
        list_response = await client.get(
            f"/api/v1/carriers/{fleet_client.id}/bot-groups/",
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
            f"/api/v1/carriers/{fleet_client.id}/bot-groups/99999",
            headers={"Authorization": f"Bearer {admin_token}"},
        )

        assert response.status_code == 404


# NOTE: The bot-internal GET /api/v1/bot/groups/check endpoint was moved to
# /api/v1/admin/bot/groups/check behind require_signed_bot_token("tgbot") as
# part of the MCP auth hardening migration.  Coverage now lives in
# tests/integration/test_admin_bot.py::TestAdminBotGroupCheckEndpoint.


# ===========================================================================
# Cross-carrier conflicts
# ===========================================================================


class TestBotGroupsCrossCarrierConflict:
    """One Telegram chat resolves to one carrier, so only one may hold it.

    The bot's own connect flows have always refused a chat another carrier is
    using. These pin the same refusal on the API surface, which could
    previously create that state from the other direction — the duplicate
    check only ever looked within the requesting carrier.
    """

    @pytest.mark.asyncio
    async def test_add_group_held_by_another_carrier(
        self,
        client: AsyncClient,
        db: AsyncSession,
        admin_user: User,
        admin_token: str,
    ):
        """Connecting a chat another carrier already uses returns 409."""
        holder = await _make_client_with_membership(
            db, admin_user, name="Holding Fleet", usdot="4000001"
        )
        claimant = await _make_client_with_membership(
            db, admin_user, name="Claiming Fleet", usdot="4000002"
        )
        await _make_bot_group(
            db,
            client_id=holder.id,
            user_id=admin_user.id,
            telegram_group_id="-100contested",
        )

        response = await client.post(
            f"/api/v1/carriers/{claimant.id}/bot-groups/",
            headers={"Authorization": f"Bearer {admin_token}"},
            json={"telegram_group_id": "-100contested"},
        )

        assert response.status_code == 409
        # The holding carrier is not named — the caller has no membership there.
        detail = response.json()["detail"]
        assert "Holding Fleet" not in detail
        assert str(holder.id) not in detail

    @pytest.mark.asyncio
    async def test_add_group_when_other_carriers_row_is_inactive(
        self,
        client: AsyncClient,
        db: AsyncSession,
        admin_user: User,
        admin_token: str,
    ):
        """A deactivated row releases the chat, so the next carrier may take it."""
        holder = await _make_client_with_membership(
            db, admin_user, name="Dormant Fleet", usdot="4000003"
        )
        claimant = await _make_client_with_membership(
            db, admin_user, name="Next Fleet", usdot="4000004"
        )
        await _make_bot_group(
            db,
            client_id=holder.id,
            user_id=admin_user.id,
            telegram_group_id="-100released",
            is_active=False,
        )

        response = await client.post(
            f"/api/v1/carriers/{claimant.id}/bot-groups/",
            headers={"Authorization": f"Bearer {admin_token}"},
            json={"telegram_group_id": "-100released"},
        )

        assert response.status_code == 201

    @pytest.mark.asyncio
    async def test_reactivating_a_chat_another_carrier_took(
        self,
        client: AsyncClient,
        db: AsyncSession,
        admin_user: User,
        admin_token: str,
    ):
        """Deactivate releases the chat; switching back on must re-check it.

        This is the path that needs no cross-carrier access at all: the row is
        the carrier's own, and only the transition back to active can collide.
        """
        original = await _make_client_with_membership(
            db, admin_user, name="First Fleet", usdot="4000005"
        )
        successor = await _make_client_with_membership(
            db, admin_user, name="Second Fleet", usdot="4000006"
        )
        dormant = await _make_bot_group(
            db,
            client_id=original.id,
            user_id=admin_user.id,
            telegram_group_id="-100reclaimed",
            is_active=False,
        )
        await _make_bot_group(
            db,
            client_id=successor.id,
            user_id=admin_user.id,
            telegram_group_id="-100reclaimed",
        )

        response = await client.patch(
            f"/api/v1/carriers/{original.id}/bot-groups/{dormant.id}",
            headers={"Authorization": f"Bearer {admin_token}"},
            json={"is_active": True},
        )

        assert response.status_code == 409

    @pytest.mark.asyncio
    async def test_reactivating_an_uncontested_chat_still_works(
        self,
        client: AsyncClient,
        db: AsyncSession,
        admin_user: User,
        admin_token: str,
    ):
        """The guard fires on the collision, not on reactivation itself."""
        fleet_client = await _make_client_with_membership(
            db, admin_user, usdot="4000007"
        )
        dormant = await _make_bot_group(
            db,
            client_id=fleet_client.id,
            user_id=admin_user.id,
            telegram_group_id="-100uncontested",
            is_active=False,
        )

        response = await client.patch(
            f"/api/v1/carriers/{fleet_client.id}/bot-groups/{dormant.id}",
            headers={"Authorization": f"Bearer {admin_token}"},
            json={"is_active": True},
        )

        assert response.status_code == 200
        assert response.json()["is_active"] is True

    @pytest.mark.asyncio
    async def test_patching_title_on_an_active_row_is_unaffected(
        self,
        client: AsyncClient,
        db: AsyncSession,
        admin_user: User,
        admin_token: str,
    ):
        """An edit that does not claim the chat must not start failing."""
        fleet_client = await _make_client_with_membership(
            db, admin_user, usdot="4000008"
        )
        group = await _make_bot_group(
            db,
            client_id=fleet_client.id,
            user_id=admin_user.id,
            telegram_group_id="-100rename",
            title="Before",
        )

        response = await client.patch(
            f"/api/v1/carriers/{fleet_client.id}/bot-groups/{group.id}",
            headers={"Authorization": f"Bearer {admin_token}"},
            json={"telegram_group_title": "After", "is_active": True},
        )

        assert response.status_code == 200
        assert response.json()["telegram_group_title"] == "After"
