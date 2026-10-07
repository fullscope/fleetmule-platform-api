"""
Integration tests for BotAllowedDM CRUD endpoints.

Endpoints under test:
  GET    /api/v1/carriers/{client_id}/bot-dms/
  POST   /api/v1/carriers/{client_id}/bot-dms/
  POST   /api/v1/carriers/{client_id}/bot-dms/from-member
  PATCH  /api/v1/carriers/{client_id}/bot-dms/{dm_id}
  DELETE /api/v1/carriers/{client_id}/bot-dms/{dm_id}
"""

from datetime import UTC, datetime

import pytest
from fleetmule_core.constants.telegram import TelegramDisconnectReason
from fleetmule_core.models.bot_allowed_dm import BotAllowedDM
from fleetmule_core.models.carrier import Carrier as Client
from fleetmule_core.models.carrier import UserClientMembership
from fleetmule_core.models.user import SystemRoleEnum, User
from fleetmule_core.rbac.carrier_role_service import (
    assign_carrier_role,
    auto_assign_carrier_owner,
)
from httpx import AsyncClient
from sqlalchemy.ext.asyncio import AsyncSession

from src.core.security import create_access_token, get_password_hash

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


# ---------------------------------------------------------------------------
# Helpers for new tests
# ---------------------------------------------------------------------------


async def _make_user_with_telegram(
    db: AsyncSession,
    *,
    email: str,
    telegram_chat_id: str,
    role: SystemRoleEnum = SystemRoleEnum.user,
) -> User:
    """Create a user with a linked Telegram chat ID."""
    user = User(
        email=email,
        first_name=email.split("@")[0],
        last_name="Test",
        hashed_password=get_password_hash("password"),
        role=role,
        is_active=True,
        telegram_chat_id=telegram_chat_id,
    )
    await user.save(db)
    return user


async def _make_user_without_telegram(
    db: AsyncSession,
    *,
    email: str,
    role: SystemRoleEnum = SystemRoleEnum.user,
) -> User:
    """Create a user without a linked Telegram chat ID."""
    user = User(
        email=email,
        first_name=email.split("@")[0],
        last_name="Test",
        hashed_password=get_password_hash("password"),
        role=role,
        is_active=True,
    )
    await user.save(db)
    return user


def _token_for(user: User) -> str:
    from datetime import timedelta

    return create_access_token(
        token_version=0, subject=user.id, expires_delta=timedelta(hours=24)
    )


# ===========================================================================
# GET / — linked user info enrichment
# ===========================================================================


class TestBotDmsListEnrichedUserInfo:
    """Test that list_bot_dms returns linked user information."""

    @pytest.mark.asyncio
    async def test_list_dms_returns_linked_user_info(
        self,
        client: AsyncClient,
        db: AsyncSession,
        admin_user: User,
        admin_token: str,
    ):
        """DM entry whose telegram_user_id matches a carrier-member user's
        telegram_chat_id should expose linked_user_name and linked_user_email."""
        fleet_client = await _make_client_with_membership(
            db, admin_user, usdot="6100001"
        )
        tg_id = "tg_linked_111"
        linked_user = await _make_user_with_telegram(
            db, email="linked_111@example.com", telegram_chat_id=tg_id
        )
        # Give linked_user carrier membership so they appear in the enrichment query.
        membership = UserClientMembership(
            user_id=linked_user.id,
            client_id=fleet_client.id,
            access_scope="full",
        )
        await membership.save(db)
        await auto_assign_carrier_owner(db, user=linked_user, carrier=fleet_client)

        await _make_bot_dm(
            db,
            client_id=fleet_client.id,
            user_id=admin_user.id,
            telegram_user_id=tg_id,
            display_name="Linked User",
        )

        response = await client.get(
            f"/api/v1/carriers/{fleet_client.id}/bot-dms/",
            headers={"Authorization": f"Bearer {admin_token}"},
        )

        assert response.status_code == 200
        data = response.json()
        assert len(data) == 1
        item = data[0]
        assert item["linked_user_id"] == linked_user.id
        assert item["linked_user_email"] == linked_user.email
        assert linked_user.first_name in item["linked_user_name"]

    @pytest.mark.asyncio
    async def test_list_dms_no_linked_user_returns_nulls(
        self,
        client: AsyncClient,
        db: AsyncSession,
        admin_user: User,
        admin_token: str,
    ):
        """DM entry with no matching user should have null linked_* fields."""
        fleet_client = await _make_client_with_membership(
            db, admin_user, usdot="6100002"
        )
        await _make_bot_dm(
            db,
            client_id=fleet_client.id,
            user_id=admin_user.id,
            telegram_user_id="tg_unlinked_999",
            display_name="Unknown User",
        )

        response = await client.get(
            f"/api/v1/carriers/{fleet_client.id}/bot-dms/",
            headers={"Authorization": f"Bearer {admin_token}"},
        )

        assert response.status_code == 200
        data = response.json()
        assert len(data) == 1
        item = data[0]
        assert item["linked_user_id"] is None
        assert item["linked_user_name"] is None
        assert item["linked_user_email"] is None


# ===========================================================================
# POST /from-member
# ===========================================================================


class TestBotDmsFromMember:
    """Test POST /api/v1/carriers/{client_id}/bot-dms/from-member"""

    @pytest.mark.asyncio
    async def test_from_member_happy_path(
        self,
        client: AsyncClient,
        db: AsyncSession,
        admin_user: User,
        admin_token: str,
    ):
        """User with carrier membership and linked telegram is added; returns 201."""
        fleet_client = await _make_client_with_membership(
            db, admin_user, usdot="6200001"
        )
        tg_id = "tg_happy_222"
        target_user = await _make_user_with_telegram(
            db, email="happy_222@example.com", telegram_chat_id=tg_id
        )
        # Give target_user carrier membership
        membership = UserClientMembership(
            user_id=target_user.id,
            client_id=fleet_client.id,
            access_scope="full",
        )
        await membership.save(db)
        await auto_assign_carrier_owner(db, user=target_user, carrier=fleet_client)

        response = await client.post(
            f"/api/v1/carriers/{fleet_client.id}/bot-dms/from-member",
            headers={"Authorization": f"Bearer {admin_token}"},
            json={"user_id": target_user.id},
        )

        assert response.status_code == 201
        data = response.json()
        assert data["telegram_user_id"] == tg_id
        assert data["client_id"] == fleet_client.id
        assert data["linked_user_id"] == target_user.id
        assert data["linked_user_email"] == target_user.email
        assert data["is_active"] is True

    @pytest.mark.asyncio
    async def test_from_member_no_telegram_link_returns_400(
        self,
        client: AsyncClient,
        db: AsyncSession,
        admin_user: User,
        admin_token: str,
    ):
        """User without telegram_chat_id should receive 400."""
        fleet_client = await _make_client_with_membership(
            db, admin_user, usdot="6200002"
        )
        target_user = await _make_user_without_telegram(
            db, email="notelegram_222@example.com"
        )
        membership = UserClientMembership(
            user_id=target_user.id,
            client_id=fleet_client.id,
            access_scope="full",
        )
        await membership.save(db)
        await auto_assign_carrier_owner(db, user=target_user, carrier=fleet_client)

        response = await client.post(
            f"/api/v1/carriers/{fleet_client.id}/bot-dms/from-member",
            headers={"Authorization": f"Bearer {admin_token}"},
            json={"user_id": target_user.id},
        )

        assert response.status_code == 400
        # Not just "Telegram": the dead-link refusal below says that too, and
        # the point of the branch is that the two are told apart.
        assert response.json()["detail"] == "User has not linked their Telegram account"

    @pytest.mark.asyncio
    async def test_from_member_dead_telegram_link_returns_400(
        self,
        client: AsyncClient,
        db: AsyncSession,
        admin_user: User,
        admin_token: str,
    ):
        """A chat id Telegram has since refused is not a link.

        The row still carries ``telegram_chat_id``, so every pre-ENG-850 read
        called this user linked — whitelisting them registers a chat the bot
        can never answer in. The refusal has to name the state, because
        "reconnect it" and "link it" are different things for the reader.
        """
        fleet_client = await _make_client_with_membership(
            db, admin_user, usdot="6200011"
        )
        target_user = await _make_user_with_telegram(
            db, email="deadlink_222@example.com", telegram_chat_id="tg_dead_222"
        )
        target_user.telegram_disconnected_at = datetime.now(UTC)
        target_user.telegram_disconnected_reason = TelegramDisconnectReason.bot_blocked
        await target_user.save(db)
        membership = UserClientMembership(
            user_id=target_user.id,
            client_id=fleet_client.id,
            access_scope="full",
        )
        await membership.save(db)
        await auto_assign_carrier_owner(db, user=target_user, carrier=fleet_client)

        response = await client.post(
            f"/api/v1/carriers/{fleet_client.id}/bot-dms/from-member",
            headers={"Authorization": f"Bearer {admin_token}"},
            json={"user_id": target_user.id},
        )

        assert response.status_code == 400
        assert response.json()["detail"] == (
            "This user's Telegram connection is no longer reachable — "
            "they need to reconnect it"
        )

    @pytest.mark.asyncio
    async def test_from_member_reconnected_link_is_accepted_again(
        self,
        client: AsyncClient,
        db: AsyncSession,
        admin_user: User,
        admin_token: str,
    ):
        """The other arm: clearing the marker makes the same row whitelistable.

        Without this the refusal above would pass just as well for a gate that
        refuses every member, which is the shape that would take the feature
        out entirely.
        """
        fleet_client = await _make_client_with_membership(
            db, admin_user, usdot="6200012"
        )
        target_user = await _make_user_with_telegram(
            db, email="reconnected_222@example.com", telegram_chat_id="tg_alive_222"
        )
        target_user.telegram_disconnected_at = datetime.now(UTC)
        target_user.telegram_disconnected_reason = TelegramDisconnectReason.bot_blocked
        await target_user.save(db)
        membership = UserClientMembership(
            user_id=target_user.id,
            client_id=fleet_client.id,
            access_scope="full",
        )
        await membership.save(db)
        await auto_assign_carrier_owner(db, user=target_user, carrier=fleet_client)

        target_user.telegram_disconnected_at = None
        target_user.telegram_disconnected_reason = None
        await target_user.save(db)

        response = await client.post(
            f"/api/v1/carriers/{fleet_client.id}/bot-dms/from-member",
            headers={"Authorization": f"Bearer {admin_token}"},
            json={"user_id": target_user.id},
        )

        assert response.status_code == 201
        assert response.json()["telegram_user_id"] == "tg_alive_222"

    @pytest.mark.asyncio
    async def test_from_member_not_a_member_returns_400(
        self,
        client: AsyncClient,
        db: AsyncSession,
        admin_user: User,
        admin_token: str,
    ):
        """User who is not a carrier member should receive 400."""
        fleet_client = await _make_client_with_membership(
            db, admin_user, usdot="6200003"
        )
        non_member = await _make_user_with_telegram(
            db, email="nonmember_222@example.com", telegram_chat_id="tg_nonmember_222"
        )

        response = await client.post(
            f"/api/v1/carriers/{fleet_client.id}/bot-dms/from-member",
            headers={"Authorization": f"Bearer {admin_token}"},
            json={"user_id": non_member.id},
        )

        assert response.status_code == 400
        assert "member" in response.json()["detail"].lower()

    @pytest.mark.asyncio
    async def test_from_member_duplicate_returns_409(
        self,
        client: AsyncClient,
        db: AsyncSession,
        admin_user: User,
        admin_token: str,
    ):
        """Adding the same user twice should return 409."""
        fleet_client = await _make_client_with_membership(
            db, admin_user, usdot="6200004"
        )
        tg_id = "tg_dup_222"
        target_user = await _make_user_with_telegram(
            db, email="dup_222@example.com", telegram_chat_id=tg_id
        )
        membership = UserClientMembership(
            user_id=target_user.id,
            client_id=fleet_client.id,
            access_scope="full",
        )
        await membership.save(db)
        await auto_assign_carrier_owner(db, user=target_user, carrier=fleet_client)

        # First add — should succeed
        first_response = await client.post(
            f"/api/v1/carriers/{fleet_client.id}/bot-dms/from-member",
            headers={"Authorization": f"Bearer {admin_token}"},
            json={"user_id": target_user.id},
        )
        assert first_response.status_code == 201

        # Second add — should conflict
        second_response = await client.post(
            f"/api/v1/carriers/{fleet_client.id}/bot-dms/from-member",
            headers={"Authorization": f"Bearer {admin_token}"},
            json={"user_id": target_user.id},
        )
        assert second_response.status_code == 409

    @pytest.mark.asyncio
    async def test_from_member_user_not_found_returns_404(
        self,
        client: AsyncClient,
        db: AsyncSession,
        admin_user: User,
        admin_token: str,
    ):
        """Non-existent user_id should return 404."""
        fleet_client = await _make_client_with_membership(
            db, admin_user, usdot="6200005"
        )

        response = await client.post(
            f"/api/v1/carriers/{fleet_client.id}/bot-dms/from-member",
            headers={"Authorization": f"Bearer {admin_token}"},
            json={"user_id": 99999999},
        )

        assert response.status_code == 404

    @pytest.mark.asyncio
    async def test_from_member_viewer_role_returns_403(
        self,
        client: AsyncClient,
        db: AsyncSession,
        admin_user: User,
        super_admin_user: User,
    ):
        """User with carrier membership but viewer role (no clients.edit) gets 403."""
        fleet_client = await _make_client_with_membership(
            db, admin_user, usdot="6200006"
        )
        # Create a viewer-role user with carrier membership
        viewer_user = User(
            email="viewer_from_member@example.com",
            first_name="Viewer",
            last_name="User",
            hashed_password="hashed",
            role=SystemRoleEnum.user,
            is_active=True,
        )
        await viewer_user.save(db)
        membership = UserClientMembership(
            user_id=viewer_user.id,
            client_id=fleet_client.id,
            access_scope="full",
        )
        await membership.save(db)
        # Assign viewer role — viewer does not have clients.edit permission
        await assign_carrier_role(
            db, viewer_user, fleet_client.id, "viewer", super_admin_user
        )
        viewer_token = _token_for(viewer_user)

        response = await client.post(
            f"/api/v1/carriers/{fleet_client.id}/bot-dms/from-member",
            headers={"Authorization": f"Bearer {viewer_token}"},
            json={"user_id": viewer_user.id},
        )

        assert response.status_code == 403


# ===========================================================================
# GET /carriers/{id}/members — has_telegram field
# ===========================================================================


class TestCarrierMembersHasTelegram:
    """Test that GET /carriers/{id}/members returns has_telegram field correctly."""

    @pytest.mark.asyncio
    async def test_members_has_telegram_field_true(
        self,
        client: AsyncClient,
        db: AsyncSession,
        admin_user: User,
        admin_token: str,
    ):
        """Member with telegram_chat_id should have has_telegram=true."""
        # Give admin_user a telegram_chat_id
        admin_user.telegram_chat_id = "tg_admin_has_it"
        await admin_user.save(db)

        fleet_client = await _make_client_with_membership(
            db, admin_user, usdot="6300001"
        )

        response = await client.get(
            f"/api/v1/carriers/{fleet_client.id}/members",
            headers={"Authorization": f"Bearer {admin_token}"},
        )

        assert response.status_code == 200
        members = response.json()
        admin_member = next((m for m in members if m["user_id"] == admin_user.id), None)
        assert admin_member is not None
        assert admin_member["has_telegram"] is True

    @pytest.mark.asyncio
    async def test_members_has_telegram_field_false(
        self,
        client: AsyncClient,
        db: AsyncSession,
        admin_user: User,
        admin_token: str,
    ):
        """Member without telegram_chat_id should have has_telegram=false."""
        # Ensure admin_user has no telegram
        admin_user.telegram_chat_id = None
        await admin_user.save(db)

        fleet_client = await _make_client_with_membership(
            db, admin_user, usdot="6300002"
        )

        response = await client.get(
            f"/api/v1/carriers/{fleet_client.id}/members",
            headers={"Authorization": f"Bearer {admin_token}"},
        )

        assert response.status_code == 200
        members = response.json()
        admin_member = next((m for m in members if m["user_id"] == admin_user.id), None)
        assert admin_member is not None
        assert admin_member["has_telegram"] is False

    @pytest.mark.asyncio
    async def test_members_mixed_telegram_status(
        self,
        client: AsyncClient,
        db: AsyncSession,
        admin_user: User,
        admin_token: str,
    ):
        """Carrier with mixed members: one has telegram, one does not."""
        admin_user.telegram_chat_id = None
        await admin_user.save(db)

        fleet_client = await _make_client_with_membership(
            db, admin_user, usdot="6300003"
        )
        tg_member = await _make_user_with_telegram(
            db,
            email="tg_member_630@example.com",
            telegram_chat_id="tg_mixed_630",
        )
        membership = UserClientMembership(
            user_id=tg_member.id,
            client_id=fleet_client.id,
            access_scope="full",
        )
        await membership.save(db)
        await auto_assign_carrier_owner(db, user=tg_member, carrier=fleet_client)

        response = await client.get(
            f"/api/v1/carriers/{fleet_client.id}/members",
            headers={"Authorization": f"Bearer {admin_token}"},
        )

        assert response.status_code == 200
        members = response.json()
        by_id = {m["user_id"]: m for m in members}

        assert by_id[admin_user.id]["has_telegram"] is False
        assert by_id[tg_member.id]["has_telegram"] is True
