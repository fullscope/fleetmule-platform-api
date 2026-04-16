"""Integration tests for the admin bot allowlist check endpoints.

Endpoints under test:
  GET /api/v1/admin/bot/dm/check?telegram_user_id=X
  GET /api/v1/admin/bot/groups/check?telegram_group_id=X
  GET /api/v1/admin/bot/user/check?telegram_user_id=X

Authentication: signed MCP JWT with surface="tgbot".
"""

import pytest
from fleetmule_core.models.bot_allowed_dm import BotAllowedDM
from fleetmule_core.models.bot_allowed_group import BotAllowedGroup
from fleetmule_core.models.carrier import Carrier as Client
from fleetmule_core.models.carrier import UserClientMembership
from fleetmule_core.models.user import User
from httpx import AsyncClient
from sqlalchemy.ext.asyncio import AsyncSession

from src.bootstrap.rbac_service import sync_user_role
from src.mcp.bot_auth_middleware import mint_mcp_jwt


async def _seed_legacy_roles(db: AsyncSession) -> None:
    """Seed the legacy ``roles`` table so that ``sync_user_role`` can resolve
    system role keys like "admin" and "super_admin".

    RBV2.7: ``seed_rbac_v2`` only populates the new system_roles/carrier_roles
    tables.  The admin_bot endpoint still reads from the legacy
    ``user_role_assignments → roles`` junction to detect admin bypass users.
    Seeding the legacy table here ensures ``sync_user_role`` succeeds and
    populates the junction table for test fixtures.
    """
    from fleetmule_core.models.rbac import Role
    from sqlmodel import select

    existing_result = await db.exec(select(Role.key))
    existing_keys: set[str] = set(existing_result.all())

    for key in ("admin", "super_admin", "manager", "user"):
        if key not in existing_keys:
            db.add(
                Role(
                    key=key,
                    name=key.replace("_", " ").title(),
                    description=f"System role {key}",
                    is_system=True,
                )
            )
    await db.commit()


TEST_BOT_API_KEY = "test-admin-bot-api-key-secret"


# ---------------------------------------------------------------------------
# Fixtures
# ---------------------------------------------------------------------------


@pytest.fixture(autouse=True)
def set_bot_api_key(test_settings):
    """Ensure BOT_API_KEY is set for every test in this module."""
    original = test_settings.BOT_API_KEY
    test_settings.BOT_API_KEY = TEST_BOT_API_KEY
    yield
    test_settings.BOT_API_KEY = original


def _make_valid_jwt(surface: str = "tgbot", ttl_seconds: int = 300) -> str:
    """Mint a valid MCP JWT signed with the test key."""
    return mint_mcp_jwt(
        sub="99999",
        surface=surface,
        signing_key=TEST_BOT_API_KEY,
        ttl_seconds=ttl_seconds,
        issuer="fleetmule-tgbot",
    )


def _make_expired_jwt(surface: str = "tgbot") -> str:
    """Mint an already-expired MCP JWT."""
    return mint_mcp_jwt(
        sub="99999",
        surface=surface,
        signing_key=TEST_BOT_API_KEY,
        ttl_seconds=-1,  # expires 1 second in the past
        issuer="fleetmule-tgbot",
    )


# ---------------------------------------------------------------------------
# Helpers
# ---------------------------------------------------------------------------


async def _make_client_with_membership(
    db: AsyncSession,
    user: User,
    name: str = "Test Fleet Co",
    usdot: str = "9000001",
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
    telegram_user_id: str = "1234567890",
    is_active: bool = True,
) -> BotAllowedDM:
    dm = BotAllowedDM(
        telegram_user_id=telegram_user_id,
        client_id=client_id,
        added_by_user_id=user_id,
        is_active=is_active,
    )
    await dm.save(db)
    return dm


async def _make_bot_group(
    db: AsyncSession,
    client_id: int,
    user_id: int,
    telegram_group_id: str = "-100123456789",
    is_active: bool = True,
) -> BotAllowedGroup:
    group = BotAllowedGroup(
        telegram_group_id=telegram_group_id,
        telegram_group_title="Test Group",
        client_id=client_id,
        added_by_user_id=user_id,
        is_active=is_active,
    )
    await group.save(db)
    return group


# ===========================================================================
# GET /api/v1/admin/bot/dm/check
# ===========================================================================


class TestAdminBotDmCheckEndpoint:
    """Tests for GET /api/v1/admin/bot/dm/check"""

    @pytest.mark.asyncio
    async def test_dm_check_whitelisted_user_returns_allowed(
        self,
        client: AsyncClient,
        db: AsyncSession,
        admin_user: User,
    ):
        """User in bot_allowed_dms with is_active=True → allowed=True."""
        fleet_client = await _make_client_with_membership(
            db, admin_user, usdot="9001001"
        )
        await _make_bot_dm(
            db,
            client_id=fleet_client.id,
            user_id=admin_user.id,
            telegram_user_id="whitelisted_tg_user",
        )
        token = _make_valid_jwt(surface="tgbot")

        response = await client.get(
            "/api/v1/admin/bot/dm/check",
            headers={"Authorization": f"Bearer {token}"},
            params={"telegram_user_id": "whitelisted_tg_user"},
        )

        assert response.status_code == 200
        data = response.json()
        assert data["allowed"] is True
        assert data["client_id"] == fleet_client.id

    @pytest.mark.asyncio
    async def test_dm_check_admin_user_bypass(
        self,
        client: AsyncClient,
        db: AsyncSession,
        admin_user: User,
    ):
        """Admin user linked via telegram_chat_id → allowed=True (bypass, no whitelist).

        RBV2.7: The admin_bot endpoint reads the legacy user_role_assignments table
        to detect admin bypass. We must seed the legacy roles table first so that
        sync_user_role can populate the junction row for admin_user.
        """
        # Seed legacy roles table and populate junction entry for admin_user.
        await _seed_legacy_roles(db)
        await sync_user_role(db, admin_user.id, "admin")

        admin_user.telegram_chat_id = "admin_tg_id_bypass"
        await admin_user.save(db)
        token = _make_valid_jwt(surface="tgbot")

        response = await client.get(
            "/api/v1/admin/bot/dm/check",
            headers={"Authorization": f"Bearer {token}"},
            params={"telegram_user_id": "admin_tg_id_bypass"},
        )

        assert response.status_code == 200
        data = response.json()
        assert data["allowed"] is True
        assert data["client_id"] is None

    @pytest.mark.asyncio
    async def test_dm_check_unknown_user_returns_not_allowed(
        self,
        client: AsyncClient,
    ):
        """User not in DB and not whitelisted → allowed=False."""
        token = _make_valid_jwt(surface="tgbot")

        response = await client.get(
            "/api/v1/admin/bot/dm/check",
            headers={"Authorization": f"Bearer {token}"},
            params={"telegram_user_id": "completely_unknown_user"},
        )

        assert response.status_code == 200
        data = response.json()
        assert data["allowed"] is False
        assert data["client_id"] is None

    @pytest.mark.asyncio
    async def test_dm_check_wrong_surface_returns_403(
        self,
        client: AsyncClient,
    ):
        """JWT with surface=web_chat (not tgbot) → 403."""
        token = _make_valid_jwt(surface="web_chat")

        response = await client.get(
            "/api/v1/admin/bot/dm/check",
            headers={"Authorization": f"Bearer {token}"},
            params={"telegram_user_id": "someone"},
        )

        assert response.status_code == 403
        assert response.json()["detail"] == "Wrong surface"

    @pytest.mark.asyncio
    async def test_dm_check_expired_jwt_returns_401(
        self,
        client: AsyncClient,
    ):
        """Expired JWT → 401."""
        token = _make_expired_jwt(surface="tgbot")

        response = await client.get(
            "/api/v1/admin/bot/dm/check",
            headers={"Authorization": f"Bearer {token}"},
            params={"telegram_user_id": "someone"},
        )

        assert response.status_code == 401

    @pytest.mark.asyncio
    async def test_dm_check_missing_auth_header_returns_401(
        self,
        client: AsyncClient,
    ):
        """No Authorization header → 401."""
        response = await client.get(
            "/api/v1/admin/bot/dm/check",
            params={"telegram_user_id": "someone"},
        )

        assert response.status_code == 401


# ===========================================================================
# GET /api/v1/admin/bot/groups/check
# ===========================================================================


class TestAdminBotGroupCheckEndpoint:
    """Tests for GET /api/v1/admin/bot/groups/check"""

    @pytest.mark.asyncio
    async def test_groups_check_allowed_group_returns_allowed(
        self,
        client: AsyncClient,
        db: AsyncSession,
        admin_user: User,
    ):
        """Active group in DB → allowed=True with client_id."""
        fleet_client = await _make_client_with_membership(
            db, admin_user, usdot="9002001"
        )
        await _make_bot_group(
            db,
            client_id=fleet_client.id,
            user_id=admin_user.id,
            telegram_group_id="-100allowed_group",
        )
        token = _make_valid_jwt(surface="tgbot")

        response = await client.get(
            "/api/v1/admin/bot/groups/check",
            headers={"Authorization": f"Bearer {token}"},
            params={"telegram_group_id": "-100allowed_group"},
        )

        assert response.status_code == 200
        data = response.json()
        assert data["allowed"] is True
        assert data["client_id"] == fleet_client.id

    @pytest.mark.asyncio
    async def test_groups_check_unknown_group_returns_not_allowed(
        self,
        client: AsyncClient,
    ):
        """Group not in DB → allowed=False."""
        token = _make_valid_jwt(surface="tgbot")

        response = await client.get(
            "/api/v1/admin/bot/groups/check",
            headers={"Authorization": f"Bearer {token}"},
            params={"telegram_group_id": "-100does_not_exist"},
        )

        assert response.status_code == 200
        data = response.json()
        assert data["allowed"] is False
        assert data["client_id"] is None

    @pytest.mark.asyncio
    async def test_groups_check_inactive_group_returns_not_allowed(
        self,
        client: AsyncClient,
        db: AsyncSession,
        admin_user: User,
    ):
        """Group exists but is_active=False → allowed=False."""
        fleet_client = await _make_client_with_membership(
            db, admin_user, usdot="9002002"
        )
        await _make_bot_group(
            db,
            client_id=fleet_client.id,
            user_id=admin_user.id,
            telegram_group_id="-100inactive_group",
            is_active=False,
        )
        token = _make_valid_jwt(surface="tgbot")

        response = await client.get(
            "/api/v1/admin/bot/groups/check",
            headers={"Authorization": f"Bearer {token}"},
            params={"telegram_group_id": "-100inactive_group"},
        )

        assert response.status_code == 200
        data = response.json()
        assert data["allowed"] is False
        assert data["client_id"] is None

    @pytest.mark.asyncio
    async def test_groups_check_wrong_surface_returns_403(
        self,
        client: AsyncClient,
    ):
        """JWT with surface=web_chat → 403."""
        token = _make_valid_jwt(surface="web_chat")

        response = await client.get(
            "/api/v1/admin/bot/groups/check",
            headers={"Authorization": f"Bearer {token}"},
            params={"telegram_group_id": "-100somegroup"},
        )

        assert response.status_code == 403
        assert response.json()["detail"] == "Wrong surface"

    @pytest.mark.asyncio
    async def test_groups_check_expired_jwt_returns_401(
        self,
        client: AsyncClient,
    ):
        """Expired JWT → 401."""
        token = _make_expired_jwt(surface="tgbot")

        response = await client.get(
            "/api/v1/admin/bot/groups/check",
            headers={"Authorization": f"Bearer {token}"},
            params={"telegram_group_id": "-100somegroup"},
        )

        assert response.status_code == 401

    @pytest.mark.asyncio
    async def test_groups_check_missing_auth_header_returns_401(
        self,
        client: AsyncClient,
    ):
        """No Authorization header → 401."""
        response = await client.get(
            "/api/v1/admin/bot/groups/check",
            params={"telegram_group_id": "-100somegroup"},
        )

        assert response.status_code == 401

    @pytest.mark.asyncio
    async def test_groups_check_read_all_messages_true_when_set(
        self,
        client: AsyncClient,
        db: AsyncSession,
        admin_user: User,
    ):
        """Allowed group whose client has read_all_messages=True → read_all_messages: True."""
        fleet_client = await _make_client_with_membership(
            db, admin_user, usdot="9003001"
        )
        # Set telegram_bot.read_all_messages on the client directly
        fleet_client.settings = {"telegram_bot": {"read_all_messages": True}}
        await fleet_client.save(db)

        await _make_bot_group(
            db,
            client_id=fleet_client.id,
            user_id=admin_user.id,
            telegram_group_id="-100read_all_true",
        )
        token = _make_valid_jwt(surface="tgbot")

        response = await client.get(
            "/api/v1/admin/bot/groups/check",
            headers={"Authorization": f"Bearer {token}"},
            params={"telegram_group_id": "-100read_all_true"},
        )

        assert response.status_code == 200
        data = response.json()
        assert data["allowed"] is True
        assert data["client_id"] == fleet_client.id
        assert data["read_all_messages"] is True

    @pytest.mark.asyncio
    async def test_groups_check_read_all_messages_false_when_not_set(
        self,
        client: AsyncClient,
        db: AsyncSession,
        admin_user: User,
    ):
        """Allowed group whose client has no telegram_bot settings → read_all_messages: False."""
        fleet_client = await _make_client_with_membership(
            db, admin_user, usdot="9003002"
        )
        await _make_bot_group(
            db,
            client_id=fleet_client.id,
            user_id=admin_user.id,
            telegram_group_id="-100read_all_false",
        )
        token = _make_valid_jwt(surface="tgbot")

        response = await client.get(
            "/api/v1/admin/bot/groups/check",
            headers={"Authorization": f"Bearer {token}"},
            params={"telegram_group_id": "-100read_all_false"},
        )

        assert response.status_code == 200
        data = response.json()
        assert data["allowed"] is True
        assert data["read_all_messages"] is False

    @pytest.mark.asyncio
    async def test_groups_check_read_all_messages_false_on_unknown_group(
        self,
        client: AsyncClient,
    ):
        """Unknown group → allowed=False, read_all_messages always False."""
        token = _make_valid_jwt(surface="tgbot")

        response = await client.get(
            "/api/v1/admin/bot/groups/check",
            headers={"Authorization": f"Bearer {token}"},
            params={"telegram_group_id": "-100completely_unknown"},
        )

        assert response.status_code == 200
        data = response.json()
        assert data["allowed"] is False
        assert data["read_all_messages"] is False


# ===========================================================================
# GET /api/v1/admin/bot/user/check
# ===========================================================================


class TestAdminBotUserCheckEndpoint:
    """Tests for GET /api/v1/admin/bot/user/check.

    The bot signs its JWT with BOT_API_KEY, but /api/v1/users/me runs
    get_current_user which decodes with SECRET_KEY and rejects the bot JWT
    with 401. This endpoint lives under admin_bot which uses
    require_signed_bot_token (HS256/BOT_API_KEY) so the bot's JWT is accepted.
    """

    @pytest.mark.asyncio
    async def test_user_check_linked_active_user_returns_linked_true(
        self,
        client: AsyncClient,
        db: AsyncSession,
        admin_user: User,
    ):
        """Active user with matching telegram_chat_id → linked=True, is_active=True."""
        admin_user.telegram_chat_id = "linked_user_tg_id"
        admin_user.is_active = True
        await admin_user.save(db)
        token = _make_valid_jwt(surface="tgbot")

        response = await client.get(
            "/api/v1/admin/bot/user/check",
            headers={"Authorization": f"Bearer {token}"},
            params={"telegram_user_id": "linked_user_tg_id"},
        )

        assert response.status_code == 200
        data = response.json()
        assert data["linked"] is True
        assert data["is_active"] is True
        assert data["user_id"] == admin_user.id

    @pytest.mark.asyncio
    async def test_user_check_inactive_user_returns_is_active_false(
        self,
        client: AsyncClient,
        db: AsyncSession,
        admin_user: User,
    ):
        """Linked user but is_active=False → linked=True, is_active=False."""
        admin_user.telegram_chat_id = "inactive_user_tg_id"
        admin_user.is_active = False
        await admin_user.save(db)
        token = _make_valid_jwt(surface="tgbot")

        response = await client.get(
            "/api/v1/admin/bot/user/check",
            headers={"Authorization": f"Bearer {token}"},
            params={"telegram_user_id": "inactive_user_tg_id"},
        )

        assert response.status_code == 200
        data = response.json()
        assert data["linked"] is True
        assert data["is_active"] is False
        assert data["user_id"] == admin_user.id

    @pytest.mark.asyncio
    async def test_user_check_unknown_user_returns_linked_false(
        self,
        client: AsyncClient,
    ):
        """No user with matching telegram_chat_id → linked=False."""
        token = _make_valid_jwt(surface="tgbot")

        response = await client.get(
            "/api/v1/admin/bot/user/check",
            headers={"Authorization": f"Bearer {token}"},
            params={"telegram_user_id": "no_such_user_anywhere"},
        )

        assert response.status_code == 200
        data = response.json()
        assert data["linked"] is False
        assert data["is_active"] is False
        assert data["user_id"] is None

    @pytest.mark.asyncio
    async def test_user_check_wrong_surface_returns_403(
        self,
        client: AsyncClient,
    ):
        """JWT with surface=web_chat → 403."""
        token = _make_valid_jwt(surface="web_chat")

        response = await client.get(
            "/api/v1/admin/bot/user/check",
            headers={"Authorization": f"Bearer {token}"},
            params={"telegram_user_id": "someone"},
        )

        assert response.status_code == 403
        assert response.json()["detail"] == "Wrong surface"

    @pytest.mark.asyncio
    async def test_user_check_expired_jwt_returns_401(
        self,
        client: AsyncClient,
    ):
        """Expired JWT → 401."""
        token = _make_expired_jwt(surface="tgbot")

        response = await client.get(
            "/api/v1/admin/bot/user/check",
            headers={"Authorization": f"Bearer {token}"},
            params={"telegram_user_id": "someone"},
        )

        assert response.status_code == 401

    @pytest.mark.asyncio
    async def test_user_check_missing_auth_header_returns_401(
        self,
        client: AsyncClient,
    ):
        """No Authorization header → 401."""
        response = await client.get(
            "/api/v1/admin/bot/user/check",
            params={"telegram_user_id": "someone"},
        )

        assert response.status_code == 401
