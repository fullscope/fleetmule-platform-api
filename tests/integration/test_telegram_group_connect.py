"""
Integration tests for the Telegram group-connect token mint endpoint.

Endpoint under test:
  POST /api/v1/carriers/{client_id}/telegram/group-connect-token

Mints a short-lived, single-use token (+ human-typeable pairing code) that
lets the "one-click web deep link" flow connect Molly to a carrier's
Telegram group without the current leave-then-re-add dance. Gated by
``require_carrier_permission("clients.edit")``.
"""

from datetime import UTC, datetime

import pytest
from fleetmule_core.models.bot_group_connect_token import BotGroupConnectToken
from fleetmule_core.models.carrier import Carrier as Client
from fleetmule_core.models.carrier import UserClientMembership
from fleetmule_core.models.user import User
from fleetmule_core.rbac.carrier_role_service import auto_assign_carrier_owner
from httpx import AsyncClient
from sqlalchemy.ext.asyncio import AsyncSession
from sqlmodel import select

# ---------------------------------------------------------------------------
# Helper: create a Client + UserClientMembership for the given user
# ---------------------------------------------------------------------------


async def _make_client_with_membership(
    db: AsyncSession,
    user: User,
    name: str = "Test Fleet Co",
    usdot: str = "9990001",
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


# ===========================================================================
# POST /api/v1/carriers/{client_id}/telegram/group-connect-token
# ===========================================================================


class TestGroupConnectTokenEndpoint:
    @pytest.mark.asyncio
    async def test_mint_token_success(
        self,
        client: AsyncClient,
        db: AsyncSession,
        admin_user: User,
        admin_token: str,
    ):
        """Carrier admin (clients.edit) mints a token — 200 with the expected shape."""
        fleet_client = await _make_client_with_membership(
            db, admin_user, usdot="9990001"
        )

        response = await client.post(
            f"/api/v1/carriers/{fleet_client.id}/telegram/group-connect-token",
            headers={"Authorization": f"Bearer {admin_token}"},
        )

        assert response.status_code == 200, response.text
        data = response.json()
        assert set(data.keys()) == {"deep_link", "code", "expires_at"}
        assert data["deep_link"].startswith("https://t.me/")
        assert "?startgroup=grp_" in data["deep_link"]
        assert len(data["code"]) == 6
        # expires_at parses as a valid datetime, roughly 30 minutes out.
        expires_at = datetime.fromisoformat(data["expires_at"])
        if expires_at.tzinfo is None:
            expires_at = expires_at.replace(tzinfo=UTC)
        delta_minutes = (expires_at - datetime.now(UTC)).total_seconds() / 60
        assert 25 <= delta_minutes <= 35

    @pytest.mark.asyncio
    async def test_mint_token_persists_record_bound_to_client_and_user(
        self,
        client: AsyncClient,
        db: AsyncSession,
        admin_user: User,
        admin_token: str,
    ):
        fleet_client = await _make_client_with_membership(
            db, admin_user, usdot="9990002"
        )

        response = await client.post(
            f"/api/v1/carriers/{fleet_client.id}/telegram/group-connect-token",
            headers={"Authorization": f"Bearer {admin_token}"},
        )
        assert response.status_code == 200, response.text
        data = response.json()

        token_value = data["deep_link"].rsplit("grp_", 1)[-1]
        result = await db.exec(
            select(BotGroupConnectToken).where(
                BotGroupConnectToken.token == token_value
            )
        )
        record = result.first()
        assert record is not None
        assert record.client_id == fleet_client.id
        assert record.user_id == admin_user.id
        assert record.code == data["code"]
        assert record.consumed_at is None

    @pytest.mark.asyncio
    async def test_mint_token_unauthorized(
        self,
        client: AsyncClient,
        db: AsyncSession,
        admin_user: User,
    ):
        """Request without auth token must return 401."""
        fleet_client = await _make_client_with_membership(
            db, admin_user, usdot="9990003"
        )

        response = await client.post(
            f"/api/v1/carriers/{fleet_client.id}/telegram/group-connect-token",
        )

        assert response.status_code == 401

    @pytest.mark.asyncio
    async def test_mint_token_forbidden_without_clients_edit(
        self,
        client: AsyncClient,
        db: AsyncSession,
        admin_user: User,
        test_user: User,
        test_token: str,
    ):
        """A carrier member without clients.edit (e.g. viewer) receives 403."""
        fleet_client = await _make_client_with_membership(
            db, admin_user, usdot="9990004"
        )
        # Give the requesting user a membership (so ClientDep tenant isolation
        # passes) but no carrier role/permission beyond that.
        membership = UserClientMembership(
            user_id=test_user.id,
            client_id=fleet_client.id,
            access_scope="full",
        )
        await membership.save(db)

        response = await client.post(
            f"/api/v1/carriers/{fleet_client.id}/telegram/group-connect-token",
            headers={"Authorization": f"Bearer {test_token}"},
        )

        assert response.status_code == 403

    @pytest.mark.asyncio
    async def test_mint_token_404_for_unknown_carrier(
        self,
        client: AsyncClient,
        admin_token: str,
    ):
        response = await client.post(
            "/api/v1/carriers/999999999/telegram/group-connect-token",
            headers={"Authorization": f"Bearer {admin_token}"},
        )
        assert response.status_code == 404

    @pytest.mark.asyncio
    async def test_mint_token_503_when_bot_username_not_configured(
        self,
        client: AsyncClient,
        db: AsyncSession,
        admin_user: User,
        admin_token: str,
        test_settings,
    ):
        """No TELEGRAM_BOT_USERNAME configured — mint endpoint fails closed."""
        fleet_client = await _make_client_with_membership(
            db, admin_user, usdot="9990005"
        )

        original = test_settings.TELEGRAM_BOT_USERNAME
        test_settings.TELEGRAM_BOT_USERNAME = ""
        try:
            response = await client.post(
                f"/api/v1/carriers/{fleet_client.id}/telegram/group-connect-token",
                headers={"Authorization": f"Bearer {admin_token}"},
            )
            assert response.status_code == 503
        finally:
            test_settings.TELEGRAM_BOT_USERNAME = original
