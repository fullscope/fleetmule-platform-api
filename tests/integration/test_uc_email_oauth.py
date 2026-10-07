"""
Integration tests for the one-click mailbox connection endpoints.

Endpoints tested:
  GET    /api/v1/unifiedchat/inboxes/email-oauth/providers
  GET    /api/v1/unifiedchat/inboxes/email-oauth/callback
  POST   /api/v1/unifiedchat/inboxes/{id}/channels/email/oauth/authorize
  DELETE /api/v1/unifiedchat/inboxes/{id}/channels/email/oauth

The callback is unauthenticated by necessity (the provider redirects the
browser to it), so most of these assert that the signed ``state`` is the only
thing standing between a request and a stored grant.
"""

from datetime import timedelta
from unittest.mock import AsyncMock, patch

import pytest_asyncio
from fleetmule_core.models.carrier import Carrier as Client
from fleetmule_core.models.carrier_role import CarrierRole
from fleetmule_core.models.uc_inbox import UcInbox, UcInboxType
from fleetmule_core.models.user import SystemRoleEnum, User
from fleetmule_core.models.user_carrier_role import UserCarrierRole
from httpx import ASGITransport, AsyncClient
from sqlmodel import select
from sqlmodel.ext.asyncio.session import AsyncSession

from src.api.deps import get_uc_db
from src.core.security import create_access_token, get_password_hash
from src.db import get_db
from src.main import app
from src.services.unifiedchat_service import email_oauth
from src.services.unifiedchat_service.inbox_channels import (
    CHANNEL_EMAIL,
    get_channel_config,
    get_email_auth_method,
)

BASE = "/api/v1/unifiedchat/inboxes"
_ENDPOINT_MODULE = "src.api.v1.endpoints.uc_inboxes"

# A grant as the providers return it, id_token carrying the mailbox address.
_TOKENS = {
    "access_token": "access-1",
    "refresh_token": "refresh-1",
    "expires_in": 3600,
}


# ---------------------------------------------------------------------------
# Helpers
# ---------------------------------------------------------------------------


async def _make_carrier(db: AsyncSession, *, usdot: str) -> Client:
    carrier = Client(
        name="Test Carrier", usdot_number=usdot, driver_count=0, vehicle_count=0
    )
    await carrier.save(db)
    return carrier


async def _make_user(db: AsyncSession, *, email: str) -> User:
    user = User(
        email=email,
        first_name="Test",
        last_name="User",
        hashed_password=get_password_hash("password123"),
        role=SystemRoleEnum.user,
        is_active=True,
    )
    await user.save(db)
    return user


async def _assign_carrier_role(
    db: AsyncSession, user: User, carrier: Client, role_name: str
) -> None:
    result = await db.exec(select(CarrierRole).where(CarrierRole.name == role_name))
    role = result.one()
    db.add(
        UserCarrierRole(user_id=user.id, carrier_id=carrier.id, carrier_role_id=role.id)
    )
    await db.commit()


async def _make_inbox(
    db: AsyncSession,
    *,
    carrier_id: int | None,
    inbox_type: UcInboxType = UcInboxType.custom,
) -> UcInbox:
    inbox = UcInbox(name="Dispatch", type=inbox_type, carrier_id=carrier_id)
    await inbox.save(db)
    return inbox


@pytest_asyncio.fixture
async def uc_client(db: AsyncSession, admin_user: User, admin_token: str):
    async def override_get_db():
        yield db

    async def override_get_uc_db(request=None):
        yield db

    app.dependency_overrides[get_db] = override_get_db
    app.dependency_overrides[get_uc_db] = override_get_uc_db

    async with AsyncClient(
        transport=ASGITransport(app=app), base_url="http://test"
    ) as ac:
        yield ac, admin_token

    app.dependency_overrides.clear()


@pytest_asyncio.fixture
async def managed_inbox(db: AsyncSession, admin_user: User) -> tuple[UcInbox, Client]:
    """A carrier inbox the admin_user holds ``inboxes.manage`` on."""
    carrier = await _make_carrier(db, usdot="9991001")
    await _assign_carrier_role(db, admin_user, carrier, "carrier_admin")
    inbox = await _make_inbox(db, carrier_id=carrier.id)
    return inbox, carrier


# ---------------------------------------------------------------------------
# Provider discovery
# ---------------------------------------------------------------------------


class TestListProviders:
    async def test_unconfigured_environment_returns_no_providers(
        self, uc_client: tuple
    ):
        """The modal reads this to decide whether to show Connect buttons at
        all; empty means it falls back to the manual form."""
        ac, token = uc_client
        response = await ac.get(
            BASE + "/email-oauth/providers",
            headers={"Authorization": f"Bearer {token}"},
        )

        assert response.status_code == 200
        assert response.json()["providers"] == []

    async def test_configured_provider_is_listed(
        self, uc_client: tuple, google_email_oauth_app
    ):
        """Also proves the static path wins over the ``/{inbox_id}`` matcher."""
        ac, token = uc_client
        response = await ac.get(
            BASE + "/email-oauth/providers",
            headers={"Authorization": f"Bearer {token}"},
        )

        assert response.status_code == 200
        body = response.json()
        assert body["providers"] == [{"provider": "google", "label": "Gmail"}]
        # The modal pins its popup listener to this rather than guessing.
        assert body["callback_origin"] == "https://api.example.com"

    async def test_requires_authentication(self, uc_client: tuple):
        ac, _ = uc_client
        response = await ac.get(BASE + "/email-oauth/providers")

        assert response.status_code == 401


# ---------------------------------------------------------------------------
# Starting a connection
# ---------------------------------------------------------------------------


class TestStartOAuth:
    async def test_returns_the_provider_consent_url(
        self, uc_client: tuple, managed_inbox: tuple, google_email_oauth_app
    ):
        ac, token = uc_client
        inbox, _ = managed_inbox

        response = await ac.post(
            f"{BASE}/{inbox.id}/channels/email/oauth/authorize",
            json={"provider": "google"},
            headers={"Authorization": f"Bearer {token}"},
        )

        assert response.status_code == 200
        url = response.json()["authorization_url"]
        assert url.startswith("https://accounts.google.com/o/oauth2/v2/auth?")

    async def test_unconfigured_provider_returns_503(
        self, uc_client: tuple, managed_inbox: tuple
    ):
        ac, token = uc_client
        inbox, _ = managed_inbox

        response = await ac.post(
            f"{BASE}/{inbox.id}/channels/email/oauth/authorize",
            json={"provider": "google"},
            headers={"Authorization": f"Bearer {token}"},
        )

        assert response.status_code == 503

    async def test_without_manage_permission_returns_403(
        self, db: AsyncSession, google_email_oauth_app
    ):
        carrier = await _make_carrier(db, usdot="9991002")
        inbox = await _make_inbox(db, carrier_id=carrier.id)
        outsider = await _make_user(db, email="outsider-oauth@example.com")
        token = create_access_token(
            token_version=0, subject=outsider.id, expires_delta=timedelta(hours=1)
        )

        async def override_get_uc_db(request=None):
            yield db

        app.dependency_overrides[get_db] = override_get_uc_db
        app.dependency_overrides[get_uc_db] = override_get_uc_db
        try:
            async with AsyncClient(
                transport=ASGITransport(app=app), base_url="http://test"
            ) as ac:
                response = await ac.post(
                    f"{BASE}/{inbox.id}/channels/email/oauth/authorize",
                    json={"provider": "google"},
                    headers={"Authorization": f"Bearer {token}"},
                )
        finally:
            app.dependency_overrides.clear()

        assert response.status_code == 403

    async def test_primary_inbox_cannot_connect_a_carrier_mailbox(
        self, uc_client: tuple, db: AsyncSession, google_email_oauth_app
    ):
        ac, token = uc_client
        primary = await _make_inbox(db, carrier_id=None, inbox_type=UcInboxType.primary)

        response = await ac.post(
            f"{BASE}/{primary.id}/channels/email/oauth/authorize",
            json={"provider": "google"},
            headers={"Authorization": f"Bearer {token}"},
        )

        assert response.status_code == 400


# ---------------------------------------------------------------------------
# Consent callback
# ---------------------------------------------------------------------------


class TestCallback:
    async def test_stores_the_grant_and_reports_back_to_the_opener(
        self, uc_client: tuple, db: AsyncSession, managed_inbox: tuple, admin_user
    ):
        ac, _ = uc_client
        inbox, _ = managed_inbox
        state = email_oauth.build_state(
            inbox_id=inbox.id, user_id=admin_user.id, provider="google"
        )

        with (
            patch(
                f"{_ENDPOINT_MODULE}.email_oauth.exchange_code",
                new_callable=AsyncMock,
                return_value=_TOKENS,
            ),
            patch(
                f"{_ENDPOINT_MODULE}.resolve_oauth_account_email",
                return_value="dispatch@carrier.com",
            ),
        ):
            response = await ac.get(
                BASE + "/email-oauth/callback",
                params={"state": state, "code": "auth-code"},
            )

        assert response.status_code == 200
        assert "fleetmule-email-oauth" in response.text
        assert '"status": "connected"' in response.text

        await db.refresh(inbox)
        assert get_email_auth_method(inbox) == "oauth"
        cfg = get_channel_config(inbox, CHANNEL_EMAIL)
        assert cfg["oauth_account_email"] == "dispatch@carrier.com"
        assert cfg["server_type"] == "gmail"
        assert inbox.email == "dispatch@carrier.com"

    async def test_invalid_state_stores_nothing(
        self, uc_client: tuple, db: AsyncSession, managed_inbox: tuple
    ):
        ac, _ = uc_client
        inbox, _ = managed_inbox

        with patch(
            f"{_ENDPOINT_MODULE}.email_oauth.exchange_code", new_callable=AsyncMock
        ) as exchange:
            response = await ac.get(
                BASE + "/email-oauth/callback",
                params={"state": "forged", "code": "auth-code"},
            )

        assert response.status_code == 200
        assert '"status": "error"' in response.text
        exchange.assert_not_called()
        await db.refresh(inbox)
        assert get_email_auth_method(inbox) == "password"

    async def test_user_who_lost_permission_cannot_complete_the_connection(
        self, uc_client: tuple, db: AsyncSession, managed_inbox: tuple
    ):
        """The state is signed, but authorization is re-checked at the callback
        — a role revoked mid-flow stops the grant landing."""
        ac, _ = uc_client
        inbox, _ = managed_inbox
        outsider = await _make_user(db, email="revoked-oauth@example.com")
        state = email_oauth.build_state(
            inbox_id=inbox.id, user_id=outsider.id, provider="google"
        )

        with patch(
            f"{_ENDPOINT_MODULE}.email_oauth.exchange_code", new_callable=AsyncMock
        ) as exchange:
            response = await ac.get(
                BASE + "/email-oauth/callback",
                params={"state": state, "code": "auth-code"},
            )

        assert '"status": "error"' in response.text
        exchange.assert_not_called()
        await db.refresh(inbox)
        assert get_email_auth_method(inbox) == "password"

    async def test_grant_without_offline_access_is_refused(
        self, uc_client: tuple, db: AsyncSession, managed_inbox: tuple, admin_user
    ):
        """No refresh token means the connection would die at the first expiry,
        so it fails loudly now instead of looking connected."""
        ac, _ = uc_client
        inbox, _ = managed_inbox
        state = email_oauth.build_state(
            inbox_id=inbox.id, user_id=admin_user.id, provider="google"
        )

        with patch(
            f"{_ENDPOINT_MODULE}.email_oauth.exchange_code",
            new_callable=AsyncMock,
            return_value={"access_token": "a", "expires_in": 3600},
        ):
            response = await ac.get(
                BASE + "/email-oauth/callback",
                params={"state": state, "code": "auth-code"},
            )

        assert '"status": "error"' in response.text
        await db.refresh(inbox)
        assert get_email_auth_method(inbox) == "password"

    async def test_declined_consent_reports_cancellation(self, uc_client: tuple):
        ac, _ = uc_client

        response = await ac.get(
            BASE + "/email-oauth/callback", params={"error": "access_denied"}
        )

        assert response.status_code == 200
        assert '"status": "error"' in response.text


# ---------------------------------------------------------------------------
# Disconnect
# ---------------------------------------------------------------------------


class TestDisconnect:
    async def test_clears_the_grant_and_the_configuration_it_came_with(
        self, uc_client: tuple, db: AsyncSession, managed_inbox: tuple
    ):
        """The modal must land on an unconfigured email channel — an address and
        a ``gmail`` server type left behind rendered as a set-up custom mail
        server the inbox held no credentials for."""
        ac, token = uc_client
        inbox, _ = managed_inbox
        email_oauth.store_tokens(
            inbox,
            provider_key="google",
            tokens=_TOKENS,
            account_email="dispatch@carrier.com",
        )
        await inbox.save(db)

        with patch(f"{_ENDPOINT_MODULE}.email_oauth.revoke_tokens"):
            response = await ac.delete(
                f"{BASE}/{inbox.id}/channels/email/oauth",
                headers={"Authorization": f"Bearer {token}"},
            )

        assert response.status_code == 200
        email = response.json()["email"]
        assert email["auth_method"] == "password"
        assert email["oauth_provider"] is None
        assert email["username"] is None
        assert email["server_type"] is None
        await db.refresh(inbox)
        assert get_email_auth_method(inbox) == "password"
        assert inbox.email is None

    async def test_without_manage_permission_returns_403(self, db: AsyncSession):
        carrier = await _make_carrier(db, usdot="9991003")
        inbox = await _make_inbox(db, carrier_id=carrier.id)
        outsider = await _make_user(db, email="outsider-disconnect@example.com")
        token = create_access_token(
            token_version=0, subject=outsider.id, expires_delta=timedelta(hours=1)
        )

        async def override_get_uc_db(request=None):
            yield db

        app.dependency_overrides[get_db] = override_get_uc_db
        app.dependency_overrides[get_uc_db] = override_get_uc_db
        try:
            async with AsyncClient(
                transport=ASGITransport(app=app), base_url="http://test"
            ) as ac:
                response = await ac.delete(
                    f"{BASE}/{inbox.id}/channels/email/oauth",
                    headers={"Authorization": f"Bearer {token}"},
                )
        finally:
            app.dependency_overrides.clear()

        assert response.status_code == 403


# ---------------------------------------------------------------------------
# The generic channel route must not be a back door into the grant
# ---------------------------------------------------------------------------


class TestChannelWriteCannotForgeAGrant:
    async def test_auth_method_and_tokens_are_ignored(
        self, uc_client: tuple, db: AsyncSession, managed_inbox: tuple
    ):
        ac, token = uc_client
        inbox, _ = managed_inbox

        response = await ac.put(
            f"{BASE}/{inbox.id}/channels/email",
            json={
                "username": "ops@carrier.com",
                "auth_method": "oauth",
                "oauth_provider": "google",
                "oauth_refresh_token": "stolen",
            },
            headers={"Authorization": f"Bearer {token}"},
        )

        assert response.status_code == 200
        await db.refresh(inbox)
        cfg = get_channel_config(inbox, CHANNEL_EMAIL)
        assert get_email_auth_method(inbox) == "password"
        assert "auth_method" not in cfg
        assert "oauth_refresh_token_encrypted" not in cfg
        # The non-OAuth fields still apply as before.
        assert cfg["username"] == "ops@carrier.com"
