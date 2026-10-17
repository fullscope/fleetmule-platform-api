"""
Integration tests for account 2FA (TOTP): self-management endpoints and the
two-step password login flow.
"""

import pyotp
import pytest
from fleetmule_core.models.user import User
from httpx import AsyncClient
from sqlalchemy import text
from sqlalchemy.ext.asyncio import AsyncSession

from src.api.v1.endpoints.auth import limiter as _auth_limiter
from src.core import security, two_factor
from tests.conftest import requires_eng1082_core


@pytest.fixture(autouse=True)
def _reset_auth_rate_limiter():
    # The login limiter is module-level: without a reset, the logins in this
    # file add up to 429s that depend on test order.
    _auth_limiter.reset()
    yield
    _auth_limiter.reset()


def _auth(token: str) -> dict:
    return {"Authorization": f"Bearer {token}"}


async def _setup_and_enable(client: AsyncClient, token: str) -> tuple[str, list[str]]:
    """Run setup + enable for the test user, returning (secret, backup_codes)."""
    setup = await client.post("/api/v1/users/me/2fa/setup", headers=_auth(token))
    assert setup.status_code == 200
    secret = setup.json()["secret"]

    code = pyotp.TOTP(secret).now()
    enable = await client.post(
        "/api/v1/users/me/2fa/enable", json={"code": code}, headers=_auth(token)
    )
    assert enable.status_code == 200
    return secret, enable.json()["backup_codes"]


class TestTwoFactorSetup:
    @pytest.mark.asyncio
    async def test_setup_returns_secret_and_uri_without_enabling(
        self, client: AsyncClient, db: AsyncSession, test_user: User, test_token: str
    ):
        response = await client.post(
            "/api/v1/users/me/2fa/setup", headers=_auth(test_token)
        )
        assert response.status_code == 200
        data = response.json()
        assert data["secret"]
        assert data["otpauth_uri"].startswith("otpauth://totp/")

        # Secret stored but 2FA not yet enforced.
        status = await client.get("/api/v1/users/me/2fa", headers=_auth(test_token))
        assert status.json() == {
            "enabled": False,
            "configured": True,
            "backup_codes_remaining": 0,
        }

    @pytest.mark.asyncio
    async def test_setup_conflicts_when_already_enabled(
        self, client: AsyncClient, db: AsyncSession, test_user: User, test_token: str
    ):
        await _setup_and_enable(client, test_token)
        response = await client.post(
            "/api/v1/users/me/2fa/setup", headers=_auth(test_token)
        )
        assert response.status_code == 409


class TestTwoFactorEnable:
    @pytest.mark.asyncio
    async def test_enable_with_valid_code_returns_backup_codes(
        self, client: AsyncClient, db: AsyncSession, test_user: User, test_token: str
    ):
        _, codes = await _setup_and_enable(client, test_token)
        assert len(codes) == two_factor.BACKUP_CODE_COUNT

        status = await client.get("/api/v1/users/me/2fa", headers=_auth(test_token))
        body = status.json()
        assert body["enabled"] is True
        assert body["backup_codes_remaining"] == two_factor.BACKUP_CODE_COUNT

    @pytest.mark.asyncio
    async def test_enable_with_invalid_code_rejected(
        self, client: AsyncClient, db: AsyncSession, test_user: User, test_token: str
    ):
        await client.post("/api/v1/users/me/2fa/setup", headers=_auth(test_token))
        response = await client.post(
            "/api/v1/users/me/2fa/enable",
            json={"code": "000000"},
            headers=_auth(test_token),
        )
        assert response.status_code == 400

    @pytest.mark.asyncio
    async def test_enable_without_setup_rejected(
        self, client: AsyncClient, db: AsyncSession, test_user: User, test_token: str
    ):
        response = await client.post(
            "/api/v1/users/me/2fa/enable",
            json={"code": "123456"},
            headers=_auth(test_token),
        )
        assert response.status_code == 400


class TestTwoFactorDisableAndRemove:
    @pytest.mark.asyncio
    async def test_disable_keeps_secret_but_stops_enforcing(
        self, client: AsyncClient, db: AsyncSession, test_user: User, test_token: str
    ):
        secret, _ = await _setup_and_enable(client, test_token)
        response = await client.post(
            "/api/v1/users/me/2fa/disable",
            json={"code": pyotp.TOTP(secret).now()},
            headers=_auth(test_token),
        )
        assert response.status_code == 200
        # Disabled but still configured (re-enable without rescanning).
        assert response.json()["enabled"] is False
        assert response.json()["configured"] is True

    @pytest.mark.asyncio
    async def test_disable_requires_valid_code(
        self, client: AsyncClient, db: AsyncSession, test_user: User, test_token: str
    ):
        await _setup_and_enable(client, test_token)
        response = await client.post(
            "/api/v1/users/me/2fa/disable",
            json={"code": "000000"},
            headers=_auth(test_token),
        )
        assert response.status_code == 400

    @pytest.mark.asyncio
    async def test_remove_clears_everything(
        self, client: AsyncClient, db: AsyncSession, test_user: User, test_token: str
    ):
        secret, _ = await _setup_and_enable(client, test_token)
        response = await client.request(
            "DELETE",
            "/api/v1/users/me/2fa",
            json={"code": pyotp.TOTP(secret).now()},
            headers=_auth(test_token),
        )
        assert response.status_code == 200
        assert response.json() == {
            "enabled": False,
            "configured": False,
            "backup_codes_remaining": 0,
        }


class TestTwoFactorLoginFlow:
    @pytest.mark.asyncio
    async def test_login_without_2fa_returns_token_directly(
        self, client: AsyncClient, db: AsyncSession, test_user: User
    ):
        response = await client.post(
            "/api/v1/auth/login",
            data={"username": test_user.email, "password": "test_password_123"},
        )
        assert response.status_code == 200
        assert "access_token" in response.json()
        assert "mfa_required" not in response.json()

    @pytest.mark.asyncio
    async def test_login_with_2fa_requires_second_step(
        self, client: AsyncClient, db: AsyncSession, test_user: User, test_token: str
    ):
        secret, _ = await _setup_and_enable(client, test_token)

        first = await client.post(
            "/api/v1/auth/login",
            data={"username": test_user.email, "password": "test_password_123"},
        )
        assert first.status_code == 200
        body = first.json()
        assert body["mfa_required"] is True
        assert "access_token" not in body

        verify = await client.post(
            "/api/v1/auth/login/verify",
            json={"mfa_token": body["mfa_token"], "code": pyotp.TOTP(secret).now()},
        )
        assert verify.status_code == 200
        assert "access_token" in verify.json()

    @requires_eng1082_core
    @pytest.mark.asyncio
    async def test_the_seed_is_stored_encrypted_and_login_still_verifies(
        self, client: AsyncClient, db: AsyncSession, test_user: User, test_token: str
    ):
        secret, _ = await _setup_and_enable(client, test_token)

        stored = (
            await db.execute(
                text("SELECT totp_secret FROM users WHERE id = :id"),
                {"id": test_user.id},
            )
        ).scalar_one()
        assert stored.startswith("gAAAAA")
        assert secret not in stored

        first = await client.post(
            "/api/v1/auth/login",
            data={"username": test_user.email, "password": "test_password_123"},
        )
        assert first.json()["mfa_required"] is True
        verify = await client.post(
            "/api/v1/auth/login/verify",
            json={
                "mfa_token": first.json()["mfa_token"],
                "code": pyotp.TOTP(secret).now(),
            },
        )
        assert verify.status_code == 200
        assert "access_token" in verify.json()

    @pytest.mark.asyncio
    async def test_login_verify_accepts_and_consumes_backup_code(
        self, client: AsyncClient, db: AsyncSession, test_user: User, test_token: str
    ):
        _, codes = await _setup_and_enable(client, test_token)

        first = await client.post(
            "/api/v1/auth/login",
            data={"username": test_user.email, "password": "test_password_123"},
        )
        mfa_token = first.json()["mfa_token"]

        verify = await client.post(
            "/api/v1/auth/login/verify",
            json={"mfa_token": mfa_token, "code": codes[0]},
        )
        assert verify.status_code == 200
        assert "access_token" in verify.json()

        # One code consumed.
        status = await client.get("/api/v1/users/me/2fa", headers=_auth(test_token))
        assert status.json()["backup_codes_remaining"] == len(codes) - 1

    @pytest.mark.asyncio
    async def test_login_verify_rejects_bad_code(
        self, client: AsyncClient, db: AsyncSession, test_user: User, test_token: str
    ):
        await _setup_and_enable(client, test_token)
        first = await client.post(
            "/api/v1/auth/login",
            data={"username": test_user.email, "password": "test_password_123"},
        )
        verify = await client.post(
            "/api/v1/auth/login/verify",
            json={"mfa_token": first.json()["mfa_token"], "code": "000000"},
        )
        assert verify.status_code == 401
        # The client keeps the user on the code step for this one.
        assert verify.json()["detail"]["code"] == "invalid_code"

    @pytest.mark.asyncio
    async def test_login_verify_names_a_dead_session(self, client: AsyncClient):
        """The client sends the user back to the password step for this one."""
        verify = await client.post(
            "/api/v1/auth/login/verify",
            json={"mfa_token": "not-a-token", "code": "000000"},
        )
        assert verify.status_code == 401
        assert verify.json()["detail"]["code"] == "mfa_session_expired"

    @pytest.mark.asyncio
    async def test_disabled_2fa_skips_second_step(
        self, client: AsyncClient, db: AsyncSession, test_user: User, test_token: str
    ):
        secret, _ = await _setup_and_enable(client, test_token)
        await client.post(
            "/api/v1/users/me/2fa/disable",
            json={"code": pyotp.TOTP(secret).now()},
            headers=_auth(test_token),
        )

        # Configured but disabled → login returns a token with no 2FA prompt.
        response = await client.post(
            "/api/v1/auth/login",
            data={"username": test_user.email, "password": "test_password_123"},
        )
        assert response.status_code == 200
        assert "access_token" in response.json()
        assert "mfa_required" not in response.json()


class TestMfaTokenRejectedAsBearerToken:
    """CRITICAL security: an MFA step-up token must NOT work as a full bearer token.

    The MFA token carries ``type="mfa"`` and proves only that the password step
    passed. ``get_current_user`` must reject it before resolving the user, so a
    caller that skips the TOTP step cannot access protected endpoints.

    Note: tests that call the /users/me or /auth/login HTTP endpoints are
    intentionally avoided here because those code paths access ``user.totp_enabled``
    which is a field being added to fleetmule-core as part of the same PR — the
    installed package may not yet have the column in its test SQLite schema.  The
    type-guard check fires in the JWT decode layer, before the endpoint code runs,
    so testing against any protected endpoint route confirms the fix.
    """

    @pytest.mark.asyncio
    async def test_mfa_token_rejected_on_protected_endpoint(
        self, client: AsyncClient, db: AsyncSession, test_user: User
    ):
        """Submitting an MFA token as a bearer token must return 401.

        The type guard in get_current_user fires before any endpoint handler
        runs, so this test is independent of whether totp_* columns exist.
        """
        mfa_token = security.create_mfa_token(subject=test_user.id)
        response = await client.get(
            "/api/v1/users/me",
            headers={"Authorization": f"Bearer {mfa_token}"},
        )
        assert response.status_code == 401

    def test_access_token_carries_type_access_claim(self, test_user: User):
        """create_access_token must embed type='access' so the guard accepts it."""
        import jwt as pyjwt

        from src.settings import get_settings

        s = get_settings()
        secret = s.SECRET_KEY
        if hasattr(secret, "get_secret_value"):
            secret = secret.get_secret_value()

        token = security.create_access_token(subject=test_user.id)
        payload = pyjwt.decode(token, secret, algorithms=[s.ALGORITHM])
        assert payload.get("type") == "access"

    def test_mfa_token_carries_type_mfa_claim(self, test_user: User):
        """create_mfa_token must embed type='mfa' so the guard rejects it."""
        import jwt as pyjwt

        from src.settings import get_settings

        s = get_settings()
        secret = s.SECRET_KEY
        if hasattr(secret, "get_secret_value"):
            secret = secret.get_secret_value()

        token = security.create_mfa_token(subject=test_user.id)
        payload = pyjwt.decode(token, secret, algorithms=[s.ALGORITHM])
        assert payload.get("type") == "mfa"

    @pytest.mark.asyncio
    async def test_mfa_token_rejected_regardless_of_endpoint(
        self, client: AsyncClient, db: AsyncSession, test_user: User
    ):
        """MFA token must be rejected on any protected route, not just /users/me.

        /api/v1/users/me/2fa/setup is a CurrentUser-gated endpoint that does NOT
        access totp_* in its dependency chain (auth happens before the handler),
        so the rejection is attributable solely to the type guard.
        """
        mfa_token = security.create_mfa_token(subject=test_user.id)

        # The request should be blocked at the JWT type guard (401), NOT inside
        # the handler (which would 500 due to missing totp_enabled field).
        response = await client.post(
            "/api/v1/users/me/2fa/setup",
            headers={"Authorization": f"Bearer {mfa_token}"},
        )
        assert response.status_code == 401


class TestOAuthCallbackEnforces2FA:
    """HIGH security: Google OAuth callback must respect totp_enabled.

    When a user has 2FA enabled, the OAuth callback must redirect with an MFA
    token (``#mfa_token=...``) instead of a full access token (``#token=...``).

    These tests stub ``sync_user_with_db`` and ``oauth.google`` completely so they
    do not require a real Google round-trip.  The user's totp_enabled / totp_secret
    attributes are set via types.SimpleNamespace because the installed
    fleetmule-core package on this branch may not yet have those columns in the
    test SQLite schema; the auth callback reads those attributes but does NOT make
    further DB calls, so a duck-typed namespace object works correctly.
    """

    @pytest.mark.asyncio
    async def test_oauth_callback_redirects_with_mfa_token_when_2fa_enabled(
        self,
        client: AsyncClient,
        db: AsyncSession,
        test_user: User,
    ):
        """When the resolved OAuth user has totp_enabled=True, the redirect must
        carry ``#mfa_token=`` instead of ``#token=``."""
        import types
        from unittest.mock import AsyncMock, patch

        mock_token_data = {
            "userinfo": {"email": test_user.email, "sub": "google-sub-123"}
        }

        # Duck-typed user object with totp_enabled=True so we don't depend on
        # whether the fleetmule_core User model has the column yet.
        mfa_user = types.SimpleNamespace(
            id=test_user.id,
            is_active=True,
            totp_enabled=True,
            totp_secret="JBSWY3DPEHPK3PXP",
        )

        import src.api.v1.endpoints.auth as auth_module

        original_google = auth_module.oauth.google
        mock_google = AsyncMock()
        mock_google.authorize_access_token = AsyncMock(return_value=mock_token_data)
        auth_module.oauth.google = mock_google

        try:
            with patch(
                "src.api.v1.endpoints.auth.sync_user_with_db",
                new=AsyncMock(return_value=mfa_user),
            ):
                response = await client.get(
                    "/api/v1/auth/google/callback",
                    follow_redirects=False,
                )
        finally:
            auth_module.oauth.google = original_google

        assert response.status_code in (302, 307)
        location = response.headers["location"]

        # Must redirect with mfa_token fragment, NOT a full access token.
        assert "mfa_token=" in location
        assert "#token=" not in location

    @pytest.mark.asyncio
    async def test_oauth_callback_issues_access_token_when_2fa_disabled(
        self,
        client: AsyncClient,
        db: AsyncSession,
        test_user: User,
    ):
        """When the resolved OAuth user has totp_enabled=False, the redirect must
        carry ``#token=`` (full access token), not ``#mfa_token=``."""
        import types
        from unittest.mock import AsyncMock, patch

        mock_token_data = {
            "userinfo": {"email": test_user.email, "sub": "google-sub-456"}
        }

        plain_user = types.SimpleNamespace(
            id=test_user.id,
            is_active=True,
            totp_enabled=False,
            totp_secret=None,
        )

        import src.api.v1.endpoints.auth as auth_module

        original_google = auth_module.oauth.google
        mock_google = AsyncMock()
        mock_google.authorize_access_token = AsyncMock(return_value=mock_token_data)
        auth_module.oauth.google = mock_google

        try:
            with patch(
                "src.api.v1.endpoints.auth.sync_user_with_db",
                new=AsyncMock(return_value=plain_user),
            ):
                response = await client.get(
                    "/api/v1/auth/google/callback",
                    follow_redirects=False,
                )
        finally:
            auth_module.oauth.google = original_google

        assert response.status_code in (302, 307)
        location = response.headers["location"]
        assert "#token=" in location
        assert "mfa_token" not in location
