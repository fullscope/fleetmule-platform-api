"""
Integration tests for account 2FA (TOTP): self-management endpoints and the
two-step password login flow.
"""

import pyotp
import pytest
from fleetmule_core.models.user import User
from httpx import AsyncClient
from sqlalchemy.ext.asyncio import AsyncSession

from src.core import two_factor


def _auth(token: str) -> dict:
    return {"Authorization": f"Bearer {token}"}


async def _setup_and_enable(
    client: AsyncClient, token: str
) -> tuple[str, list[str]]:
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
