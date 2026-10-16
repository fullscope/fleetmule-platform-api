"""Per-account sign-in lock (ENG-1021).

The per-IP slowapi limit is switched off in this file: it is keyed on an
address a client can choose, which is the point of the per-account lock, and
leaving it on would answer these tests' sixth attempt with the IP 429.
"""

import asyncio
from unittest.mock import AsyncMock, patch

import pyotp
import pytest
import structlog
from fleetmule_core.models.user import User
from httpx import AsyncClient
from redis.exceptions import ConnectionError as RedisConnectionError
from sqlalchemy.ext.asyncio import AsyncSession

from src.api.v1.endpoints.auth import limiter
from src.core import security
from src.services import login_throttle

# Captured before the autouse ``login_throttle_store`` fixture patches it.
_real_redis_lookup = login_throttle._redis

LOGIN_URL = "/api/v1/auth/login"
VERIFY_URL = "/api/v1/auth/login/verify"
GOOD_PASSWORD = "test_password_123"


@pytest.fixture(autouse=True)
def _no_ip_limit(monkeypatch):
    monkeypatch.setattr(limiter, "enabled", False)


async def _login(client: AsyncClient, email: str, password: str):
    return await client.post(LOGIN_URL, data={"username": email, "password": password})


async def _admin_reset_link_token(
    client: AsyncClient, user_id: int, admin_token: str
) -> str:
    """Reset *user_id* as an admin and return the emailed link's token."""
    with patch(
        "src.api.v1.endpoints.admin.send_password_reset_email", autospec=True
    ) as send:
        response = await client.post(
            f"/api/v1/admin/users/{user_id}/reset-password",
            headers={"Authorization": f"Bearer {admin_token}"},
        )
    assert response.status_code == 200, response.text
    return send.call_args.kwargs["token"]


class TestPasswordLock:
    async def test_locked_address_refuses_even_the_right_password(
        self, client: AsyncClient, test_user: User, test_settings
    ):
        for _ in range(test_settings.LOGIN_FAILURE_LIMIT):
            assert (await _login(client, test_user.email, "wrong")).status_code == 401

        response = await _login(client, test_user.email, GOOD_PASSWORD)

        assert response.status_code == 429
        window = test_settings.LOGIN_FAILURE_WINDOW_SECONDS
        assert response.headers["Retry-After"] == str(window)
        assert response.json()["detail"] == (
            f"Too many failed sign-in attempts. Try again in {window // 60} minutes."
        )

    async def test_one_below_the_limit_still_signs_in(
        self, client: AsyncClient, test_user: User, test_settings
    ):
        for _ in range(test_settings.LOGIN_FAILURE_LIMIT - 1):
            await _login(client, test_user.email, "wrong")

        response = await _login(client, test_user.email, GOOD_PASSWORD)

        assert response.status_code == 200
        assert "access_token" in response.json()

    async def test_unregistered_address_locks_the_same_way(
        self, client: AsyncClient, test_settings
    ):
        """A lock only registered addresses could reach would say which are."""
        email = "nobody-registered@example.com"
        for _ in range(test_settings.LOGIN_FAILURE_LIMIT):
            assert (await _login(client, email, "wrong")).status_code == 401

        assert (await _login(client, email, "wrong")).status_code == 429

    async def test_case_and_spacing_variants_share_one_count(
        self, client: AsyncClient, test_user: User, test_settings
    ):
        variants = [test_user.email.upper(), f" {test_user.email} ", test_user.email]
        for i in range(test_settings.LOGIN_FAILURE_LIMIT):
            await _login(client, variants[i % len(variants)], "wrong")

        assert (await _login(client, test_user.email, GOOD_PASSWORD)).status_code == 429

    async def test_success_clears_the_count(
        self,
        client: AsyncClient,
        test_user: User,
        test_settings,
        login_throttle_store,
    ):
        for _ in range(test_settings.LOGIN_FAILURE_LIMIT - 1):
            await _login(client, test_user.email, "wrong")
        key = login_throttle.password_key(test_user.email)
        assert login_throttle_store.counts[key] == test_settings.LOGIN_FAILURE_LIMIT - 1

        assert (await _login(client, test_user.email, GOOD_PASSWORD)).status_code == 200

        assert key not in login_throttle_store.counts

    async def test_the_window_starts_at_the_first_attempt(
        self, client: AsyncClient, test_user: User, test_settings, login_throttle_store
    ):
        await _login(client, test_user.email, "wrong")

        key = login_throttle.password_key(test_user.email)
        assert (
            login_throttle_store.ttls[key] == test_settings.LOGIN_FAILURE_WINDOW_SECONDS
        )

    async def test_other_addresses_are_unaffected(
        self, client: AsyncClient, test_user: User, test_settings
    ):
        for _ in range(test_settings.LOGIN_FAILURE_LIMIT):
            await _login(client, "someone-else@example.com", "wrong")

        assert (await _login(client, test_user.email, GOOD_PASSWORD)).status_code == 200


class TestPasswordResetLiftsTheLock:
    """Resetting the password is what a locked-out person does next; the new
    password must work at once, not when the window ends."""

    NEW_PASSWORD = "Brand-new-Passw0rd"

    async def _lock_out(self, client: AsyncClient, user: User, limit: int) -> None:
        for _ in range(limit):
            await _login(client, user.email, "wrong")
        assert (await _login(client, user.email, "wrong")).status_code == 429

    async def test_self_service_reset(
        self, client: AsyncClient, test_user: User, test_settings
    ):
        await self._lock_out(client, test_user, test_settings.LOGIN_FAILURE_LIMIT)
        token = security.create_password_reset_token(
            user_id=test_user.id, hashed_password=test_user.hashed_password
        )

        reset = await client.post(
            "/api/v1/auth/reset-password",
            json={"token": token, "new_password": self.NEW_PASSWORD},
        )

        assert reset.status_code == 200
        assert (
            await _login(client, test_user.email, self.NEW_PASSWORD)
        ).status_code == 200

    async def test_admin_reset(
        self, client: AsyncClient, test_user: User, admin_token: str, test_settings
    ):
        await self._lock_out(client, test_user, test_settings.LOGIN_FAILURE_LIMIT)
        token = await _admin_reset_link_token(client, test_user.id, admin_token)

        reset = await client.post(
            "/api/v1/auth/reset-password",
            json={"token": token, "new_password": self.NEW_PASSWORD},
        )

        assert reset.status_code == 200
        assert (
            await _login(client, test_user.email, self.NEW_PASSWORD)
        ).status_code == 200


class TestPasswordResetLiftsTheMfaLock:
    """A user locked out on the 2FA step resets their password; the code step
    must open again too, not stay shut until the window ends."""

    NEW_PASSWORD = "Brand-new-Passw0rd"

    @pytest.fixture
    async def locked_mfa_user(self, db: AsyncSession, test_user: User) -> User:
        test_user.totp_secret = pyotp.random_base32()
        test_user.totp_enabled = True
        await test_user.save(db)
        return test_user

    async def _lock_code_step(self, client: AsyncClient, user: User, limit: int):
        for _ in range(limit):
            token = (await _login(client, user.email, GOOD_PASSWORD)).json()[
                "mfa_token"
            ]
            await client.post(VERIFY_URL, json={"mfa_token": token, "code": "000000"})

    async def _right_code_status(self, client: AsyncClient, user: User) -> int:
        login = await _login(client, user.email, GOOD_PASSWORD)
        assert login.status_code == 200, login.text
        response = await client.post(
            VERIFY_URL,
            json={
                "mfa_token": login.json()["mfa_token"],
                "code": pyotp.TOTP(user.totp_secret).now(),
            },
        )
        return response.status_code

    async def test_self_service_reset(
        self, client: AsyncClient, locked_mfa_user: User, test_settings
    ):
        user = locked_mfa_user
        await self._lock_code_step(client, user, test_settings.LOGIN_FAILURE_LIMIT)
        assert await self._right_code_status(client, user) == 429
        token = security.create_password_reset_token(
            user_id=user.id, hashed_password=user.hashed_password
        )

        reset = await client.post(
            "/api/v1/auth/reset-password",
            json={"token": token, "new_password": self.NEW_PASSWORD},
        )

        assert reset.status_code == 200
        login = await _login(client, user.email, self.NEW_PASSWORD)
        verify = await client.post(
            VERIFY_URL,
            json={
                "mfa_token": login.json()["mfa_token"],
                "code": pyotp.TOTP(user.totp_secret).now(),
            },
        )
        assert verify.status_code == 200

    async def test_admin_reset(
        self,
        client: AsyncClient,
        locked_mfa_user: User,
        admin_token: str,
        test_settings,
    ):
        user = locked_mfa_user
        await self._lock_code_step(client, user, test_settings.LOGIN_FAILURE_LIMIT)
        assert await self._right_code_status(client, user) == 429
        token = await _admin_reset_link_token(client, user.id, admin_token)

        reset = await client.post(
            "/api/v1/auth/reset-password",
            json={"token": token, "new_password": self.NEW_PASSWORD},
        )

        assert reset.status_code == 200
        login = await _login(client, user.email, self.NEW_PASSWORD)
        verify = await client.post(
            VERIFY_URL,
            json={
                "mfa_token": login.json()["mfa_token"],
                "code": pyotp.TOTP(user.totp_secret).now(),
            },
        )
        assert verify.status_code == 200

    async def test_a_reset_leaves_other_accounts_locks_alone(
        self,
        client: AsyncClient,
        locked_mfa_user: User,
        login_throttle_store,
    ):
        other_mfa = login_throttle.mfa_key(locked_mfa_user.id + 1000)
        other_pw = login_throttle.password_key("other-user@example.com")
        await login_throttle.admit(other_mfa)
        await login_throttle.admit(other_pw)
        await login_throttle.admit(login_throttle.mfa_key(locked_mfa_user.id))
        token = security.create_password_reset_token(
            user_id=locked_mfa_user.id, hashed_password=locked_mfa_user.hashed_password
        )

        reset = await client.post(
            "/api/v1/auth/reset-password",
            json={"token": token, "new_password": self.NEW_PASSWORD},
        )

        assert reset.status_code == 200

        assert login_throttle.mfa_key(locked_mfa_user.id) not in (
            login_throttle_store.counts
        )
        assert other_mfa in login_throttle_store.counts
        assert other_pw in login_throttle_store.counts


class TestParallelGuesses:
    async def test_a_burst_cannot_get_past_the_limit(
        self, client: AsyncClient, test_user: User, test_settings
    ):
        """Each attempt is counted before it is checked, so guesses sent at
        once cannot all slip past a "locked?" read taken before any of them
        was recorded."""
        burst = test_settings.LOGIN_FAILURE_LIMIT + 5

        responses = await asyncio.gather(
            *(_login(client, test_user.email, "wrong") for _ in range(burst))
        )

        statuses = sorted(r.status_code for r in responses)
        assert statuses.count(401) == test_settings.LOGIN_FAILURE_LIMIT
        assert statuses.count(429) == burst - test_settings.LOGIN_FAILURE_LIMIT


class TestMfaLock:
    @pytest.fixture
    async def mfa_user(self, db: AsyncSession, test_user: User) -> User:
        test_user.totp_secret = pyotp.random_base32()
        test_user.totp_enabled = True
        await test_user.save(db)
        return test_user

    async def _mfa_token(self, client: AsyncClient, user: User) -> str:
        response = await _login(client, user.email, GOOD_PASSWORD)
        assert response.status_code == 200
        return response.json()["mfa_token"]

    async def test_wrong_codes_lock_the_user_across_fresh_mfa_tokens(
        self, client: AsyncClient, mfa_user: User, test_settings
    ):
        """A new MFA token per guess must not reset the count."""
        for _ in range(test_settings.LOGIN_FAILURE_LIMIT):
            token = await self._mfa_token(client, mfa_user)
            response = await client.post(
                VERIFY_URL, json={"mfa_token": token, "code": "000000"}
            )
            assert response.status_code == 401

        token = await self._mfa_token(client, mfa_user)
        right_code = pyotp.TOTP(mfa_user.totp_secret).now()
        response = await client.post(
            VERIFY_URL, json={"mfa_token": token, "code": right_code}
        )

        assert response.status_code == 429
        assert int(response.headers["Retry-After"]) > 0

    async def test_right_code_clears_the_count(
        self, client: AsyncClient, mfa_user: User, login_throttle_store
    ):
        token = await self._mfa_token(client, mfa_user)
        await client.post(VERIFY_URL, json={"mfa_token": token, "code": "000000"})
        assert login_throttle_store.counts[login_throttle.mfa_key(mfa_user.id)] == 1

        right_code = pyotp.TOTP(mfa_user.totp_secret).now()
        response = await client.post(
            VERIFY_URL, json={"mfa_token": token, "code": right_code}
        )

        assert response.status_code == 200
        assert login_throttle.mfa_key(mfa_user.id) not in login_throttle_store.counts


class TestRedisUnavailable:
    async def test_sign_in_still_works_when_redis_is_down(
        self, client: AsyncClient, test_user: User
    ):
        broken = AsyncMock()
        broken.eval.side_effect = RedisConnectionError("down")
        broken.delete.side_effect = RedisConnectionError("down")

        with (
            patch("src.services.login_throttle._redis", return_value=broken),
            structlog.testing.capture_logs() as logs,
        ):
            wrong = await _login(client, test_user.email, "wrong")
            right = await _login(client, test_user.email, GOOD_PASSWORD)

        assert wrong.status_code == 401
        assert right.status_code == 200
        ops = {e["op"] for e in logs if e["event"] == "login_throttle_unavailable"}
        assert ops == {"admit", "clear"}

    async def test_no_redis_url_means_no_lock(self, test_settings, monkeypatch):
        monkeypatch.setattr(login_throttle, "_client", None)
        monkeypatch.setattr(login_throttle, "_redis", _real_redis_lookup)
        monkeypatch.setattr(test_settings, "REDIS_URL", None)
        key = login_throttle.password_key("a@example.com")

        with patch(
            "src.services.login_throttle.get_settings", return_value=test_settings
        ):
            admitted = [
                await login_throttle.admit(key)
                for _ in range(test_settings.LOGIN_FAILURE_LIMIT + 5)
            ]

        assert admitted == [None] * (test_settings.LOGIN_FAILURE_LIMIT + 5)


def test_password_key_ignores_case_and_spacing():
    assert login_throttle.password_key(
        " A@Example.COM "
    ) == login_throttle.password_key("a@example.com")
    assert login_throttle.password_key("a@example.com") != login_throttle.password_key(
        "b@example.com"
    )
    assert security.email_fingerprint("a@example.com") in login_throttle.password_key(
        "a@example.com"
    )
