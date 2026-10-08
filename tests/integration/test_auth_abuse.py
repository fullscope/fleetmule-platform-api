"""Auth abuse and rate limiting (ENG-1044).

Each limit is driven through the real app, the way an attacker meets it: the
test client connects from a trusted proxy address (127.0.0.1), and every
request names its client the way the ALB does, in ``X-Forwarded-For``. The
per-account sign-in and 2FA locks are ENG-1021's and tested in
``test_login_throttle.py``; the counters here ride on the same lock, through
the autouse ``login_throttle_store``.
"""

from __future__ import annotations

from unittest.mock import MagicMock, patch

import pytest
from fleetmule_core.models.carrier import Carrier as Client
from fleetmule_core.models.user import User
from httpx import AsyncClient
from pydantic import SecretStr
from starlette.applications import Starlette
from starlette.requests import Request
from starlette.responses import PlainTextResponse
from starlette.routing import Route
from uvicorn.middleware.proxy_headers import ProxyHeadersMiddleware

from src.services import login_throttle
from src.settings import get_settings

# Captured before the autouse ``login_throttle_store`` fixture patches it.
_real_login_throttle_redis = login_throttle._redis

LOGIN = "/api/v1/auth/login"
PASSWORD = "test_password_123"  # conftest's test_user


def _from(ip: str, *, forged: str | None = None) -> dict[str, str]:
    """Headers for a request the ALB accepted from *ip*.

    *forged* is what the client itself wrote into the header before the ALB
    appended *ip* — the part a client controls.
    """
    chain = f"{forged}, {ip}" if forged else ip
    return {"X-Forwarded-For": chain}


async def _login(client: AsyncClient, email: str, password: str, ip: str):
    return await client.post(
        LOGIN, data={"username": email, "password": password}, headers=_from(ip)
    )


# ---------------------------------------------------------------------------
# Who the client is
# ---------------------------------------------------------------------------


class TestClientAddress:
    def test_default_trusts_only_private_networks(self):
        from src.main import _trusted_hosts

        assert _trusted_hosts != "*"
        assert "10.0.0.0/8" in _trusted_hosts

    @pytest.mark.parametrize("peer", ["10.0.1.17", "127.0.0.1"])
    async def test_a_forged_entry_does_not_become_the_client(self, peer):
        from src.main import _trusted_hosts

        async def echo(request: Request) -> PlainTextResponse:
            return PlainTextResponse(request.client.host)

        probe = ProxyHeadersMiddleware(
            Starlette(routes=[Route("/", echo)]), trusted_hosts=_trusted_hosts
        )
        from httpx import ASGITransport

        transport = ASGITransport(app=probe, client=(peer, 4242))
        async with AsyncClient(transport=transport, base_url="http://t") as c:
            resp = await c.get("/", headers=_from("203.0.113.9", forged="6.6.6.6"))

        assert resp.text == "203.0.113.9"

    async def test_rotating_the_forged_entry_does_not_reset_the_ip_limit(
        self, client: AsyncClient, test_user: User
    ):
        limit = int(get_settings().AUTH_RATE_LIMIT_LOGIN.split("/")[0])
        statuses = [
            (
                await client.post(
                    LOGIN,
                    data={"username": f"nobody{i}@example.com", "password": "x"},
                    headers=_from("203.0.113.9", forged=f"6.6.6.{i}"),
                )
            ).status_code
            for i in range(limit + 1)
        ]

        assert statuses[:limit] == [401] * limit
        assert statuses[limit] == 429


# ---------------------------------------------------------------------------
# Password reset
# ---------------------------------------------------------------------------


class TestPasswordReset:
    async def test_sends_at_most_the_cap_per_address(
        self, client: AsyncClient, test_user: User
    ):
        cap = get_settings().PASSWORD_RESET_EMAIL_LIMIT
        email_service = MagicMock()
        with patch(
            "fleetmule_core.integrations.email.get_email_service",
            return_value=email_service,
        ):
            statuses = [
                (
                    await client.post(
                        "/api/v1/auth/forgot-password",
                        json={"email": test_user.email},
                        headers=_from(f"198.51.100.{i}"),
                    )
                ).status_code
                for i in range(cap + 2)
            ]

        assert statuses == [202] * (cap + 2)
        assert email_service.send_notification_email.call_count == cap


# ---------------------------------------------------------------------------
# Telegram token exchange
# ---------------------------------------------------------------------------

_BOT_KEY = "test-telegram-bot-api-key-abcdefgh"


@pytest.fixture
def bot_key(monkeypatch):
    # On the object the route will read: another test may have cleared the
    # settings cache, so ``test_settings`` is not necessarily that object.
    monkeypatch.setattr(get_settings(), "BOT_API_KEY", SecretStr(_BOT_KEY))
    return _BOT_KEY


async def _exchange(client: AsyncClient, key: str, ip: str):
    return await client.post(
        "/api/v1/auth/telegram-token",
        json={"telegram_chat_id": "no-such-chat"},
        headers={"X-Bot-Api-Key": key, **_from(ip)},
    )


class TestTelegramToken:
    async def test_wrong_keys_lock_their_address_only(
        self, client: AsyncClient, bot_key: str
    ):
        limit = get_settings().BOT_KEY_FAILURE_LIMIT
        for _ in range(limit):
            assert (await _exchange(client, "wrong", "203.0.113.50")).status_code == 403

        # The right key from that address is refused until the window ends ...
        assert (await _exchange(client, bot_key, "203.0.113.50")).status_code == 429
        # ... and the bot, elsewhere, is not affected (404: no such chat linked).
        assert (await _exchange(client, bot_key, "10.0.2.15")).status_code == 404

    async def test_the_right_key_is_never_counted(
        self, client: AsyncClient, bot_key: str
    ):
        limit = get_settings().BOT_KEY_FAILURE_LIMIT
        for _ in range(limit + 5):
            assert (await _exchange(client, bot_key, "10.0.2.15")).status_code == 404

    async def test_a_non_ascii_key_is_refused_not_a_500(
        self, client: AsyncClient, bot_key: str
    ):
        resp = await client.post(
            "/api/v1/auth/telegram-token",
            json={"telegram_chat_id": "x"},
            headers={"X-Bot-Api-Key": "clé".encode()},
        )
        assert resp.status_code == 403


# ---------------------------------------------------------------------------
# Universal apply link
# ---------------------------------------------------------------------------


class TestApplyStart:
    async def test_lead_creation_is_limited_per_address(self, client: AsyncClient, db):
        carrier = Client(name="Lead Co", usdot_number="1044001", driver_count=0)
        carrier.public_application_enabled = True
        carrier.public_application_token = "eng1044-lead-token"
        await carrier.save(db)
        per_minute = int(
            get_settings().PUBLIC_RATE_LIMIT_APPLY_START.split(";")[0].split("/")[0]
        )

        statuses = [
            (
                await client.post(
                    "/api/v1/public/apply/start/eng1044-lead-token",
                    json={
                        "first_name": "Lee",
                        "last_name": f"Applicant{i}",
                        "email": f"lee{i}@example.com",
                        "phone": f"+1555000{i:04d}",
                    },
                    headers=_from("203.0.113.77", forged=f"6.6.6.{i}"),
                )
            ).status_code
            for i in range(per_minute + 1)
        ]

        assert statuses[:per_minute] == [201] * per_minute
        assert statuses[per_minute] == 429


# ---------------------------------------------------------------------------
# Where the counts live
# ---------------------------------------------------------------------------


class TestSharedStore:
    def test_an_override_wins_over_redis_url(self, test_settings, monkeypatch):
        monkeypatch.setattr(test_settings, "REDIS_URL", "redis://cache:6379/0")
        monkeypatch.setattr(
            test_settings, "RATE_LIMIT_STORAGE_URI", "redis://rl:6379/1"
        )
        assert test_settings.rate_limit_storage_uri == "redis://rl:6379/1"

        monkeypatch.setattr(test_settings, "RATE_LIMIT_STORAGE_URI", None)
        assert test_settings.rate_limit_storage_uri == "redis://cache:6379/0"

    @pytest.mark.parametrize(
        ("uri", "host"), [("redis://rl:6379/1", "rl"), ("memory://", None)]
    )
    def test_the_sign_in_lock_counts_in_the_same_store(
        self, test_settings, monkeypatch, uri, host
    ):
        monkeypatch.setattr(login_throttle, "_client", None)
        monkeypatch.setattr(test_settings, "REDIS_URL", "redis://cache:6379/0")
        monkeypatch.setattr(test_settings, "RATE_LIMIT_STORAGE_URI", uri)
        with patch(
            "src.services.login_throttle.get_settings", return_value=test_settings
        ):
            redis = _real_login_throttle_redis()

        if host is None:
            assert redis is None
        else:
            assert redis.connection_pool.connection_kwargs["host"] == host


# ---------------------------------------------------------------------------
# MCP limit
# ---------------------------------------------------------------------------


def test_the_mcp_limit_is_enforced_by_default():
    from src.settings.security import SecuritySettings

    assert SecuritySettings.model_fields["MCP_RATE_LIMIT_MODE"].default == "enforce"
