"""Auth abuse and rate limiting (ENG-1044).

Each limit is driven through the real app, the way an attacker meets it: the
test client connects from a trusted proxy address (127.0.0.1), and every
request names its client the way the ALB does, in ``X-Forwarded-For``. The
per-account sign-in and 2FA locks are ENG-1021's and tested in
``test_login_throttle.py``; the counters here ride on the same lock, through
the autouse ``login_throttle_store``.
"""

from __future__ import annotations

import asyncio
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


async def _forgot(client: AsyncClient, email: str, ip: str):
    return await client.post(
        "/api/v1/auth/forgot-password", json={"email": email}, headers=_from(ip)
    )


class TestPasswordReset:
    async def test_one_caller_gets_the_cap_for_an_address(
        self, client: AsyncClient, test_user: User
    ):
        cap = get_settings().PASSWORD_RESET_EMAIL_LIMIT
        email_service = MagicMock()
        with patch(
            "fleetmule_core.integrations.email.get_email_service",
            return_value=email_service,
        ):
            statuses = [
                (await _forgot(client, test_user.email, "198.51.100.9")).status_code
                for _ in range(cap + 2)
            ]

        assert statuses == [202] * (cap + 2)
        assert email_service.send_notification_email.call_count == cap

    async def test_a_strangers_requests_do_not_silence_the_owner(
        self, client: AsyncClient, test_user: User
    ):
        cap = get_settings().PASSWORD_RESET_EMAIL_LIMIT
        email_service = MagicMock()
        with patch(
            "fleetmule_core.integrations.email.get_email_service",
            return_value=email_service,
        ):
            for _ in range(cap + 3):
                await _forgot(client, test_user.email, "198.51.100.9")
            sent_to_attacker = email_service.send_notification_email.call_count
            resp = await _forgot(client, test_user.email, "203.0.113.4")

        assert resp.status_code == 202
        assert sent_to_attacker == cap
        assert email_service.send_notification_email.call_count == cap + 1

    async def test_many_callers_hit_the_per_address_ceiling(
        self, client: AsyncClient, test_user: User
    ):
        ceiling = get_settings().PASSWORD_RESET_EMAIL_ADDRESS_LIMIT
        email_service = MagicMock()
        with patch(
            "fleetmule_core.integrations.email.get_email_service",
            return_value=email_service,
        ):
            for i in range(ceiling + 3):
                await _forgot(client, test_user.email, f"198.51.100.{i}")

        assert email_service.send_notification_email.call_count == ceiling

    async def test_requests_a_caller_cap_refused_do_not_use_the_ceiling(
        self, client: AsyncClient, test_user: User
    ):
        cap = get_settings().PASSWORD_RESET_EMAIL_LIMIT
        ceiling = get_settings().PASSWORD_RESET_EMAIL_ADDRESS_LIMIT
        email_service = MagicMock()
        with patch(
            "fleetmule_core.integrations.email.get_email_service",
            return_value=email_service,
        ):
            for _ in range(ceiling + 5):
                await _forgot(client, test_user.email, "198.51.100.9")
            await _forgot(client, test_user.email, "203.0.113.4")

        assert email_service.send_notification_email.call_count == cap + 1


# ---------------------------------------------------------------------------
# Limits sized for the shared count
# ---------------------------------------------------------------------------

# Peak requests per minute from one client address over the 14 days to
# 2026-10-08 (access log, answered 200). The limit is now one count across all
# tasks, so it must clear these.
_TELEGRAM_PEAK = 41
_UPLOAD_PEAK = 65
_PREVIEW_PEAK = 19


def _per_minute(limit: str) -> int:
    count, per = limit.split(";")[0].split("/")
    assert per == "minute"
    return int(count)


class TestLimitsClearObservedTraffic:
    def test_settings_clear_the_observed_peaks(self):
        s = get_settings()
        assert _per_minute(s.WEBHOOK_RATE_LIMIT_TELEGRAM) > _TELEGRAM_PEAK
        assert _per_minute(s.PUBLIC_RATE_LIMIT_UPLOAD) > _UPLOAD_PEAK
        assert _per_minute(s.PUBLIC_RATE_LIMIT_PREVIEW) > _PREVIEW_PEAK

    async def test_the_telegram_webhook_takes_a_peak_minute(self, client: AsyncClient):
        with patch("src.api.v1.endpoints.uc_webhook_telegram.celery_app"):
            statuses = [
                (
                    await client.post(
                        "/api/v1/unifiedchat/webhooks/telegram",
                        json={},
                        headers=_from("91.108.5.74"),
                    )
                ).status_code
                for _ in range(_TELEGRAM_PEAK + 5)
            ]

        assert 429 not in statuses
        assert set(statuses) == {200}

    async def test_uploads_take_a_peak_minute(self, client: AsyncClient):
        statuses = [
            (
                await client.put(
                    "/api/v1/public/uploads/no-such-link",
                    content=b"x",
                    headers=_from("203.0.113.90"),
                )
            ).status_code
            for _ in range(_UPLOAD_PEAK + 5)
        ]

        assert 429 not in statuses

    async def test_the_preview_render_takes_a_peak_minute(self, client: AsyncClient):
        statuses = [
            (
                await client.post(
                    "/api/v1/public/sign/"
                    "00000000-0000-0000-0000-000000000000/no-such-token/preview-pdf",
                    json={},
                    headers=_from("203.0.113.91"),
                )
            ).status_code
            for _ in range(_PREVIEW_PEAK + 3)
        ]

        assert 429 not in statuses

    async def test_the_submit_limit_is_left_where_it_was(self):
        assert get_settings().PUBLIC_RATE_LIMIT_SUBMIT == "10/minute"
        assert get_settings().WEBHOOK_RATE_LIMIT == "30/minute"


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
