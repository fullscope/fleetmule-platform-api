"""Integration tests for the Twilio Voice SDK token + presence endpoints.

Covers:
  1. Admin user with valid Twilio creds + inbox with TwiML App SID → 200 with token.
  2. Missing Twilio credentials → 503.
  3. Inbox with no TwiML App SID → 503.
  4. Unauthenticated request → 401.
  5. carrier_id passed in body → resolve_inbox_for_user called with that carrier_id.
  6. Identity reuse when caller passes their own identity.
  7. Heartbeat / offline identity-ownership enforcement.
"""

from __future__ import annotations

from unittest.mock import AsyncMock, MagicMock, patch

import pytest
from fleetmule_core.models.user import User
from httpx import AsyncClient
from pydantic import SecretStr
from sqlmodel.ext.asyncio.session import AsyncSession

from src.api.deps import get_uc_redis
from src.main import app

URL = "/api/v1/unifiedchat/voice/token"
HEARTBEAT_URL = "/api/v1/unifiedchat/voice/heartbeat"
OFFLINE_URL = "/api/v1/unifiedchat/voice/offline"

_PATCH_SETTINGS = "src.api.v1.endpoints.uc_twilio_voice.settings"
_PATCH_RESOLVER = "src.api.v1.endpoints.uc_twilio_voice.resolve_inbox_for_user"


@pytest.fixture
def fake_redis():
    """Stub async Redis that records calls and survives zadd/zrem/zrangebyscore."""
    redis = AsyncMock()
    redis.zadd = AsyncMock(return_value=1)
    redis.zrem = AsyncMock(return_value=1)
    redis.zrangebyscore = AsyncMock(return_value=[])
    redis.zremrangebyscore = AsyncMock(return_value=0)

    async def _override():
        return redis

    app.dependency_overrides[get_uc_redis] = _override
    try:
        yield redis
    finally:
        app.dependency_overrides.pop(get_uc_redis, None)


def _mock_settings(
    account_sid: str = "ACtest",
    api_key_sid: str = "SKtest",
    api_key_secret: str = "secret",
) -> MagicMock:
    """Return a settings mock with unifiedchat.twilio fields pre-populated."""
    mock = MagicMock()
    mock.unifiedchat.twilio.account_sid = account_sid
    mock.unifiedchat.twilio.api_key_sid = api_key_sid
    mock.unifiedchat.twilio.api_key_secret = SecretStr(api_key_secret)
    return mock


def _mock_inbox(twiml_app_sid: str | None = "AP123") -> MagicMock:
    """Return a minimal inbox mock."""
    inbox = MagicMock()
    inbox.id = 1
    inbox.type = "primary"
    inbox.twiml_app_sid = twiml_app_sid
    return inbox


class TestMintVoiceToken:
    """POST /api/v1/twilio/voice-token"""

    async def test_mint_voice_token_success_for_admin(
        self,
        client: AsyncClient,
        db: AsyncSession,
        admin_user: User,
        admin_token: str,
        fake_redis,
    ):
        """Admin user with valid Twilio creds and provisioned inbox → 200 with
        a per-session identity + presence registered in Redis."""
        with (
            patch(_PATCH_SETTINGS, _mock_settings()),
            patch(_PATCH_RESOLVER, new=AsyncMock(return_value=_mock_inbox("AP123"))),
        ):
            resp = await client.post(
                URL,
                headers={"Authorization": f"Bearer {admin_token}"},
            )

        assert resp.status_code == 200
        data = resp.json()
        assert "token" in data
        assert isinstance(data["token"], str)
        assert len(data["token"]) > 0
        assert data["identity"].startswith(f"operator-{admin_user.id}-")
        assert data["ttl"] == 3600
        # Presence was registered on mint.
        fake_redis.zadd.assert_called_once()

    async def test_mint_voice_token_twilio_not_configured_returns_503(
        self,
        client: AsyncClient,
        db: AsyncSession,
        admin_user: User,
        admin_token: str,
        fake_redis,
    ):
        """Empty Twilio credentials → 503 Service Unavailable."""
        with patch(
            _PATCH_SETTINGS,
            _mock_settings(account_sid="", api_key_sid="", api_key_secret=""),
        ):
            resp = await client.post(
                URL,
                headers={"Authorization": f"Bearer {admin_token}"},
            )

        assert resp.status_code == 503
        assert "not configured" in resp.json()["detail"].lower()

    async def test_mint_voice_token_inbox_no_twiml_app_returns_503(
        self,
        client: AsyncClient,
        db: AsyncSession,
        admin_user: User,
        admin_token: str,
        fake_redis,
    ):
        """Inbox with twiml_app_sid=None → 503 Service Unavailable."""
        with (
            patch(_PATCH_SETTINGS, _mock_settings()),
            patch(
                _PATCH_RESOLVER,
                new=AsyncMock(return_value=_mock_inbox(twiml_app_sid=None)),
            ),
        ):
            resp = await client.post(
                URL,
                headers={"Authorization": f"Bearer {admin_token}"},
            )

        assert resp.status_code == 503
        detail = resp.json()["detail"]
        assert (
            "no twiml app sid" in detail.lower() or "not provisioned" in detail.lower()
        )

    async def test_mint_voice_token_requires_auth(
        self,
        client: AsyncClient,
        db: AsyncSession,
    ):
        """No Authorization header → 401 Unauthorized."""
        resp = await client.post(URL)

        assert resp.status_code == 401

    async def test_mint_voice_token_with_carrier_id(
        self,
        client: AsyncClient,
        db: AsyncSession,
        admin_user: User,
        admin_token: str,
        fake_redis,
    ):
        """carrier_id in request body is forwarded to resolve_inbox_for_user."""
        mock_resolver = AsyncMock(return_value=_mock_inbox("AP456"))

        with (
            patch(_PATCH_SETTINGS, _mock_settings()),
            patch(_PATCH_RESOLVER, new=mock_resolver),
        ):
            resp = await client.post(
                URL,
                json={"carrier_id": 123},
                headers={"Authorization": f"Bearer {admin_token}"},
            )

        assert resp.status_code == 200

        # Verify resolve_inbox_for_user was called with the supplied carrier_id.
        mock_resolver.assert_called_once()
        _db_arg, _user_arg = mock_resolver.call_args.args
        assert mock_resolver.call_args.kwargs.get("carrier_id") == 123

    async def test_mint_voice_token_reuses_identity_on_refresh(
        self,
        client: AsyncClient,
        db: AsyncSession,
        admin_user: User,
        admin_token: str,
        fake_redis,
    ):
        """When the caller passes an identity belonging to them, the server
        reuses it so hourly token refreshes don't rotate the presence entry."""
        with (
            patch(_PATCH_SETTINGS, _mock_settings()),
            patch(_PATCH_RESOLVER, new=AsyncMock(return_value=_mock_inbox("AP123"))),
        ):
            existing = f"operator-{admin_user.id}-deadbeef"
            resp = await client.post(
                URL,
                json={"identity": existing},
                headers={"Authorization": f"Bearer {admin_token}"},
            )

        assert resp.status_code == 200
        assert resp.json()["identity"] == existing

    async def test_mint_voice_token_rejects_foreign_identity(
        self,
        client: AsyncClient,
        db: AsyncSession,
        admin_user: User,
        admin_token: str,
        fake_redis,
    ):
        """An identity belonging to a different user is ignored (new one issued)."""
        with (
            patch(_PATCH_SETTINGS, _mock_settings()),
            patch(_PATCH_RESOLVER, new=AsyncMock(return_value=_mock_inbox("AP123"))),
        ):
            foreign = f"operator-{admin_user.id + 999}-feedface"
            resp = await client.post(
                URL,
                json={"identity": foreign},
                headers={"Authorization": f"Bearer {admin_token}"},
            )

        assert resp.status_code == 200
        # Server generated a fresh identity prefixed for the caller, not the foreign one.
        assert resp.json()["identity"] != foreign
        assert resp.json()["identity"].startswith(f"operator-{admin_user.id}-")


class TestVoicePresence:
    """Heartbeat / offline — presence endpoints backing the <Dial> fan-out."""

    async def test_heartbeat_rejects_foreign_identity(
        self,
        client: AsyncClient,
        admin_user: User,
        admin_token: str,
        fake_redis,
    ):
        foreign = f"operator-{admin_user.id + 1}-aabbccdd"
        resp = await client.post(
            HEARTBEAT_URL,
            json={"identity": foreign},
            headers={"Authorization": f"Bearer {admin_token}"},
        )
        assert resp.status_code == 403
        fake_redis.zadd.assert_not_called()

    async def test_heartbeat_accepts_own_identity(
        self,
        client: AsyncClient,
        admin_user: User,
        admin_token: str,
        fake_redis,
    ):
        own = f"operator-{admin_user.id}-aabbccdd"
        resp = await client.post(
            HEARTBEAT_URL,
            json={"identity": own},
            headers={"Authorization": f"Bearer {admin_token}"},
        )
        assert resp.status_code == 200
        fake_redis.zadd.assert_called_once()

    async def test_offline_rejects_foreign_identity(
        self,
        client: AsyncClient,
        admin_user: User,
        admin_token: str,
        fake_redis,
    ):
        foreign = f"operator-{admin_user.id + 1}-aabbccdd"
        resp = await client.post(
            OFFLINE_URL,
            json={"identity": foreign},
            headers={"Authorization": f"Bearer {admin_token}"},
        )
        assert resp.status_code == 403
        fake_redis.zrem.assert_not_called()

    async def test_offline_accepts_own_identity(
        self,
        client: AsyncClient,
        admin_user: User,
        admin_token: str,
        fake_redis,
    ):
        own = f"operator-{admin_user.id}-aabbccdd"
        resp = await client.post(
            OFFLINE_URL,
            json={"identity": own},
            headers={"Authorization": f"Bearer {admin_token}"},
        )
        assert resp.status_code == 200
        fake_redis.zrem.assert_called_once()
