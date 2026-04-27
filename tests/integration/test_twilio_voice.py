"""Integration tests for the Twilio Voice SDK token endpoint.

Endpoint: POST /api/v1/twilio/voice-token

Covers:
  1. Admin user with valid Twilio creds + inbox with TwiML App SID → 200 with token.
  2. Missing Twilio credentials → 503.
  3. Inbox with no TwiML App SID → 503.
  4. Unauthenticated request → 401.
  5. carrier_id passed in body → resolve_inbox_for_user called with that carrier_id.
"""

from __future__ import annotations

from unittest.mock import AsyncMock, MagicMock, patch

import pytest
from fleetmule_core.models.user import User
from httpx import AsyncClient
from pydantic import SecretStr
from sqlmodel.ext.asyncio.session import AsyncSession

URL = "/api/v1/unifiedchat/voice/token"

_PATCH_SETTINGS = "src.api.v1.endpoints.uc_twilio_voice.settings"
_PATCH_RESOLVER = "src.api.v1.endpoints.uc_twilio_voice.resolve_inbox_for_user"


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
    ):
        """Admin user with valid Twilio creds and provisioned inbox → 200 with token."""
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
        assert data["identity"] == "fleetmule-operator"
        assert data["ttl"] == 3600

    async def test_mint_voice_token_twilio_not_configured_returns_503(
        self,
        client: AsyncClient,
        db: AsyncSession,
        admin_user: User,
        admin_token: str,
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
