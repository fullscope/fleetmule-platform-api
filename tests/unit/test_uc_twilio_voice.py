"""Unit tests for the uc_twilio_voice access-token endpoint."""

from __future__ import annotations

from unittest.mock import AsyncMock, MagicMock, patch

from fastapi import FastAPI
from fastapi.testclient import TestClient
from pydantic import SecretStr

from src.api.v1.endpoints import uc_twilio_voice

_MODULE = "src.api.v1.endpoints.uc_twilio_voice"


# ---------------------------------------------------------------------------
# Helpers
# ---------------------------------------------------------------------------


def _build_app() -> FastAPI:
    app = FastAPI()
    app.include_router(uc_twilio_voice.router, prefix="/voice")

    from src.api.deps import get_uc_redis

    async def _fake_redis():
        return AsyncMock()

    app.dependency_overrides[get_uc_redis] = _fake_redis
    return app


def _mock_user(user_id: int = 1) -> MagicMock:
    user = MagicMock()
    user.id = user_id
    user.is_active = True
    return user


def _mock_settings(
    account_sid: str = "ACtest",
    api_key_sid: str = "SKtest",
    api_key_secret: str = "secret123",
) -> MagicMock:
    s = MagicMock()
    s.unifiedchat.twilio.account_sid = account_sid
    s.unifiedchat.twilio.api_key_sid = api_key_sid
    s.unifiedchat.twilio.api_key_secret = SecretStr(api_key_secret)
    return s


def _mock_inbox(twiml_app_sid: str | None = "AP_test_sid", inbox_id: int = 7):
    inbox = MagicMock()
    inbox.id = inbox_id
    inbox.twiml_app_sid = twiml_app_sid
    inbox.type = "primary"
    return inbox


def _override_auth(app: FastAPI, user: MagicMock):
    """Override the get_current_active_user dependency to return our mock user."""
    from src.api.deps import get_current_active_user

    async def _fake_user():
        return user

    app.dependency_overrides[get_current_active_user] = _fake_user


def _override_db(app: FastAPI, db: AsyncMock | None = None):
    """Override get_db to yield a mock db."""
    from src.api.deps import get_db

    _db = db or AsyncMock()

    async def _fake_db():
        yield _db

    app.dependency_overrides[get_db] = _fake_db


# ---------------------------------------------------------------------------
# Tests
# ---------------------------------------------------------------------------


class TestMintVoiceToken:
    """Tests for POST /voice/token."""

    def test_missing_twilio_config_returns_503(self):
        """When any Twilio credential is empty, return 503."""
        app = _build_app()
        user = _mock_user()
        _override_auth(app, user)
        _override_db(app)

        settings = _mock_settings(account_sid="", api_key_sid="SKtest")
        with patch(f"{_MODULE}.settings", settings):
            client = TestClient(app, raise_server_exceptions=False)
            resp = client.post("/voice/token", json={"carrier_id": None})

        assert resp.status_code == 503
        assert "not configured" in resp.json()["detail"]

    def test_missing_api_key_secret_returns_503(self):
        """When api_key_secret is empty, return 503."""
        app = _build_app()
        user = _mock_user()
        _override_auth(app, user)
        _override_db(app)

        settings = _mock_settings(api_key_secret="")
        with patch(f"{_MODULE}.settings", settings):
            client = TestClient(app, raise_server_exceptions=False)
            resp = client.post("/voice/token", json={})

        assert resp.status_code == 503

    def test_inbox_without_twiml_app_sid_returns_503(self):
        """When the resolved inbox has no twiml_app_sid, return 503."""
        app = _build_app()
        user = _mock_user()
        _override_auth(app, user)
        _override_db(app)

        settings = _mock_settings()
        inbox = _mock_inbox(twiml_app_sid=None, inbox_id=42)

        with (
            patch(f"{_MODULE}.settings", settings),
            patch(
                f"{_MODULE}.resolve_inbox_for_user",
                new_callable=AsyncMock,
                return_value=inbox,
            ),
        ):
            client = TestClient(app, raise_server_exceptions=False)
            resp = client.post("/voice/token", json={"carrier_id": 10})

        assert resp.status_code == 503
        assert "Inbox 42" in resp.json()["detail"]
        assert "not provisioned" in resp.json()["detail"]

    def test_successful_token_mint(self):
        """Happy path: returns token, identity, and ttl."""
        app = _build_app()
        user = _mock_user(user_id=5)
        _override_auth(app, user)
        _override_db(app)

        settings = _mock_settings()
        inbox = _mock_inbox(twiml_app_sid="AP_real_sid")

        mock_token = MagicMock()
        mock_token.to_jwt.return_value = "fake-jwt-token"

        with (
            patch(f"{_MODULE}.settings", settings),
            patch(
                f"{_MODULE}.resolve_inbox_for_user",
                new_callable=AsyncMock,
                return_value=inbox,
            ),
            patch(f"{_MODULE}.AccessToken", return_value=mock_token),
            patch(f"{_MODULE}.VoiceGrant") as mock_grant_cls,
        ):
            client = TestClient(app)
            resp = client.post("/voice/token", json={"carrier_id": 10})

        assert resp.status_code == 200
        data = resp.json()
        assert data["token"] == "fake-jwt-token"
        assert data["identity"].startswith("operator-5-")
        assert data["ttl"] == 3600

        # Verify VoiceGrant was created with correct params
        mock_grant_cls.assert_called_once_with(
            incoming_allow=True,
            outgoing_application_sid="AP_real_sid",
        )
        mock_token.add_grant.assert_called_once()

    def test_token_mint_without_body(self):
        """When no request body is sent, carrier_id defaults to None."""
        app = _build_app()
        user = _mock_user()
        _override_auth(app, user)
        _override_db(app)

        settings = _mock_settings()
        inbox = _mock_inbox()

        mock_token = MagicMock()
        mock_token.to_jwt.return_value = "jwt-no-body"

        with (
            patch(f"{_MODULE}.settings", settings),
            patch(
                f"{_MODULE}.resolve_inbox_for_user",
                new_callable=AsyncMock,
                return_value=inbox,
            ) as mock_resolve,
            patch(f"{_MODULE}.AccessToken", return_value=mock_token),
            patch(f"{_MODULE}.VoiceGrant"),
        ):
            client = TestClient(app)
            # Send empty JSON body (body defaults to None for carrier_id)
            resp = client.post("/voice/token")

        assert resp.status_code == 200
        # resolve_inbox_for_user should be called with carrier_id=None
        mock_resolve.assert_called_once()
        call_kwargs = mock_resolve.call_args
        assert call_kwargs.kwargs.get("carrier_id") is None or (
            len(call_kwargs.args) >= 3 and call_kwargs.args[2] is None
        )

    def test_token_mint_with_carrier_id(self):
        """When carrier_id is provided, it's passed to resolve_inbox_for_user."""
        app = _build_app()
        user = _mock_user()
        _override_auth(app, user)
        _override_db(app)

        settings = _mock_settings()
        inbox = _mock_inbox()

        mock_token = MagicMock()
        mock_token.to_jwt.return_value = "jwt-with-carrier"

        with (
            patch(f"{_MODULE}.settings", settings),
            patch(
                f"{_MODULE}.resolve_inbox_for_user",
                new_callable=AsyncMock,
                return_value=inbox,
            ) as mock_resolve,
            patch(f"{_MODULE}.AccessToken", return_value=mock_token),
            patch(f"{_MODULE}.VoiceGrant"),
        ):
            client = TestClient(app)
            resp = client.post("/voice/token", json={"carrier_id": 42})

        assert resp.status_code == 200
        mock_resolve.assert_called_once()
        _, kwargs = mock_resolve.call_args
        assert kwargs["carrier_id"] == 42

    def test_access_token_created_with_correct_params(self):
        """Verify AccessToken is initialized with account SID, key, secret."""
        app = _build_app()
        user = _mock_user()
        _override_auth(app, user)
        _override_db(app)

        settings = _mock_settings(
            account_sid="ACabc",
            api_key_sid="SKxyz",
            api_key_secret="s3cret",
        )
        inbox = _mock_inbox()

        mock_token = MagicMock()
        mock_token.to_jwt.return_value = "jwt"

        with (
            patch(f"{_MODULE}.settings", settings),
            patch(
                f"{_MODULE}.resolve_inbox_for_user",
                new_callable=AsyncMock,
                return_value=inbox,
            ),
            patch(f"{_MODULE}.AccessToken", return_value=mock_token) as mock_at,
            patch(f"{_MODULE}.VoiceGrant"),
        ):
            client = TestClient(app)
            resp = client.post("/voice/token", json={})

        assert resp.status_code == 200
        mock_at.assert_called_once()
        args, kwargs = mock_at.call_args
        assert args == ("ACabc", "SKxyz", "s3cret")
        assert kwargs["ttl"] == 3600
        assert kwargs["identity"].startswith("operator-1-")

    def test_all_twilio_fields_empty_returns_503(self):
        """When all three Twilio fields are empty strings, return 503."""
        app = _build_app()
        user = _mock_user()
        _override_auth(app, user)
        _override_db(app)

        settings = _mock_settings(account_sid="", api_key_sid="", api_key_secret="")
        with patch(f"{_MODULE}.settings", settings):
            client = TestClient(app, raise_server_exceptions=False)
            resp = client.post("/voice/token", json={})

        assert resp.status_code == 503

    def test_resolve_inbox_error_propagates(self):
        """If resolve_inbox_for_user raises, the error propagates as 500."""
        app = _build_app()
        user = _mock_user()
        _override_auth(app, user)
        _override_db(app)

        settings = _mock_settings()

        with (
            patch(f"{_MODULE}.settings", settings),
            patch(
                f"{_MODULE}.resolve_inbox_for_user",
                new_callable=AsyncMock,
                side_effect=ValueError("no inbox found"),
            ),
        ):
            client = TestClient(app, raise_server_exceptions=False)
            resp = client.post("/voice/token", json={"carrier_id": 1})

        assert resp.status_code == 500
