"""Unit tests for the Google connector token service.

All Google HTTP traffic is faked at the httpx boundary. DB comes from the
shared conftest session; each test clears the module's in-process token
cache so cache state can never leak between tests.
"""

from datetime import UTC, datetime, timedelta
from unittest.mock import AsyncMock, patch

import jwt as pyjwt
import pytest
from fleetmule_core.models.user import User
from fleetmule_core.models.user_connection import (
    ConnectionStatus,
    ConnectorProvider,
)
from fleetmule_core.services import user_connection_service

from src.core.security import get_password_hash
from src.services import connector_token_service

pytestmark = pytest.mark.asyncio


@pytest.fixture(autouse=True)
def _clear_token_cache():
    connector_token_service._token_cache.clear()
    yield
    connector_token_service._token_cache.clear()


class _FakeResponse:
    def __init__(self, status_code: int, payload: dict | None = None, text: str = ""):
        self.status_code = status_code
        self._payload = payload or {}
        self.text = text or str(payload)

    def json(self) -> dict:
        return self._payload


def _patch_google_post(response: _FakeResponse):
    """Patch httpx.AsyncClient.post inside the service module."""
    return patch(
        "src.services.connector_token_service.httpx.AsyncClient.post",
        new=AsyncMock(return_value=response),
    )


async def _user_with_connection(db) -> User:
    user = User(
        email="cal@example.com",
        first_name="Cal",
        last_name="User",
        hashed_password=get_password_hash("pw"),
        is_active=True,
    )
    await user.save(db)
    await user_connection_service.upsert_connection(
        db,
        user.id,
        ConnectorProvider.google_calendar,
        refresh_token="1//refresh",
        granted_scopes="cal-scope",
    )
    return user


# ── state token ──────────────────────────────────────────────────────────────


async def test_state_token_round_trip():
    token = connector_token_service.create_state_token(42)
    decoded = connector_token_service.decode_state_token(token)
    assert decoded.user_id == 42
    assert decoded.return_to == "settings"


async def test_state_token_round_trip_carries_return_to():
    token = connector_token_service.create_state_token(42, return_to="onboarding")
    decoded = connector_token_service.decode_state_token(token)
    assert decoded.user_id == 42
    assert decoded.return_to == "onboarding"


async def test_state_token_rejects_other_token_types():
    from src.core.security import create_access_token

    with pytest.raises(pyjwt.InvalidTokenError):
        connector_token_service.decode_state_token(
            create_access_token(token_version=0, subject=42)
        )


async def test_state_token_missing_return_to_claim_falls_back_to_settings():
    """State tokens minted before the return_to claim existed (in-flight
    OAuth round-trips at deploy time) must keep working."""
    from src.settings import get_settings

    settings = get_settings()
    secret = settings.SECRET_KEY
    if hasattr(secret, "get_secret_value"):
        secret = secret.get_secret_value()
    legacy_payload = {
        "exp": datetime.now(UTC) + timedelta(seconds=600),
        "sub": "42",
        "type": "connector_oauth_state",
    }
    legacy_token = pyjwt.encode(legacy_payload, secret, algorithm=settings.ALGORITHM)

    decoded = connector_token_service.decode_state_token(legacy_token)
    assert decoded.user_id == 42
    assert decoded.return_to == "settings"


async def test_state_token_malicious_return_to_claim_falls_back_to_settings():
    """A forged/unknown return_to claim (e.g. an absolute URL) must never
    reach the redirect builder — it collapses to the safe default."""
    from src.settings import get_settings

    settings = get_settings()
    secret = settings.SECRET_KEY
    if hasattr(secret, "get_secret_value"):
        secret = secret.get_secret_value()
    forged_payload = {
        "exp": datetime.now(UTC) + timedelta(seconds=600),
        "sub": "42",
        "type": "connector_oauth_state",
        "return_to": "https://evil.example.com/phish",
    }
    forged_token = pyjwt.encode(forged_payload, secret, algorithm=settings.ALGORITHM)

    decoded = connector_token_service.decode_state_token(forged_token)
    assert decoded.user_id == 42
    assert decoded.return_to == "settings"


# ── authorize url ────────────────────────────────────────────────────────────


async def test_authorize_url_carries_offline_consent_and_scopes():
    url = connector_token_service.build_authorize_url(
        7, ConnectorProvider.google_calendar
    )
    assert "access_type=offline" in url
    assert "prompt=consent" in url
    for scope in connector_token_service.provider_scopes(
        ConnectorProvider.google_calendar
    ):
        assert scope.rsplit("/", 1)[-1] in url


# ── get_access_token ─────────────────────────────────────────────────────────


async def test_refresh_returns_and_caches_token(db):
    user = await _user_with_connection(db)
    ok = _FakeResponse(200, {"access_token": "ya29.minted", "expires_in": 3600})

    with _patch_google_post(ok) as post_mock:
        first = await connector_token_service.get_access_token(
            db, user.id, ConnectorProvider.google_calendar
        )
        second = await connector_token_service.get_access_token(
            db, user.id, ConnectorProvider.google_calendar
        )

    assert first == "ya29.minted"
    assert second == "ya29.minted"
    post_mock.assert_awaited_once()  # second call served from cache


async def test_no_connection_returns_none_without_http(db):
    user = User(
        email="nocal@example.com",
        first_name="No",
        last_name="Cal",
        hashed_password=get_password_hash("pw"),
        is_active=True,
    )
    await user.save(db)

    with _patch_google_post(_FakeResponse(200, {})) as post_mock:
        token = await connector_token_service.get_access_token(
            db, user.id, ConnectorProvider.google_calendar
        )

    assert token is None
    post_mock.assert_not_awaited()


async def test_invalid_grant_marks_connection_error(db):
    user = await _user_with_connection(db)
    dead = _FakeResponse(
        400, {"error": "invalid_grant"}, text='{"error": "invalid_grant"}'
    )

    with _patch_google_post(dead):
        token = await connector_token_service.get_access_token(
            db, user.id, ConnectorProvider.google_calendar
        )

    assert token is None
    connection = await user_connection_service.get_connection(
        db, user.id, ConnectorProvider.google_calendar
    )
    assert connection.status == ConnectionStatus.error
    assert "invalid_grant" in connection.last_error


async def test_transient_google_error_keeps_connection_active(db):
    user = await _user_with_connection(db)
    outage = _FakeResponse(503, {}, text="upstream unavailable")

    with _patch_google_post(outage):
        token = await connector_token_service.get_access_token(
            db, user.id, ConnectorProvider.google_calendar
        )

    assert token is None
    connection = await user_connection_service.get_connection(
        db, user.id, ConnectorProvider.google_calendar
    )
    assert connection.status == ConnectionStatus.active


# ── exchange_code ────────────────────────────────────────────────────────────


async def test_exchange_code_requires_refresh_token(db):
    no_refresh = _FakeResponse(200, {"access_token": "ya29.x"})

    with _patch_google_post(no_refresh):
        with pytest.raises(connector_token_service.ConnectorOAuthError):
            await connector_token_service.exchange_code(
                "code", ConnectorProvider.google_calendar
            )


async def test_exchange_code_raises_on_rejection(db):
    rejected = _FakeResponse(400, {"error": "invalid_code"})

    with _patch_google_post(rejected):
        with pytest.raises(connector_token_service.ConnectorOAuthError):
            await connector_token_service.exchange_code(
                "bad-code", ConnectorProvider.google_calendar
            )


# ── multi-provider registry ──────────────────────────────────────────────────


@pytest.mark.parametrize("provider", list(connector_token_service.PROVIDER_SCOPES))
async def test_every_provider_requests_only_read_scopes(provider):
    """A write scope reaching this table would silently undo the read-only
    guarantee for that product — the agent-side allowlist would be the only
    thing left standing."""
    scopes = connector_token_service.provider_scopes(provider)
    assert scopes, provider
    for scope in scopes:
        leaf = scope.rsplit("/", 1)[-1]
        assert (
            leaf.endswith(".readonly")
            or leaf.endswith(".freebusy")
            or leaf == "userinfo.email"
        ), f"{provider.value} requests non-read scope {scope}"


@pytest.mark.parametrize("provider", list(connector_token_service.PROVIDER_SCOPES))
async def test_every_provider_has_a_distinct_slug_and_redirect(provider):
    slug = connector_token_service.provider_slug(provider)
    assert "_" not in slug
    assert connector_token_service.PROVIDER_SLUGS[slug] is provider
    assert connector_token_service.redirect_uri(provider).endswith(
        f"/connections/{slug}/callback"
    )


async def test_token_cache_is_keyed_per_provider(db):
    """Two products connected by the same user must not share a cached token
    — handing Drive's token to Gmail would fail closed at best and leak
    across products at worst."""
    user = await _user_with_connection(db)
    await user_connection_service.upsert_connection(
        db,
        user.id,
        ConnectorProvider.google_drive,
        refresh_token="1//drive-refresh",
        granted_scopes="drive-scope",
    )

    calls: list[str] = []

    class _Resp:
        status_code = 200
        text = ""

        def __init__(self, token: str):
            self._token = token

        def json(self):
            return {"access_token": self._token, "expires_in": 3600}

    async def fake_post(self, url, data=None, **kwargs):
        calls.append(data["refresh_token"])
        return _Resp(
            "cal-tok" if data["refresh_token"] == "1//refresh" else "drive-tok"
        )

    with patch(
        "src.services.connector_token_service.httpx.AsyncClient.post", new=fake_post
    ):
        cal = await connector_token_service.get_access_token(
            db, user.id, ConnectorProvider.google_calendar
        )
        drive = await connector_token_service.get_access_token(
            db, user.id, ConnectorProvider.google_drive
        )

    assert cal == "cal-tok"
    assert drive == "drive-tok"
    assert calls == ["1//refresh", "1//drive-refresh"]
