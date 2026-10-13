"""Integration tests for the per-user Google Calendar connection endpoints.

Google's OAuth endpoints are always mocked at the service boundary
(``exchange_code`` / ``get_access_token`` / ``revoke_refresh_token``) — these
tests exercise routing, auth, state handling, persistence, and the redirect
contract of the callback, not Google itself.
"""

from unittest.mock import AsyncMock, patch

import pytest
from fleetmule_core.models.user_connection import (
    ConnectionStatus,
    ConnectorProvider,
)
from fleetmule_core.services import user_connection_service

from src.services import connector_token_service

pytestmark = pytest.mark.asyncio


def _auth(token: str) -> dict[str, str]:
    return {"Authorization": f"Bearer {token}"}


async def _connect(db, user_id: int) -> None:
    await user_connection_service.upsert_connection(
        db,
        user_id,
        ConnectorProvider.google_calendar,
        refresh_token="1//refresh",
        granted_scopes="cal-scope",
        external_account_email="mike@gmail.com",
    )


# ── list ─────────────────────────────────────────────────────────────────────


async def test_list_connections_empty(client, test_user, test_token):
    response = await client.get(
        "/api/v1/users/me/connections", headers=_auth(test_token)
    )
    assert response.status_code == 200
    assert response.json() == []


async def test_list_connections_requires_auth(client):
    response = await client.get("/api/v1/users/me/connections")
    assert response.status_code == 401


async def test_list_connections_shows_connection_without_tokens(
    client, db, test_user, test_token
):
    await _connect(db, test_user.id)

    response = await client.get(
        "/api/v1/users/me/connections", headers=_auth(test_token)
    )

    assert response.status_code == 200
    [row] = response.json()
    assert row["provider"] == "google_calendar"
    assert row["status"] == "active"
    assert row["external_account_email"] == "mike@gmail.com"
    # The refresh token must never serialize out in any shape.
    assert "refresh" not in str(row)


async def test_connections_are_per_user(client, db, test_user, admin_user, admin_token):
    await _connect(db, test_user.id)

    response = await client.get(
        "/api/v1/users/me/connections", headers=_auth(admin_token)
    )

    assert response.status_code == 200
    assert response.json() == []


# ── authorize ────────────────────────────────────────────────────────────────


async def test_authorize_returns_google_consent_url(
    client, test_user, test_token, monkeypatch
):
    from pydantic import SecretStr

    from src.settings import get_settings

    settings = get_settings()
    monkeypatch.setattr(settings, "GOOGLE_CLIENT_ID", "fake-client-id")
    monkeypatch.setattr(settings, "GOOGLE_CLIENT_SECRET", SecretStr("fake-secret"))

    response = await client.post(
        "/api/v1/users/me/connections/google-calendar/authorize",
        headers=_auth(test_token),
    )

    assert response.status_code == 200
    url = response.json()["authorize_url"]
    assert url.startswith("https://accounts.google.com/o/oauth2/v2/auth?")
    assert "calendar.events.readonly" in url
    assert "access_type=offline" in url
    assert "prompt=consent" in url
    assert "state=" in url


# ── callback ─────────────────────────────────────────────────────────────────


async def test_callback_happy_path_stores_connection(client, db, test_user):
    state = connector_token_service.create_state_token(test_user.id)
    fake_tokens = {
        "refresh_token": "1//new-refresh",
        "access_token": "ya29.x",
        "expires_in": 3600,
        "scope": "cal-scope",
        "id_token": None,
    }

    with patch.object(
        connector_token_service,
        "exchange_code",
        new=AsyncMock(return_value=fake_tokens),
    ):
        response = await client.get(
            "/api/v1/connections/google-calendar/callback",
            params={"state": state, "code": "auth-code"},
            follow_redirects=False,
        )

    assert response.status_code == 302
    assert "connected=google_calendar" in response.headers["location"]

    connection = await user_connection_service.get_connection(
        db, test_user.id, ConnectorProvider.google_calendar
    )
    assert connection is not None
    assert connection.status == ConnectionStatus.active
    assert connection.refresh_token_decrypted == "1//new-refresh"


async def test_callback_consent_denied_redirects_with_error(client):
    response = await client.get(
        "/api/v1/connections/google-calendar/callback",
        params={"error": "access_denied"},
        follow_redirects=False,
    )
    assert response.status_code == 302
    assert "connect_error=consent_denied" in response.headers["location"]


async def test_callback_bad_state_redirects_with_error(client, db):
    response = await client.get(
        "/api/v1/connections/google-calendar/callback",
        params={"state": "not-a-jwt", "code": "auth-code"},
        follow_redirects=False,
    )
    assert response.status_code == 302
    assert "connect_error=expired_state" in response.headers["location"]


async def test_callback_rejects_access_token_as_state(
    client, db, test_user, test_token
):
    """A regular access JWT must not pass as consent state — different type."""
    response = await client.get(
        "/api/v1/connections/google-calendar/callback",
        params={"state": test_token, "code": "auth-code"},
        follow_redirects=False,
    )
    assert response.status_code == 302
    assert "connect_error=expired_state" in response.headers["location"]


# ── token mint ───────────────────────────────────────────────────────────────


async def test_token_endpoint_returns_access_token(client, db, test_user, test_token):
    await _connect(db, test_user.id)

    with patch.object(
        connector_token_service,
        "get_access_token",
        new=AsyncMock(return_value="ya29.fresh"),
    ):
        response = await client.get(
            "/api/v1/users/me/connections/google-calendar/token",
            headers=_auth(test_token),
        )

    assert response.status_code == 200
    assert response.json() == {"access_token": "ya29.fresh"}


async def test_token_endpoint_404_when_not_connected(client, test_user, test_token):
    with patch.object(
        connector_token_service,
        "get_access_token",
        new=AsyncMock(return_value=None),
    ):
        response = await client.get(
            "/api/v1/users/me/connections/google-calendar/token",
            headers=_auth(test_token),
        )

    assert response.status_code == 404


# ── disconnect ───────────────────────────────────────────────────────────────


async def test_disconnect_revokes_and_deletes(client, db, test_user, test_token):
    await _connect(db, test_user.id)

    with patch.object(
        connector_token_service,
        "revoke_refresh_token",
        new=AsyncMock(return_value=True),
    ) as revoke_mock:
        response = await client.delete(
            "/api/v1/users/me/connections/google-calendar",
            headers=_auth(test_token),
        )

    assert response.status_code == 204
    revoke_mock.assert_awaited_once_with("1//refresh")
    assert (
        await user_connection_service.get_connection(
            db, test_user.id, ConnectorProvider.google_calendar
        )
        is None
    )


async def test_disconnect_404_when_not_connected(client, test_user, test_token):
    response = await client.delete(
        "/api/v1/users/me/connections/google-calendar",
        headers=_auth(test_token),
    )
    assert response.status_code == 404


async def test_authorize_503_when_oauth_unconfigured(
    client, test_user, test_token, monkeypatch
):
    """No client_id configured → clear 503, never a broken Google URL."""
    from src.settings import get_settings

    settings = get_settings()
    monkeypatch.setattr(settings, "GOOGLE_CLIENT_ID", "")

    response = await client.post(
        "/api/v1/users/me/connections/google-calendar/authorize",
        headers=_auth(test_token),
    )

    assert response.status_code == 503
    assert "isn't available" in response.json()["detail"]


# ── multi-provider routing ───────────────────────────────────────────────────


@pytest.mark.parametrize(
    "slug",
    [
        "google-calendar",
        "google-gmail",
        "google-drive",
        "google-docs",
        "google-sheets",
        "google-slides",
        "google-chat",
        "google-people",
    ],
)
async def test_authorize_works_for_every_provider(
    client, test_user, test_token, monkeypatch, slug
):
    from pydantic import SecretStr

    from src.settings import get_settings

    settings = get_settings()
    monkeypatch.setattr(settings, "GOOGLE_CLIENT_ID", "fake-client-id")
    monkeypatch.setattr(settings, "GOOGLE_CLIENT_SECRET", SecretStr("fake-secret"))

    response = await client.post(
        f"/api/v1/users/me/connections/{slug}/authorize",
        headers=_auth(test_token),
    )

    assert response.status_code == 200
    url = response.json()["authorize_url"]
    from urllib.parse import parse_qs, urlparse

    query = parse_qs(urlparse(url).query)
    assert query["redirect_uri"][0].endswith(f"/connections/{slug}/callback")
    assert query["access_type"] == ["offline"]


async def test_unknown_provider_is_404_not_500(client, test_user, test_token):
    response = await client.post(
        "/api/v1/users/me/connections/google-keep/authorize",
        headers=_auth(test_token),
    )
    assert response.status_code == 404


async def test_unknown_provider_callback_is_404(client):
    response = await client.get(
        "/api/v1/connections/dropbox/callback",
        params={"state": "x", "code": "y"},
        follow_redirects=False,
    )
    assert response.status_code == 404


async def test_authorize_with_return_to_onboarding_carries_it_in_state(
    client, test_user, test_token, monkeypatch
):
    from pydantic import SecretStr

    from src.settings import get_settings

    settings = get_settings()
    monkeypatch.setattr(settings, "GOOGLE_CLIENT_ID", "fake-client-id")
    monkeypatch.setattr(settings, "GOOGLE_CLIENT_SECRET", SecretStr("fake-secret"))

    response = await client.post(
        "/api/v1/users/me/connections/google-calendar/authorize",
        json={"return_to": "onboarding"},
        headers=_auth(test_token),
    )

    assert response.status_code == 200
    url = response.json()["authorize_url"]
    from urllib.parse import parse_qs, urlparse

    state = parse_qs(urlparse(url).query)["state"][0]
    decoded = connector_token_service.decode_state_token(state)
    assert decoded.user_id == test_user.id
    assert decoded.return_to == "onboarding"


async def test_authorize_rejects_arbitrary_return_to_values(
    client, test_token, monkeypatch
):
    """return_to is a closed enum — an absolute URL (open-redirect probe)
    must be rejected with 422 at the schema boundary."""
    from pydantic import SecretStr

    from src.settings import get_settings

    settings = get_settings()
    monkeypatch.setattr(settings, "GOOGLE_CLIENT_ID", "fake-client-id")
    monkeypatch.setattr(settings, "GOOGLE_CLIENT_SECRET", SecretStr("fake-secret"))

    response = await client.post(
        "/api/v1/users/me/connections/google-calendar/authorize",
        json={"return_to": "https://evil.example.com/phish"},
        headers=_auth(test_token),
    )

    assert response.status_code == 422


# ── return_to: onboarding vs settings redirect targets ──────────────────────


async def test_callback_return_to_onboarding_redirects_to_welcome(
    client, db, test_user
):
    state = connector_token_service.create_state_token(
        test_user.id, return_to="onboarding"
    )
    fake_tokens = {
        "refresh_token": "1//new-refresh",
        "access_token": "ya29.x",
        "expires_in": 3600,
        "scope": "cal-scope",
        "id_token": None,
    }

    with patch.object(
        connector_token_service,
        "exchange_code",
        new=AsyncMock(return_value=fake_tokens),
    ):
        response = await client.get(
            "/api/v1/connections/google-calendar/callback",
            params={"state": state, "code": "auth-code"},
            follow_redirects=False,
        )

    assert response.status_code == 302
    location = response.headers["location"]
    assert "/welcome?" in location
    assert "connected=google_calendar" in location


async def test_callback_return_to_onboarding_error_path_redirects_to_welcome(
    client, test_user
):
    state = connector_token_service.create_state_token(
        test_user.id, return_to="onboarding"
    )

    with patch.object(
        connector_token_service,
        "exchange_code",
        new=AsyncMock(side_effect=connector_token_service.ConnectorOAuthError("nope")),
    ):
        response = await client.get(
            "/api/v1/connections/google-calendar/callback",
            params={"state": state, "code": "auth-code"},
            follow_redirects=False,
        )

    assert response.status_code == 302
    location = response.headers["location"]
    assert "/welcome?" in location
    assert "connect_error=exchange_failed" in location


async def test_callback_no_body_return_to_settings_still_redirects_to_settings(
    client, db, test_user
):
    """Regression: authorize with no body / return_to='settings' behaves
    exactly as before this change — callback still lands on /settings."""
    state = connector_token_service.create_state_token(test_user.id)
    fake_tokens = {
        "refresh_token": "1//new-refresh",
        "access_token": "ya29.x",
        "expires_in": 3600,
        "scope": "cal-scope",
        "id_token": None,
    }

    with patch.object(
        connector_token_service,
        "exchange_code",
        new=AsyncMock(return_value=fake_tokens),
    ):
        response = await client.get(
            "/api/v1/connections/google-calendar/callback",
            params={"state": state, "code": "auth-code"},
            follow_redirects=False,
        )

    assert response.status_code == 302
    location = response.headers["location"]
    assert "/settings/connectors?" in location
    assert "connected=google_calendar" in location


async def test_authorize_with_no_body_defaults_to_settings(
    client, test_user, test_token, monkeypatch
):
    """Regression: existing callers that send no body are unaffected."""
    from pydantic import SecretStr

    from src.settings import get_settings

    settings = get_settings()
    monkeypatch.setattr(settings, "GOOGLE_CLIENT_ID", "fake-client-id")
    monkeypatch.setattr(settings, "GOOGLE_CLIENT_SECRET", SecretStr("fake-secret"))

    response = await client.post(
        "/api/v1/users/me/connections/google-calendar/authorize",
        headers=_auth(test_token),
    )

    assert response.status_code == 200
    url = response.json()["authorize_url"]
    from urllib.parse import parse_qs, urlparse

    state = parse_qs(urlparse(url).query)["state"][0]
    decoded = connector_token_service.decode_state_token(state)
    assert decoded.return_to == "settings"


async def test_disconnecting_one_product_leaves_the_others(
    client, db, test_user, test_token
):
    """Per-product rows mean severing Gmail must not cost the user Calendar."""
    await _connect(db, test_user.id)
    await user_connection_service.upsert_connection(
        db,
        test_user.id,
        ConnectorProvider.google_gmail,
        refresh_token="1//gmail",
        granted_scopes="gmail-scope",
    )

    with patch.object(
        connector_token_service,
        "revoke_refresh_token",
        new=AsyncMock(return_value=True),
    ):
        response = await client.delete(
            "/api/v1/users/me/connections/google-gmail",
            headers=_auth(test_token),
        )

    assert response.status_code == 204
    remaining = await user_connection_service.list_connections(db, test_user.id)
    assert [c.provider for c in remaining] == [ConnectorProvider.google_calendar]


async def test_callback_storage_failure_still_redirects(
    client, db, test_user, monkeypatch
):
    """An unexpected failure while storing the connection must land the user
    back on settings with an error flag, never on a bare 500."""
    state = connector_token_service.create_state_token(test_user.id)
    with (
        patch.object(
            connector_token_service,
            "exchange_code",
            new=AsyncMock(return_value={"refresh_token": "1//r", "scope": "s"}),
        ),
        patch.object(
            user_connection_service,
            "upsert_connection",
            new=AsyncMock(side_effect=RuntimeError("db exploded")),
        ),
    ):
        response = await client.get(
            f"/api/v1/connections/google-calendar/callback?state={state}&code=c",
            follow_redirects=False,
        )
    assert response.status_code == 302
    assert "connect_error=server_error" in response.headers["location"]
