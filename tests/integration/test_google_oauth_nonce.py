"""The SPA nonce rides through Google sign-in to ``/auth/callback`` (ENG-1071).

fm-web stores a nonce before sending the browser to ``/auth/google/login`` and
accepts the callback's token only when the same nonce comes back with it. These
tests drive the real session cookie between the two requests, with Google itself
stubbed out.
"""

import types
import urllib.parse
from unittest.mock import AsyncMock, patch

import pytest
from fastapi.responses import RedirectResponse
from fleetmule_core.models.user import SystemRoleEnum, User
from httpx import AsyncClient

import src.api.v1.endpoints.auth as auth_module

NONCE = "Zm9vYmFyYmF6cXV4LW5vbmNlXzEyMzQ1Njc4OQ"


@pytest.fixture
def stub_google():
    original = auth_module.oauth.google
    google = AsyncMock()
    google.authorize_redirect = AsyncMock(
        return_value=RedirectResponse("https://accounts.google.com/o/oauth2/auth")
    )
    google.authorize_access_token = AsyncMock(
        return_value={"userinfo": {"email": "x@example.com", "sub": "google-sub"}}
    )
    auth_module.oauth.google = google
    yield google
    auth_module.oauth.google = original


def _signed_in_as(
    user: User, *, totp: bool = False, role: SystemRoleEnum = SystemRoleEnum.user
):
    resolved = types.SimpleNamespace(
        id=user.id,
        role=role,
        is_active=True,
        totp_enabled=totp,
        totp_secret="JBSWY3DPEHPK3PXP" if totp else None,
    )
    return patch(
        "src.api.v1.endpoints.auth.sync_user_with_db",
        new=AsyncMock(return_value=resolved),
    )


async def _callback_fragment(client: AsyncClient) -> dict[str, str]:
    response = await client.get("/api/v1/auth/google/callback", follow_redirects=False)
    assert response.status_code in (302, 307)
    location = urllib.parse.urlsplit(response.headers["location"])
    assert location.path == "/auth/callback"
    assert location.query == ""
    return dict(urllib.parse.parse_qsl(location.fragment))


@pytest.mark.asyncio
async def test_callback_echoes_the_nonce_beside_the_token(
    client: AsyncClient, test_user: User, stub_google
):
    start = await client.get(
        "/api/v1/auth/google/login", params={"nonce": NONCE}, follow_redirects=False
    )
    assert start.status_code in (302, 307)

    with _signed_in_as(test_user):
        fragment = await _callback_fragment(client)

    assert set(fragment) == {"token", "nonce"}
    assert fragment["nonce"] == NONCE


@pytest.mark.asyncio
async def test_callback_echoes_the_nonce_beside_the_enrollment_token(
    client: AsyncClient, test_user: User, stub_google
):
    # An admin without 2FA is sent to enrol rather than signed in; that exit
    # carries the nonce like the other two.
    await client.get(
        "/api/v1/auth/google/login", params={"nonce": NONCE}, follow_redirects=False
    )

    with _signed_in_as(test_user, role=SystemRoleEnum.admin):
        fragment = await _callback_fragment(client)

    assert set(fragment) == {"mfa_enrollment_token", "nonce"}
    assert fragment["nonce"] == NONCE


@pytest.mark.asyncio
async def test_callback_echoes_the_nonce_beside_the_mfa_token(
    client: AsyncClient, test_user: User, stub_google
):
    await client.get(
        "/api/v1/auth/google/login", params={"nonce": NONCE}, follow_redirects=False
    )

    with _signed_in_as(test_user, totp=True):
        fragment = await _callback_fragment(client)

    assert set(fragment) == {"mfa_token", "nonce"}
    assert fragment["nonce"] == NONCE


@pytest.mark.asyncio
async def test_a_start_without_a_nonce_gets_a_callback_without_one(
    client: AsyncClient, test_user: User, stub_google
):
    """An SPA that predates the nonce still signs in, and the token is unchanged."""
    await client.get("/api/v1/auth/google/login", follow_redirects=False)

    with _signed_in_as(test_user):
        fragment = await _callback_fragment(client)

    assert set(fragment) == {"token"}


@pytest.mark.asyncio
async def test_a_restart_without_a_nonce_drops_the_earlier_one(
    client: AsyncClient, test_user: User, stub_google
):
    """An abandoned attempt's nonce is never echoed into a later sign-in."""
    await client.get(
        "/api/v1/auth/google/login", params={"nonce": NONCE}, follow_redirects=False
    )
    await client.get("/api/v1/auth/google/login", follow_redirects=False)

    with _signed_in_as(test_user):
        fragment = await _callback_fragment(client)

    assert "nonce" not in fragment


@pytest.mark.asyncio
async def test_the_nonce_is_used_once(
    client: AsyncClient, test_user: User, stub_google
):
    await client.get(
        "/api/v1/auth/google/login", params={"nonce": NONCE}, follow_redirects=False
    )
    with _signed_in_as(test_user):
        first = await _callback_fragment(client)
        second = await _callback_fragment(client)

    assert first["nonce"] == NONCE
    assert "nonce" not in second


@pytest.mark.asyncio
@pytest.mark.parametrize(
    "nonce",
    [
        "short",
        NONCE + "&token=planted",
        NONCE + "#x",
        "a" * 129,
    ],
)
async def test_a_nonce_that_could_alter_the_fragment_is_refused(
    client: AsyncClient, stub_google, nonce: str
):
    response = await client.get(
        "/api/v1/auth/google/login", params={"nonce": nonce}, follow_redirects=False
    )

    assert response.status_code == 422
    stub_google.authorize_redirect.assert_not_awaited()
