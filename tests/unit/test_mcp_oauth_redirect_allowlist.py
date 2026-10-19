"""Redirect URI allowlist on the MCP OAuth server (ENG-1065).

Drives the real ``/register`` and ``/authorize`` routes that ``_build_mcp_auth``
publishes, with the Redis client store swapped for an in-memory one: dynamic
registration, a stored registration, and the Google client_id presented without
one. CIMD clients, which fetch a remote document, are not exercised here.
"""

from __future__ import annotations

import pytest
from fastmcp.server.auth.redirect_validation import matches_allowed_pattern
from key_value.aio.stores.memory import MemoryStore
from starlette.applications import Starlette
from starlette.testclient import TestClient

from src.main import _build_mcp_auth
from src.mcp import oauth_storage

from .test_mcp_oauth_wiring import DEFAULT_REDIRECT_URIS, _settings

GOOGLE_CLIENT_ID = "client-id.apps.googleusercontent.com"
CLAUDE_CALLBACK = "https://claude.ai/api/mcp/auth_callback"
ATTACKER_CALLBACK = "https://attacker.example/cb"

# The callback each supported client documents, one per allowlist entry.
DOCUMENTED_CALLBACKS = [
    CLAUDE_CALLBACK,
    "https://claude.com/api/mcp/auth_callback",
    "https://chatgpt.com/connector_platform_oauth_redirect",
    "https://chatgpt.com/connector/oauth/cb-123",
    "http://localhost:3118/callback",
    "http://127.0.0.1:55454/callback",
]


def _client_for(**settings_overrides) -> TestClient:
    auth = _build_mcp_auth(_settings(**settings_overrides))
    app = Starlette(routes=auth.get_routes(mcp_path="/mcp"))
    return TestClient(app, base_url="https://mcp.example.test")


@pytest.fixture
def client_store(monkeypatch) -> MemoryStore:
    """One in-memory store behind every provider a test builds, as Redis is.

    Swapped where the encrypted storage builds it, so registrations still pass
    through the encryption wrapper as they do in production.
    """
    store = MemoryStore(default_collection="mcp_oauth_clients")
    monkeypatch.setattr(
        oauth_storage, "RedisStore", lambda client, default_collection: store
    )
    return store


@pytest.fixture
def oauth(client_store) -> TestClient:
    return _client_for()


def _register(oauth: TestClient, redirect_uri: str):
    return oauth.post(
        "/register",
        json={
            "client_name": "Claude",
            "redirect_uris": [redirect_uri],
            "token_endpoint_auth_method": "none",
            "grant_types": ["authorization_code", "refresh_token"],
            "response_types": ["code"],
        },
    )


def _authorize(oauth: TestClient, client_id: str, redirect_uri: str):
    return oauth.get(
        "/authorize",
        params={
            "response_type": "code",
            "client_id": client_id,
            "redirect_uri": redirect_uri,
            "code_challenge": "c" * 43,
            "code_challenge_method": "S256",
            "state": "state-1",
        },
        follow_redirects=False,
    )


def test_every_allowlist_entry_has_a_documented_callback():
    matched = {
        pattern
        for pattern in DEFAULT_REDIRECT_URIS
        for uri in DOCUMENTED_CALLBACKS
        if matches_allowed_pattern(uri, pattern)
    }

    assert matched == set(DEFAULT_REDIRECT_URIS)
    assert all(
        any(matches_allowed_pattern(uri, p) for p in DEFAULT_REDIRECT_URIS)
        for uri in DOCUMENTED_CALLBACKS
    )


@pytest.mark.parametrize("redirect_uri", DOCUMENTED_CALLBACKS)
def test_register_documented_callback_is_accepted(oauth, redirect_uri):
    assert _register(oauth, redirect_uri).status_code == 201


def test_register_unlisted_redirect_returns_invalid_redirect_uri(oauth):
    response = _register(oauth, ATTACKER_CALLBACK)

    assert response.status_code == 400
    assert response.json()["error"] == "invalid_redirect_uri"


def test_authorize_registered_callback_proceeds_to_consent(oauth):
    client_id = _register(oauth, CLAUDE_CALLBACK).json()["client_id"]

    response = _authorize(oauth, client_id, CLAUDE_CALLBACK)

    assert response.status_code == 302
    assert response.headers["location"].startswith(
        "https://mcp.example.test/mcp/consent"
    )


def test_authorize_unlisted_redirect_returns_invalid_request(oauth):
    client_id = _register(oauth, CLAUDE_CALLBACK).json()["client_id"]

    response = _authorize(oauth, client_id, ATTACKER_CALLBACK)

    assert response.status_code == 400
    assert response.json()["error"] == "invalid_request"
    assert "location" not in response.headers


def test_authorize_client_registered_before_the_allowlist_returns_invalid_request(
    client_store,
):
    # A registration Redis kept from before the allowlist is held to it too.
    before = _client_for(MCP_ALLOWED_CLIENT_REDIRECT_URIS=None)
    client_id = _register(before, ATTACKER_CALLBACK).json()["client_id"]
    assert _authorize(before, client_id, ATTACKER_CALLBACK).status_code == 302

    response = _authorize(_client_for(), client_id, ATTACKER_CALLBACK)

    assert response.status_code == 400
    assert response.json()["error"] == "invalid_request"


def test_authorize_upstream_client_id_with_unlisted_redirect_returns_invalid_request(
    oauth,
):
    # A client may skip registration and present the Google client_id, which
    # fastmcp answers with a synthesized client that registered no URI at all.
    response = _authorize(oauth, GOOGLE_CLIENT_ID, ATTACKER_CALLBACK)

    assert response.status_code == 400
    assert response.json()["error"] == "invalid_request"
    assert "location" not in response.headers


def test_authorize_upstream_client_id_with_listed_redirect_proceeds_to_consent(
    oauth,
):
    response = _authorize(oauth, GOOGLE_CLIENT_ID, CLAUDE_CALLBACK)

    assert response.status_code == 302
    assert "/mcp/consent" in response.headers["location"]
