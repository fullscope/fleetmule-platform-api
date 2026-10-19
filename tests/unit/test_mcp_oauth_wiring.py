"""Unit tests for the ``MCP_BASE_URL`` branch of ``src.main._build_mcp_auth``.

Covers the Google OAuth provider, the encrypted Redis-backed client store and the
``MultiAuth`` wiring on fastmcp 4. Nothing dials out: ``Redis.from_url`` only
builds a lazy client, and the HTTP routes are inspected, never called.
"""

from __future__ import annotations

from types import SimpleNamespace

import pytest
from cryptography.fernet import Fernet
from fastmcp.server.auth.auth import MultiAuth
from fastmcp.server.auth.providers.google import GoogleProvider
from pydantic import SecretStr

from src.main import _build_mcp_auth
from src.mcp.bot_auth_middleware import BotTokenVerifier
from src.settings.security import SecuritySettings

DEFAULT_REDIRECT_URIS = SecuritySettings.model_fields[
    "MCP_ALLOWED_CLIENT_REDIRECT_URIS"
].default_factory()


def _settings(**overrides):
    values = {
        "MCP_BASE_URL": "https://mcp.example.test",
        "MCP_PATH": "/mcp",
        "MCP_ALLOWED_CLIENT_REDIRECT_URIS": DEFAULT_REDIRECT_URIS,
        "REDIS_URL": "redis://redis.invalid:6379/0",
        "GOOGLE_CLIENT_ID": "client-id.apps.googleusercontent.com",
        "GOOGLE_CLIENT_SECRET": SecretStr("google-secret"),
        "SECRET_KEY": SecretStr("k" * 64),
        "ENCRYPTION_KEY": SecretStr(Fernet.generate_key().decode()),
        "BOT_API_KEY": SecretStr("bot-key"),
        "MCP_LEGACY_BOT_TOKEN_ACCEPTED": False,
    }
    values.update(overrides)
    return SimpleNamespace(**values)


def test_no_base_url_means_no_auth():
    assert _build_mcp_auth(_settings(MCP_BASE_URL="")) is None


def test_base_url_builds_multiauth_around_google_provider():
    auth = _build_mcp_auth(_settings())

    assert isinstance(auth, MultiAuth)
    assert isinstance(auth.server, GoogleProvider)
    assert [type(v) for v in auth.verifiers] == [BotTokenVerifier]
    assert str(auth.server.base_url).rstrip("/") == "https://mcp.example.test/mcp"


def test_oauth_client_storage_is_the_redis_store_encrypted():
    """FastMCP encrypts only a store it builds itself (ENG-1082)."""
    from key_value.aio.stores.redis import RedisStore
    from key_value.aio.wrappers.encryption import FernetEncryptionWrapper

    auth = _build_mcp_auth(_settings())

    store = auth.server._client_storage
    assert isinstance(store, FernetEncryptionWrapper)
    assert isinstance(store.key_value, RedisStore)


def test_oauth_without_an_encryption_key_refuses_to_start():
    with pytest.raises(RuntimeError, match="APP_ENCRYPTION_KEY"):
        _build_mcp_auth(_settings(ENCRYPTION_KEY=SecretStr("")))


def test_redis_url_falls_back_to_localhost_when_unset():
    # No exception, and the lazy client is built without any connection.
    assert isinstance(_build_mcp_auth(_settings(REDIS_URL=None)), MultiAuth)


def test_well_known_and_oauth_routes_are_published():
    auth = _build_mcp_auth(_settings())

    paths = {getattr(r, "path", "") for r in auth.get_routes(mcp_path="/")}

    assert any(p.startswith("/.well-known/oauth-authorization-server") for p in paths)
    assert any(p.startswith("/.well-known/oauth-protected-resource") for p in paths)
    assert {"/authorize", "/token", "/register"} <= paths
