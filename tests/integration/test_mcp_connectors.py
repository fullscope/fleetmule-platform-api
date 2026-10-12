"""Integration tests for the per-user custom MCP connector endpoints.

The MCP server itself is always mocked at the client-class boundary — these
tests exercise routing, auth, validation, persistence, per-user isolation,
and the secret-never-serializes contract, not a live MCP handshake.
"""

from types import SimpleNamespace
from unittest.mock import patch

import pytest
from fleetmule_core.services import mcp_connector_service
from pydantic import SecretStr

from src.settings import get_settings

pytestmark = pytest.mark.asyncio

_BASE = "/api/v1/users/me/mcp-connectors"


def _auth(token: str) -> dict[str, str]:
    return {"Authorization": f"Bearer {token}"}


def _payload(**overrides) -> dict:
    payload = {
        "name": "Acme TMS",
        "description": "Dispatch board: loads and drivers",
        "url": "https://mcp.example.com/mcp",
        "auth_type": "bearer",
        "auth_secret": "tok-123",
    }
    payload.update(overrides)
    return payload


async def _create(client, token: str, **overrides) -> dict:
    response = await client.post(
        _BASE, headers=_auth(token), json=_payload(**overrides)
    )
    assert response.status_code == 201, response.text
    return response.json()


# ── list + create ────────────────────────────────────────────────────────────


async def test_list_connectors_empty(client, test_user, test_token):
    response = await client.get(_BASE, headers=_auth(test_token))
    assert response.status_code == 200
    assert response.json() == []


async def test_list_requires_auth(client):
    response = await client.get(_BASE)
    assert response.status_code == 401


async def test_create_never_serializes_the_secret(client, test_user, test_token):
    data = await _create(client, test_token)
    assert data["name"] == "Acme TMS"
    assert data["auth_type"] == "bearer"
    assert data["has_auth_secret"] is True
    assert "auth_secret" not in data
    assert "tok-123" not in str(data)


async def test_create_bearer_without_secret_is_422(client, test_user, test_token):
    response = await client.post(
        _BASE, headers=_auth(test_token), json=_payload(auth_secret=None)
    )
    assert response.status_code == 422


async def test_create_duplicate_name_is_409(client, test_user, test_token):
    await _create(client, test_token)
    response = await client.post(_BASE, headers=_auth(test_token), json=_payload())
    assert response.status_code == 409


async def test_connectors_are_per_user(client, test_user, test_token, admin_token):
    await _create(client, test_token)
    response = await client.get(_BASE, headers=_auth(admin_token))
    assert response.status_code == 200
    assert response.json() == []


# ── update ───────────────────────────────────────────────────────────────────


async def test_update_without_secret_keeps_it(client, test_user, test_token):
    created = await _create(client, test_token)
    response = await client.patch(
        f"{_BASE}/{created['id']}",
        headers=_auth(test_token),
        json={"description": "updated"},
    )
    assert response.status_code == 200
    data = response.json()
    assert data["description"] == "updated"
    assert data["has_auth_secret"] is True


async def test_update_rotates_secret(client, db, test_user, test_token):
    created = await _create(client, test_token)
    response = await client.patch(
        f"{_BASE}/{created['id']}",
        headers=_auth(test_token),
        json={"auth_secret": "tok-456"},
    )
    assert response.status_code == 200

    connector = await mcp_connector_service.get_connector(
        db, test_user.id, created["id"]
    )
    assert connector.auth_secret_decrypted == "tok-456"


async def test_update_other_users_connector_is_404(
    client, test_user, test_token, admin_user, admin_token
):
    created = await _create(client, test_token)
    response = await client.patch(
        f"{_BASE}/{created['id']}",
        headers=_auth(admin_token),
        json={"description": "hijack"},
    )
    assert response.status_code == 404


# ── delete ───────────────────────────────────────────────────────────────────


async def test_delete_connector(client, test_user, test_token):
    created = await _create(client, test_token)
    response = await client.delete(
        f"{_BASE}/{created['id']}", headers=_auth(test_token)
    )
    assert response.status_code == 204

    response = await client.delete(
        f"{_BASE}/{created['id']}", headers=_auth(test_token)
    )
    assert response.status_code == 404


# ── test-connection ──────────────────────────────────────────────────────────


class _FakeServer:
    """Stands in for MCPToolset in the test-connection route."""

    def __init__(self, tools: list[str] | None = None, fail: bool = False):
        self._tools = tools or []
        self._fail = fail

    def __call__(self, *args, **kwargs):
        self.args = args
        self.kwargs = kwargs
        return self

    async def __aenter__(self):
        if self._fail:
            raise ConnectionError("connection refused")
        return self

    async def __aexit__(self, *args):
        return None

    async def list_tools(self):
        return [SimpleNamespace(name=n) for n in self._tools]


async def test_test_connection_lists_tools(client, test_user, test_token):
    created = await _create(client, test_token)
    fake = _FakeServer(tools=["get_load", "list_loads"])
    with patch("src.api.v1.endpoints.mcp_connectors.MCPToolset", new=fake):
        response = await client.post(
            f"{_BASE}/{created['id']}/test", headers=_auth(test_token)
        )
    assert response.status_code == 200
    data = response.json()
    assert data["ok"] is True
    assert data["tool_count"] == 2
    assert data["tools"] == ["get_load", "list_loads"]
    # The stored secret reached the wire headers, not the response.
    assert fake.kwargs["headers"] == {"Authorization": "Bearer tok-123"}
    # MCPToolset takes the URL positionally and has no ``timeout`` kwarg.
    assert fake.args and isinstance(fake.args[0], str)
    assert "timeout" not in fake.kwargs
    assert fake.kwargs["init_timeout"] == fake.kwargs["read_timeout"] == 15.0
    assert "tok-123" not in str(data)


async def test_test_connection_reports_failure_inline(client, test_user, test_token):
    created = await _create(client, test_token)
    with patch(
        "src.api.v1.endpoints.mcp_connectors.MCPToolset",
        new=_FakeServer(fail=True),
    ):
        response = await client.post(
            f"{_BASE}/{created['id']}/test", headers=_auth(test_token)
        )
    assert response.status_code == 200
    data = response.json()
    assert data["ok"] is False
    assert "ConnectionError" in data["error"]


# ── auth-headers (Tier-2 bot route) ──────────────────────────────────────────


@pytest.fixture()
def bot_key(monkeypatch):
    settings = get_settings()
    monkeypatch.setattr(settings, "BOT_API_KEY", SecretStr("test-bot-key"))
    return "test-bot-key"


async def test_auth_headers_rejects_plain_jwt(client, test_user, test_token, bot_key):
    """A browser session must never read stored secrets back out."""
    created = await _create(client, test_token)
    response = await client.get(
        f"{_BASE}/{created['id']}/auth-headers", headers=_auth(test_token)
    )
    assert response.status_code == 403


async def test_auth_headers_rejects_wrong_key(client, test_user, test_token, bot_key):
    created = await _create(client, test_token)
    response = await client.get(
        f"{_BASE}/{created['id']}/auth-headers",
        headers={**_auth(test_token), "X-Bot-Api-Key": "wrong"},
    )
    assert response.status_code == 403


async def test_auth_headers_serves_composed_headers(
    client, test_user, test_token, bot_key
):
    created = await _create(client, test_token)
    response = await client.get(
        f"{_BASE}/{created['id']}/auth-headers",
        headers={**_auth(test_token), "X-Bot-Api-Key": bot_key},
    )
    assert response.status_code == 200
    assert response.json() == {"headers": {"Authorization": "Bearer tok-123"}}


async def test_auth_headers_other_users_connector_is_404(
    client, test_user, test_token, admin_user, admin_token, bot_key
):
    created = await _create(client, test_token)
    response = await client.get(
        f"{_BASE}/{created['id']}/auth-headers",
        headers={**_auth(admin_token), "X-Bot-Api-Key": bot_key},
    )
    assert response.status_code == 404


async def test_create_malformed_port_url_is_422(client, test_user, test_token):
    """A netloc that parses lazily (bad port) must be a validation error,
    never an unhandled 500."""
    response = await client.post(
        _BASE,
        headers=_auth(test_token),
        json=_payload(url="https://mcp.example.com:abc/mcp"),
    )
    assert response.status_code == 422
