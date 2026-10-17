"""The MCP OAuth proxy's Redis state is stored encrypted (ENG-1082).

Driven through the real ``RedisStore`` and ``FernetEncryptionWrapper`` over a
dict standing in for Redis, so what is asserted about the stored strings is
what Redis would hold: the key layout ``encrypt_stored_entries`` scans for
comes from the store itself, not from this file.
"""

from __future__ import annotations

import base64
import fnmatch
import json

import pytest
from cryptography.fernet import Fernet, InvalidToken
from key_value.aio.stores.redis import RedisStore
from redis.asyncio import Redis

from src.mcp import oauth_storage
from src.mcp.oauth_storage import McpOAuthStorage, encrypt_stored_entries

_CLIENT = {
    "client_id": "abc",
    "client_secret": "dcr-client-secret",
    "redirect_uris": ["https://claude.ai/api/mcp/auth_callback"],
}
_TOKENS = {"access_token": "ya29.google-access", "refresh_token": "1//google-refresh"}


class FakeRedis(Redis):
    """The calls ``RedisStore`` and the startup pass make, over a dict.

    A ``Redis`` subclass only to satisfy the store's runtime type checks; no
    connection is ever made.
    """

    def __init__(self) -> None:  # noqa: D107 — deliberately skips Redis.__init__
        self.data: dict[str, str] = {}
        self.expiry: dict[str, int] = {}

    async def get(self, name):
        return self.data.get(name)

    async def mget(self, keys):
        return [self.data.get(k) for k in keys]

    async def set(self, name, value):
        self.data[name] = value
        self.expiry.pop(name, None)

    async def setex(self, name, time, value):
        self.data[name] = value
        self.expiry[name] = time

    async def scan_iter(self, match=None, count=None):
        for key in list(self.data):
            if match is None or fnmatch.fnmatchcase(key, match):
                yield key


@pytest.fixture
def key() -> str:
    return Fernet.generate_key().decode()


@pytest.fixture
def storage_for(monkeypatch):
    """Build the storage the app builds, over *redis*."""

    def build(redis: FakeRedis, key: str) -> McpOAuthStorage:
        monkeypatch.setattr(oauth_storage.AsyncRedis, "from_url", lambda *a, **k: redis)
        return oauth_storage.build_mcp_oauth_storage("redis://unused", key)

    return build


def _readable(raw: str) -> str:
    return json.dumps(json.loads(raw))


async def test_what_the_proxy_writes_is_unreadable_in_redis(key, storage_for) -> None:
    redis = FakeRedis()
    storage = storage_for(redis, key)

    await storage.store.put("abc", _CLIENT, collection="mcp-oauth-proxy-clients")
    await storage.store.put("t1", _TOKENS, collection="mcp-upstream-tokens", ttl=3600)

    assert set(redis.data) == {
        "mcp-oauth-proxy-clients::abc",
        "mcp-upstream-tokens::t1",
    }
    for raw in redis.data.values():
        for secret in ["dcr-client-secret", "ya29.google-access", "1//google-refresh"]:
            assert secret not in _readable(raw)
    assert (
        await storage.store.get("abc", collection="mcp-oauth-proxy-clients") == _CLIENT
    )
    assert 3590 <= redis.expiry["mcp-upstream-tokens::t1"] <= 3600


async def test_every_task_derives_the_same_key_and_not_the_column_key(
    key, storage_for
) -> None:
    redis = FakeRedis()
    await storage_for(redis, key).store.put("abc", _CLIENT, collection="mcp-x")

    assert await storage_for(redis, key).store.get("abc", collection="mcp-x") == _CLIENT
    raw = json.loads(redis.data["mcp-x::abc"])["value"]["__encrypted_data__"]
    with pytest.raises(InvalidToken):
        Fernet(key.encode()).decrypt(base64.b64decode(raw))


async def test_entries_stored_before_encryption_are_rewritten_and_still_read(
    key, storage_for
) -> None:
    redis = FakeRedis()
    plain = RedisStore(client=redis)
    await plain.put("abc", _CLIENT, collection="mcp-oauth-proxy-clients")
    await plain.put("t1", _TOKENS, collection="mcp-upstream-tokens", ttl=3600)
    redis.data["celery-task-meta-1"] = '{"status": "SUCCESS"}'
    redis.data["login_throttle:pw:x"] = "3"
    storage = storage_for(redis, key)

    # Readable through the encrypted store before the pass: no outage.
    assert (
        await storage.store.get("abc", collection="mcp-oauth-proxy-clients") == _CLIENT
    )

    assert await encrypt_stored_entries(storage) == 2

    for name in ["mcp-oauth-proxy-clients::abc", "mcp-upstream-tokens::t1"]:
        assert "dcr-client-secret" not in redis.data[name]
        assert "google-refresh" not in redis.data[name]
    assert (
        await storage.store.get("abc", collection="mcp-oauth-proxy-clients") == _CLIENT
    )
    assert await storage.store.get("t1", collection="mcp-upstream-tokens") == _TOKENS
    assert 3590 <= redis.expiry["mcp-upstream-tokens::t1"] <= 3600
    assert "mcp-oauth-proxy-clients::abc" not in redis.expiry
    # Nothing outside the OAuth collections is touched.
    assert redis.data["celery-task-meta-1"] == '{"status": "SUCCESS"}'
    assert redis.data["login_throttle:pw:x"] == "3"


async def test_after_a_key_rotation_old_entries_read_as_missing(
    key, storage_for
) -> None:
    """A miss is what makes a connector register and sign in again; a raise
    would answer every OAuth request with a 500 until Redis was flushed."""
    redis = FakeRedis()
    await storage_for(redis, key).store.put(
        "abc", _CLIENT, collection="mcp-oauth-proxy-clients"
    )
    rotated = storage_for(redis, Fernet.generate_key().decode())

    assert await rotated.store.get("abc", collection="mcp-oauth-proxy-clients") is None
    # The startup pass leaves the unreadable entry alone rather than failing.
    assert await encrypt_stored_entries(rotated) == 0

    await rotated.store.put("abc", _CLIENT, collection="mcp-oauth-proxy-clients")
    assert (
        await rotated.store.get("abc", collection="mcp-oauth-proxy-clients") == _CLIENT
    )


async def test_a_second_pass_rewrites_nothing(key, storage_for) -> None:
    redis = FakeRedis()
    await RedisStore(client=redis).put("abc", _CLIENT, collection="mcp-a")
    storage = storage_for(redis, key)

    assert await encrypt_stored_entries(storage) == 1
    before = dict(redis.data)
    assert await encrypt_stored_entries(storage) == 0
    assert redis.data == before


def test_the_startup_pass_scans_every_collection_the_proxy_writes(key) -> None:
    """The pass finds entries by name pattern, so a collection a FastMCP
    upgrade adds under another name would be skipped, silently plaintext."""
    from key_value.aio.adapters.pydantic.base import BasePydanticAdapter
    from pydantic import SecretStr

    from src.main import _build_mcp_auth
    from tests.unit.test_mcp_oauth_wiring import _settings

    auth = _build_mcp_auth(_settings(ENCRYPTION_KEY=SecretStr(key)))
    stores = [
        value
        for value in vars(auth.server).values()
        if isinstance(value, BasePydanticAdapter)
        and value._key_value is auth.server._client_storage
    ]
    collections = {store._default_collection for store in stores}

    assert len(collections) == 7, collections
    prefix = oauth_storage._STORED_ENTRY_PATTERN.split("::")[0]
    assert all(fnmatch.fnmatchcase(c, prefix) for c in collections), collections
