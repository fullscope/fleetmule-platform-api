"""Unit tests for MCP session → client_id binding (P5.5).

Covers:
- InMemorySessionClientStore get/set semantics
- Path and header client_id extraction helpers
- MCPSessionClientBindingMiddleware in all three modes (off, log_only, enforce):
  - Session init with client_id=5; subsequent request with client_id=5 → ok
  - Session init with client_id=5; subsequent request with client_id=7 → 403
    (enforce) or pass-through with log (log_only)
  - Fresh session; first request with client_id=5 → ok + binds
  - No session header → pass-through
  - No client_id on the request → pass-through
  - off mode → all mismatches pass through without store interaction
"""

from __future__ import annotations

import json
import sys
from typing import Any
from unittest.mock import AsyncMock, MagicMock, patch

from src.mcp.session_binding import (
    InMemorySessionClientStore,
    MCPSessionClientBindingMiddleware,
    RedisSessionClientStore,
    SessionClientStore,
    _extract_client_id_from_headers,
    _extract_client_id_from_path,
    _extract_session_id,
    make_default_session_client_store,
)

# ---------------------------------------------------------------------------
# Helpers
# ---------------------------------------------------------------------------


def _make_headers(
    session_id: str | None = None,
    client_id: int | None = None,
    user_id: str | None = None,
) -> list[tuple[bytes, bytes]]:
    headers: list[tuple[bytes, bytes]] = []
    if session_id is not None:
        headers.append((b"mcp-session-id", session_id.encode()))
    if client_id is not None:
        headers.append((b"x-fleetmule-client-id", str(client_id).encode()))
    if user_id is not None:
        headers.append((b"x-fleetmule-user-id", user_id.encode()))
    return headers


def _make_scope(
    path: str = "/",
    session_id: str | None = None,
    client_id_header: int | None = None,
    user_id: str | None = None,
) -> dict:
    return {
        "type": "http",
        "path": path,
        "headers": _make_headers(
            session_id=session_id,
            client_id=client_id_header,
            user_id=user_id,
        ),
    }


# Simple ASGI passthrough app used as the inner app in tests.
_PASSTHROUGH_RESPONSE = {
    "status": 200,
    "body": b'{"ok":true}',
}


async def _passthrough_app(scope, receive, send):
    await send(
        {
            "type": "http.response.start",
            "status": 200,
            "headers": [(b"content-type", b"application/json")],
        }
    )
    await send({"type": "http.response.body", "body": _PASSTHROUGH_RESPONSE["body"]})


class _Collector:
    """Collects ASGI send events so tests can inspect the response."""

    def __init__(self):
        self.events: list[dict] = []

    async def __call__(self, event: dict):
        self.events.append(event)

    @property
    def status(self) -> int | None:
        for ev in self.events:
            if ev.get("type") == "http.response.start":
                return ev["status"]
        return None

    @property
    def body(self) -> bytes:
        chunks = [
            ev.get("body", b"")
            for ev in self.events
            if ev.get("type") == "http.response.body"
        ]
        return b"".join(chunks)

    @property
    def json(self) -> Any:
        return json.loads(self.body)


async def _drive(middleware, scope: dict) -> _Collector:
    """Run the middleware with a no-op receive and collect send events."""
    collector = _Collector()

    async def _receive():
        return {}

    await middleware(scope, _receive, collector)
    return collector


# ---------------------------------------------------------------------------
# Tests: helper functions
# ---------------------------------------------------------------------------


class TestExtractClientIdFromPath:
    def test_simple_carriers_path(self):
        assert _extract_client_id_from_path("/api/v1/carriers/42/drivers") == 42

    def test_root_carriers_path(self):
        assert _extract_client_id_from_path("/carriers/7") == 7

    def test_trailing_slash(self):
        assert _extract_client_id_from_path("/carriers/99/") == 99

    def test_no_client_id(self):
        assert _extract_client_id_from_path("/api/v1/users") is None

    def test_empty_path(self):
        assert _extract_client_id_from_path("") is None

    def test_non_numeric_segment(self):
        assert _extract_client_id_from_path("/carriers/abc/drivers") is None

    def test_legacy_clients_path_not_matched(self):
        """After RBV2.7, /clients/* paths are no longer matched."""
        assert _extract_client_id_from_path("/api/v1/clients/42/drivers") is None


class TestExtractClientIdFromHeaders:
    def test_header_present(self):
        headers = [(b"x-fleetmule-client-id", b"5")]
        assert _extract_client_id_from_headers(headers) == 5

    def test_header_absent(self):
        headers: list[tuple[bytes, bytes]] = []
        assert _extract_client_id_from_headers(headers) is None

    def test_non_numeric_header(self):
        headers = [(b"x-fleetmule-client-id", b"abc")]
        assert _extract_client_id_from_headers(headers) is None

    def test_case_insensitive_header_name(self):
        headers = [(b"X-Fleetmule-Client-Id", b"10")]
        assert _extract_client_id_from_headers(headers) == 10


class TestExtractSessionId:
    def test_header_present(self):
        headers = [(b"mcp-session-id", b"sess-abc-123")]
        assert _extract_session_id(headers) == "sess-abc-123"

    def test_header_absent(self):
        assert _extract_session_id([]) is None


# ---------------------------------------------------------------------------
# Tests: InMemorySessionClientStore
# ---------------------------------------------------------------------------


class TestInMemorySessionClientStoreProtocol:
    def test_satisfies_protocol(self):
        store = InMemorySessionClientStore()
        assert isinstance(store, SessionClientStore)


class TestInMemorySessionClientStore:
    async def test_get_unset_returns_none(self):
        store = InMemorySessionClientStore()
        assert await store.get("nonexistent") is None

    async def test_set_then_get_returns_value(self):
        store = InMemorySessionClientStore()
        await store.set("sess-1", 42, ttl_seconds=300)
        assert await store.get("sess-1") == 42

    async def test_overwrite_with_new_client_id(self):
        store = InMemorySessionClientStore()
        await store.set("sess-1", 1, ttl_seconds=300)
        await store.set("sess-1", 2, ttl_seconds=300)
        # In-memory store allows overwriting (TTL is irrelevant).
        assert await store.get("sess-1") == 2

    async def test_independent_sessions(self):
        store = InMemorySessionClientStore()
        await store.set("sess-a", 10, ttl_seconds=300)
        await store.set("sess-b", 20, ttl_seconds=300)
        assert await store.get("sess-a") == 10
        assert await store.get("sess-b") == 20


# ---------------------------------------------------------------------------
# Tests: MCPSessionClientBindingMiddleware — off mode
# ---------------------------------------------------------------------------


class TestMiddlewareOffMode:
    """In off mode the middleware is fully transparent."""

    def _middleware(self, store=None):
        return MCPSessionClientBindingMiddleware(
            _passthrough_app, mode="off", store=store or InMemorySessionClientStore()
        )

    async def test_off_mode_passes_through_always(self):
        mw = self._middleware()
        scope = _make_scope(
            path="/clients/5/drivers",
            session_id="sess-off",
            client_id_header=5,
        )
        collector = await _drive(mw, scope)
        assert collector.status == 200

    async def test_off_mode_does_not_bind(self):
        store = InMemorySessionClientStore()
        mw = self._middleware(store=store)
        scope = _make_scope(
            path="/clients/5/drivers",
            session_id="sess-off",
            client_id_header=5,
        )
        await _drive(mw, scope)
        # Store must not have been written.
        assert await store.get("sess-off") is None

    async def test_off_mode_mismatch_still_passes(self):
        store = InMemorySessionClientStore()
        # Pre-bind manually — off mode should ignore this.
        await store.set("sess-off2", 5, ttl_seconds=300)
        mw = self._middleware(store=store)
        scope = _make_scope(
            path="/clients/7/drivers",
            session_id="sess-off2",
            client_id_header=7,
        )
        collector = await _drive(mw, scope)
        assert collector.status == 200


# ---------------------------------------------------------------------------
# Tests: MCPSessionClientBindingMiddleware — no session header
# ---------------------------------------------------------------------------


class TestMiddlewareNoSessionHeader:
    async def test_no_session_passes_through(self):
        store = InMemorySessionClientStore()
        mw = MCPSessionClientBindingMiddleware(
            _passthrough_app, mode="enforce", store=store
        )
        scope = _make_scope(path="/clients/5/drivers")
        collector = await _drive(mw, scope)
        assert collector.status == 200

    async def test_no_session_does_not_write_store(self):
        store = InMemorySessionClientStore()
        mw = MCPSessionClientBindingMiddleware(
            _passthrough_app, mode="enforce", store=store
        )
        scope = _make_scope(path="/clients/5/drivers")
        await _drive(mw, scope)
        # Nothing should have been stored.
        assert await store.get("any") is None


# ---------------------------------------------------------------------------
# Tests: MCPSessionClientBindingMiddleware — fresh session binding
# ---------------------------------------------------------------------------


class TestMiddlewareFreshSessionBinding:
    async def test_first_request_binds_client_id_from_header(self):
        store = InMemorySessionClientStore()
        mw = MCPSessionClientBindingMiddleware(
            _passthrough_app, mode="enforce", store=store, session_ttl_seconds=300
        )
        scope = _make_scope(session_id="sess-fresh", client_id_header=5)
        collector = await _drive(mw, scope)
        assert collector.status == 200
        assert await store.get("sess-fresh") == 5

    async def test_first_request_binds_client_id_from_path(self):
        store = InMemorySessionClientStore()
        mw = MCPSessionClientBindingMiddleware(
            _passthrough_app, mode="enforce", store=store, session_ttl_seconds=300
        )
        scope = _make_scope(path="/api/v1/carriers/99/drivers", session_id="sess-path")
        collector = await _drive(mw, scope)
        assert collector.status == 200
        assert await store.get("sess-path") == 99

    async def test_first_request_no_client_id_does_not_bind(self):
        store = InMemorySessionClientStore()
        mw = MCPSessionClientBindingMiddleware(
            _passthrough_app, mode="enforce", store=store, session_ttl_seconds=300
        )
        scope = _make_scope(session_id="sess-empty")
        collector = await _drive(mw, scope)
        assert collector.status == 200
        assert await store.get("sess-empty") is None

    async def test_header_takes_precedence_over_path(self):
        store = InMemorySessionClientStore()
        mw = MCPSessionClientBindingMiddleware(
            _passthrough_app, mode="enforce", store=store, session_ttl_seconds=300
        )
        # Header says 5, path says 42.
        scope = _make_scope(
            path="/clients/42/drivers",
            session_id="sess-precedence",
            client_id_header=5,
        )
        await _drive(mw, scope)
        # Header wins.
        assert await store.get("sess-precedence") == 5


# ---------------------------------------------------------------------------
# Tests: MCPSessionClientBindingMiddleware — enforce mode
# ---------------------------------------------------------------------------


class TestMiddlewareEnforceMode:
    """enforce mode: mismatch → 403; match → 200; fresh → bind + 200."""

    def _middleware(self, store: InMemorySessionClientStore):
        return MCPSessionClientBindingMiddleware(
            _passthrough_app, mode="enforce", store=store, session_ttl_seconds=300
        )

    async def test_same_client_id_passes(self):
        """Session init with client_id=5; subsequent request with client_id=5 → ok."""
        store = InMemorySessionClientStore()
        mw = self._middleware(store)

        # First request — binds.
        scope1 = _make_scope(session_id="sess-e", client_id_header=5)
        c1 = await _drive(mw, scope1)
        assert c1.status == 200
        assert await store.get("sess-e") == 5

        # Second request — same client_id.
        scope2 = _make_scope(session_id="sess-e", client_id_header=5)
        c2 = await _drive(mw, scope2)
        assert c2.status == 200

    async def test_different_client_id_returns_403(self):
        """Session init with client_id=5; subsequent request with client_id=7 → 403."""
        store = InMemorySessionClientStore()
        mw = self._middleware(store)

        # Bind to 5.
        scope1 = _make_scope(session_id="sess-e2", client_id_header=5)
        await _drive(mw, scope1)

        # Attempt to use client_id=7.
        scope2 = _make_scope(session_id="sess-e2", client_id_header=7)
        c2 = await _drive(mw, scope2)
        assert c2.status == 403
        body = c2.json
        assert "5" in body["detail"]
        assert "7" in body["detail"]

    async def test_fresh_session_binds_on_first_request(self):
        """Fresh session; first request with client_id=5 → ok + binds."""
        store = InMemorySessionClientStore()
        mw = self._middleware(store)

        scope = _make_scope(session_id="sess-new", client_id_header=5)
        collector = await _drive(mw, scope)
        assert collector.status == 200
        assert await store.get("sess-new") == 5

    async def test_request_without_client_id_on_bound_session_passes(self):
        """Requests with no client_id on a bound session always pass through."""
        store = InMemorySessionClientStore()
        mw = self._middleware(store)

        await store.set("sess-e3", 5, 300)

        scope = _make_scope(session_id="sess-e3")  # no client_id
        c = await _drive(mw, scope)
        assert c.status == 200

    async def test_path_based_client_id_mismatch_returns_403(self):
        store = InMemorySessionClientStore()
        mw = self._middleware(store)

        await store.set("sess-path-mismatch", 5, 300)

        scope = _make_scope(path="/carriers/7/drivers", session_id="sess-path-mismatch")
        c = await _drive(mw, scope)
        assert c.status == 403

    async def test_non_http_scope_passes_through(self):
        store = InMemorySessionClientStore()
        mw = self._middleware(store)

        scope = {"type": "websocket", "path": "/ws", "headers": []}
        collector = _Collector()

        async def _receive():
            return {}

        await mw(scope, _receive, collector)
        # Middleware passed through to the inner app (passthrough responds 200).
        assert collector.status == 200


# ---------------------------------------------------------------------------
# Tests: MCPSessionClientBindingMiddleware — log_only mode
# ---------------------------------------------------------------------------


class TestMiddlewareLogOnlyMode:
    """log_only mode: mismatches are logged but the call proceeds."""

    def _middleware(self, store: InMemorySessionClientStore):
        return MCPSessionClientBindingMiddleware(
            _passthrough_app, mode="log_only", store=store, session_ttl_seconds=300
        )

    async def test_mismatch_passes_through_in_log_only(self):
        store = InMemorySessionClientStore()
        mw = self._middleware(store)

        # Bind to 5.
        scope1 = _make_scope(session_id="sess-log", client_id_header=5)
        await _drive(mw, scope1)

        # Different client_id — should NOT 403.
        scope2 = _make_scope(session_id="sess-log", client_id_header=7)
        c2 = await _drive(mw, scope2)
        assert c2.status == 200

    async def test_match_passes_through_in_log_only(self):
        store = InMemorySessionClientStore()
        mw = self._middleware(store)

        scope1 = _make_scope(session_id="sess-log2", client_id_header=5)
        await _drive(mw, scope1)

        scope2 = _make_scope(session_id="sess-log2", client_id_header=5)
        c2 = await _drive(mw, scope2)
        assert c2.status == 200

    async def test_fresh_session_binds_in_log_only(self):
        store = InMemorySessionClientStore()
        mw = self._middleware(store)

        scope = _make_scope(session_id="sess-log-fresh", client_id_header=5)
        c = await _drive(mw, scope)
        assert c.status == 200
        assert await store.get("sess-log-fresh") == 5


# ---------------------------------------------------------------------------
# Tests: MCPSessionClientBindingMiddleware — Fix 5: fail-closed on store error
# ---------------------------------------------------------------------------


class TestMiddlewareStoreErrorBehavior:
    """Fix 5: in enforce mode, a store.get() error → 503 (fail-closed).
    In log_only / off modes the same error → pass-through (fail-open)."""

    class _ErrorStore:
        """Store that always raises on get()."""

        async def get(self, session_id: str) -> int | None:
            raise RuntimeError("Redis unreachable")

        async def set(self, session_id: str, client_id: int, ttl_seconds: int) -> None:
            pass

    async def test_enforce_mode_returns_503_on_store_error(self):
        """Fix 5: enforce mode must fail-closed when store.get() raises."""
        store = self._ErrorStore()
        mw = MCPSessionClientBindingMiddleware(
            _passthrough_app, mode="enforce", store=store, session_ttl_seconds=300
        )
        # Provide a session header so the binding check is reached.
        scope = _make_scope(session_id="sess-err", client_id_header=5)
        collector = await _drive(mw, scope)
        assert collector.status == 503
        body = collector.json
        assert body["detail"] == "session store unavailable"

    async def test_log_only_mode_passes_through_on_store_error(self):
        """In log_only mode the same store error is treated as fail-open."""
        store = self._ErrorStore()
        mw = MCPSessionClientBindingMiddleware(
            _passthrough_app, mode="log_only", store=store, session_ttl_seconds=300
        )
        scope = _make_scope(session_id="sess-err-log", client_id_header=5)
        collector = await _drive(mw, scope)
        assert collector.status == 200

    async def test_off_mode_never_reaches_store(self):
        """In off mode the store is never consulted at all."""
        store = self._ErrorStore()
        mw = MCPSessionClientBindingMiddleware(
            _passthrough_app, mode="off", store=store, session_ttl_seconds=300
        )
        scope = _make_scope(session_id="sess-err-off", client_id_header=5)
        # off mode short-circuits before calling store.get() → no 503.
        collector = await _drive(mw, scope)
        assert collector.status == 200


# ---------------------------------------------------------------------------
# Helpers for Redis store tests
# ---------------------------------------------------------------------------


def _make_redis_store() -> RedisSessionClientStore:
    """Return a RedisSessionClientStore with a pre-injected AsyncMock client."""
    store = RedisSessionClientStore("redis://fake")
    store._client = AsyncMock()
    return store


# ---------------------------------------------------------------------------
# Tests: RedisSessionClientStore — get()
# ---------------------------------------------------------------------------


class TestRedisSessionClientStoreGet:
    async def test_get_returns_stored_client_id(self):
        """client.get() returns a JSON-encoded int → get() returns that int."""
        store = _make_redis_store()
        store._client.get = AsyncMock(return_value='"42"')
        result = await store.get("sess-redis-1")
        assert result == 42

    async def test_get_returns_none_when_key_missing(self):
        """client.get() returns None (key absent) → get() returns None."""
        store = _make_redis_store()
        store._client.get = AsyncMock(return_value=None)
        result = await store.get("sess-missing")
        assert result is None

    async def test_get_returns_none_on_connection_error(self):
        """client.get() raises → get() returns None (fail-open on reads)."""
        store = _make_redis_store()
        store._client.get = AsyncMock(side_effect=ConnectionError("Redis down"))
        result = await store.get("sess-err")
        assert result is None

    async def test_get_returns_none_on_invalid_json(self):
        """client.get() returns a non-JSON string → get() returns None."""
        store = _make_redis_store()
        store._client.get = AsyncMock(return_value="not-json")
        result = await store.get("sess-bad-json")
        assert result is None

    async def test_get_uses_correct_key_format(self):
        """get() constructs the Redis key as mcp:session:client:{session_id}."""
        store = _make_redis_store()
        store._client.get = AsyncMock(return_value=None)
        await store.get("my-session-id")
        store._client.get.assert_called_once_with("mcp:session:client:my-session-id")


# ---------------------------------------------------------------------------
# Tests: RedisSessionClientStore — set()
# ---------------------------------------------------------------------------


class TestRedisSessionClientStoreSet:
    async def test_set_calls_redis_set_with_json_and_ttl(self):
        """set() calls client.set() with the JSON-encoded client_id and the given TTL."""
        store = _make_redis_store()
        store._client.set = AsyncMock(return_value=True)
        await store.set("sess-set", 7, ttl_seconds=300)
        store._client.set.assert_called_once_with(
            "mcp:session:client:sess-set",
            json.dumps(7),
            ex=300,
        )

    async def test_set_min_ttl_is_one(self):
        """set() enforces a minimum TTL of 1 even when ttl_seconds=0."""
        store = _make_redis_store()
        store._client.set = AsyncMock(return_value=True)
        await store.set("sess-ttl0", 5, ttl_seconds=0)
        store._client.set.assert_called_once_with(
            "mcp:session:client:sess-ttl0",
            json.dumps(5),
            ex=1,
        )

    async def test_set_swallows_connection_error(self):
        """set() swallows Redis exceptions — no exception propagated (fail-open)."""
        store = _make_redis_store()
        store._client.set = AsyncMock(side_effect=ConnectionError("Redis down"))
        # Must not raise.
        await store.set("sess-set-err", 3, ttl_seconds=60)


# ---------------------------------------------------------------------------
# Tests: RedisSessionClientStore — _get_client() lazy initialisation
# ---------------------------------------------------------------------------


class TestRedisSessionClientStoreGetClient:
    async def test_get_client_lazy_init(self):
        """_get_client() initialises _client lazily on first call and reuses it.

        The key behaviours verified:
        - _client starts as None before any call.
        - After the first call, _client is set to the object returned by from_url.
        - A second call returns the same object without calling from_url again.
        """
        import redis.asyncio as real_aioredis

        store = RedisSessionClientStore("redis://fake-lazy")
        assert store._client is None

        mock_redis_client = MagicMock()

        # Patch from_url on the real redis.asyncio module so the local import
        # inside _get_client picks up our mock regardless of the import cache.
        with patch.object(
            real_aioredis, "from_url", return_value=mock_redis_client
        ) as mock_from_url:
            client_first = await store._get_client()
            client_second = await store._get_client()

        # from_url called exactly once — second call reuses the cached client.
        mock_from_url.assert_called_once()
        assert client_first is mock_redis_client
        assert client_second is mock_redis_client

    async def test_get_client_redis_import_error(self):
        """_get_client() raises RuntimeError when redis is not installed."""
        import builtins

        import pytest

        store = RedisSessionClientStore("redis://fake-no-redis")
        assert store._client is None

        real_import = builtins.__import__

        def _fake_import(name, *args, **kwargs):
            if name in ("redis", "redis.asyncio"):
                raise ImportError("No module named 'redis'")
            return real_import(name, *args, **kwargs)

        # Also remove redis from sys.modules cache so the import is re-evaluated.
        saved_redis = sys.modules.pop("redis", None)
        saved_redis_asyncio = sys.modules.pop("redis.asyncio", None)
        try:
            with patch("builtins.__import__", side_effect=_fake_import):
                with pytest.raises(RuntimeError, match="redis package is required"):
                    await store._get_client()
        finally:
            if saved_redis is not None:
                sys.modules["redis"] = saved_redis
            if saved_redis_asyncio is not None:
                sys.modules["redis.asyncio"] = saved_redis_asyncio


# ---------------------------------------------------------------------------
# Tests: make_default_session_client_store factory
# ---------------------------------------------------------------------------


class TestMakeDefaultSessionClientStore:
    def test_factory_uses_settings_redis_url(self):
        """Factory returns a RedisSessionClientStore using REDIS_URL from settings."""
        mock_settings = MagicMock()
        mock_settings.REDIS_URL = "redis://myhost:6380/1"

        # get_settings is imported locally inside make_default_session_client_store,
        # so we patch it at the source module rather than on session_binding.
        with patch("src.settings.get_settings", return_value=mock_settings):
            store = make_default_session_client_store()

        assert isinstance(store, RedisSessionClientStore)
        assert store._redis_url == "redis://myhost:6380/1"

    def test_factory_falls_back_when_no_redis_url(self):
        """Factory falls back to redis://localhost:6379/0 when REDIS_URL is None."""
        mock_settings = MagicMock()
        mock_settings.REDIS_URL = None

        with patch("src.settings.get_settings", return_value=mock_settings):
            store = make_default_session_client_store()

        assert isinstance(store, RedisSessionClientStore)
        assert store._redis_url == "redis://localhost:6379/0"


# ---------------------------------------------------------------------------
# Tests: helper edge cases
# ---------------------------------------------------------------------------


class TestExtractSessionIdEdgeCases:
    def test_unicode_error_returns_none(self):
        """_extract_session_id() returns None when the header value can't be decoded."""
        # Construct a raw bytes header value that is not valid UTF-8.
        invalid_utf8 = b"\xff\xfe"
        headers = [(b"mcp-session-id", invalid_utf8)]
        result = _extract_session_id(headers)
        assert result is None


class TestGetTtl:
    def test_get_ttl_from_settings(self):
        """_get_ttl() returns ACCESS_TOKEN_EXPIRE_MINUTES * 60 from settings."""
        mock_settings = MagicMock()
        mock_settings.ACCESS_TOKEN_EXPIRE_MINUTES = 30

        mw = MCPSessionClientBindingMiddleware(_passthrough_app, mode="log_only")

        # get_settings is imported locally inside _get_ttl.
        with patch("src.settings.get_settings", return_value=mock_settings):
            ttl = mw._get_ttl()

        assert ttl == 1800  # 30 * 60

    def test_get_ttl_settings_error_falls_back_to_3600(self):
        """_get_ttl() returns 3600 (safe fallback) when settings cannot be loaded."""
        mw = MCPSessionClientBindingMiddleware(_passthrough_app, mode="log_only")

        with patch(
            "src.settings.get_settings",
            side_effect=RuntimeError("settings unavailable"),
        ):
            ttl = mw._get_ttl()

        assert ttl == 3600

    def test_get_ttl_returns_cached_value_on_second_call(self):
        """_get_ttl() caches the computed TTL so settings is only called once."""
        mock_settings = MagicMock()
        mock_settings.ACCESS_TOKEN_EXPIRE_MINUTES = 60

        mw = MCPSessionClientBindingMiddleware(_passthrough_app, mode="log_only")

        with patch("src.settings.get_settings", return_value=mock_settings) as mock_get:
            mw._get_ttl()
            mw._get_ttl()

        # Settings should only be queried once; second call hits the cache.
        mock_get.assert_called_once()


# ---------------------------------------------------------------------------
# Tests: middleware — store.set() error during initial binding
# ---------------------------------------------------------------------------


class TestMiddlewareBindingStoreSetError:
    """When store.set() raises during the first bind, the request still passes through."""

    class _SetErrorStore:
        """Store where set() raises but get() returns None (unbound session)."""

        async def get(self, session_id: str) -> int | None:
            return None  # session is unbound

        async def set(self, session_id: str, client_id: int, ttl_seconds: int) -> None:
            raise RuntimeError("Redis write failed")

    async def test_binding_store_set_error_still_passes_through(self):
        """store.set() raising during initial binding does not block the request."""
        store = self._SetErrorStore()
        mw = MCPSessionClientBindingMiddleware(
            _passthrough_app,
            mode="enforce",
            store=store,
            session_ttl_seconds=300,
        )
        scope = _make_scope(session_id="sess-set-fail", client_id_header=5)
        collector = await _drive(mw, scope)
        # Despite the set() error, the request must complete normally.
        assert collector.status == 200
