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
from typing import Any

from src.mcp.session_binding import (
    InMemorySessionClientStore,
    MCPSessionClientBindingMiddleware,
    SessionClientStore,
    _extract_client_id_from_headers,
    _extract_client_id_from_path,
    _extract_session_id,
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
