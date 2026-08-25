"""MCP session → client_id binding (P5.5).

Prevents lateral tenant movement by binding each MCP Mcp-Session-Id to a
single ``client_id`` at session-init time.

Scope — read before relying on this
-----------------------------------
Two conditions must both hold for this middleware to reject anything, and on
the Streamable HTTP surface neither does:

1. The request must carry an explicit ``client_id``.  A JSON-RPC tool call
   carries the carrier in its *body*, which this middleware never parses, so
   ``requested_client_id`` is ``None`` and every branch falls through to the
   inner app — including in ``enforce`` mode against a bound session.  Neither
   source can supply one here: no caller sends ``X-Fleetmule-Client-Id``, and
   the request path is the MCP endpoint itself, never a ``/carriers/{id}/``
   URL.
2. The request must carry an ``Mcp-Session-Id``.  The MCP app is served
   statelessly, so none is issued.

Condition 1 held before stateless mode too, so this is not something the
transport change took away, and reverting that change would not bring it
back.  RBAC (``user_carrier_roles``, enforced per request downstream) is what
actually separates tenants here.  Making this effective means moving the
check in-band — a ``fastmcp`` ``Middleware`` on ``on_call_tool``, reading the
carrier from the tool arguments and the identity from ``get_access_token()``
— which is a different design, not a config change.

How it works
------------
On the very first request that carries both an ``Mcp-Session-Id`` header and a
``client_id`` (as an ``X-Fleetmule-Client-Id`` header OR as a URL path segment
``/carriers/{client_id}/...``), the middleware records the mapping:

    session_id → client_id

in the configured session store (Redis in production, in-memory in tests).

On every subsequent request with the same session, the observed ``client_id``
must match the stored one.  When it does not:

- ``off``       — binding is skipped entirely; middleware is transparent.
- ``log_only``  — mismatch is logged at WARNING level, call proceeds.
- ``enforce``   — mismatch returns HTTP 403 immediately.

The structured log event ``mcp.session.client_mismatch`` carries:

    session_id, session_client_id, requested_client_id, user_id, tool_name

Admin / super-admin users are still subject to binding: their first explicit
``client_id`` selection fixes the session.  Switching clients requires a new
MCP session.

Session store interface
-----------------------
Any object that satisfies ``SessionClientStore`` can be used:

    async def get(session_id: str) -> int | None
    async def set(session_id: str, client_id: int, ttl_seconds: int) -> None

``InMemorySessionClientStore`` is provided for tests and single-process dev.
``RedisSessionClientStore`` is provided for production.
``make_default_session_client_store()`` builds the Redis-backed store from
settings when no explicit store is injected.
"""

from __future__ import annotations

import asyncio
import json
import re
from typing import Any, Literal, Protocol, runtime_checkable

import structlog

logger = structlog.get_logger(__name__)

# ---------------------------------------------------------------------------
# Regex to extract client_id from URL paths like /carriers/42/drivers
# ---------------------------------------------------------------------------

_CLIENT_ID_PATH_RE = re.compile(r"/carriers/(\d+)(?:/|$)")


def _extract_client_id_from_path(path: str) -> int | None:
    """Return the client_id embedded in a URL path segment, or None."""
    m = _CLIENT_ID_PATH_RE.search(path)
    if m:
        try:
            return int(m.group(1))
        except ValueError:
            return None
    return None


def _extract_client_id_from_headers(
    headers: list[tuple[bytes, bytes]],
) -> int | None:
    """Return the client_id from the ``X-Fleetmule-Client-Id`` header, or None."""
    for name, value in headers:
        if name.lower() == b"x-fleetmule-client-id":
            try:
                return int(value.decode())
            except (ValueError, UnicodeDecodeError):
                return None
    return None


def _extract_session_id(headers: list[tuple[bytes, bytes]]) -> str | None:
    """Return the ``Mcp-Session-Id`` header value, or None when absent."""
    for name, value in headers:
        if name.lower() == b"mcp-session-id":
            try:
                return value.decode()
            except UnicodeDecodeError:
                return None
    return None


def _extract_user_id(headers: list[tuple[bytes, bytes]]) -> str | None:
    """Return ``X-Fleetmule-User-Id`` or ``sub`` best-effort, or None."""
    for name, value in headers:
        if name.lower() == b"x-fleetmule-user-id":
            try:
                return value.decode()
            except UnicodeDecodeError:
                return None
    return None


# ---------------------------------------------------------------------------
# Session store protocol
# ---------------------------------------------------------------------------


@runtime_checkable
class SessionClientStore(Protocol):
    async def get(self, session_id: str) -> int | None:
        """Return the bound client_id for *session_id*, or None if unbound."""
        ...  # pragma: no cover

    async def set(self, session_id: str, client_id: int, ttl_seconds: int) -> None:
        """Bind *client_id* to *session_id* with the given TTL."""
        ...  # pragma: no cover


# ---------------------------------------------------------------------------
# In-memory implementation — for tests and single-process dev
# ---------------------------------------------------------------------------


class InMemorySessionClientStore:
    """Thread-safe in-memory session → client_id store (for tests/dev)."""

    def __init__(self) -> None:
        self._store: dict[str, int] = {}
        self._lock = asyncio.Lock()

    async def get(self, session_id: str) -> int | None:
        async with self._lock:
            return self._store.get(session_id)

    async def set(self, session_id: str, client_id: int, ttl_seconds: int) -> None:
        # TTL is intentionally ignored in the in-memory implementation —
        # tests control object lifetime via fixture scope.
        async with self._lock:
            self._store[session_id] = client_id


# ---------------------------------------------------------------------------
# Redis implementation — for production
# ---------------------------------------------------------------------------


class RedisSessionClientStore:
    """Redis-backed session → client_id store.

    Key format: ``mcp:session:client:{session_id}``
    Value: JSON-encoded integer (``"42"``) with EX TTL.
    """

    def __init__(self, redis_url: str) -> None:
        self._redis_url = redis_url
        self._client: Any = None

    async def _get_client(self) -> Any:
        if self._client is None:
            try:
                import redis.asyncio as aioredis  # noqa: PLC0415
            except ImportError as exc:
                raise RuntimeError(
                    "redis package is required for RedisSessionClientStore. "
                    "Install it with: uv add redis"
                ) from exc
            self._client = aioredis.from_url(
                self._redis_url,
                decode_responses=True,
                socket_connect_timeout=2,
                socket_timeout=2,
            )
        return self._client

    async def get(self, session_id: str) -> int | None:
        client = await self._get_client()
        key = f"mcp:session:client:{session_id}"
        try:
            value = await client.get(key)
        except Exception as exc:
            logger.warning(
                "mcp.session.store_read_error",
                session_id=session_id,
                error=str(exc),
            )
            return None
        if value is None:
            return None
        try:
            return int(json.loads(value))
        except (ValueError, TypeError):
            return None

    async def set(self, session_id: str, client_id: int, ttl_seconds: int) -> None:
        client = await self._get_client()
        key = f"mcp:session:client:{session_id}"
        try:
            await client.set(key, json.dumps(client_id), ex=max(ttl_seconds, 1))
        except Exception as exc:
            logger.warning(
                "mcp.session.store_write_error",
                session_id=session_id,
                client_id=client_id,
                error=str(exc),
            )


# ---------------------------------------------------------------------------
# Default factory
# ---------------------------------------------------------------------------


def make_default_session_client_store() -> RedisSessionClientStore:
    """Build a ``RedisSessionClientStore`` from application settings."""
    from src.settings import get_settings  # noqa: PLC0415

    s = get_settings()
    redis_url = s.REDIS_URL or "redis://localhost:6379/0"
    return RedisSessionClientStore(redis_url=redis_url)


# ---------------------------------------------------------------------------
# ASGI middleware
# ---------------------------------------------------------------------------

_Scope = dict
_Receive = Any
_Send = Any


async def _send_403(send: _Send, detail: str) -> None:
    """Emit a minimal 403 Forbidden ASGI response."""
    body = json.dumps({"detail": detail}).encode()
    await send(
        {
            "type": "http.response.start",
            "status": 403,
            "headers": [
                (b"content-type", b"application/json"),
                (b"content-length", str(len(body)).encode()),
            ],
        }
    )
    await send({"type": "http.response.body", "body": body, "more_body": False})


async def _send_503(send: _Send) -> None:
    """Emit a minimal 503 Service Unavailable ASGI response.

    Used in enforce mode when the session store is unreachable — we cannot
    validate the binding so we fail-closed rather than allow lateral movement.
    """
    body = json.dumps({"detail": "session store unavailable"}).encode()
    await send(
        {
            "type": "http.response.start",
            "status": 503,
            "headers": [
                (b"content-type", b"application/json"),
                (b"content-length", str(len(body)).encode()),
            ],
        }
    )
    await send({"type": "http.response.body", "body": body, "more_body": False})


class MCPSessionClientBindingMiddleware:
    """ASGI middleware that binds ``Mcp-Session-Id`` to a single ``client_id``.

    Parameters
    ----------
    app:
        The wrapped ASGI application.
    mode:
        ``"off"`` | ``"log_only"`` | ``"enforce"``
    store:
        A ``SessionClientStore`` implementation.  When *None*, a
        ``RedisSessionClientStore`` is built lazily from settings on the
        first request (production path).
    session_ttl_seconds:
        TTL for session bindings in the store.  Defaults to the JWT TTL from
        settings when not supplied.
    """

    def __init__(
        self,
        app,
        *,
        mode: Literal["off", "log_only", "enforce"] = "log_only",
        store: SessionClientStore | None = None,
        session_ttl_seconds: int | None = None,
    ) -> None:
        self._app = app
        self._mode = mode
        self._store = store  # None → lazy-init from settings
        self._session_ttl_seconds = session_ttl_seconds  # None → lazy-init

    def _get_store(self) -> SessionClientStore:
        if self._store is not None:
            return self._store
        self._store = make_default_session_client_store()
        return self._store

    def _get_ttl(self) -> int:
        if self._session_ttl_seconds is not None:
            return self._session_ttl_seconds
        try:
            from src.settings import get_settings  # noqa: PLC0415

            s = get_settings()
            # Use ACCESS_TOKEN_EXPIRE_MINUTES converted to seconds as TTL
            minutes: int = s.ACCESS_TOKEN_EXPIRE_MINUTES
            ttl = minutes * 60
            self._session_ttl_seconds = ttl
            return ttl
        except Exception:
            return 3600  # safe fallback: 1 hour

    async def __call__(self, scope: _Scope, receive: _Receive, send: _Send) -> None:
        # Only inspect HTTP requests — pass WebSocket / lifespan scopes through.
        if scope["type"] != "http" or self._mode == "off":
            await self._app(scope, receive, send)
            return

        headers: list[tuple[bytes, bytes]] = scope.get("headers", [])

        session_id = _extract_session_id(headers)
        if session_id is None:
            # No session header — this is a stateless request (e.g. initialize
            # before FastMCP assigns a session ID).  Pass through unchanged.
            await self._app(scope, receive, send)
            return

        # Resolve the client_id from the request: prefer explicit header,
        # fall back to URL path extraction.
        path: str = scope.get("path", "")
        requested_client_id = _extract_client_id_from_headers(
            headers
        ) or _extract_client_id_from_path(path)

        store = self._get_store()

        # Retrieve currently bound client_id for this session.
        try:
            bound_client_id = await store.get(session_id)
        except Exception as exc:
            logger.warning(
                "mcp.session.store_error",
                session_id=session_id,
                error=str(exc),
            )
            if self._mode == "enforce":
                # Fail-closed in enforce mode: a store error means we cannot
                # validate the binding, so we must refuse the request rather
                # than silently allow lateral tenant movement.
                await _send_503(send)
                return
            # log_only / off: fail-open — log and proceed without binding.
            await self._app(scope, receive, send)
            return

        if bound_client_id is None:
            # Session is unbound.  If the request carries a client_id, bind it now.
            if requested_client_id is not None:
                ttl = self._get_ttl()
                try:
                    await store.set(session_id, requested_client_id, ttl)
                    logger.info(
                        "mcp.session.client_bound",
                        session_id=session_id,
                        client_id=requested_client_id,
                        ttl_seconds=ttl,
                    )
                except Exception as exc:
                    logger.warning(
                        "mcp.session.store_error",
                        session_id=session_id,
                        client_id=requested_client_id,
                        error=str(exc),
                    )
            # No prior binding and no client_id on the request — proceed normally.
            await self._app(scope, receive, send)
            return

        # Session already bound.
        if requested_client_id is None or requested_client_id == bound_client_id:
            # No client_id on this request or it matches — OK.
            await self._app(scope, receive, send)
            return

        # Mismatch detected.
        user_id = _extract_user_id(headers)
        logger.warning(
            "mcp.session.client_mismatch",
            session_id=session_id,
            session_client_id=bound_client_id,
            requested_client_id=requested_client_id,
            user_id=user_id,
            path=path,
        )

        if self._mode == "enforce":
            await _send_403(
                send,
                f"Session is bound to client_id={bound_client_id}; "
                f"requested client_id={requested_client_id}. "
                "Start a new session to switch clients.",
            )
            return

        # log_only: fall through.
        await self._app(scope, receive, send)
