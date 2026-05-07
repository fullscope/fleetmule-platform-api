"""ASGI rate-limiting middleware for the MCP sub-app (P5.6).

Limits requests per authenticated user (keyed on the JWT ``sub`` claim) with
a fallback to the client IP address when no valid bearer token is present.
This protects against runaway tool-call loops and external abuse without
breaking normal usage.

Three operating modes controlled by ``MCP_RATE_LIMIT_MODE``:

``off``
    Middleware is a transparent pass-through — no counting, no blocking.

``log_only``  *(default)*
    Requests are always allowed through. When a request *would have* exceeded
    the limit a structured log event ``mcp.rate_limit.hit`` is emitted with
    ``user_id``, ``limit``, ``endpoint``, and ``would_block=True``.  Use this
    for an observation window before flipping to ``enforce``.

``enforce``
    Requests that exceed the configured limit are rejected immediately with
    ``429 Too Many Requests`` and a ``Retry-After`` header.  Requests within
    the limit are still logged at DEBUG level.

Storage
-------
The underlying ``limits`` library is used for counting.  In production the
Redis-backed storage is used (via ``REDIS_URL`` from settings); during tests
or when Redis is unavailable the middleware falls back to an in-process
``MemoryStorage`` and emits a warning log.

Usage in main.py::

    from src.mcp.rate_limit_middleware import MCPRateLimitMiddleware

    _mcp_http_app_with_rate_limit = MCPRateLimitMiddleware(
        _mcp_http_app_with_bot_auth,
        mode=settings.MCP_RATE_LIMIT_MODE,
        limit_string=settings.MCP_RATE_LIMIT,
        redis_url=settings.REDIS_URL,
    )
    app.mount(settings.MCP_PATH, _mcp_http_app_with_rate_limit)
"""

from __future__ import annotations

import asyncio
import json
import math
import time
from typing import Any, Literal

import structlog
from limits import RateLimitItem, parse
from limits.aio.storage import MemoryStorage, RedisStorage, Storage
from limits.aio.strategies import MovingWindowRateLimiter

logger = structlog.get_logger(__name__)


def _extract_bearer_sub(scope: dict[str, Any]) -> str | None:
    """Extract the ``sub`` claim from a Bearer JWT without full verification.

    We intentionally skip signature verification here — the request will be
    fully authenticated by FastMCP's auth layer later in the stack.  We only
    need the ``sub`` to build a rate-limit key; an attacker who forges a ``sub``
    cannot gain extra budget because the downstream auth will still reject them.

    Returns ``None`` when the Authorization header is absent, malformed, or
    the token cannot be decoded.
    """
    headers: list[tuple[bytes, bytes]] = scope.get("headers", [])
    auth_value: str | None = None
    for name, value in headers:
        if name.lower() == b"authorization":
            auth_value = value.decode("latin-1")
            break

    if not auth_value or not auth_value.startswith("Bearer "):
        return None

    raw_token = auth_value[len("Bearer ") :]
    try:
        import base64

        # JWT has three dot-separated parts; decode the payload (index 1).
        parts = raw_token.split(".")
        if len(parts) != 3:
            return None
        # Add correct padding — length mod 4, so 0 extra chars when
        # the segment is already 4-aligned (avoids double-padding).
        payload_b64 = parts[1]
        payload_b64 = payload_b64 + "=" * (-len(payload_b64) % 4)
        payload_bytes = base64.urlsafe_b64decode(payload_b64)
        claims = json.loads(payload_bytes)
        return str(claims.get("sub")) if claims.get("sub") is not None else None
    except Exception:
        logger.warning("rate_limit_check_error", exc_info=True)
        return None


def _get_client_ip(scope: dict[str, Any]) -> str:
    """Extract the best-effort client IP from an ASGI HTTP scope.

    Tries ``X-Forwarded-For`` first (set by ProxyHeadersMiddleware in prod),
    then falls back to the raw ``client`` tuple in the ASGI scope.
    """
    headers: list[tuple[bytes, bytes]] = scope.get("headers", [])
    for name, value in headers:
        if name.lower() == b"x-forwarded-for":
            # X-Forwarded-For may contain a comma-separated list; take the first.
            first_ip = value.decode("latin-1").split(",")[0].strip()
            if first_ip:
                return first_ip

    client = scope.get("client")
    if client and isinstance(client, (list, tuple)) and len(client) >= 1:
        return str(client[0])

    return "unknown"


def _build_rate_limit_key(scope: dict[str, Any]) -> tuple[str, bool]:
    """Return ``(key, is_authenticated)`` for the given ASGI scope.

    ``is_authenticated=True`` when the key was derived from a JWT ``sub``
    claim; ``False`` when it fell back to the client IP address.

    Security note: when a bearer token is present we key by ``"{sub}:{ip}"``
    rather than just ``sub``.  An unauthenticated attacker can forge any
    ``sub`` claim (the downstream auth will still reject them), but the forged
    key now consumes the *attacker's own IP budget*, not the victim's.
    """
    ip = _get_client_ip(scope)
    sub = _extract_bearer_sub(scope)
    if sub is not None:
        return f"mcp:user:{sub}:{ip}", True
    return f"mcp:ip:{ip}", False


async def _build_storage_async(redis_url: str | None) -> Storage:
    """Create an async rate-limit storage backend.

    Tries Redis first when ``redis_url`` is supplied; falls back to in-process
    ``MemoryStorage`` (safe for single-process deploys, tests, and local dev).
    The probe is awaited so it does not block the event loop.
    """
    if redis_url:
        try:
            storage = RedisStorage(redis_url)
            # Probe connectivity — async check() sends a real command to Redis.
            await storage.check()
            logger.info("mcp_rate_limit_storage", backend="redis", url=redis_url)
            return storage
        except Exception as exc:
            logger.warning(
                "mcp_rate_limit_storage_fallback",
                reason=str(exc),
                fallback="memory",
            )

    logger.info("mcp_rate_limit_storage", backend="memory")
    return MemoryStorage()


async def _send_429(send: Any, retry_after: int) -> None:
    """Emit a minimal ``429 Too Many Requests`` ASGI response."""
    body = json.dumps(
        {
            "detail": "Rate limit exceeded. Try again later.",
            "retry_after": retry_after,
        }
    ).encode()
    await send(
        {
            "type": "http.response.start",
            "status": 429,
            "headers": [
                (b"content-type", b"application/json"),
                (b"content-length", str(len(body)).encode()),
                (b"retry-after", str(retry_after).encode()),
            ],
        }
    )
    await send({"type": "http.response.body", "body": body, "more_body": False})


class MCPRateLimitMiddleware:
    """ASGI middleware that rate-limits requests to the MCP sub-app.

    Parameters
    ----------
    app:
        The wrapped ASGI application.
    mode:
        ``"off"`` | ``"log_only"`` | ``"enforce"`` — controls behaviour.
    limit_string:
        A ``limits``-compatible rate string, e.g. ``"120/minute"`` or
        ``"10/second"``.
    redis_url:
        Optional Redis URL for distributed rate-limit storage.  Falls back to
        in-process ``MemoryStorage`` when ``None`` or unreachable.
    storage:
        Optional pre-built storage backend (for unit tests that want to inject
        an ``MemoryStorage`` directly without touching settings).
    """

    def __init__(
        self,
        app,
        *,
        mode: Literal["off", "log_only", "enforce"] = "log_only",
        limit_string: str = "120/minute",
        redis_url: str | None = None,
        storage: Storage | None = None,
    ) -> None:
        self._app = app
        self._mode = mode
        self._limit: RateLimitItem = parse(limit_string)
        self._limit_string = limit_string
        self._redis_url = redis_url
        # When a pre-built storage is provided (tests) wire it up immediately.
        # Otherwise, storage is initialised lazily on the first request so the
        # async Redis probe does not run at import time.
        if storage is not None:
            self._limiter: MovingWindowRateLimiter | None = MovingWindowRateLimiter(
                storage
            )
        else:
            self._limiter = None
        self._init_lock: asyncio.Lock = asyncio.Lock()

    async def _get_limiter(self) -> MovingWindowRateLimiter:
        """Return the limiter, initialising storage on first call."""
        if self._limiter is not None:
            return self._limiter
        async with self._init_lock:
            # Double-checked locking: another coroutine may have finished init
            # while we were waiting for the lock.
            if self._limiter is None:
                _storage = await _build_storage_async(self._redis_url)
                self._limiter = MovingWindowRateLimiter(_storage)
        return self._limiter  # type: ignore[return-value]

    async def __call__(self, scope: dict[str, Any], receive: Any, send: Any) -> None:
        # Only inspect HTTP requests — pass WebSocket / lifespan through.
        if scope["type"] != "http" or self._mode == "off":
            await self._app(scope, receive, send)
            return

        key, is_authenticated = _build_rate_limit_key(scope)
        path = scope.get("path", "")
        key_type = "user" if is_authenticated else "ip"

        limiter = await self._get_limiter()

        # Count the request against the limit.
        allowed = await limiter.hit(self._limit, key)

        if allowed:
            logger.debug(
                "mcp.rate_limit.hit",
                key=key,
                key_type=key_type,
                limit=self._limit_string,
                endpoint=path,
                allowed=True,
            )
            await self._app(scope, receive, send)
            return

        # Compute Retry-After from window stats.
        stats = await limiter.get_window_stats(self._limit, key)
        retry_after = max(1, math.ceil(stats.reset_time - time.time()))

        log_event = {
            "key": key,
            "key_type": key_type,
            "limit": self._limit_string,
            "endpoint": path,
            "retry_after": retry_after,
            "allowed": False,
        }

        if self._mode == "log_only":
            logger.warning("mcp.rate_limit.hit", **log_event, would_block=True)
            await self._app(scope, receive, send)
        else:
            # enforce mode
            logger.warning("mcp.rate_limit.hit", **log_event, blocked=True)
            await _send_429(send, retry_after)
