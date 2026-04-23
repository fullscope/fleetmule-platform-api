"""JTI (JWT ID) replay-detection cache for MCP bot tokens.

Provides a pluggable interface so tests can inject an in-memory
implementation while production uses Redis.

Protocol contract
-----------------
``JtiCache.claim(jti, ttl_seconds) -> bool``
    Atomically try to claim a jti for the first time.
    Returns ``True`` when newly claimed (token is fresh).
    Returns ``False`` when the jti was already seen (replay attempt).
    **Raises** on connection / backend errors so that callers can decide the
    appropriate fail mode.  Callers MUST NOT silently swallow the exception
    and treat the token as valid unless they are operating in explicit
    log-only (fail-open) mode gated by ``MCP_STRICT_JTI=False``.

Fail-closed policy (matches live behavior as of P0-R3 fix)
-----------------------------------------------------------
On Redis error: ``RedisJtiCache.claim`` logs at ERROR level and re-raises.
``BotTokenVerifier.verify_token`` catches the exception and either:
  - Raises ``JtiCacheUnavailableError`` (MCP_STRICT_JTI=True, default) → HTTP 503.
  - Logs at ERROR level and allows through (MCP_STRICT_JTI=False, log-only mode).

On replay (claim returns False): ``BotTokenVerifier.verify_token`` raises
``JtiReplayError`` unconditionally → HTTP 403, regardless of MCP_STRICT_JTI.

Both paths are enforced at the ASGI boundary by ``BotApiKeyAuthMiddleware``.
Replay detection (``JtiReplayError``) is always a hard rejection — failing
open on a confirmed replay would reintroduce the vulnerability this cache is
designed to prevent.  Cache unavailability (``JtiCacheUnavailableError``) can
be softened to log-only via ``MCP_STRICT_JTI=False`` for gradual rollout, but
the default is fail-closed (strict mode).
"""

from __future__ import annotations

import asyncio
import time
from typing import Any, Protocol, runtime_checkable

import structlog

logger = structlog.get_logger(__name__)


# ---------------------------------------------------------------------------
# Protocol — the interface every cache implementation must satisfy
# ---------------------------------------------------------------------------


@runtime_checkable
class JtiCache(Protocol):
    async def claim(self, jti: str, ttl_seconds: int) -> bool:
        """Atomically claim a jti.

        Returns True if newly claimed, False if already seen.
        Raises on connection errors so the caller can fail-closed.
        """
        ...  # pragma: no cover


# ---------------------------------------------------------------------------
# In-memory implementation — for tests and single-process dev
# ---------------------------------------------------------------------------


class InMemoryJtiCache:
    """Thread-safe in-memory JTI cache backed by a plain dict.

    Entries expire after ``ttl_seconds`` (checked lazily on each call so
    no background sweeper thread is needed in tests).
    """

    def __init__(self) -> None:
        # Maps jti -> expiry_unix_timestamp
        self._store: dict[str, float] = {}
        self._lock = asyncio.Lock()

    async def claim(self, jti: str, ttl_seconds: int) -> bool:
        """Atomically claim a jti.  Returns True if new, False if replayed."""
        now = time.monotonic()
        async with self._lock:
            # Lazy expiry: remove stale entries before checking
            if jti in self._store and self._store[jti] <= now:
                del self._store[jti]

            if jti in self._store:
                return False  # already seen

            self._store[jti] = now + ttl_seconds
            return True


# ---------------------------------------------------------------------------
# Redis implementation — for production
# ---------------------------------------------------------------------------


class RedisJtiCache:
    """Redis-backed JTI replay cache using atomic SET NX EX.

    The key ``mcp:jti:<jti>`` is set with NX (only if not exists) and EX
    (TTL in seconds equal to the token's remaining lifetime).  If the key
    already existed, ``SET NX`` returns ``None`` / falsy, indicating replay.

    Fail-closed: any Redis connection error is re-raised to the caller.
    """

    def __init__(self, redis_url: str) -> None:
        self._redis_url = redis_url
        # Typed ``Any`` so pyright does not complain about ``.set()`` access on
        # the lazily-constructed redis.asyncio client.  The runtime type is
        # ``redis.asyncio.Redis`` but importing it at module load would make
        # ``redis`` a hard dependency for tests that don't need a real cache.
        self._client: Any = None

    async def _get_client(self) -> Any:
        """Lazy-init the async Redis client (import deferred to avoid hard
        dependency when Redis is not available in unit tests)."""
        if self._client is None:
            try:
                import redis.asyncio as aioredis  # noqa: PLC0415
            except ImportError as exc:
                raise RuntimeError(
                    "redis package is required for RedisJtiCache. "
                    "Install it with: uv add redis"
                ) from exc
            self._client = aioredis.from_url(
                self._redis_url,
                decode_responses=True,
                socket_connect_timeout=2,
                socket_timeout=2,
            )
        return self._client

    async def claim(self, jti: str, ttl_seconds: int) -> bool:
        """Atomically claim a jti using SET NX EX.

        Returns True if newly claimed, False if already seen.
        Raises on connection errors (fail-closed).
        """
        client = await self._get_client()
        key = f"mcp:jti:{jti}"
        try:
            result = await client.set(key, "1", nx=True, ex=max(ttl_seconds, 1))
        except Exception as exc:
            logger.error(
                "mcp_jti_cache_unavailable",
                error=str(exc),
                jti=jti,
            )
            raise  # fail-closed: caller must reject the token
        # result is the OK string on success, None if key already existed
        return result is not None


# ---------------------------------------------------------------------------
# Default factory — builds a RedisJtiCache from settings
# ---------------------------------------------------------------------------


def make_default_jti_cache() -> RedisJtiCache:
    """Build a ``RedisJtiCache`` from application settings.

    Import is deferred so this file remains importable even when settings
    are not yet loaded (e.g. in unit-test imports).
    """
    from src.settings import get_settings  # noqa: PLC0415

    s = get_settings()
    redis_url = s.REDIS_URL or "redis://localhost:6379/0"
    return RedisJtiCache(redis_url=redis_url)
