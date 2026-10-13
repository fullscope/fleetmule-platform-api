"""Access-token cache for generic connectors.

Redis first (shared across API workers and Celery), so a refresh done by one
process is seen by the others and a disconnect drops the token everywhere.
When Redis is unconfigured or down, an in-process dict takes over; the Redis
client is then left alone for ``_REDIS_RETRY_SECONDS`` so an outage costs one
failed connect, not one per tool call.

Values are Fernet-encrypted at rest in Redis (the same service that protects
the database columns), TTL = token expiry minus ``EXPIRY_SLACK_SECONDS``.
"""

from __future__ import annotations

import asyncio
import time
import uuid
import weakref
from collections.abc import AsyncIterator
from contextlib import asynccontextmanager
from typing import Any

import structlog
from fleetmule_core.db.encryption import get_encryption_service

from src.settings import get_settings

logger = structlog.get_logger(__name__)

#: Ceiling on any cached token's life. A disconnect that could not reach Redis
#: (so could not drop the entry) is therefore stale for at most this long.
MAX_TTL_SECONDS = 600
#: A token is refreshed this long before its real expiry.
EXPIRY_SLACK_SECONDS = 60
_KEY_PREFIX = "fm:connector_token"
_REDIS_RETRY_SECONDS = 30.0
_REDIS_TIMEOUT_SECONDS = 1.0

# (user_id, slug) -> (monotonic_deadline, token). Fallback only.
_local: dict[tuple[int, str], tuple[float, str]] = {}
_claimed: dict[str, float] = {}
_local_locks: weakref.WeakValueDictionary[str, asyncio.Lock] = (
    weakref.WeakValueDictionary()
)
# Above http.REQUEST_DEADLINE_SECONDS (20 s) plus DB time, so the lock cannot
# expire while the refresh it protects is still running.
_REFRESH_LOCK_TTL_MS = 30_000
_REFRESH_LOCK_WAIT_SECONDS = 10.0
_RELEASE_LUA = (
    "if redis.call('get', KEYS[1]) == ARGV[1] then "
    "return redis.call('del', KEYS[1]) else return 0 end"
)
_redis_client: Any = None
_redis_down_until = 0.0


def _key(user_id: int, slug: str) -> str:
    return f"{_KEY_PREFIX}:{user_id}:{slug}"


def _redis() -> Any | None:
    global _redis_client
    if time.monotonic() < _redis_down_until:
        return None
    url = get_settings().REDIS_URL
    if not url:
        return None
    if _redis_client is None:
        from redis.asyncio import Redis  # noqa: PLC0415

        _redis_client = Redis.from_url(
            url,
            socket_connect_timeout=_REDIS_TIMEOUT_SECONDS,
            socket_timeout=_REDIS_TIMEOUT_SECONDS,
        )
    return _redis_client


def _mark_redis_down(exc: Exception) -> None:
    global _redis_down_until
    _redis_down_until = time.monotonic() + _REDIS_RETRY_SECONDS
    logger.warning("connector_token_cache_redis_unavailable", error=str(exc)[:200])


def reset_for_tests() -> None:
    global _redis_client, _redis_down_until
    _local.clear()
    _claimed.clear()
    _local_locks.clear()
    _redis_client = None
    _redis_down_until = 0.0


async def get(user_id: int, slug: str) -> str | None:
    client = _redis()
    if client is not None:
        try:
            raw = await client.get(_key(user_id, slug))
        except Exception as e:
            _mark_redis_down(e)
        else:
            if raw is None:
                return None
            try:
                return get_encryption_service().decrypt(
                    raw.decode() if isinstance(raw, bytes) else raw
                )
            except Exception:
                return None
    entry = _local.get((user_id, slug))
    if entry and entry[0] > time.monotonic():
        return entry[1]
    return None


async def put(user_id: int, slug: str, token: str, ttl_seconds: int) -> None:
    """Cache *token* for ``ttl_seconds`` (callers pass expiry minus slack)."""
    ttl_seconds = min(ttl_seconds, MAX_TTL_SECONDS)
    if ttl_seconds <= 0:
        return
    client = _redis()
    if client is not None:
        try:
            await client.set(
                _key(user_id, slug),
                get_encryption_service().encrypt(token),
                ex=ttl_seconds,
            )
            return
        except Exception as e:
            _mark_redis_down(e)
    _local[(user_id, slug)] = (time.monotonic() + ttl_seconds, token)


async def drop(user_id: int, slug: str) -> None:
    _local.pop((user_id, slug), None)
    client = _redis()
    if client is None:
        return
    try:
        await client.delete(_key(user_id, slug))
    except Exception as e:
        # The entry may outlive a disconnect; MAX_TTL_SECONDS bounds it.
        logger.error("connector_token_cache_drop_failed", slug=slug, error=str(e)[:200])
        _mark_redis_down(e)


async def claim_once(name: str, ttl_seconds: int) -> bool:
    """Claim *name* exactly once within ``ttl_seconds`` (Redis ``SET NX EX``).

    ``False`` means somebody already claimed it. When Redis is unavailable the
    claim is per-process only, which still stops a replay on the same worker.
    """
    key = f"fm:connector_claim:{name}"
    client = _redis()
    if client is not None:
        try:
            return bool(await client.set(key, "1", nx=True, ex=ttl_seconds))
        except Exception as e:
            _mark_redis_down(e)
    now = time.monotonic()
    for stale in [k for k, deadline in _claimed.items() if deadline <= now]:
        _claimed.pop(stale, None)
    if key in _claimed:
        return False
    _claimed[key] = now + ttl_seconds
    return True


@asynccontextmanager
async def refresh_lock(user_id: int, slug: str) -> AsyncIterator[None]:
    """Serialise token refreshes for one (user, connector) across processes.

    A process-local lock first (cheap, keeps one worker from queueing on
    Redis), then a Redis ``SET NX PX`` lock released by compare-and-delete.
    Waiting is bounded: on timeout or Redis trouble we carry on unlocked and
    the caller re-reads the stored token, which is the safe fallback.
    """
    name = f"{user_id}:{slug}"
    local = _local_locks.get(name)
    if local is None:
        local = asyncio.Lock()
        _local_locks[name] = local
    async with local:
        client = _redis()
        key = f"fm:connector_refresh:{name}"
        owner = uuid.uuid4().hex
        held = False
        if client is not None:
            deadline = time.monotonic() + _REFRESH_LOCK_WAIT_SECONDS
            try:
                while True:
                    if await client.set(key, owner, nx=True, px=_REFRESH_LOCK_TTL_MS):
                        held = True
                        break
                    if time.monotonic() >= deadline:
                        logger.warning("connector_refresh_lock_timeout", slug=slug)
                        break
                    await asyncio.sleep(0.2)
            except Exception as e:
                _mark_redis_down(e)
        try:
            yield
        finally:
            if held and client is not None:
                try:
                    await client.eval(_RELEASE_LUA, 1, key, owner)
                except Exception as e:
                    _mark_redis_down(e)
