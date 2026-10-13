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

import time
from typing import Any

import structlog
from fleetmule_core.db.encryption import get_encryption_service

from src.settings import get_settings

logger = structlog.get_logger(__name__)

#: A token is refreshed this long before its real expiry.
EXPIRY_SLACK_SECONDS = 60
_KEY_PREFIX = "fm:connector_token"
_REDIS_RETRY_SECONDS = 30.0
_REDIS_TIMEOUT_SECONDS = 1.0

# (user_id, slug) -> (monotonic_deadline, token). Fallback only.
_local: dict[tuple[int, str], tuple[float, str]] = {}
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
        _mark_redis_down(e)
