"""The async ``limits`` storage every rate limiter in this app counts in.

``limits``' async ``RedisStorage`` defaults to the ``coredis`` client, which is
not installed — constructing it raised "'coredis' prerequisite not available"
and every limiter that tried quietly fell back to per-process memory, so each
ECS task kept its own count. ``redis`` (redis-py) is installed and serves the
same storage through ``implementation="redispy"``.
"""

from __future__ import annotations

import structlog
from limits.aio.storage import MemoryStorage, RedisStorage, Storage

logger = structlog.get_logger(__name__)


def async_redis_uri(uri: str) -> str:
    """*uri* in the ``async+redis://`` / ``async+rediss://`` scheme ``limits`` reads."""
    return uri if uri.startswith("async+") else f"async+{uri}"


async def build_async_storage(uri: str | None, *, purpose: str) -> Storage:
    """Redis storage for *uri* when it answers, otherwise in-process memory.

    ``memory://`` or no *uri* is memory without a probe. The probe is a real
    round trip, so a Redis that is configured but unreachable is found here
    and logged once, rather than failing the first request it would count.
    """
    if uri and not uri.startswith("memory://"):
        try:
            storage = RedisStorage(
                async_redis_uri(uri),
                implementation="redispy",
                socket_timeout=0.5,
                socket_connect_timeout=0.5,
            )
            await storage.check()
            logger.info("rate_limit_storage", purpose=purpose, backend="redis")
            return storage
        except Exception as exc:
            logger.warning(
                "rate_limit_storage_fallback",
                purpose=purpose,
                reason=str(exc),
                fallback="memory",
            )

    logger.info("rate_limit_storage", purpose=purpose, backend="memory")
    return MemoryStorage()
