import structlog
from redis.asyncio import Redis

logger = structlog.get_logger(__name__)

DEDUP_TTL_SECONDS = 300  # 5 minutes


async def acquire_dedup_lock(redis: Redis, source_id: str, channel_type: str) -> bool:
    """Acquire a Redis lock to deduplicate messages by source_id.

    Returns True if the lock was acquired (message is new),
    False if the source_id was already processed.
    """
    key = f"uc:dedup:{channel_type}:{source_id}"
    acquired = await redis.set(key, "1", nx=True, ex=DEDUP_TTL_SECONDS)
    if not acquired:
        logger.info(
            "dedup_duplicate_skipped", source_id=source_id, channel=channel_type
        )
    return bool(acquired)
