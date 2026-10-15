"""Process each screening-provider webhook delivery once (ENG-1043).

Checkr, AccuSource and TazWorks deliveries had no idempotency of their own:
a retried or replayed delivery re-ran everything it triggers — the candidate
notification, the paid AI screening review, refunds, PDF attachment, stage
advances. Checkr signs no timestamp, so a captured request stayed valid for
good. A delivery is claimed here before it is processed; a repeat inside the
window is acknowledged and does nothing.

Deduping the delivery rather than the record's state is deliberate: the manual
"refresh status" routes set the same fields without running the AI review, so
a state guard ("status unchanged → skip") would have skipped a review nothing
else ever ran.

Redis being absent or broken processes the delivery, as before the claim
existed: losing a notification to a cache outage would be worse than sending
one twice.
"""

from __future__ import annotations

import asyncio
import hashlib

import structlog
from redis.asyncio import Redis
from redis.exceptions import RedisError

from src.settings import get_settings

logger = structlog.get_logger(__name__)

#: How long a delivery is remembered. Providers retry within hours; a week also
#: covers the retry schedules of the slowest of them.
CLAIM_TTL_SECONDS = 7 * 24 * 3600

_REDIS_ERRORS = (RedisError, OSError, asyncio.TimeoutError)

_client: Redis | None = None


def _redis() -> Redis | None:
    global _client  # noqa: PLW0603
    if _client is None:
        url = get_settings().REDIS_URL
        if not url:
            return None
        _client = Redis.from_url(url, socket_connect_timeout=0.5, socket_timeout=0.5)
    return _client


def delivery_key(provider: str, raw_body: bytes, event_id: object = None) -> str:
    """The claim key for one delivery: the provider's event id, else its body.

    A body hash is what identifies a delivery from a provider that sends no
    event id; a retry or replay is byte-for-byte the same request.
    """
    if isinstance(event_id, str) and event_id:
        return f"webhook:seen:{provider}:id:{event_id}"
    digest = hashlib.sha256(raw_body).hexdigest()
    return f"webhook:seen:{provider}:body:{digest}"


async def claim(key: str) -> bool:
    """``True`` for the first delivery under *key*, ``False`` for a repeat."""
    redis = _redis()
    if redis is None:
        return True
    try:
        return bool(await redis.set(key, "1", nx=True, ex=CLAIM_TTL_SECONDS))
    except _REDIS_ERRORS:
        logger.warning("webhook_replay_store_unavailable", op="claim")
        return True


async def release(key: str) -> None:
    """Forget *key*, so the provider's retry of a delivery that failed runs."""
    redis = _redis()
    if redis is None:
        return
    try:
        await redis.delete(key)
    except _REDIS_ERRORS:
        logger.warning("webhook_replay_store_unavailable", op="release")
