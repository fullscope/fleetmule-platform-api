"""Celery task: poll pending Clearinghouse full-query consents and resolve results."""

import structlog

from src.workers.async_bridge import get_async_db, run_async
from src.workers.celery_app import app

logger = structlog.get_logger()

LOCK_KEY = "clearinghouse:consent_poll:lock"
LOCK_TTL_SECONDS = 240  # 4 minutes — shorter than the 5-minute beat interval


@app.task(
    name="src.workers.tasks.clearinghouse_consent_poll.poll_clearinghouse_consents"
)
def poll_clearinghouse_consents():
    """Poll drivers awaiting Clearinghouse consent and update results when resolved.

    Uses a Redis distributed lock to prevent duplicate runs during rolling deploys.
    """
    import redis

    from src.settings.settings import get_settings

    settings = get_settings()
    if not settings.REDIS_URL:
        logger.warning("clearinghouse_consent_poll_skipped_no_redis")
        return

    r = redis.from_url(settings.REDIS_URL)
    if not r.set(LOCK_KEY, "1", nx=True, ex=LOCK_TTL_SECONDS):
        logger.info("clearinghouse_consent_poll_skipped_locked")
        return

    try:
        run_async(_poll_clearinghouse_consents())
    finally:
        try:
            r.delete(LOCK_KEY)
        except Exception:
            pass  # Lock will expire via TTL anyway


async def _poll_clearinghouse_consents():
    from src.services.clearinghouse_service import get_clearinghouse_service

    async with get_async_db() as db:
        count = await get_clearinghouse_service().poll_pending_consents(db)
        if count:
            logger.info("clearinghouse_consents_resolved", count=count)
