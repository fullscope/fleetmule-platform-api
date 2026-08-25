"""Celery tasks: sync Quest ESP collection sites (daily + monthly full).

Uses platform Quest credentials (``APP_QUEST_ESP__USERNAME`` / ``PASSWORD``).

Beat times are US off-hours expressed in UTC (Quest FullRetrieve guidance):
daily 05:15 UTC and monthly 04:00 UTC on the 1st — early morning US, not
"UTC business hours." Do not shift these into US daytime.
"""

from __future__ import annotations

from collections.abc import Awaitable, Callable
from typing import Any

import structlog
from fleetmule_core.integrations.quest_esp import QuestEspError

from src.workers.async_bridge import get_async_db, run_async
from src.workers.celery_app import app

logger = structlog.get_logger(__name__)

# Shared lock so monthly FullRetrieve (04:00 UTC) and daily sync (05:15 UTC)
# cannot overlap, and rolling deploys cannot double-fire.
LOCK_KEY = "quest_sites:sync:lock"
# Must exceed hard time_limit so a killed worker does not leave a stale lock
# shorter than the task itself; still well under the daily schedule gap.
LOCK_TTL_SECONDS = 2100
SOFT_TIME_LIMIT_SECONDS = 1500
HARD_TIME_LIMIT_SECONDS = 1800

_TASK_RETRY_KWARGS = {
    "soft_time_limit": SOFT_TIME_LIMIT_SECONDS,
    "time_limit": HARD_TIME_LIMIT_SECONDS,
    "autoretry_for": (QuestEspError,),
    "retry_backoff": True,
    "retry_backoff_max": 600,
    "retry_jitter": True,
    "max_retries": 3,
    "dont_autoretry_for": (SystemExit, KeyboardInterrupt),
}


@app.task(
    name="src.workers.tasks.quest_sites.sync_quest_sites_daily",
    **_TASK_RETRY_KWARGS,
)
def sync_quest_sites_daily() -> dict | None:
    """US off-hours daily sync: FullRetrieve if cache empty, else UpdateRetrieve."""
    return _run_with_lock("daily", _sync_daily)


@app.task(
    name="src.workers.tasks.quest_sites.sync_quest_sites_full_monthly",
    **_TASK_RETRY_KWARGS,
)
def sync_quest_sites_full_monthly() -> dict | None:
    """US off-hours monthly FullRetrieve to refresh the shared site catalog."""
    return _run_with_lock("monthly", _sync_monthly_full)


def _run_with_lock(
    label: str,
    runner: Callable[[], Awaitable[dict]],
) -> dict | None:
    """Acquire the shared Redis lock, run *runner*, always release the lock."""
    import redis

    from src.settings.settings import get_settings

    settings = get_settings()
    if not settings.REDIS_URL:
        logger.warning("quest_sites_sync_skipped_no_redis", label=label)
        return None

    r = redis.from_url(settings.REDIS_URL)
    if not r.set(LOCK_KEY, "1", nx=True, ex=LOCK_TTL_SECONDS):
        logger.info("quest_sites_sync_skipped_locked", label=label)
        return None

    try:
        return run_async(runner())
    finally:
        try:
            r.delete(LOCK_KEY)
        except Exception:
            logger.debug(
                "redis_lock_delete_failed",
                lock_key=LOCK_KEY,
                label=label,
                exc_info=True,
            )


def _primary_result(batch: dict[str, Any]) -> dict[str, Any] | None:
    results = batch.get("results") or []
    return results[0] if results else None


def _is_credentials_skip(batch: dict[str, Any]) -> bool:
    """True when platform Quest ESP env login is missing (intentional no-op)."""
    attempted = int(batch.get("carriers_attempted") or 0)
    results = batch.get("results") or []
    return attempted == 0 and not results


def _batch_failed(batch: dict[str, Any]) -> bool:
    """True only for a real sync attempt that produced zero successes."""
    attempted = int(batch.get("carriers_attempted") or 0)
    succeeded = int(batch.get("carriers_succeeded") or 0)
    return attempted > 0 and succeeded == 0


def _log_batch_outcome(
    *,
    label: str,
    batch: dict[str, Any],
    extra: dict[str, Any] | None = None,
) -> None:
    extra = extra or {}
    if _is_credentials_skip(batch):
        logger.warning(
            f"quest_sites_{label}_sync_skipped_no_credentials",
            carriers_attempted=batch.get("carriers_attempted"),
            errors=batch.get("errors") or [],
            **extra,
        )
        return

    if _batch_failed(batch):
        logger.error(
            f"quest_sites_{label}_sync_failed",
            errors=batch.get("errors") or [],
            carriers_succeeded=batch.get("carriers_succeeded"),
            carriers_attempted=batch.get("carriers_attempted"),
            **extra,
        )
        return

    primary = _primary_result(batch) or {}
    logger.info(
        f"quest_sites_{label}_sync_succeeded",
        mode=primary.get("mode"),
        since=primary.get("since"),
        parsed=primary.get("parsed"),
        upserted=primary.get("upserted"),
        message=primary.get("message"),
        **extra,
    )


async def _sync_daily() -> dict:
    logger.info("quest_sites_daily_sync_started")
    try:
        async with get_async_db() as db:
            from fleetmule_core.services.quest_sites_sync import (
                _site_count,
                sync_quest_collection_sites_all_carriers,
            )

            # Core forces FullRetrieve when the cache is empty; we only count
            # here so logs show which path was expected before the call.
            empty_cache = (await _site_count(db)) == 0
            mode_requested = "full" if empty_cache else "incremental"
            logger.info(
                "quest_sites_daily_sync_mode_selected",
                empty_cache=empty_cache,
                mode=mode_requested,
            )
            # Always pass full=False — empty-cache upgrade lives in core so
            # this task cannot drift from sync_quest_collection_sites.
            batch = await sync_quest_collection_sites_all_carriers(db, full=False)

        _log_batch_outcome(
            label="daily",
            batch=batch,
            extra={
                "mode_requested": mode_requested,
                "empty_cache": empty_cache,
            },
        )
        return batch
    except Exception as exc:
        logger.exception(
            "quest_sites_daily_sync_failed",
            error=str(exc),
            error_type=type(exc).__name__,
        )
        raise


async def _sync_monthly_full() -> dict:
    logger.info("quest_sites_monthly_full_sync_started")
    try:
        async with get_async_db() as db:
            from fleetmule_core.services.quest_sites_sync import (
                sync_quest_collection_sites_all_carriers,
            )

            batch = await sync_quest_collection_sites_all_carriers(db, full=True)

        _log_batch_outcome(label="monthly_full", batch=batch)
        return batch
    except Exception as exc:
        logger.exception(
            "quest_sites_monthly_full_sync_failed",
            error=str(exc),
            error_type=type(exc).__name__,
        )
        raise
