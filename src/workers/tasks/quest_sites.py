"""Celery tasks: sync Quest ESP collection sites (daily + monthly full).

Uses platform Quest credentials (``APP_QUEST_ESP__USERNAME`` / ``PASSWORD``).

Scheduled off-hours (UTC) so FullRetrieve is within Quest's window when needed.
"""

from __future__ import annotations

from typing import Any

import structlog
from sqlalchemy import func
from sqlmodel import select

from src.workers.async_bridge import get_async_db, run_async
from src.workers.celery_app import app

logger = structlog.get_logger(__name__)


@app.task(name="src.workers.tasks.quest_sites.sync_quest_sites_daily")
def sync_quest_sites_daily() -> dict:
    """Daily off-hours sync: FullRetrieve if cache empty, else UpdateRetrieve."""
    return run_async(_sync_daily())


@app.task(name="src.workers.tasks.quest_sites.sync_quest_sites_full_monthly")
def sync_quest_sites_full_monthly() -> dict:
    """Monthly off-hours FullRetrieve to refresh the shared site catalog."""
    return run_async(_sync_monthly_full())


async def _site_count(db) -> int:
    from fleetmule_core.models.quest import QuestCollectionSite

    result = await db.execute(select(func.count()).select_from(QuestCollectionSite))
    return int(result.scalar_one() or 0)


def _primary_result(batch: dict[str, Any]) -> dict[str, Any] | None:
    results = batch.get("results") or []
    return results[0] if results else None


def _batch_failed(batch: dict[str, Any]) -> bool:
    errors = batch.get("errors") or []
    return bool(errors) or int(batch.get("carriers_succeeded") or 0) == 0


async def _sync_daily() -> dict:
    logger.info("quest_sites_daily_sync_started")
    try:
        async with get_async_db() as db:
            from fleetmule_core.services.quest_sites_sync import (
                sync_quest_collection_sites_all_carriers,
            )

            empty_cache = (await _site_count(db)) == 0
            mode_requested = "full" if empty_cache else "incremental"
            logger.info(
                "quest_sites_daily_sync_mode_selected",
                empty_cache=empty_cache,
                mode=mode_requested,
            )
            batch = await sync_quest_collection_sites_all_carriers(
                db, full=empty_cache
            )

        if _batch_failed(batch):
            logger.error(
                "quest_sites_daily_sync_failed",
                mode=mode_requested,
                empty_cache=empty_cache,
                errors=batch.get("errors") or [],
                carriers_succeeded=batch.get("carriers_succeeded"),
                carriers_attempted=batch.get("carriers_attempted"),
            )
            return batch

        primary = _primary_result(batch) or {}
        logger.info(
            "quest_sites_daily_sync_succeeded",
            mode_requested=mode_requested,
            mode=primary.get("mode"),
            empty_cache=empty_cache,
            since=primary.get("since"),
            parsed=primary.get("parsed"),
            upserted=primary.get("upserted"),
            message=primary.get("message"),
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

        if _batch_failed(batch):
            logger.error(
                "quest_sites_monthly_full_sync_failed",
                errors=batch.get("errors") or [],
                carriers_succeeded=batch.get("carriers_succeeded"),
                carriers_attempted=batch.get("carriers_attempted"),
            )
            return batch

        primary = _primary_result(batch) or {}
        logger.info(
            "quest_sites_monthly_full_sync_succeeded",
            mode=primary.get("mode"),
            since=primary.get("since"),
            parsed=primary.get("parsed"),
            upserted=primary.get("upserted"),
            message=primary.get("message"),
        )
        return batch
    except Exception as exc:
        logger.exception(
            "quest_sites_monthly_full_sync_failed",
            error=str(exc),
            error_type=type(exc).__name__,
        )
        raise
