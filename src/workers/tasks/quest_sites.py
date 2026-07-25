"""Celery tasks: sync Quest ESP collection sites (full + incremental).

Uses each carrier's Quest vault credentials (Integrations → Credentials),
never ``APP_QUEST_ESP__USERNAME`` / ``PASSWORD``.
"""

from __future__ import annotations

import structlog

from src.workers.async_bridge import get_async_db, run_async
from src.workers.celery_app import app

logger = structlog.get_logger(__name__)


@app.task(name="src.workers.tasks.quest_sites.sync_quest_sites_full")
def sync_quest_sites_full() -> None:
    """One-shot / off-hours full retrieve of Quest collection sites."""
    return run_async(_sync(full=True))


@app.task(name="src.workers.tasks.quest_sites.sync_quest_sites_incremental")
def sync_quest_sites_incremental() -> None:
    """Daily incremental update (sites changed since yesterday)."""
    return run_async(_sync(full=False))


@app.task(name="src.workers.tasks.quest_sites.sync_quest_sites_for_carrier")
def sync_quest_sites_for_carrier(client_id: int, full: bool = True) -> dict:
    """Sync sites using one carrier's vault Quest credentials."""
    return run_async(_sync_one(client_id=int(client_id), full=bool(full)))


async def _sync(*, full: bool) -> dict:
    from fleetmule_core.services.quest_sites_sync import (
        sync_quest_collection_sites_all_carriers,
    )

    async with get_async_db() as db:
        return await sync_quest_collection_sites_all_carriers(db, full=full)


async def _sync_one(*, client_id: int, full: bool) -> dict:
    from fleetmule_core.services.quest_sites_sync import (
        sync_quest_collection_sites_for_carrier,
    )

    async with get_async_db() as db:
        return await sync_quest_collection_sites_for_carrier(db, client_id, full=full)
