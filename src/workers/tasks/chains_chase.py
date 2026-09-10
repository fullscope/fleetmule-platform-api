"""Celery task: daily winter-chain chase.

Chain-law season runs roughly October through March, and a truck that reaches a
chain-control checkpoint without chains is turned around.  This sweep is the
nudge: once a day it walks every carrier that switched Winter Chains on, and —
for those inside (or just ahead of) their configured season — tells the
configured roles how many in-service units are still untagged and reminds the
driver of each untagged unit.

All candidate selection, rate limiting, and message rendering live in
fleetmule-core's ``chains_chase_service.evaluate_chains_chase`` (single source
of truth, shared with the tests); this task only sweeps on a schedule.

Carriers that never opted in are skipped before any query runs, so on a fleet
where nobody has enabled the feature this task is a no-op that touches one
table (``carriers``) and sends nothing.
"""

from __future__ import annotations

import structlog

from src.workers.async_bridge import get_async_db, run_async
from src.workers.celery_app import app

logger = structlog.get_logger(__name__)


@app.task(
    name="src.workers.tasks.chains_chase.scan_chains_chase",
    bind=True,
    max_retries=3,
)
def scan_chains_chase(self) -> dict:
    """Daily sweep: chase every carrier's units that still have no chains."""
    try:
        return run_async(_async_scan())
    except Exception as exc:
        logger.error("chains_chase_task_failed", error=str(exc), exc_info=True)
        raise


async def _async_scan() -> dict:
    from fleetmule_core.services import chains_chase_service

    async with get_async_db() as db:
        totals = await chains_chase_service.evaluate_chains_chase(db)

    logger.info("chains_chase_task_complete", **totals)
    return totals
