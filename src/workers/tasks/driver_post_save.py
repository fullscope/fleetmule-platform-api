"""Deferred post-save tasks for driver updates."""

import structlog

from src.workers.async_bridge import get_async_db, run_async
from src.workers.celery_app import app

logger = structlog.get_logger()


@app.task(
    name="src.workers.tasks.driver_post_save.run_compliance_scan",
    soft_time_limit=120,
    time_limit=180,
    autoretry_for=(Exception,),
    retry_backoff=True,
    retry_backoff_max=300,
    retry_jitter=True,
    max_retries=2,
    dont_autoretry_for=(SystemExit, KeyboardInterrupt),
)
def run_compliance_scan(client_id: int):
    """Run fleet-wide compliance alert scan in the background."""
    run_async(_run_compliance_scan(client_id))


async def _run_compliance_scan(client_id: int):
    from fleetmule_core.services import compliance_service

    async with get_async_db() as db:
        logger.info("compliance_scan_bg_start", client_id=client_id)
        result = await compliance_service.generate_client_alerts(client_id, db)
        await db.commit()
        logger.info("compliance_scan_bg_complete", client_id=client_id, result=result)


@app.task(
    name="src.workers.tasks.driver_post_save.relink_fmcsa_inspections",
    soft_time_limit=30,
    time_limit=60,
    autoretry_for=(Exception,),
    retry_backoff=True,
    retry_backoff_max=120,
    retry_jitter=True,
    max_retries=2,
    dont_autoretry_for=(SystemExit, KeyboardInterrupt),
)
def relink_fmcsa_inspections(client_id: int):
    """Re-link FMCSA inspections by CDL in the background."""
    run_async(_relink_fmcsa_inspections(client_id))


async def _relink_fmcsa_inspections(client_id: int):
    from fleetmule_core.services import fleet_service

    async with get_async_db() as db:
        logger.info("inspection_relink_bg_start", client_id=client_id)
        result = await fleet_service.link_inspections_for_client(
            db, client_id=client_id
        )
        await db.commit()
        logger.info("inspection_relink_bg_complete", client_id=client_id, result=result)
