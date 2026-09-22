"""Celery task: sync fleet (trucks + trailers + drivers) for a QuickManage
integration. Retries up to 3 times with 60-second delay on failure.

Companion to datatruck_sync.py — same async-bridge pattern, different
provider.
"""

from __future__ import annotations

import structlog

from src.workers.async_bridge import get_async_db, run_async
from src.workers.celery_app import app

logger = structlog.get_logger(__name__)


@app.task(
    name="src.workers.tasks.quickmanage_sync.sync_quickmanage_for_integration",
    bind=True,
    max_retries=3,
    default_retry_delay=60,
    soft_time_limit=540,
    time_limit=600,
)
def sync_quickmanage_for_integration(self, integration_id: int) -> dict:
    """Sync trucks, trailers, and drivers for a single QuickManage integration."""
    try:
        return run_async(_sync(integration_id))
    except Exception as exc:
        logger.error(
            "quickmanage_sync_task_failed",
            integration_id=integration_id,
            error=str(exc),
            exc_info=True,
        )
        try:
            self.retry(exc=exc)
        except self.MaxRetriesExceededError:
            raise


async def _sync(integration_id: int) -> dict:
    from fleetmule_core.db.encryption import get_encryption_service
    from fleetmule_core.integrations.quickmanage.quickmanage_service import (
        get_quickmanage_service,
    )
    from fleetmule_core.models.carrier_integration import (
        CarrierIntegration,
        TelematicsProvider,
    )
    from fleetmule_core.services import quickmanage_sync_service

    async with get_async_db() as db:
        integration = await CarrierIntegration.find(db, integration_id)
        if integration is None:
            logger.warning(
                "quickmanage_sync_integration_not_found",
                integration_id=integration_id,
            )
            return {"fetched": 0, "created": 0, "updated": 0, "errors": []}

        if integration.provider != TelematicsProvider.quickmanage:
            logger.warning(
                "quickmanage_sync_wrong_provider",
                integration_id=integration_id,
                provider=str(integration.provider),
            )
            return {"fetched": 0, "created": 0, "updated": 0, "errors": []}

        # ``async with``: the service owns one HTTP connection pool for the
        # whole run (hydration issues one GET per record), so it has to be
        # closed when the run ends.
        async with get_quickmanage_service() as quickmanage_svc:
            result = await quickmanage_sync_service.sync_fleet(
                db,
                integration,
                quickmanage_svc,
                get_encryption_service(),
            )

        logger.info(
            "quickmanage_sync_task_complete",
            integration_id=integration_id,
            fetched=result["fetched"],
            created=result["created"],
            updated=result["updated"],
            error_count=len(result.get("errors", [])),
        )
        return {
            "fetched": result["fetched"],
            "created": result["created"],
            "updated": result["updated"],
            "errors": result.get("errors", []),
        }
