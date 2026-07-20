"""Celery task: sync fleet (trucks + trailers + drivers) for a Datatruck
integration. Retries up to 3 times with 60-second delay on failure.

Companion to safety_event_sync.py — same async-bridge pattern, different
provider.
"""

from __future__ import annotations

import structlog

from src.workers.async_bridge import get_async_db, run_async
from src.workers.celery_app import app

logger = structlog.get_logger(__name__)


@app.task(
    name="src.workers.tasks.datatruck_sync.sync_datatruck_for_integration",
    bind=True,
    max_retries=3,
    default_retry_delay=60,
    soft_time_limit=540,
    time_limit=600,
)
def sync_datatruck_for_integration(self, integration_id: int) -> dict:
    """Sync trucks, trailers, and drivers for a single Datatruck integration."""
    try:
        return run_async(_sync(integration_id))
    except Exception as exc:
        logger.error(
            "datatruck_sync_task_failed",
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
    from fleetmule_core.integrations.datatruck.datatruck_service import (
        get_datatruck_service,
    )
    from fleetmule_core.models.carrier_integration import (
        CarrierIntegration,
        TelematicsProvider,
    )
    from fleetmule_core.services import datatruck_sync_service

    async with get_async_db() as db:
        integration = await CarrierIntegration.find(db, integration_id)
        if integration is None:
            logger.warning(
                "datatruck_sync_integration_not_found",
                integration_id=integration_id,
            )
            return {"fetched": 0, "created": 0, "updated": 0, "errors": []}

        if integration.provider != TelematicsProvider.datatruck:
            logger.warning(
                "datatruck_sync_wrong_provider",
                integration_id=integration_id,
                provider=str(integration.provider),
            )
            return {"fetched": 0, "created": 0, "updated": 0, "errors": []}

        result = await datatruck_sync_service.sync_fleet(
            db,
            integration,
            get_datatruck_service(),
            get_encryption_service(),
        )

        logger.info(
            "datatruck_sync_task_complete",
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
