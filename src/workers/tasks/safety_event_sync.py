"""Celery task: sync safety events for a single carrier integration.

Fetches safety events from the Samsara API and upserts them into the database.
Retries up to 3 times with a 60-second delay on failure.
"""

from __future__ import annotations

import structlog

from src.workers.async_bridge import get_async_db, run_async
from src.workers.celery_app import app

logger = structlog.get_logger(__name__)


@app.task(
    name="src.workers.tasks.safety_event_sync.sync_safety_events_for_integration",
    bind=True,
    max_retries=3,
    default_retry_delay=60,
)
def sync_safety_events_for_integration(self, integration_id: int) -> dict:
    """Sync safety events for a single carrier integration."""
    try:
        return run_async(_sync(integration_id))
    except Exception as exc:
        logger.error(
            "safety_event_sync_task_failed",
            integration_id=integration_id,
            error=str(exc),
            exc_info=True,
        )
        try:
            self.retry(exc=exc)
        except self.MaxRetriesExceededError:
            raise


async def _sync(integration_id: int) -> dict:
    """Load integration and run safety event sync."""
    from fleetmule_core.db.encryption import get_encryption_service
    from fleetmule_core.integrations.samsara.samsara_service import get_samsara_service
    from fleetmule_core.models.carrier_integration import CarrierIntegration
    from fleetmule_core.services import safety_event_service

    async with get_async_db() as db:
        integration = await CarrierIntegration.find(db, integration_id)
        if integration is None:
            logger.warning(
                "safety_event_sync_integration_not_found",
                integration_id=integration_id,
            )
            return {"fetched": 0, "created": 0, "updated": 0}

        samsara_svc = get_samsara_service()
        encryption_svc = get_encryption_service()

        result = await safety_event_service.sync_safety_events(
            db,
            integration,
            samsara_svc,
            encryption_svc,
        )
        logger.info(
            "safety_event_sync_task_complete",
            integration_id=integration_id,
            **result,
        )
        return result
