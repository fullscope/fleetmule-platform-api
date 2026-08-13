"""Celery periodic task: driver auto-match + safety-score sync for Samsara integrations.

Samsara has no webhook for driver-roster changes or safety-score updates —
those only exist as pollable REST endpoints. ``safety_event_poll.py`` skips
webhook-registered integrations entirely (their safety events arrive via
webhook instead), so this task runs the auto-match/score-sync/composite-
recompute maintenance work — via the shared ``run_samsara_maintenance``
helper in ``safety_event_sync.py`` — on its own schedule, for ALL active
Samsara integrations regardless of webhook status. For non-webhook
integrations this duplicates work the poll's own sync already does; that's
intentional — it's cheap (driver roster + scores, not the full safety-event
fetch) and keeps this task simple rather than conditional on webhook state.
"""

from __future__ import annotations

import structlog

from src.workers.async_bridge import get_async_db, run_async
from src.workers.celery_app import app

logger = structlog.get_logger(__name__)


@app.task(name="src.workers.tasks.samsara_maintenance_sync.poll_samsara_maintenance")
def poll_samsara_maintenance() -> None:
    """Periodic task: dispatch maintenance sync for every active Samsara integration."""
    return run_async(_poll())


async def _poll() -> None:
    from fleetmule_core.models.carrier_integration import (
        CarrierIntegration,
        IntegrationStatus,
        TelematicsProvider,
    )
    from sqlmodel import select

    async with get_async_db() as db:
        result = await db.exec(
            select(CarrierIntegration).where(
                CarrierIntegration.status == IntegrationStatus.active,
                CarrierIntegration.provider == TelematicsProvider.samsara,
            )
        )
        integration_ids = [i.id for i in result.all()]

        for integration_id in integration_ids:
            app.send_task(
                "src.workers.tasks.samsara_maintenance_sync.sync_samsara_maintenance_for_integration",
                args=[integration_id],
            )

        logger.info(
            "samsara_maintenance_poll_complete",
            dispatched=len(integration_ids),
        )


@app.task(
    name="src.workers.tasks.samsara_maintenance_sync.sync_samsara_maintenance_for_integration",
    bind=True,
    max_retries=3,
    default_retry_delay=60,
)
def sync_samsara_maintenance_for_integration(self, integration_id: int) -> None:
    """Run driver auto-match + safety-score sync for a single integration."""
    try:
        return run_async(_sync(integration_id))
    except Exception as exc:
        logger.error(
            "samsara_maintenance_sync_task_failed",
            integration_id=integration_id,
            error=str(exc),
            exc_info=True,
        )
        try:
            self.retry(exc=exc)
        except self.MaxRetriesExceededError:
            raise


async def _sync(integration_id: int) -> None:
    from fleetmule_core.db.encryption import get_encryption_service
    from fleetmule_core.integrations.samsara.samsara_service import get_samsara_service
    from fleetmule_core.models.carrier_integration import (
        CarrierIntegration,
        TelematicsProvider,
    )

    from src.workers.tasks.safety_event_sync import run_samsara_maintenance

    async with get_async_db() as db:
        integration = await CarrierIntegration.find(db, integration_id)
        if integration is None:
            logger.warning(
                "samsara_maintenance_sync_integration_not_found",
                integration_id=integration_id,
            )
            return

        if integration.provider != TelematicsProvider.samsara:
            logger.warning(
                "samsara_maintenance_sync_wrong_provider",
                integration_id=integration_id,
                provider=str(integration.provider),
            )
            return

        samsara_svc = get_samsara_service()
        encryption_svc = get_encryption_service()

        await run_samsara_maintenance(db, integration, samsara_svc, encryption_svc)

        logger.info(
            "samsara_maintenance_sync_task_complete",
            integration_id=integration_id,
        )
