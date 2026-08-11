"""Celery tasks: keep Motive driver mappings fresh.

This is the **only** scheduled Motive job. It is not event ingestion — safety
events arrive by webhook. It exists because Motive webhooks carry only
``driver_id`` with no name, so an event for an unmapped driver cannot be
matched from the payload alone; the mapping table must be populated ahead of
time and kept current as the carrier hires.

Runs daily rather than every 30 minutes (as the Samsara poll does) because
driver rosters change slowly, and each run also back-fills ``driver_id`` on
events that arrived before their mapping existed.
"""

from __future__ import annotations

import structlog

from src.workers.async_bridge import get_async_db, run_async
from src.workers.celery_app import app

logger = structlog.get_logger(__name__)


@app.task(name="src.workers.tasks.motive_driver_sync.poll_motive_driver_sync")
def poll_motive_driver_sync() -> None:
    """Periodic task: dispatch a driver sync for every active Motive integration."""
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
                CarrierIntegration.provider == TelematicsProvider.motive,
                CarrierIntegration.status != IntegrationStatus.inactive,
            )
        )
        integrations = list(result.all())

        dispatched = 0
        for integration in integrations:
            app.send_task(
                "src.workers.tasks.motive_driver_sync.sync_motive_drivers_for_integration",
                args=[integration.id],
            )
            dispatched += 1

        logger.info(
            "motive_driver_poll_complete",
            dispatched=dispatched,
            total_integrations=len(integrations),
        )


@app.task(
    name="src.workers.tasks.motive_driver_sync.sync_motive_drivers_for_integration",
    bind=True,
    max_retries=3,
    default_retry_delay=60,
)
def sync_motive_drivers_for_integration(self, integration_id: int) -> dict:
    """Refresh driver mappings for a single Motive integration."""
    try:
        return run_async(_sync(integration_id))
    except Exception as exc:
        logger.error(
            "motive_driver_sync_task_failed",
            integration_id=integration_id,
            error=str(exc),
            exc_info=True,
        )
        try:
            self.retry(exc=exc)
        except self.MaxRetriesExceededError:
            raise
        return {"matched": 0, "unmatched": 0}


async def _sync(integration_id: int) -> dict:
    from datetime import UTC, datetime

    from fleetmule_core.db.encryption import get_encryption_service
    from fleetmule_core.integrations.motive.motive_service import (
        MotiveAuthError,
        get_motive_service,
    )
    from fleetmule_core.models.carrier_integration import (
        CarrierIntegration,
        IntegrationStatus,
        TelematicsProvider,
    )
    from fleetmule_core.services import (
        motive_credential_service,
        motive_driver_sync_service,
    )
    from fleetmule_core.services.integration_sync_summary import format_sync_summary

    from src.settings.settings import get_settings

    async with get_async_db() as db:
        integration = await CarrierIntegration.find(db, integration_id)
        if integration is None:
            logger.warning(
                "motive_driver_sync_integration_not_found",
                integration_id=integration_id,
            )
            return {"matched": 0, "unmatched": 0}

        if integration.provider != TelematicsProvider.motive:
            logger.warning(
                "motive_driver_sync_wrong_provider",
                integration_id=integration_id,
                provider=str(integration.provider),
            )
            return {"matched": 0, "unmatched": 0}

        motive_cfg = get_settings().motive
        motive_svc = get_motive_service()
        encryption_svc = get_encryption_service()

        try:
            access_token = await motive_credential_service.ensure_fresh_access_token(
                db,
                integration,
                motive_svc,
                encryption_svc,
                redirect_uri=motive_cfg.redirect_uri,
            )
        except MotiveAuthError:
            # Carrier revoked access. Surface it and stop — do NOT retry, a
            # revoked grant will not recover on its own.
            integration.status = IntegrationStatus.error
            integration.last_sync_error = (
                "Motive authorization was revoked — reconnect required."
            )
            await integration.save(db)
            logger.warning(
                "motive_driver_sync_auth_revoked", integration_id=integration_id
            )
            return {"matched": 0, "unmatched": 0}

        result = await motive_driver_sync_service.sync_motive_drivers(
            db,
            integration,
            motive_svc,
            encryption_svc,
            access_token=access_token,
        )
        await db.commit()

        integration.last_sync_at = datetime.now(UTC)
        integration.last_sync_error = None
        integration.last_sync_summary = format_sync_summary(
            {
                "Drivers matched": {
                    "new": result.get("matched", 0),
                    "updated": result.get("events_backfilled", 0),
                }
            }
        )
        await integration.save(db)

        logger.info(
            "motive_driver_sync_task_complete",
            integration_id=integration_id,
            matched=result.get("matched", 0),
            unmatched=result.get("unmatched", 0),
            events_backfilled=result.get("events_backfilled", 0),
        )
        return result
