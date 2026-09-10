"""Daily Motive driver-mapping sync. Events arrive by webhook."""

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
    from fleetmule_core.db.encryption import get_encryption_service
    from fleetmule_core.models.carrier_integration import (
        CarrierIntegration,
        IntegrationStatus,
        TelematicsProvider,
    )
    from fleetmule_core.services import motive_credential_service
    from sqlmodel import select

    async with get_async_db() as db:
        result = await db.exec(
            select(CarrierIntegration).where(
                CarrierIntegration.provider == TelematicsProvider.motive,
                CarrierIntegration.status != IntegrationStatus.inactive,
            )
        )
        integrations = list(result.all())
        encryption_svc = get_encryption_service()

        dispatched = 0
        for integration in integrations:
            if not motive_credential_service.get_api_key(integration, encryption_svc):
                continue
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
    from fleetmule_core.integrations.motive.motive_service import MotiveAuthError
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

    from src.services.motive_compat import get_motive_service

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

        motive_svc = get_motive_service()
        encryption_svc = get_encryption_service()

        try:
            access_token = motive_credential_service.get_api_key(
                integration, encryption_svc
            )
            if not access_token:
                raise MotiveAuthError(
                    "No Motive API key stored — the carrier must reconnect."
                )
        except MotiveAuthError:
            integration.status = IntegrationStatus.error
            integration.last_sync_error = (
                "Motive API key is missing or invalid — reconnect required."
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

        from fleetmule_core.services.driver_safety_score_service import (
            sync_motive_live_scores,
            sync_motive_monthly_scores,
        )

        score_sync_error: str | None = None
        score_result: dict = {}
        live_result: dict = {}
        try:
            score_result = await sync_motive_monthly_scores(
                db,
                integration,
                motive_svc,
                encryption_svc,
                api_key=access_token,
                update_live_driver=False,
            )
            live_result = await sync_motive_live_scores(
                db,
                integration,
                motive_svc,
                encryption_svc,
                api_key=access_token,
            )
            await db.commit()
        except Exception:
            logger.warning(
                "motive_score_sync_failed",
                integration_id=integration_id,
                exc_info=True,
            )
            await db.rollback()
            score_result = {}
            live_result = {}
            score_sync_error = (
                "Motive scorecard sync failed; driver mappings were saved."
            )
            integration = await CarrierIntegration.find(db, integration_id)
            if integration is None:
                return result

        recompute_ids = list(
            dict.fromkeys(
                (score_result.get("updated_driver_ids") or [])
                + (live_result.get("updated_driver_ids") or [])
            )
        )
        for driver_id in recompute_ids:
            try:
                app.send_task(
                    "src.workers.tasks.driver_scoring_sync.recompute_driver_score",
                    args=[driver_id],
                )
            except Exception:
                logger.warning(
                    "motive_score_recompute_dispatch_failed",
                    integration_id=integration_id,
                    driver_id=driver_id,
                    exc_info=True,
                )

        integration.last_sync_at = datetime.now(UTC)
        integration.last_sync_error = score_sync_error
        summary: dict = {
            "Drivers matched": {
                "new": result.get("matched", 0),
                "updated": result.get("events_backfilled", 0),
            },
        }
        if score_sync_error:
            summary["Safety scores"] = {"error": "failed"}
        else:
            summary["Safety scores"] = {
                "updated": (
                    score_result.get("updated", 0) + live_result.get("updated", 0)
                ),
                "snapshots": score_result.get("snapshots", 0),
            }
        integration.last_sync_summary = format_sync_summary(summary)
        await integration.save(db)

        logger.info(
            "motive_driver_sync_task_complete",
            integration_id=integration_id,
            matched=result.get("matched", 0),
            unmatched=result.get("unmatched", 0),
            events_backfilled=result.get("events_backfilled", 0),
            scores_updated=(
                score_result.get("updated", 0) + live_result.get("updated", 0)
            ),
            score_sync_error=score_sync_error,
        )
        return {**result, "scores": {**score_result, "live": live_result}}
