"""Daily telematics safety-score snapshots.

For each active Samsara/Motive integration:

* Freeze the previous calendar month (``is_final=True``) so MoM comparison
  does not drift after the live Driver column moves on.
* Samsara only: also refresh the **open** month (``is_final=False``). The
  30-minute safety-event beat writes the rolling 30-day live column only —
  Samsara's score endpoint is one sequential GET per driver.
"""

from __future__ import annotations

import structlog

from src.workers.async_bridge import get_async_db, run_async
from src.workers.celery_app import app

logger = structlog.get_logger(__name__)


@app.task(name="src.workers.tasks.safety_score_finalize.poll_finalize_monthly_scores")
def poll_finalize_monthly_scores() -> None:
    """Dispatch previous-month finalize (and Samsara open-month MTD) for
    every active telematics integration."""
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
                CarrierIntegration.provider.in_(
                    [TelematicsProvider.samsara, TelematicsProvider.motive]
                ),
            )
        )
        ids = [i.id for i in result.all()]

    for integration_id in ids:
        app.send_task(
            "src.workers.tasks.safety_score_finalize.finalize_monthly_scores_for_integration",
            args=[integration_id],
        )

    logger.info("safety_score_finalize_poll_complete", dispatched=len(ids))


@app.task(
    name="src.workers.tasks.safety_score_finalize.finalize_monthly_scores_for_integration",
    bind=True,
    max_retries=3,
    default_retry_delay=120,
)
def finalize_monthly_scores_for_integration(self, integration_id: int) -> dict:
    try:
        return run_async(_finalize(integration_id))
    except Exception as exc:
        logger.error(
            "safety_score_finalize_failed",
            integration_id=integration_id,
            error=str(exc),
            exc_info=True,
        )
        try:
            self.retry(exc=exc)
        except self.MaxRetriesExceededError:
            raise
        return {"snapshots": 0}


async def _finalize(integration_id: int) -> dict:
    from fleetmule_core.db.encryption import get_encryption_service
    from fleetmule_core.integrations.samsara.samsara_service import get_samsara_service
    from fleetmule_core.models.carrier_integration import (
        CarrierIntegration,
        TelematicsProvider,
    )
    from fleetmule_core.services.driver_safety_score_service import (
        finalize_previous_month_scores,
        sync_samsara_monthly_scores,
    )

    async with get_async_db() as db:
        integration = await CarrierIntegration.find(db, integration_id)
        if integration is None:
            return {"snapshots": 0}

        encryption_svc = get_encryption_service()
        result: dict
        if integration.provider == TelematicsProvider.samsara:
            samsara_svc = get_samsara_service()
            result = await finalize_previous_month_scores(
                db,
                integration,
                samsara_svc=samsara_svc,
                encryption_svc=encryption_svc,
            )
            open_month = await sync_samsara_monthly_scores(
                db,
                integration,
                samsara_svc,
                encryption_svc,
                is_final=False,
                update_live_driver=False,
            )
            result = {**result, "open_month": open_month}
        elif integration.provider == TelematicsProvider.motive:
            from src.services.motive_compat import get_motive_service

            result = await finalize_previous_month_scores(
                db,
                integration,
                motive_svc=get_motive_service(),
                encryption_svc=encryption_svc,
            )
        else:
            result = {"snapshots": 0}

        await db.commit()
        logger.info(
            "safety_score_finalize_complete",
            integration_id=integration_id,
            provider=str(integration.provider),
            **{k: result.get(k) for k in ("snapshots", "updated", "failed")},
        )
        return result
