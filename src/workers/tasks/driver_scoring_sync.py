"""Celery tasks: recompute composite driver scores.

Two tasks:
  1. ``nightly_recompute_driver_scores`` — batch nightly task that iterates all
     active drivers across all carriers and recomputes sub-scores + composite.
     Registered in beat_schedule at 2:00 AM UTC daily.

  2. ``recompute_driver_score`` — single-driver task for opportunistic dispatch
     (e.g., after Samsara sync, MVR/PSP result, FMCSA inspection link).

Error handling: individual driver failures are logged and skipped; one bad driver
does not abort the batch.

Chat refs: F2 #13859-#13877 (Epic B3).
"""

from __future__ import annotations

import structlog

from src.workers.async_bridge import get_async_db, run_async
from src.workers.celery_app import app

logger = structlog.get_logger(__name__)


@app.task(
    name="src.workers.tasks.driver_scoring_sync.recompute_driver_score",
    bind=True,
    max_retries=2,
    default_retry_delay=30,
)
def recompute_driver_score(self, driver_id: int) -> dict:
    """Recompute all scores for a single driver.

    Called opportunistically after:
    - Samsara safety score sync
    - MVR result received (webhook)
    - PSP result completed
    - FMCSA inspection linked to a driver

    Args:
        driver_id: PK of the Driver to recompute.

    Returns:
        Dict with keys ``driver_id`` and ``overall_driver_score``.
    """
    try:
        return run_async(_recompute_single(driver_id))
    except Exception as exc:
        logger.error(
            "driver_score_recompute_failed",
            driver_id=driver_id,
            error=str(exc),
            exc_info=True,
        )
        try:
            self.retry(exc=exc)
        except self.MaxRetriesExceededError:
            raise


@app.task(
    name="src.workers.tasks.driver_scoring_sync.nightly_recompute_driver_scores",
    bind=True,
)
def nightly_recompute_driver_scores(self) -> dict:
    """Batch nightly task: recompute scores for all active drivers across all carriers.

    Iterates every active (non-archived) Driver in the database and calls
    ``update_driver_all_scores`` for each.  Individual driver failures are
    caught, logged, and skipped so one bad record does not abort the batch.

    Scheduled daily at 2:00 AM UTC via ``beat_schedule``.

    Returns:
        Dict with keys ``processed``, ``updated``, ``failed``.
    """
    try:
        return run_async(_recompute_batch())
    except Exception as exc:
        logger.error(
            "nightly_driver_score_batch_failed",
            error=str(exc),
            exc_info=True,
        )
        raise


# ---------------------------------------------------------------------------
# Async implementations
# ---------------------------------------------------------------------------


async def _load_carrier_weights(
    driver_client_id: int | None,
) -> dict[str, float] | None:
    """Load per-carrier driver score weights for a given carrier.

    Returns a dict suitable for passing to ``compute_overall_driver_score``
    (float values, keys "samsara"/"mvr"/"psp"/"roadside"), or None when no
    custom weights are configured.
    """
    if driver_client_id is None:
        return None

    from fleetmule_core.models.carrier import Carrier as _Carrier

    async with get_async_db() as db:
        carrier = await _Carrier.find(db, driver_client_id)
        if carrier is None:
            return None
        raw_weights = (carrier.settings or {}).get("driver_score_weights")
        if not raw_weights or not isinstance(raw_weights, dict):
            return None
        # Map the API schema keys (samsara_weight, mvr_weight, …) to the
        # float-proportion keys that compute_overall_driver_score expects
        # ("samsara", "mvr", "psp", "roadside").
        mapping = {
            "samsara": raw_weights.get("samsara_weight"),
            "mvr": raw_weights.get("mvr_weight"),
            "psp": raw_weights.get("psp_weight"),
            "roadside": raw_weights.get("roadside_weight"),
        }
        # Only return if at least one weight is present; convert int% → float ratio.
        if not any(v is not None for v in mapping.values()):
            return None
        return {k: (v / 100.0) if v is not None else 0.0 for k, v in mapping.items()}


async def _recompute_single(driver_id: int) -> dict:
    """Async implementation for single-driver recompute."""
    from fleetmule_core.models.driver import Driver
    from fleetmule_core.services.driver_scoring_service import update_driver_all_scores

    # Resolve the carrier so we can use per-carrier weights.
    async with get_async_db() as db:
        driver_obj = await Driver.find(db, driver_id)
        client_id = driver_obj.client_id if driver_obj else None

    weights = await _load_carrier_weights(client_id)

    async with get_async_db() as db:
        try:
            driver = await update_driver_all_scores(db, driver_id, weights=weights)
            await db.commit()
            logger.info(
                "driver_score_recompute_complete",
                driver_id=driver_id,
                overall_driver_score=driver.overall_driver_score,
            )
            return {
                "driver_id": driver_id,
                "overall_driver_score": driver.overall_driver_score,
            }
        except ValueError:
            logger.warning(
                "driver_score_recompute_driver_not_found",
                driver_id=driver_id,
            )
            return {"driver_id": driver_id, "overall_driver_score": None}


async def _recompute_batch() -> dict:
    """Async implementation for batch nightly recompute."""
    from fleetmule_core.models.driver import Driver
    from fleetmule_core.services.driver_scoring_service import update_driver_all_scores
    from sqlmodel import select

    async with get_async_db() as db:
        # Load all non-archived drivers with their client_id for weight lookup.
        # We purposely do NOT filter by lifecycle stage so that candidates in
        # the pipeline also get scores where data exists.
        stmt = select(Driver.id, Driver.client_id).where(Driver.archived_at.is_(None))
        result = await db.exec(stmt)
        driver_rows: list[tuple[int, int | None]] = list(result.all())

    logger.info(
        "nightly_driver_score_batch_start",
        total_drivers=len(driver_rows),
    )

    processed = 0
    updated = 0
    failed = 0

    # Cache per-carrier weights so we don't re-query the carrier table for
    # every driver in a large fleet.
    carrier_weights_cache: dict[int | None, dict[str, float] | None] = {}

    for driver_id, client_id in driver_rows:
        processed += 1
        try:
            if client_id not in carrier_weights_cache:
                carrier_weights_cache[client_id] = await _load_carrier_weights(
                    client_id
                )
            weights = carrier_weights_cache[client_id]

            async with get_async_db() as db:
                await update_driver_all_scores(db, driver_id, weights=weights)
                await db.commit()
            updated += 1
        except Exception as exc:
            failed += 1
            logger.error(
                "nightly_driver_score_batch_driver_failed",
                driver_id=driver_id,
                error=str(exc),
                exc_info=True,
            )
        finally:
            # Log progress every 100 drivers
            if processed % 100 == 0:
                logger.info(
                    "nightly_driver_score_batch_progress",
                    processed=processed,
                    total=len(driver_rows),
                    updated=updated,
                    failed=failed,
                )

    logger.info(
        "nightly_driver_score_batch_complete",
        processed=processed,
        updated=updated,
        failed=failed,
    )

    return {"processed": processed, "updated": updated, "failed": failed}
