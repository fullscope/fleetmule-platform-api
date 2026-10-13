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

import time

import structlog
from sqlmodel.ext.asyncio.session import AsyncSession

from src.workers.async_bridge import get_async_db, run_async
from src.workers.celery_app import app

logger = structlog.get_logger(__name__)

# Drivers per chunk for the nightly batch. Each chunk shares a single DB
# session/engine and commits once, instead of the old session-per-driver
# design (3000+ sequential engine creations — see _recompute_batch docstring).
_CHUNK_SIZE = 150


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
    # Explicit headroom for a full run over 3000+ drivers (2 read queries +
    # 1 flush each). The global default (soft=240s/hard=300s, see
    # celery_app.py) was never enough for a run this size and let the hard
    # limit SIGKILL the worker mid-run every night — see driver-score-2.
    # Chunked commits (see _recompute_batch) bound the damage from a kill to
    # at most one in-flight chunk, but we still want plenty of margin so a
    # kill is the rare exception, not the nightly norm.
    soft_time_limit=1800,  # 30 min — raises SoftTimeLimitExceeded, catchable
    time_limit=2100,  # 35 min — hard SIGKILL, 5 min past soft for cleanup
)
def nightly_recompute_driver_scores(self) -> dict:
    """Batch nightly task: recompute scores for all active drivers across all carriers.

    Iterates every active (non-archived) Driver in the database in chunks of
    ``_CHUNK_SIZE``, sharing one DB session per chunk and committing once per
    chunk. Individual driver failures are caught, logged, and counted so one
    bad record can never abort the batch; a failure while acquiring/committing
    a chunk's session counts every driver in that chunk as failed rather than
    losing the whole run.

    Scheduled daily at 2:00 AM UTC via ``beat_schedule``.

    Returns:
        Dict with keys ``processed``, ``updated``, ``failed``, ``skipped``,
        ``elapsed_seconds``.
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
    db: AsyncSession,
    driver_client_id: int | None,
) -> dict[str, float] | None:
    """Load per-carrier driver score weights for a given carrier.

    Takes an already-open session (caller-managed) rather than opening its
    own — reused across many drivers sharing a carrier within a batch chunk,
    it must not open a fresh engine/connection per call.

    Returns a dict suitable for passing to ``compute_overall_driver_score``
    (float values, keys "samsara"/"mvr"/"psp"/"roadside"), or None when no
    custom weights are configured.
    """
    if driver_client_id is None:
        return None

    from fleetmule_core.models.carrier import Carrier as _Carrier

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
        weights = await _load_carrier_weights(db, client_id)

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
    """Async implementation for batch nightly recompute.

    Processes drivers in chunks of ``_CHUNK_SIZE``, sharing a single DB
    session/engine per chunk and committing once per chunk. The previous
    implementation opened a brand-new engine + session (``get_async_db()``
    creates a fresh ``create_async_engine`` every call, not just a session)
    and committed once *per driver* — for 3000+ drivers that meant 3000+
    sequential engine/connection round trips, which routinely blew through
    the (unset, defaulted) 240s/300s soft/hard Celery time limits and got
    the whole task SIGKILL'd mid-run before reaching every driver. See
    driver-score-2 for the production evidence.

    Two layers of failure isolation:
      - Per-driver: wrapped in a SAVEPOINT (``db.begin_nested()``) so a
        failed flush for one driver rolls back only that driver's change,
        leaving the shared chunk session usable for the rest of the chunk.
        Session/engine acquisition for the *chunk* happens inside the same
        outer try as the per-driver loop and the chunk commit, so a failure
        there is caught too, not just failures inside the scoring call.
      - Per-chunk: if the chunk's session acquisition or final commit itself
        fails, nothing in that chunk was durably persisted (an uncommitted
        SAVEPOINT release is not durable), so every driver in the chunk is
        counted as failed and the run continues with the next chunk instead
        of aborting.
    """
    from fleetmule_core.models.driver import Driver, DriverStatus
    from fleetmule_core.services.driver_scoring_service import update_driver_all_scores
    from sqlmodel import select

    start = time.monotonic()

    async with get_async_db() as db:
        # Load all non-archived drivers with their client_id for weight lookup.
        # We purposely do NOT filter by status so that candidates in
        # the pipeline also get scores where data exists.
        stmt = select(Driver.id, Driver.client_id).where(
            Driver.status != DriverStatus.archived
        )
        result = await db.exec(stmt)
        driver_rows: list[tuple[int, int | None]] = list(result.all())

    total = len(driver_rows)
    chunks = [driver_rows[i : i + _CHUNK_SIZE] for i in range(0, total, _CHUNK_SIZE)]

    logger.info(
        "nightly_driver_score_batch_start",
        total_drivers=total,
        chunk_size=_CHUNK_SIZE,
        chunk_count=len(chunks),
    )

    processed = 0
    updated = 0
    failed = 0
    skipped = 0

    # Cache per-carrier weights so we don't re-query the carrier table for
    # every driver in a large fleet.
    carrier_weights_cache: dict[int | None, dict[str, float] | None] = {}

    for chunk_index, chunk in enumerate(chunks, start=1):
        chunk_updated = 0
        chunk_skipped = 0
        chunk_failed = 0
        try:
            async with get_async_db() as db:
                for driver_id, client_id in chunk:
                    try:
                        if client_id not in carrier_weights_cache:
                            carrier_weights_cache[
                                client_id
                            ] = await _load_carrier_weights(db, client_id)
                        weights = carrier_weights_cache[client_id]

                        # Per-row savepoint: a failed flush rolls back only
                        # this driver, leaving the shared chunk session
                        # usable for the remaining drivers in the chunk.
                        async with db.begin_nested():
                            await update_driver_all_scores(
                                db, driver_id, weights=weights
                            )
                        chunk_updated += 1
                    except ValueError:
                        # Driver.find() returned None inside
                        # update_driver_all_scores — the driver was deleted
                        # between the initial select and this chunk running.
                        # Not a failure, just nothing to do.
                        chunk_skipped += 1
                        logger.warning(
                            "nightly_driver_score_batch_driver_not_found",
                            driver_id=driver_id,
                        )
                    except Exception as exc:
                        chunk_failed += 1
                        logger.error(
                            "nightly_driver_score_batch_driver_failed",
                            driver_id=driver_id,
                            error=str(exc),
                            exc_info=True,
                        )
                await db.commit()
        except Exception as exc:
            # Session acquisition or the final chunk commit failed — nothing
            # from this chunk landed durably, so count every driver in it as
            # failed and move on to the next chunk rather than aborting the
            # whole run.
            logger.error(
                "nightly_driver_score_batch_chunk_failed",
                chunk_index=chunk_index,
                chunk_count=len(chunks),
                chunk_size=len(chunk),
                error=str(exc),
                exc_info=True,
            )
            processed += len(chunk)
            failed += len(chunk)
        else:
            processed += len(chunk)
            updated += chunk_updated
            skipped += chunk_skipped
            failed += chunk_failed

        logger.info(
            "nightly_driver_score_batch_progress",
            processed=processed,
            total=total,
            updated=updated,
            failed=failed,
            skipped=skipped,
            chunk_index=chunk_index,
            chunk_count=len(chunks),
        )

    elapsed_seconds = round(time.monotonic() - start, 2)

    logger.info(
        "nightly_driver_score_batch_complete",
        processed=processed,
        updated=updated,
        failed=failed,
        skipped=skipped,
        elapsed_seconds=elapsed_seconds,
    )

    return {
        "processed": processed,
        "updated": updated,
        "failed": failed,
        "skipped": skipped,
        "elapsed_seconds": elapsed_seconds,
    }
