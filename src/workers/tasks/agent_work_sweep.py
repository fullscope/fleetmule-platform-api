"""Sweeps that keep agent-created work in step with why it was created.

Two entry points over the same reconciliation:

* :func:`sync_carrier_agent_work` — enqueued after a candidate changes. Given a
  *driver_id* it reconciles that one candidate, which is what the post-save
  hook does; without one it reconciles the whole carrier.
* :func:`sweep_agent_work` — every carrier, daily. The safety net: it is what
  closes work whose reason cleared through a path that forgot to say so, and
  what picks up the remainder after a first enable was capped. Only creating
  work waits for a carrier to switch agent tasks on; closing it does not.

Both call the same function, so the fast path and the safety net cannot
disagree about what "blocked" means or create a second task for one candidate.

**These stay on the default Celery queue, deliberately.** They are DB-only —
no model call, no provider — and the agent queue exists to keep long LLM runs
away from timer-driven work, not to collect everything the assistant touches.
Routing them behind agent runs would mean a wedged agent worker also stops the
sweep that closes stale work.
"""

from __future__ import annotations

import structlog
from celery.exceptions import SoftTimeLimitExceeded
from sqlalchemy.ext.asyncio import AsyncSession
from sqlmodel import col, select

from src.workers.async_bridge import get_async_db, run_async
from src.workers.celery_app import app

logger = structlog.get_logger()


@app.task(
    name="src.workers.tasks.agent_work_sweep.sync_carrier_agent_work",
    soft_time_limit=120,
    time_limit=180,
)
def sync_carrier_agent_work(client_id: int, driver_id: int | None = None) -> None:
    """Reconcile one candidate's blocked tasks, or the whole carrier's.

    *driver_id* defaults to ``None`` so a message already on the queue when
    this deploys still runs, as the carrier-wide reconcile it was enqueued as.
    """
    run_async(_sync_carrier_agent_work(client_id, driver_id))


async def _sync_carrier_agent_work(client_id: int, driver_id: int | None) -> None:
    async with get_async_db() as db:
        await sync_one_carrier(db, client_id, driver_id=driver_id)


async def sync_one_carrier(
    db: AsyncSession, client_id: int, *, driver_id: int | None = None
) -> None:
    """Reconcile one carrier, on a session the caller owns.

    Split from the task body so the session is opened at the edge — the same
    shape as the compliance post-save task, and what lets this be driven
    directly by a test rather than through Celery.

    Runs whatever the carrier's agent-tasks switch says: the event handlers
    open blocked and stall work under a different switch, and this is where it
    closes once the candidate is unblocked.

    With *driver_id* this is one candidate's reconcile rather than the
    carrier's: the post-save hook fires on every driver PATCH, and a
    carrier-wide pass there means a bulk import queues one full reconcile per
    updated row, each re-evaluating every candidate the carrier has.

    A *driver_id* that is no longer in the pipeline — hired, archived,
    rejected — is the case worth naming. Reconciling them as a candidate would
    re-create the very tasks their departure should retire, so their blocked
    and stall keys are closed instead. That makes this the timely half of the same
    guarantee :func:`sweep_carriers` provides late: the sweep still catches
    anyone who left by a path that never reached this hook.
    """
    from fleetmule_core.models.carrier import Carrier

    from src.services import agent_work

    carrier = await Carrier.find(db, client_id)
    if carrier is None or carrier.deleted_at is not None:
        return

    if driver_id is not None:
        candidate = await agent_work.pipeline_candidate(
            db, carrier_id=client_id, driver_id=driver_id
        )
        if candidate is None:
            closed = await agent_work.close_work_for_departed(
                db, client_id=client_id, driver_id=driver_id
            )
            await db.commit()
            if closed:
                logger.info(
                    "agent_work_sync_complete",
                    client_id=client_id,
                    driver_id=driver_id,
                    created=0,
                    closed=len(closed),
                    capped=0,
                )
            return
        counts = await agent_work.sync_blocked_candidate_tasks(
            db, carrier=carrier, candidates=[candidate]
        )
        # And record what *moved*, which is what the event-driven triggers
        # read. A driver edit is not a domain event — filling in a licence
        # number emits nothing — so without this the transition engine only
        # ever sees provider results and document uploads, and a block cleared
        # by hand is never announced as cleared.
        #
        # Alongside the task sync above rather than instead of it, and safely
        # so: both key work on ``blocked:{driver_id}:{step}:{reason}``, so
        # whichever runs first creates and the other touches. Retiring the
        # older path is a separate decision, because it is also what converts
        # a carrier's *standing* backlog into tasks on first enable, and
        # transitions alone would only ever cover what changes from now on.
        await _record_readiness_transitions(db, carrier, candidate)
    else:
        counts = await agent_work.sync_blocked_candidate_tasks(db, carrier=carrier)

    await db.commit()
    if counts["created"] or counts["closed"]:
        logger.info("agent_work_sync_complete", client_id=client_id, **counts)


async def _record_readiness_transitions(db: AsyncSession, carrier, candidate) -> None:
    """Sync one candidate's step states, swallowing failures.

    Guarded because this is the newer half of a path that already worked: the
    task sync above has done its job by the time we get here, and a failure in
    the transition engine must not roll that back or make the post-save hook
    look broken. The daily compliance scan re-syncs regardless, so a dropped
    pass costs freshness rather than correctness.
    """
    from fleetmule_core.services.hiring_readiness_service import sync_readiness

    try:
        await sync_readiness(db, candidate=candidate, carrier=carrier)
    except Exception:
        logger.warning(
            "readiness_sync_failed",
            client_id=carrier.id,
            driver_id=candidate.id,
            exc_info=True,
        )


@app.task(
    name="src.workers.tasks.agent_work_sweep.sweep_agent_work",
    soft_time_limit=600,
    time_limit=900,
)
def sweep_agent_work() -> None:
    """Daily reconciliation across every carrier."""
    run_async(_sweep_agent_work())


async def _sweep_agent_work() -> None:
    async with get_async_db() as db:
        await sweep_carriers(db)


async def sweep_carriers(db: AsyncSession) -> dict[str, int]:
    """Reconcile every eligible carrier, on a session the caller owns."""
    from fleetmule_core.models.carrier import Carrier

    from src.services import agent_work

    # Soft-deleted carriers are excluded here, the same way the scheduler
    # excludes them: their people and alerts still exist, so without this the
    # sweep would create and assign work for a carrier somebody deleted.
    #
    # The opt-in flag is NOT filtered in SQL, and could not be: it gates only
    # creating work, and a carrier that has not opted in still has the event
    # handlers' blocked and stall tasks to close. The per-carrier call costs
    # two key lookups for a carrier that holds no such work and has not opted
    # in, and nothing more.
    # Ids, not ORM objects. Rolling back after a failure below expires every
    # instance in the session, so a list of carriers held across the loop would
    # try to refresh itself on the next iteration — outside the async context,
    # raising MissingGreenlet and killing the sweep. Which is precisely what the
    # per-carrier recovery exists to prevent.
    result = await db.exec(select(Carrier.id).where(col(Carrier.deleted_at).is_(None)))
    carrier_ids = [cid for cid in result.all() if cid is not None]

    totals = {"carriers": 0, "created": 0, "closed": 0, "capped": 0}
    reached = 0
    try:
        for carrier_id in carrier_ids:
            try:
                carrier = await Carrier.find(db, carrier_id)
                if carrier is None:
                    continue
                counts = await agent_work.sync_blocked_candidate_tasks(
                    db, carrier=carrier
                )
            except Exception:
                # One carrier's bad data must not stop the sweep for the rest,
                # and the session needs rolling back before the next one uses it.
                logger.warning(
                    "agent_work_sweep_carrier_failed",
                    client_id=carrier_id,
                    exc_info=True,
                )
                await db.rollback()
                continue
            reached += 1
            if counts["created"] or counts["closed"] or counts["capped"]:
                totals["carriers"] += 1
                for key in ("created", "closed", "capped"):
                    totals[key] += counts[key]
            await db.commit()
    except SoftTimeLimitExceeded:
        # Deliberately re-raised: the run really did not finish, and swallowing
        # it would report a partial sweep as a complete one. What this catch
        # buys is the record — without it the only log line is the one at the
        # end, which never runs, so a timing-out sweep is indistinguishable in
        # Logfire from one that was never scheduled.
        #
        # The starvation is the reason it matters. ``carrier_ids`` is in id
        # order, so the same tail is cut every day rather than a different
        # slice each time; the carriers past the cut are never swept at all,
        # and nothing says so. ``reached`` against ``len(carrier_ids)`` is what
        # makes that visible before somebody notices stale work by hand.
        logger.warning(
            "agent_work_sweep_timed_out",
            reached=reached,
            total_carriers=len(carrier_ids),
            **totals,
        )
        raise

    logger.info("agent_work_sweep_complete", total_carriers=len(carrier_ids), **totals)
    return totals
