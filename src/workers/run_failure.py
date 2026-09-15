"""Recording that a run failed, on a session the failure may have broken.

A run row is written twice: ``running`` when the work starts, and a terminal
status when it ends. The second write is the one that has to survive the thing
it is reporting on — and it usually shares a session with it.

That is the whole problem. A handler or an agent tool that fails *at the
database* — a unique constraint, a bad column, a lost connection — leaves the
session needing a rollback, so the ``except`` clause that carefully sets
``status`` and ``error_message`` then raises ``PendingRollbackError`` out of
``commit()`` instead of writing anything. What is left behind is a run stuck at
``running``, the real error replaced by SQLAlchemy's complaint about it, and no
record for the person reading the automations page. Postgres fails the same way
by a different route: asyncpg refuses every statement after an error until an
explicit ``ROLLBACK``.

So the terminal write rolls back first and re-reads the row. Rolling back is
safe because the work is already lost — that is what is being reported — and
re-reading is necessary because ``rollback()`` expires every object in the
session regardless of ``expire_on_commit``, and touching an expired attribute
in async code raises ``MissingGreenlet`` rather than loading it.

``agent_runner`` and ``automation_runner`` each carry their own older copy of
this recovery. This exists so the two event runners share one instead of
growing a third and a fourth — and, for the same reason, one way of closing a
run neither of them could see in time, and one of closing a run whose message
may never have been queued, which the scheduler and the trigger route share.
"""

from __future__ import annotations

from datetime import UTC, datetime

import structlog
from fleetmule_core.models.scheduled_task import RunStatus, ScheduledTaskRun
from sqlalchemy import update
from sqlalchemy.ext.asyncio import AsyncSession

from src.workers.async_bridge import get_async_db

logger = structlog.get_logger()


async def record_run_failure(
    db: AsyncSession,
    *,
    run_id: int,
    status: RunStatus,
    error_message: str,
    started: datetime,
) -> ScheduledTaskRun | None:
    """Mark *run_id* terminally failed and commit. Returns the row, or ``None``.

    ``None`` means the row is gone — the carrier was hard-deleted mid-run, or
    the run was never committed in the first place. There is nothing to record
    it on and nothing the caller can do about it, so it is logged here and the
    caller carries on failing.
    """
    await db.rollback()

    run = await db.get(ScheduledTaskRun, run_id)
    if run is None:
        logger.error("run_missing_after_rollback", run_id=run_id, status=str(status))
        return None

    finished = datetime.now(UTC)
    run.status = status
    run.error_message = error_message
    run.finished_at = finished
    run.duration_ms = int((finished - started).total_seconds() * 1000)
    db.add(run)
    await db.commit()
    return run


async def fail_unexecuted_run(
    *,
    runner: str,
    task_id: int,
    run_id: int,
    event_id: int,
    retries: int,
    delay_seconds: int,
) -> None:
    """Close a run its worker never found, if the row is there by now.

    Both event runners end here once their visibility retries run out. The
    relay commits after it enqueues, and a slow commit is exactly the case those
    retries exist for, so the run is very likely there now — sitting
    ``pending`` with nothing left that will ever execute it. Nothing else would:
    ``reap_zombie_runs`` filters ``status = 'running'``, and the event is
    already marked published, so there is no second dispatch. Left alone it is
    an invisible unexecuted run rather than a legible failed one. *runner* names
    which runner gave up, on the log lines; *retries* and *delay_seconds* are
    the retry budget it spent, which the message reports.

    Best effort by design: the row genuinely may not exist, and this is the
    last thing that runs before the message is gone either way. Anything raised
    here would replace a legible failed run with an unhandled worker error, so
    it is logged and swallowed.
    """
    try:
        async with get_async_db() as db:
            run = await db.get(ScheduledTaskRun, run_id)
            if run is None:
                logger.error(
                    "event_run_never_appeared",
                    runner=runner,
                    task_id=task_id,
                    run_id=run_id,
                    event_id=event_id,
                )
                return
            if run.status is not RunStatus.pending:
                # Somebody took it between the last attempt and now, which is
                # the good outcome and needs nothing.
                return
            now = datetime.now(UTC)
            run.status = RunStatus.failed
            # The first attempt and every retry, with a delay before each retry.
            run.error_message = (
                f"The run row was not visible after {retries + 1} attempts over "
                f"{retries * delay_seconds}s."
            )
            # Nobody ran it: one instant as its start and its finish.
            run.started_at = now
            run.finished_at = now
            run.duration_ms = 0
            db.add(run)
            await db.commit()
            logger.warning(
                "event_run_abandoned",
                runner=runner,
                task_id=task_id,
                run_id=run_id,
                event_id=event_id,
            )
    except Exception:
        logger.exception(
            "event_run_abandon_failed", runner=runner, task_id=task_id, run_id=run_id
        )


async def close_unqueued_run(db: AsyncSession, run: ScheduledTaskRun) -> None:
    """Close *run* as failed unless a runner has taken it, then reload it.

    Called when publishing the run's message raised. A publish can raise after
    the broker took the message, so a runner may already be working the run, or
    be done with it: only a run still ``pending`` is closed, in one conditional
    statement so the check and the write cannot fall either side of the
    runner's own. Nobody ran it, so it takes one instant as its start and its
    finish. The message says only what is known.
    """
    now = datetime.now(UTC)
    await db.execute(
        update(ScheduledTaskRun)
        .where(
            ScheduledTaskRun.id == run.id,
            ScheduledTaskRun.status == RunStatus.pending,
        )
        .values(
            status=RunStatus.failed,
            error_message=(
                "Couldn't confirm this run was queued. If it doesn't start "
                "shortly, trigger it again."
            ),
            started_at=now,
            finished_at=now,
            duration_ms=0,
        )
    )
    await db.commit()
    await db.refresh(run)
