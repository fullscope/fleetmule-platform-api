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
growing a third and a fourth.
"""

from __future__ import annotations

from datetime import UTC, datetime

import structlog
from fleetmule_core.models.scheduled_task import RunStatus, ScheduledTaskRun
from sqlalchemy.ext.asyncio import AsyncSession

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
