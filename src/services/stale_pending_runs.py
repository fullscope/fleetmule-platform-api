"""Close ``scheduled_task_runs`` rows that are ``pending`` and will never start.

``reap_zombie_runs`` only touches ``running`` rows. A run can be left
``pending`` when the relay created it and then failed to enqueue, when the
worker never picked the message up, or after an outage (237 rows from the
2026-09-23/24 RDS TooManyConnections incident). Nothing else ever closes them,
so they read as "queued" on the automations page and pollute run metrics.

Shared by the recurring beat sweeper (``sweep_stale_pending_runs``) and the
one-time human-run script (``scripts/close_stale_pending_runs.py``).
"""

from __future__ import annotations

from datetime import UTC, datetime, timedelta

import sqlalchemy as sa
import structlog
from fleetmule_core.models.scheduled_task import RunStatus, ScheduledTaskRun
from sqlmodel.ext.asyncio.session import AsyncSession

logger = structlog.get_logger()

STALE_PENDING_ERROR_MESSAGE = "Auto-closed: never started (stale pending)"

#: Cap on the ids written to the log line.
_LOG_ID_LIMIT = 100


def _stale_conditions(cutoff: datetime, client_id: int | None) -> list:
    conditions = [
        ScheduledTaskRun.status == RunStatus.pending,
        ScheduledTaskRun.created_at < cutoff,
    ]
    if client_id is not None:
        conditions.append(ScheduledTaskRun.client_id == client_id)
    return conditions


async def find_stale_pending_run_ids(
    db: AsyncSession,
    *,
    older_than: timedelta,
    client_id: int | None = None,
    now: datetime | None = None,
) -> list[int]:
    """Read-only: ids of pending runs created more than *older_than* ago."""
    cutoff = (now or datetime.now(UTC)) - older_than
    result = await db.execute(
        sa.select(ScheduledTaskRun.id)
        .where(*_stale_conditions(cutoff, client_id))
        .order_by(ScheduledTaskRun.id)
    )
    return [row[0] for row in result.all()]


async def close_stale_pending_runs(
    db: AsyncSession,
    *,
    older_than: timedelta,
    client_id: int | None = None,
    now: datetime | None = None,
) -> list[int]:
    """Mark stale pending runs ``failed`` and return their ids.

    A single set-based UPDATE guarded by ``status = 'pending'``, so a run a
    worker picks up between the age check and the write is left alone.
    Idempotent: a second pass finds nothing. The caller owns the commit.
    """
    now = now or datetime.now(UTC)
    result = await db.execute(
        sa.update(ScheduledTaskRun)
        .where(*_stale_conditions(now - older_than, client_id))
        .values(
            status=RunStatus.failed,
            finished_at=now,
            error_message=STALE_PENDING_ERROR_MESSAGE,
        )
        .returning(ScheduledTaskRun.id)
        .execution_options(synchronize_session=False)
    )
    closed = sorted(row[0] for row in result.all())
    if closed:
        logger.warning(
            "automation_runner_stale_pending_runs_closed",
            count=len(closed),
            run_ids=closed[:_LOG_ID_LIMIT],
            truncated=len(closed) > _LOG_ID_LIMIT,
        )
    return closed
