"""Celery Beat periodic task — polls DB for due scheduled tasks and dispatches them."""

from datetime import UTC, datetime, timedelta

import structlog

from src.workers.async_bridge import get_async_db, run_async
from src.workers.celery_app import app

logger = structlog.get_logger()

LOCK_KEY = "poll_due_tasks:lock"
LOCK_TTL_SECONDS = 50  # shorter than the 60s Beat interval


def _calculate_next_run(task) -> datetime:
    """Calculate the next run time based on interval_minutes."""
    return datetime.now(UTC) + timedelta(minutes=task.interval_minutes)


@app.task(
    name="src.workers.tasks.scheduler.poll_due_tasks",
    soft_time_limit=240,
    time_limit=300,
    autoretry_for=(Exception,),
    retry_backoff=True,
    retry_backoff_max=600,
    retry_jitter=True,
    max_retries=3,
    dont_autoretry_for=(SystemExit, KeyboardInterrupt),
)
def poll_due_tasks():
    """Runs every 60s via Celery Beat. Finds due ScheduledTasks and dispatches them.

    Uses a Redis distributed lock to prevent double-fire on rolling deploys.
    """
    import redis

    from src.settings.settings import get_settings

    settings = get_settings()
    if not settings.REDIS_URL:
        logger.warning("poll_due_tasks_skipped_no_redis")
        return

    r = redis.from_url(settings.REDIS_URL)
    if not r.set(LOCK_KEY, "1", nx=True, ex=LOCK_TTL_SECONDS):
        logger.info("poll_due_tasks_skipped_locked")
        return

    try:
        run_async(_poll_due_tasks_async())
    finally:
        try:
            r.delete(LOCK_KEY)
        except Exception:
            logger.debug("redis_lock_delete_failed", lock_key=LOCK_KEY, exc_info=True)


async def _poll_due_tasks_async():
    from fleetmule_core.models.scheduled_task import (
        RunStatus,
        ScheduledTask,
        ScheduledTaskRun,
        ScheduledTaskStatus,
        ScheduledTaskType,
        TriggeredBy,
    )
    from sqlmodel import select

    now = datetime.now(UTC)
    async with get_async_db() as db:
        stmt = select(ScheduledTask).where(
            ScheduledTask.status == ScheduledTaskStatus.active,
            ScheduledTask.next_run_at <= now,
        )
        result = await db.exec(stmt)
        due_tasks = list(result.all())

        if not due_tasks:
            return

        logger.info("scheduler_found_due_tasks", count=len(due_tasks))

        for task in due_tasks:
            try:
                # Create run record
                run = ScheduledTaskRun(
                    scheduled_task_id=task.id,
                    client_id=task.client_id,
                    status=RunStatus.pending,
                    triggered_by=TriggeredBy.scheduler,
                )
                db.add(run)

                # Update next_run_at atomically with the run record so that a
                # crash between the two writes cannot leave next_run_at in the
                # past and trigger a duplicate run on the next poll.
                task.next_run_at = _calculate_next_run(task)
                db.add(task)

                await db.commit()
                await db.refresh(run)

                # Dispatch to appropriate runner
                if task.task_type == ScheduledTaskType.cron_agent:
                    from src.workers.tasks.agent_runner import execute_cron_agent

                    execute_cron_agent.delay(task.id, run.id)
                else:
                    from src.workers.tasks.automation_runner import execute_automation

                    execute_automation.delay(task.id, run.id)

                logger.info(
                    "scheduler_dispatched_task",
                    task_id=task.id,
                    run_id=run.id,
                    task_type=str(task.task_type),
                )
            except Exception:
                logger.error(
                    "scheduler_dispatch_error",
                    task_id=task.id,
                    exc_info=True,
                )
