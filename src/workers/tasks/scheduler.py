"""Celery Beat periodic task — polls DB for due scheduled tasks and dispatches them."""

from datetime import UTC, datetime, timedelta

import structlog

from src.workers.async_bridge import get_async_db, run_async
from src.workers.celery_app import app

logger = structlog.get_logger()


def _calculate_next_run(task) -> datetime:
    """Calculate the next run time based on interval_minutes."""
    return datetime.now(UTC) + timedelta(minutes=task.interval_minutes)


@app.task(name="src.workers.tasks.scheduler.poll_due_tasks")
def poll_due_tasks():
    """Runs every 60s via Celery Beat. Finds due ScheduledTasks and dispatches them."""
    run_async(_poll_due_tasks_async())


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
                await db.commit()
                await db.refresh(run)

                # Update next_run_at on the task
                task.next_run_at = _calculate_next_run(task)
                db.add(task)
                await db.commit()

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
