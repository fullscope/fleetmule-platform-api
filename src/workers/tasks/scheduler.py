"""Celery Beat periodic task — polls DB for due scheduled tasks and dispatches them."""

import uuid
from datetime import UTC, datetime

import structlog

from src.api.agent_action import paused_policy
from src.workers.async_bridge import get_async_db, run_async
from src.workers.celery_app import app
from src.workers.run_failure import close_unqueued_run

logger = structlog.get_logger()

LOCK_KEY = "poll_due_tasks:lock"
LOCK_TTL_SECONDS = 50  # shorter than the 60s Beat interval

# Delete the lock only while it still holds this pass's token. A pass that
# outlives the TTL would otherwise delete the lock a later pass has taken since,
# and let a third start alongside it.
_RELEASE_LUA = (
    "if redis.call('get', KEYS[1]) == ARGV[1] then "
    "return redis.call('del', KEYS[1]) else return 0 end"
)


def _calculate_next_run(task) -> datetime | None:
    """Next UTC instant *task* should run, or ``None`` when the schedule is spent.

    Thin wrapper over ``src.services.schedule_service`` so the
    interval / daily / weekly / once arithmetic stays identical to what the
    ``scheduled-tasks`` REST endpoints compute at write time. The occurrence
    being dispatched is the anchor, so an interval task keeps its phase rather
    than re-anchoring on whenever this pass happened to run.
    """
    from src.services.schedule_service import compute_next_run

    return compute_next_run(task, anchor=task.next_run_at)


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

    The Redis lock keeps two passes from working the same list at once; it is
    not what stops a task running twice. A pass can outlive the lock's TTL, so
    each due row is claimed with a conditional update (see
    ``_poll_due_tasks_async``) and a row two passes both read is dispatched by
    one of them.
    """
    import redis

    from src.settings.settings import get_settings

    settings = get_settings()
    if not settings.REDIS_URL:
        logger.warning("poll_due_tasks_skipped_no_redis")
        return

    r = redis.from_url(settings.REDIS_URL)
    token = uuid.uuid4().hex
    if not r.set(LOCK_KEY, token, nx=True, ex=LOCK_TTL_SECONDS):
        logger.info("poll_due_tasks_skipped_locked")
        return

    try:
        run_async(_poll_due_tasks_async())
    finally:
        try:
            r.eval(_RELEASE_LUA, 1, LOCK_KEY, token)
        except Exception:
            logger.debug("redis_lock_delete_failed", lock_key=LOCK_KEY, exc_info=True)


async def _carriers_holding_molly(db, carrier_ids: set[int]) -> set[int]:
    """The carriers among *carrier_ids* whose paused policy holds Molly's runs.

    A check that fails holds its carrier too: a run that waits one more pass
    costs a minute, and one that starts runs Molly straight through a pause.
    Each check has its own savepoint, because on PostgreSQL a failed statement
    aborts the transaction, and with it every later check and every dispatch
    in the pass. A check answered from settings sends nothing, savepoint
    included.
    """
    held: set[int] = set()
    for carrier_id in sorted(carrier_ids):
        try:
            async with db.begin_nested():
                paused = await paused_policy(db, carrier_id)
        except Exception:
            logger.error(
                "scheduler_pause_check_failed", carrier_id=carrier_id, exc_info=True
            )
            held.add(carrier_id)
            continue
        if paused is not None:
            held.add(carrier_id)
    return held


async def _poll_due_tasks_async():
    from fleetmule_core.models.carrier import Carrier as Client
    from fleetmule_core.models.scheduled_task import (
        RunStatus,
        ScheduledTask,
        ScheduledTaskRun,
        ScheduledTaskStatus,
        ScheduledTaskType,
        TriggeredBy,
    )
    from sqlmodel import select, update

    now = datetime.now(UTC)
    async with get_async_db() as db:
        # Joined against Client and filtered on deleted_at so a soft-deleted
        # carrier's automations stop firing at the source, instead of relying
        # on every downstream handler to re-check carrier status. An outer
        # join: a personal schedule has no carrier (client_id NULL), and the
        # NULL deleted_at it then gets lets it through the same filter.
        stmt = (
            select(ScheduledTask)
            .outerjoin(Client, Client.id == ScheduledTask.client_id)
            .where(
                ScheduledTask.status == ScheduledTaskStatus.active,
                ScheduledTask.next_run_at <= now,
                Client.deleted_at.is_(None),
            )
        )
        result = await db.exec(stmt)
        due_tasks = list(result.all())

        if not due_tasks:
            return

        # Molly's own runs wait while she is paused for their carrier: no run
        # row, and ``next_run_at`` left where it is, so each runs once she is
        # resumed and a one-time automation is not spent while she is stopped.
        # A held task stays due, so every pass counts it again. ``agent_runner``
        # asks again for a run that was already queued when the pause landed.
        held = await _carriers_holding_molly(
            db,
            {
                task.client_id
                for task in due_tasks
                # A personal schedule has no carrier, so no carrier pause
                # applies to it.
                if task.task_type == ScheduledTaskType.cron_agent
                and task.client_id is not None
            },
        )
        runnable = [
            task
            for task in due_tasks
            if task.task_type != ScheduledTaskType.cron_agent
            or task.client_id not in held
        ]

        # A held task stays due, so a pass with nothing else to run would repeat
        # this at info every minute for as long as she is paused.
        (logger.info if runnable else logger.debug)(
            "scheduler_found_due_tasks",
            count=len(due_tasks),
            held=len(due_tasks) - len(runnable),
        )

        # Detached, so the rollback that follows a failed task cannot expire
        # them. ``rollback()`` expires every instance in the session, and
        # reading an expired attribute in async code raises ``MissingGreenlet``
        # — from inside the ``except`` below, out of the loop, and every task
        # after the failed one went undispatched. Nothing here writes through
        # these instances: the claim is a statement of its own.
        for task in due_tasks:
            db.expunge(task)

        for task in runnable:
            task_id = task.id
            due_at = task.next_run_at
            try:
                next_run_at = _calculate_next_run(task)
                # Claim the occurrence: move ``next_run_at`` on only if it still
                # holds the value this pass read, so a row two overlapping
                # passes both selected is dispatched by one. A spent schedule
                # (a one-time automation that has now fired) is retired here
                # too — a NULL next_run_at already falls out of the WHERE
                # clause; the status makes the reason legible in the UI.
                values: dict = {"next_run_at": next_run_at}
                if next_run_at is None:
                    values["status"] = ScheduledTaskStatus.completed
                claimed = await db.execute(
                    update(ScheduledTask)
                    .where(
                        ScheduledTask.id == task_id,
                        ScheduledTask.status == ScheduledTaskStatus.active,
                        ScheduledTask.next_run_at == due_at,
                    )
                    .values(**values)
                    .execution_options(synchronize_session=False)
                )
                if claimed.rowcount != 1:
                    await db.rollback()
                    logger.info("scheduler_task_already_claimed", task_id=task_id)
                    continue

                # The run commits with the claim, so a crash between the two
                # cannot leave a claimed occurrence with no run, or a run whose
                # occurrence the next pass dispatches again.
                run = ScheduledTaskRun(
                    scheduled_task_id=task_id,
                    client_id=task.client_id,
                    status=RunStatus.pending,
                    triggered_by=TriggeredBy.scheduler,
                )
                db.add(run)
                await db.commit()
                run_id = run.id
            except Exception:
                # Roll back before carrying on, or this task's failure becomes
                # every later task's. A failed ``commit()`` leaves the session
                # in a state that refuses further work, so the next iteration's
                # ``add()``/``commit()`` raises ``PendingRollbackError``, lands
                # in this same handler, and the rest of ``runnable`` is skipped
                # — while the log shows one line per task and reads as "this
                # one failed, the pass continued".
                await db.rollback()
                logger.error(
                    "scheduler_dispatch_error",
                    task_id=task_id,
                    exc_info=True,
                )
                continue

            try:
                # Dispatch to appropriate runner
                if task.task_type == ScheduledTaskType.cron_agent:
                    from src.workers.tasks.agent_runner import execute_cron_agent

                    execute_cron_agent.delay(task_id, run_id)
                else:
                    from src.workers.tasks.automation_runner import execute_automation

                    execute_automation.delay(task_id, run_id)
            except Exception:
                # The run is committed and its schedule moved on, and nothing
                # executes a run whose message never reached the broker —
                # ``reap_zombie_runs`` only looks at ``running`` rows — so it is
                # closed rather than left ``pending`` for good. The schedule is
                # not wound back: a publish can raise after the broker took the
                # message, and the occurrence would then run twice. A one-time
                # automation stays completed, and a person can trigger it again.
                logger.error(
                    "scheduler_dispatch_error",
                    task_id=task_id,
                    run_id=run_id,
                    exc_info=True,
                )
                try:
                    await close_unqueued_run(db, run)
                except Exception:
                    await db.rollback()
                    logger.error(
                        "scheduler_unqueued_run_not_closed",
                        task_id=task_id,
                        run_id=run_id,
                        exc_info=True,
                    )
                continue

            logger.info(
                "scheduler_dispatched_task",
                task_id=task_id,
                run_id=run_id,
                task_type=str(task.task_type),
                schedule_type=str(task.schedule_type),
                next_run_at=next_run_at,
            )
