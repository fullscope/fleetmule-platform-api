"""Running a deterministic handler against the event that woke it.

The relay creates the run row and enqueues this; here the handler actually
executes. Deliberately thin, and deliberately *not* the agent runner: there is
no model call, no credit check and no prompt, so none of that machinery applies
and paying for it would mean a carrier's monthly AI allowance being spent on
arithmetic — and, worse, deterministic work stopping the moment the allowance
ran out, which is exactly when somebody most needs the platform still noticing
things.

The run row is the audit trail: it names the event that caused it
(``trigger_event_id``), what the handler did (``output_data``), and how it
ended. That chain — domain event to run to whatever the handler wrote — is what
makes a user-visible outcome traceable back to the occurrence behind it.
"""

from __future__ import annotations

from datetime import UTC, datetime

import structlog
from celery.exceptions import SoftTimeLimitExceeded

from src.workers.async_bridge import get_async_db, run_async
from src.workers.celery_app import app
from src.workers.run_failure import record_run_failure

logger = structlog.get_logger()


#: How long to keep looking for a run row that is not visible yet.
#:
#: The relay enqueues *before* it commits, keeping its own ordering, so a
#: worker can reach this while the run is still inside an open transaction.
#: Retrying is what distinguishes that from the other reason a run is missing —
#: the relay's transaction rolled back — because in that case the row never
#: appears, these retries run out, and the event is still pending for the next
#: pass to dispatch afresh.
_VISIBILITY_RETRIES = 3
_VISIBILITY_DELAY_SECONDS = 5


@app.task(
    bind=True,
    name="src.workers.tasks.event_handler_runner.execute_event_handler",
    soft_time_limit=120,
    time_limit=180,
    max_retries=_VISIBILITY_RETRIES,
)
def execute_event_handler(self, task_id: int, run_id: int, event_id: int) -> None:
    """Run one deterministic handler. Stays on the default queue.

    Not in ``AGENT_TASK_GLOBS``: this is DB-only work measured in milliseconds,
    and the agent queue exists to keep long model runs away from timer-driven
    work rather than to collect everything the assistant touches. Behind a
    queue busy with multi-minute triage runs, the handler that opens a task
    about a blocked candidate would arrive late for no reason.
    """
    found = run_async(_execute(task_id, run_id, event_id))
    if found:
        return

    # Either the relay has not committed yet, or it never will. Both look
    # identical from here, and retrying is right for one and harmless for the
    # other.
    if self.request.retries < _VISIBILITY_RETRIES:
        raise self.retry(countdown=_VISIBILITY_DELAY_SECONDS)

    # Out of retries. The rows may have landed since the last attempt — the
    # relay commits after it enqueues, and a slow commit is exactly the case
    # these retries exist for — so the run is very likely there now, sitting
    # ``pending`` with nothing left that will ever execute it. Nothing else
    # would: ``reap_zombie_runs`` filters ``status = 'running'``, and the event
    # is already marked published so there is no second dispatch. Left alone it
    # is an invisible unexecuted run rather than a legible failed one.
    run_async(
        _fail_unexecuted(
            task_id,
            run_id,
            event_id,
            f"The run row was not visible after "
            f"{_VISIBILITY_RETRIES} attempts over "
            f"{_VISIBILITY_RETRIES * _VISIBILITY_DELAY_SECONDS}s.",
        )
    )


async def _fail_unexecuted(
    task_id: int, run_id: int, event_id: int, reason: str
) -> None:
    """Mark a run that was never executed as failed, if it is there by now.

    Best effort by design: the row genuinely may not exist, and this is the
    last thing that runs before the message is gone either way. Anything raised
    here would replace a legible failed run with an unhandled worker error, so
    it is logged and swallowed.
    """
    from fleetmule_core.models.scheduled_task import (  # noqa: PLC0415
        RunStatus,
        ScheduledTaskRun,
    )

    try:
        async with get_async_db() as db:
            run = await db.get(ScheduledTaskRun, run_id)
            if run is None:
                logger.error(
                    "event_handler_run_never_appeared",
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
            run.error_message = reason
            run.started_at = run.started_at or now
            run.finished_at = now
            db.add(run)
            await db.commit()
            logger.warning(
                "event_handler_run_abandoned",
                task_id=task_id,
                run_id=run_id,
                event_id=event_id,
            )
    except Exception:
        logger.exception("event_handler_abandon_failed", task_id=task_id, run_id=run_id)


async def _execute(task_id: int, run_id: int, event_id: int) -> bool:
    """Run the handler. ``False`` means the rows were not visible."""
    from fleetmule_core.models.carrier import Carrier
    from fleetmule_core.models.domain_event import DomainEvent
    from fleetmule_core.models.scheduled_task import (
        RunStatus,
        ScheduledTask,
        ScheduledTaskRun,
    )
    from fleetmule_core.schemas.event_trigger import EventTriggerConfig

    from src.workers.tasks.event_handlers import EVENT_HANDLERS, HandlerContext

    async with get_async_db() as db:
        run = await db.get(ScheduledTaskRun, run_id)
        task = await db.get(ScheduledTask, task_id)
        event = await db.get(DomainEvent, event_id)
        if run is None or task is None or event is None:
            logger.info(
                "event_handler_records_not_visible",
                task_id=task_id,
                run_id=run_id,
                event_id=event_id,
            )
            return False

        if run.status is not RunStatus.pending:
            # A redelivered Celery message for a run somebody already took.
            # The run row's unique index stops a *second run* being created;
            # this stops the same run being executed twice.
            logger.info(
                "event_handler_run_already_taken",
                run_id=run_id,
                status=str(run.status),
            )
            return True

        carrier = await db.get(Carrier, task.client_id)
        if carrier is None or carrier.deleted_at is not None:
            run.status = RunStatus.failed
            run.error_message = "Carrier is no longer active."
            run.finished_at = datetime.now(UTC)
            db.add(run)
            await db.commit()
            return True

        started = datetime.now(UTC)
        run.status = RunStatus.running
        run.started_at = started
        db.add(run)
        await db.commit()

        try:
            config = EventTriggerConfig.model_validate(task.config or {})
            handler = EVENT_HANDLERS.get(config.handler or "")
            if handler is None:
                # Reachable during a two-step release, or after a handler is
                # renamed without its catalog entry. A legible failed run beats
                # a traceback nobody connects to a trigger.
                raise ValueError(
                    f"No handler named {config.handler!r} on this deploy — "
                    f"the trigger names one this release does not implement."
                )

            result = await handler(
                db, HandlerContext(event=event, task=task, carrier=carrier)
            )

            run.status = RunStatus.success
            run.output_data = {
                "event_id": event.id,
                "event_type": event.event_type,
                "handler": config.handler,
                **dict(result),
            }
            run.output_text = _summarise(config.handler, dict(result))
        except SoftTimeLimitExceeded:
            # Re-raised so Celery records the timeout, but the run is marked
            # first: a handler killed mid-way leaves a row that would otherwise
            # sit at ``running`` until the zombie reaper found it.
            await record_run_failure(
                db,
                run_id=run_id,
                status=RunStatus.timeout,
                error_message="Handler exceeded its time limit.",
                started=started,
            )
            raise
        except Exception as exc:  # noqa: BLE001 — recorded on the run
            from fleetmule_core.services.domain_event_service import truncate_error

            logger.exception(
                "event_handler_failed",
                task_id=task_id,
                run_id=run_id,
                event_id=event_id,
            )
            run = await record_run_failure(
                db,
                run_id=run_id,
                status=RunStatus.failed,
                error_message=truncate_error(exc),
                started=started,
            )
        else:
            run.finished_at = datetime.now(UTC)
            run.duration_ms = int((run.finished_at - started).total_seconds() * 1000)
            db.add(run)
            await db.commit()

        if run is not None:
            logger.info(
                "event_handler_finished",
                task_id=task_id,
                run_id=run_id,
                event_id=event_id,
                status=str(run.status),
                duration_ms=run.duration_ms,
            )
        return True


def _summarise(handler: str | None, result: dict) -> str:
    """One line for the automations page.

    What it says has to match what happened: "opened 1 task" over a run that
    opened none is the only record a person has of whether the platform did
    anything, and a count that is always cheerful is one they stop reading.
    """
    if skipped := result.get("skipped"):
        return f"{handler}: nothing to do ({skipped})."
    parts = [
        f"{value} {name.replace('_', ' ')}"
        for name, value in result.items()
        if isinstance(value, int)
    ]
    return f"{handler}: " + (", ".join(parts) if parts else "no changes") + "."
