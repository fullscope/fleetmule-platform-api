"""Waking the orchestrator for an event that needs judgement.

Most of what the platform notices needs none — see ``event_handlers``, which is
plain Python and costs nothing per event. This is the other path: a model call,
against a carrier's monthly allowance, for the one shipped trigger where the
answer is a written summary rather than a lookup.

It reuses ``headless_run`` for everything that is not about *when*: whether
Molly is paused for the carrier, whether the identity still has access, whether
the carrier has credit, and how the deps are built. The run itself is one
``Molly.run_unattended`` call (CS-20), the same as ``agent_runner``'s, so neither
can quietly grow its own answer.

The output guard is the part this path would most easily have shipped without.
Nobody is reading, so an answer ending in "Would you like me to open a task?" is
not a short report — it is no report. The run's outcome functions send such an
answer back inside the run (``fleetmule_agents.unattended``), and a question that
genuinely needs a person is ``NeedsHuman``.

*Who* the run acts as is resolved here rather than shared, because the two
callers genuinely differ: a scheduled automation runs as its author, and a
platform-seeded trigger has no author to run as. What they share is the switch
made on top of that answer: where the carrier enabled the autonomy policy the
run acts as Molly, and the identity resolved here is kept as who asked
(``headless_run.resolve_molly_actor``).

**Autonomy is a prompt instruction, not an enforcement.** ``report_only`` is
told to the model and is not a sandbox; the tools it holds are the ones its
identity holds. The approval primitive that makes it real is a later
workstream, which is why the shipped LLM trigger is seeded paused.
"""

from __future__ import annotations

from datetime import UTC, datetime

import structlog
from celery.exceptions import SoftTimeLimitExceeded

from src.workers.async_bridge import get_async_db, run_async
from src.workers.celery_app import app
from src.workers.run_failure import fail_unexecuted_run, record_run_failure
from src.workers.unattended_run import (
    BILLED_USER_KEY,
    RUN_BUDGET_SECONDS,
    UnattendedRunFailed,
    failure_message,
    get_unattended_molly,
)

logger = structlog.get_logger()

#: Same visibility window as the deterministic runner — the relay enqueues
#: before it commits, so a worker can arrive before the run row is readable.
_VISIBILITY_RETRIES = 3
_VISIBILITY_DELAY_SECONDS = 5

#: What an event-driven run is told about the shape of its job. Separate from
#: the scheduled prefix because the situation is different: a scheduled run is
#: asked to produce a report on a cadence, and this one is asked about a thing
#: that just happened.
_EVENT_PREFIX = """You are running unattended, triggered by something that just
happened on this carrier's account. Nobody is reading in real time and nobody
can answer a question, so do not ask one in your report — produce the answer you
can with what you can look up. Only if a decision truly needs a person at the
carrier, finish with the NeedsHuman outcome instead.

Triggering event: {event_type}{entity}.

{autonomy}
"""

_REPORT_ONLY = """You may read anything, and you may create or close tasks for
the carrier's own staff. You must not message a driver or any other external
party, and you must not change carrier settings or automations."""

_ACT_TASKS = """You may read anything, and you may create or close tasks for
the carrier's own staff. You must not message a driver or any other external
party."""


def _prefix(*, event_type: str, entity_name: str | None, autonomy: str) -> str:
    entity = f" about {entity_name}" if entity_name else ""
    return _EVENT_PREFIX.format(
        event_type=event_type,
        entity=entity,
        autonomy=_REPORT_ONLY if autonomy == "report_only" else _ACT_TASKS,
    )


@app.task(
    bind=True,
    name="src.workers.tasks.event_agent_runner.execute_event_agent",
    soft_time_limit=1500,
    time_limit=1800,
    max_retries=_VISIBILITY_RETRIES,
)
def execute_event_agent(self, task_id: int, run_id: int, event_id: int) -> None:
    """Run the orchestrator for one event. Routed to the agent queue.

    Unlike the deterministic handler, this is a multi-minute model run and
    belongs behind ``AGENT_TASK_GLOBS`` — which is exactly why the relay and
    the handlers are not: they must not queue behind it.
    """
    found = run_async(_execute(task_id, run_id, event_id))
    if found:
        return

    # The deterministic runner's window, and its end: out of retries, the run
    # is closed rather than left pending with nothing that will execute it.
    if self.request.retries < _VISIBILITY_RETRIES:
        raise self.retry(countdown=_VISIBILITY_DELAY_SECONDS)
    run_async(
        fail_unexecuted_run(
            runner="event_agent",
            task_id=task_id,
            run_id=run_id,
            event_id=event_id,
            retries=_VISIBILITY_RETRIES,
            delay_seconds=_VISIBILITY_DELAY_SECONDS,
        )
    )


async def _execute(task_id: int, run_id: int, event_id: int) -> bool:
    from fleetmule_agents import Done, NeedsHuman, Proposed, UnattendedRequest
    from fleetmule_agents.unattended import kind_of
    from fleetmule_core.models.carrier import Carrier
    from fleetmule_core.models.domain_event import DomainEvent
    from fleetmule_core.models.scheduled_task import (
        RunStatus,
        ScheduledTask,
        ScheduledTaskRun,
    )
    from fleetmule_core.schemas.event_trigger import EventTriggerConfig

    from src.workers.agent_support import ensure_worker_agents_configured
    from src.workers.headless_outcome import open_question_task
    from src.workers.headless_run import (
        HeadlessPreflightError,
        MollyActorUnresolved,
        build_headless_deps,
        close_run_while_paused,
        preflight_headless_run,
        resolve_molly_actor,
        resolve_system_run_identity,
    )

    async with get_async_db() as db:
        run = await db.get(ScheduledTaskRun, run_id)
        task = await db.get(ScheduledTask, task_id)
        event = await db.get(DomainEvent, event_id)
        if run is None or task is None or event is None:
            logger.info(
                "event_agent_records_not_visible",
                task_id=task_id,
                run_id=run_id,
                event_id=event_id,
            )
            return False

        if run.status is not RunStatus.pending:
            logger.info(
                "event_agent_run_already_taken", run_id=run_id, status=str(run.status)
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

        # A paused Molly's run ends before it starts: no model call, no credit
        # and no usage row. The dispatcher skips her triggers while she is
        # paused, so what reaches here was queued before the pause landed, or
        # dispatched when the dispatcher's own check could not answer.
        if await close_run_while_paused(db, run, client_id=task.client_id):
            return True

        started = datetime.now(UTC)
        run.status = RunStatus.running
        run.started_at = started
        db.add(run)
        await db.commit()

        try:
            ensure_worker_agents_configured()
            config = EventTriggerConfig.model_validate(task.config or {})

            # An explicit ``run_as_user_id`` wins, and a missing one is not
            # quietly replaced: somebody named that identity on purpose, and
            # falling back to an owner would run with access they did not
            # choose. The preflight below turns the ``None`` into a legible
            # failure instead.
            from fleetmule_core.models.user import User  # noqa: PLC0415

            user = (
                await db.get(User, config.run_as_user_id)
                if config.run_as_user_id is not None
                else await resolve_system_run_identity(db, task)
            )
            user = await preflight_headless_run(
                db,
                client_id=task.client_id,
                user=user,
                # The one difference between the two headless callers, and not
                # a convenience: this path calls a model, so it is the path
                # that spends the allowance.
                charge_credits=True,
            )
            # Where the carrier enabled the autonomy policy the run acts as
            # Molly, and the identity resolved above is kept as who asked — the
            # same switch ``agent_runner`` makes. A lookup that cannot tell
            # raises rather than run as that identity.
            molly = await resolve_molly_actor(db, task.client_id)

            end = await get_unattended_molly("event_agent").run_unattended(
                UnattendedRequest(
                    task=task.agent_prompt
                    or "Summarise what just happened and what is outstanding.",
                    instructions=_prefix(
                        event_type=event.event_type,
                        entity_name=event.entity_name,
                        autonomy=config.autonomy,
                    ),
                    deps=build_headless_deps(
                        user=molly or user,
                        client_id=task.client_id,
                        db=db,
                        surface_name="event_agent",
                        metadata={
                            "scheduled_task_id": task.id,
                            "run_id": run.id,
                            "domain_event_id": event.id,
                            "requested_by_user_id": (
                                user.id if molly is not None else None
                            ),
                        },
                    ),
                    budget_seconds=RUN_BUDGET_SECONDS,
                    # The usage row is the turn's own (``UnattendedUsageSink``),
                    # booked to the trigger's author, if any, whoever it acted as.
                    usage_metadata={
                        "scheduled_task_id": task.id,
                        "run_id": run.id,
                        BILLED_USER_KEY: task.created_by,
                    },
                    conversation_key=f"run:{run.id}",
                )
            )
            if not isinstance(end, Done):  # a ``Failed``: no outcome to record
                raise UnattendedRunFailed(failure_message(end))
            outcome = end.output
            kind = kind_of(outcome)
            logger.info(
                "headless_run_outcome",
                outcome=kind,
                stopped_at_budget=end.stopped_at_budget,
                task_id=task_id,
                run_id=run_id,
            )

            run.status = RunStatus.success
            run.output_text = end.reply
            run.input_tokens = end.usage.input_tokens or 0
            run.output_tokens = end.usage.output_tokens or 0
            output_data = {
                "event_id": event.id,
                "event_type": event.event_type,
                "mode": "llm",
                "outcome": kind,
            }
            if end.stopped_at_budget:
                output_data["stopped_at_budget"] = True
            if isinstance(outcome, NeedsHuman):
                output_data["task_id"] = await open_question_task(
                    db,
                    outcome=outcome,
                    client_id=task.client_id,
                    automation_id=task.id,
                    run_id=run.id,
                    source="event_agent",
                )
            elif isinstance(outcome, Proposed):
                output_data["action_ids"] = outcome.action_ids
                # Paid orders an unattended run was refused (SR-02): shown to the
                # person who reads the run, who has to place them.
                output_data["held"] = list(outcome.held)
            # Assigned whole: a JSON column does not see an in-place edit.
            run.output_data = output_data
        except HeadlessPreflightError as exc:
            # A carrier-fixable reason, worded for the person who reads it in
            # the automations UI rather than for us.
            logger.info(
                "event_agent_preflight_failed",
                task_id=task_id,
                run_id=run_id,
                reason=str(exc),
            )
            await record_run_failure(
                db,
                run_id=run_id,
                status=RunStatus.failed,
                error_message=str(exc),
                started=started,
            )
        except MollyActorUnresolved as exc:
            # Refused rather than run as the identity above. The resolver has
            # logged why, so the row carries only the sentence for the carrier.
            await record_run_failure(
                db,
                run_id=run_id,
                status=RunStatus.failed,
                error_message=str(exc),
                started=started,
            )
        except SoftTimeLimitExceeded:
            await record_run_failure(
                db,
                run_id=run_id,
                status=RunStatus.timeout,
                error_message="The run exceeded its time limit.",
                started=started,
            )
            raise
        except Exception as exc:  # noqa: BLE001 — recorded on the run
            from fleetmule_core.services.domain_event_service import truncate_error

            logger.exception(
                "event_agent_failed", task_id=task_id, run_id=run_id, event_id=event_id
            )
            await record_run_failure(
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
        return True
