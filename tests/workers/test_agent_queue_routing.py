"""Agent work belongs on its own queue, and its reaper does not.

A ``cron_agent`` run is allowed 1800s (``execute_cron_agent``'s ``time_limit``).
The default queue is served at concurrency=2 and also carries ``poll_due_tasks``
every 60s, so two concurrent agent runs stall every timed job on the platform
for as long as they take. That is what ``AGENT_QUEUE_NAME`` exists to prevent.

Every way of getting this wrong is silent, which is why they are all pinned here:

* Point the shipped default at a queue nothing consumes. The tasks are accepted
  and sit in the broker — so the default stays the default queue until a worker
  is actually serving the agent queue in that environment.
* Hardcode the queue instead of reading the setting. Writing ``"celery"`` today
  reads as correct and then ignores ``APP_AGENT_QUEUE_NAME`` on the day someone
  sets it, so the new worker comes up and drains nothing.
* Sweep ``automation_runner`` in with the agent families. It carries
  ``reap_zombie_runs``, the DB-only beat job that resets runs whose worker was
  SIGKILLed — including agent runs, which share ``scheduled_task_runs``.
  ``execute_cron_agent``'s docstring already relies on that reaper working; a
  reaper sitting behind the wedge it exists to clear cannot.
* Let a glob swallow DB-only work that happens to live in an agent module.
  ``sweep_claim_deadlines`` is inside ``autopilot.*`` and routed back out by
  name, because a deadline measured in hours must not queue behind multi-minute
  triage runs.

Routing is asserted against a probe app: the shipped ``task_routes`` with the
agent globs pointed at a distinct queue name. Reading the live app directly
would prove nothing while the agent queue *is* the default queue — "routed
there" and "not routed at all" are the same string — and reloading the real
module to change the setting swaps the Celery app out from under every other
test in the session.
"""

from __future__ import annotations

import importlib

import pytest
from celery import Celery

#: Distinct from the default queue, so a task that resolves here did so by
#: matching an agent glob rather than by falling through to the default.
_PROBE_QUEUE = "agents-probe"

_AGENT_TASKS = (
    "src.workers.tasks.agent_runner.execute_cron_agent",
    # A multi-minute model run, unlike its deterministic sibling, which stays
    # on the default queue in ``_STAYS_PUT`` below.
    "src.workers.tasks.event_agent_runner.execute_event_agent",
    "src.workers.tasks.background_agent.execute_background_agent",
    # The digest's rewrite into prose: a model call, unlike the pass that
    # queues it, which stays put below.
    "src.workers.tasks.agent_digests.polish_agent_digest",
)

#: Imported before the registry is read, so a name below that no longer exists
#: fails loudly instead of being absent for a boring reason.
_TASK_MODULES = (
    "src.workers.tasks.agent_runner",
    "src.workers.tasks.agent_digests",
    "src.workers.tasks.background_agent",
    "src.workers.tasks.automation_runner",
    "src.workers.tasks.scheduler",
    "src.workers.tasks.domain_event_relay",
    "src.workers.tasks.event_handler_runner",
    "src.workers.tasks.event_agent_runner",
)

#: DB-only beat job that cleans up after killed agent workers.
_REAPER = "src.workers.tasks.automation_runner.reap_zombie_runs"

#: Arrives with the Autopilot executors PR, so it cannot be looked up in the
#: registry yet — its routing is asserted, its existence is not.
_SWEEP_CLAIM_DEADLINES = "src.workers.tasks.autopilot.sweep_claim_deadlines"

#: DB-only, timer-driven work that must not queue behind long agent runs.
_STAYS_PUT = (
    _REAPER,
    "src.workers.tasks.automation_runner.execute_automation",
    "src.workers.tasks.scheduler.poll_due_tasks",
    _SWEEP_CLAIM_DEADLINES,
    # The outbox relay is what *starts* event-driven agent runs. Behind them it
    # would be the delivery of the events that wake the next ones, queued
    # behind the last ones — and its own beat interval is 15s, so it is the
    # most sensitive job on the platform to a wedged queue.
    "src.workers.tasks.domain_event_relay.relay_domain_events",
    # A deterministic handler makes no model call — it is DB work measured in
    # milliseconds. The agent queue exists to keep long model runs away from
    # timer-driven work, not to collect everything the assistant touches.
    "src.workers.tasks.event_handler_runner.execute_event_handler",
    # The digest pass reads and notifies on the hour people expect it; behind a
    # queue of agent runs, their morning digest would arrive at lunch.
    "src.workers.tasks.agent_digests.send_agent_digests",
)

#: Every name above that must resolve to a real task today. A routing assertion
#: over a name nobody registers passes for the wrong reason: an unregistered
#: task routes to the default queue, which is exactly what _STAYS_PUT asserts.
_MUST_BE_REGISTERED = tuple(
    name for name in (*_AGENT_TASKS, *_STAYS_PUT) if name != _SWEEP_CLAIM_DEADLINES
)


def _probe_app() -> Celery:
    """The shipped route table with the agent queue renamed to a distinct value.

    Derived from ``app.conf.task_routes`` rather than rebuilt from the two
    tuples: a rebuilt table can agree with itself while disagreeing with what
    actually ships — an exception added inline instead of to the tuple, or an
    entry whose position matters. Only the agent globs are rewritten, so every
    other route (the exceptions, permits, clearinghouse) is exercised exactly as
    configured.

    Renaming is what makes the assertions mean anything: while
    ``AGENT_QUEUE_NAME`` is still the default queue, "routed to celery" and "not
    routed at all" are the same string on the live app.
    """
    from src.workers.celery_app import AGENT_TASK_GLOBS, app

    probe = Celery("agent-route-probe")
    probe.conf.task_routes = {
        key: ({"queue": _PROBE_QUEUE} if key in AGENT_TASK_GLOBS else value)
        for key, value in app.conf.task_routes.items()
    }
    return probe


def _queue_for(app: Celery, task_name: str) -> str:
    return app.amqp.router.route({}, task_name)["queue"].name


def test_the_tasks_this_file_names_actually_exist() -> None:
    """Routing assertions over names nobody registers pass for the wrong reason."""
    for module in _TASK_MODULES:
        importlib.import_module(module)
    from src.workers.celery_app import AGENT_TASK_GLOBS, app

    assert AGENT_TASK_GLOBS, "no agent globs — this file is asserting nothing"
    for name in _MUST_BE_REGISTERED:
        assert name in app.tasks, (
            f"{name} is not a registered task; this file is guarding a name "
            "that no longer exists"
        )


def test_agent_queue_defaults_to_the_default_queue() -> None:
    """Until a worker serves the agent queue, routing there loses the task.

    Asserts the *field default* rather than the resolved value: the resolved
    value is whatever this machine's environment says, so reading it would fail
    for anyone who has legitimately set APP_AGENT_QUEUE_NAME=agents locally —
    which is the configuration this change exists to make possible.
    """
    from src.settings.settings import Settings

    shipped_default = Settings.model_fields["AGENT_QUEUE_NAME"].default
    assert shipped_default == "celery", (
        "AGENT_QUEUE_NAME's default moved off the default queue. A task routed "
        "to a queue no worker consumes is accepted and then sits in the broker, "
        "silently — set this per-environment once the worker exists, not in the "
        "shipped default."
    )


def test_the_live_routes_agree_with_the_configured_queue() -> None:
    """Catches a literal that differs from the setting — e.g. hardcoding
    "agents" while the environment still has no worker serving it."""
    from src.settings import settings
    from src.workers.celery_app import AGENT_TASK_GLOBS, app

    for glob in AGENT_TASK_GLOBS:
        assert app.conf.task_routes[glob] == {"queue": settings.AGENT_QUEUE_NAME}


def test_the_agent_routes_are_built_from_the_setting_not_a_literal() -> None:
    """The value comparison above cannot see a literal equal to the current
    default: hardcoding "celery" today reads as correct, and then silently
    ignores APP_AGENT_QUEUE_NAME on the day someone sets it — the agents worker
    comes up and drains nothing. Read the construction instead of the result.
    """
    import inspect

    import src.workers.celery_app as celery_app

    source = inspect.getsource(celery_app)
    _, marker, after = source.partition("app.conf.task_routes = {")
    routes_block, _, _ = after.partition("\n}")

    # Confirm the slice actually caught the route table before reading anything
    # into its contents — a partition that missed would leave an empty string,
    # and "the literal is absent" is then true for the wrong reason.
    assert marker, "could not find the task_routes assignment"
    assert "permit_health" in routes_block, (
        "the slice did not capture the route table; the assertions below would "
        "be reading the wrong text"
    )

    assert "AGENT_TASK_GLOBS" in routes_block, (
        "the agent routes are no longer built from AGENT_TASK_GLOBS"
    )
    assert "settings.AGENT_QUEUE_NAME" in routes_block, (
        "the agent route queue is a literal, so APP_AGENT_QUEUE_NAME is "
        "ignored at runtime and the agent queue can never be turned on"
    )


@pytest.mark.parametrize("task_name", _AGENT_TASKS)
def test_an_agent_task_is_covered_by_the_agent_globs(task_name: str) -> None:
    assert _queue_for(_probe_app(), task_name) == _PROBE_QUEUE


@pytest.mark.parametrize("task_name", _STAYS_PUT)
def test_scheduler_and_automation_work_is_not_covered_by_the_agent_globs(
    task_name: str,
) -> None:
    """Two shapes here. The reaper exists to clean up after killed agent
    workers, so it cannot live on their queue. The claim-deadline sweep is
    DB-only and beat-driven against a deadline measured in hours — behind
    multi-minute triage runs it is the pass that silently arrives late. The
    scheduler and automation entries catch a glob broadened to the package."""
    assert _queue_for(_probe_app(), task_name) != _PROBE_QUEUE, (
        f"{task_name} would move to the agent queue. For the reaper that means a "
        "SIGKILLed agent worker leaves its runs stuck at 'running'; for the claim "
        "sweep it means deadline escalations wait behind multi-minute triage "
        "runs. Add it to AGENT_QUEUE_EXCEPTIONS or narrow the glob."
    )
