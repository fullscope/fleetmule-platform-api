"""Agent work belongs on its own queue, and its reaper does not.

A ``cron_agent`` run is allowed 1800s (``execute_cron_agent``'s ``time_limit``).
The default queue is served at concurrency=2 and also carries ``poll_due_tasks``
every 60s, so two concurrent agent runs stall every timed job on the platform
for as long as they take. That is what ``AGENT_QUEUE_NAME`` exists to prevent.

Two ways to get this wrong, both silent:

* Point the default at a queue nothing consumes. The tasks are accepted, never
  run, and nothing reports it — so the default has to stay the default queue
  until a worker is actually serving the agent queue in that environment.
* Sweep ``automation_runner`` in with the agent families. It carries
  ``reap_zombie_runs``, the DB-only beat job that resets runs whose worker was
  SIGKILLed — including agent runs, which share ``scheduled_task_runs``.
  ``execute_cron_agent``'s docstring already relies on that reaper working; a
  reaper sitting behind the wedge it exists to clear cannot.

Routing is asserted against a probe app built from ``AGENT_TASK_GLOBS`` with a
queue name that differs from the default. Resolving against the live app would
prove nothing while the default is still the default queue, and reloading the
real module to change it swaps the Celery app out from under every other test
in the session.
"""

from __future__ import annotations

import importlib

import pytest
from celery import Celery

#: Distinct from the default so a route that resolves here resolved by matching,
#: not by falling through to the default queue.
_PROBE_QUEUE = "agents-probe"

_AGENT_TASKS = (
    "src.workers.tasks.agent_runner.execute_cron_agent",
    "src.workers.tasks.background_agent.execute_background_agent",
)

_AGENT_MODULES = (
    "src.workers.tasks.agent_runner",
    "src.workers.tasks.background_agent",
)

#: DB-only beat job that cleans up after killed agent workers.
_REAPER = "src.workers.tasks.automation_runner.reap_zombie_runs"

#: DB-only, timer-driven work that must not queue behind long agent runs.
#: The claim-deadline sweep is inside the autopilot glob and routed back out by
#: name — it arrives with the Autopilot executors PR, so it is not registered
#: here yet and is asserted by routing rather than by task lookup.
_STAYS_PUT = (
    _REAPER,
    "src.workers.tasks.automation_runner.execute_automation",
    "src.workers.tasks.scheduler.poll_due_tasks",
    "src.workers.tasks.autopilot.sweep_claim_deadlines",
)


def _probe_app() -> Celery:
    """A throwaway app carrying the agent routes, on a distinct queue.

    Includes the exact-name exceptions, because they are half the contract:
    a glob that sweeps up a sweeper is the failure this file is about.
    """
    from src.workers.celery_app import AGENT_QUEUE_EXCEPTIONS, AGENT_TASK_GLOBS

    probe = Celery("agent-route-probe")
    probe.conf.task_routes = {
        **{name: {"queue": "celery"} for name in AGENT_QUEUE_EXCEPTIONS},
        **{glob: {"queue": _PROBE_QUEUE} for glob in AGENT_TASK_GLOBS},
    }
    return probe


def _queue_for(app: Celery, task_name: str) -> str:
    return app.amqp.router.route({}, task_name)["queue"].name


def test_the_tasks_this_file_names_actually_exist() -> None:
    """Routing assertions over names nobody registers pass for the wrong reason."""
    for module in _AGENT_MODULES:
        importlib.import_module(module)
    importlib.import_module("src.workers.tasks.automation_runner")
    from src.workers.celery_app import AGENT_TASK_GLOBS, app

    assert AGENT_TASK_GLOBS, "no agent globs — this file is asserting nothing"
    for name in (*_AGENT_TASKS, _REAPER):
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
        "to a queue no worker consumes never runs and reports nothing — set it "
        "per-environment once the worker exists, not in the shipped default."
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
    _, _, after = source.partition("app.conf.task_routes = {")
    routes_block, _, _ = after.partition("\n}")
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
        f"{task_name} is covered by AGENT_TASK_GLOBS. If that is the reaper, a "
        "SIGKILLed agent worker now leaves its runs stuck at 'running' forever."
    )
