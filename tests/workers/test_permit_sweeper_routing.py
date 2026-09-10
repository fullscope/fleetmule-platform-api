"""The permit sweepers must not sit on the queue they exist to clean up after.

``permits`` is served by one ``--pool=solo`` worker shared with
``clearinghouse``, each job up to its own ``time_limit``. A sweep whose whole
purpose is to close records abandoned by a wedged or dead browser worker cannot
do that from behind the wedge — it would be scheduled, it would never run, and
nothing would say so. Because the module-glob route (``permit_sync.*`` →
``permits``) is the default, getting this wrong is the silent outcome of simply
not thinking about it.
"""

from __future__ import annotations

import importlib

import pytest

#: The queue whose backlog these tasks exist to survive.
_BLOCKED_QUEUE = "permits"

#: Modules that register permit sweepers. Imported so the tasks are on the app
#: before the registry is walked — an empty walk would pass vacuously.
_SWEEPER_MODULES = ("src.workers.tasks.permit_sync",)


def _scheduled_permit_sweepers() -> set[str]:
    """Beat-scheduled permit sweeps, read off the schedule rather than listed.

    The beat schedule is the authority for "this has to fire on a timer"; a
    sweeper added next month appears here on the day it ships instead of the
    day someone remembers to update a list.
    """
    for module in _SWEEPER_MODULES:
        importlib.import_module(module)
    from src.workers.celery_app import app

    return {
        entry["task"]
        for entry in app.conf.beat_schedule.values()
        if "permit" in entry["task"] and "sweep" in entry["task"]
    }


def _queue_for(task_name: str) -> str:
    from src.workers.celery_app import app

    return app.amqp.router.route({}, task_name)["queue"].name


def test_the_derivation_finds_the_sweepers_it_is_meant_to_cover() -> None:
    """A derivation that silently yields nothing gates nothing."""
    found = _scheduled_permit_sweepers()
    assert found, "no permit sweepers derived — this file is asserting nothing"
    assert "src.workers.tasks.permit_sync.sweep_stale_permit_runs" in found
    assert "src.workers.tasks.permit_sync.sweep_stale_hut_requests" in found


@pytest.mark.parametrize("task_name", sorted(_scheduled_permit_sweepers()))
def test_a_permit_sweeper_runs_off_the_queue_it_cleans_up_after(
    task_name: str,
) -> None:
    assert _queue_for(task_name) != _BLOCKED_QUEUE, (
        f"{task_name} is routed to '{_BLOCKED_QUEUE}', so it cannot run in the "
        "one situation it exists for. Add an exact-name route to 'celery' — "
        "exact names win over the module glob."
    )


def test_the_guard_does_not_fire_on_ordinary_permit_work() -> None:
    """A guard that catches everything gates as little as one that catches
    nothing. Real portal work belongs on the browser queue."""
    assert (
        _queue_for("src.workers.tasks.permit_sync.list_vehicles_browser")
        == _BLOCKED_QUEUE
    )
    assert (
        _queue_for("src.workers.tasks.permit_automation.get_permit_document_browser")
        == _BLOCKED_QUEUE
    )
