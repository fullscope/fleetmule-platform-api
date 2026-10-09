"""Every scheduled task name must resolve in the worker's registry.

Beat and the worker agree on nothing but a dotted string. Beat reads it
from ``beat_schedule``; the worker resolves it against the tasks its
``include`` modules registered. Nothing links the two, so a task that is
renamed, moved, or left out of ``include`` still schedules perfectly —
beat keeps publishing, and the worker rejects each message with
``Received unregistered task``. No test touches that seam, because tasks
are normally called as functions, and beat never runs in the suite.
"""

from __future__ import annotations

import importlib

import pytest


@pytest.fixture(scope="module")
def app():
    """The Celery app with its task modules imported, as a worker boots it."""
    from src.workers.celery_app import app

    # Registration happens on import, and Celery defers that to worker
    # start-up — without this the registry holds only built-ins and every
    # assertion below would fail for the wrong reason.
    app.loader.import_default_modules()
    return app


def test_every_included_module_imports(app):
    """A module that raises on import registers nothing and is never noticed."""
    failures = {}
    for module in app.conf.include:
        try:
            importlib.import_module(module)
        except Exception as exc:  # noqa: BLE001 - reported, not handled
            failures[module] = f"{type(exc).__name__}: {exc}"
    assert failures == {}


def test_every_scheduled_task_is_registered(app):
    scheduled = {name: entry["task"] for name, entry in app.conf.beat_schedule.items()}
    assert scheduled, "beat schedule is empty — this test would prove nothing"

    unregistered = {
        name: task for name, task in scheduled.items() if task not in app.tasks
    }
    assert unregistered == {}


def test_the_prompt_evolution_pass_is_schedulable(app):
    """The pass has no other trigger: if beat cannot reach it, it never runs."""
    entry = app.conf.beat_schedule["prompt-evolution-daily-pass"]
    assert entry["task"] in app.tasks


def test_the_domain_event_relay_is_schedulable(app):
    """Beat is the relay's only trigger, and the outbox does not drain itself.

    A missing entry here is silent in the worst way: emitters keep writing
    rows, the table keeps growing, and every event-driven reaction on the
    platform simply never happens.
    """
    entry = app.conf.beat_schedule["relay-domain-events"]
    assert entry["task"] in app.tasks
    assert entry["schedule"] == 15.0


def test_the_inbound_ingest_sweep_is_schedulable(app):
    """Beat is the only thing that finds a message no provider redelivers.

    Missing, a message stored before its worker died stays unannounced and
    unbilled for good, and nothing errors.
    """
    entry = app.conf.beat_schedule["finish-pending-inbound-messages"]
    assert entry["task"] in app.tasks
    assert "src.workers.tasks.uc_ingest_recovery.resume_ingest" in app.tasks
    # Every few minutes: a reply nobody was told about is a missed reply.
    assert entry["schedule"] <= 600


def test_the_digest_pass_is_schedulable(app):
    """Beat is the digest's only trigger, and the hour it runs on has to come
    from a wall clock: a float interval is reset by every deploy, and this
    service ships more than once a day."""
    from celery.schedules import crontab  # noqa: PLC0415

    from src.api.agent_action import AGENT_DIGEST_IN_CORE  # noqa: PLC0415

    entry = app.conf.beat_schedule.get("send-agent-digests")
    if not AGENT_DIGEST_IN_CORE:
        assert entry is None, "scheduled at a pin that cannot run it"
        return
    assert entry["task"] in app.tasks
    assert isinstance(entry["schedule"], crontab)
    assert entry["schedule"].minute == {5}


def test_quest_sites_daily_and_monthly_are_schedulable(app):
    daily = app.conf.beat_schedule["sync-quest-sites-daily"]
    monthly = app.conf.beat_schedule["sync-quest-sites-full-monthly"]
    assert daily["task"] in app.tasks
    assert monthly["task"] in app.tasks
    assert "sync-quest-sites-incremental" not in app.conf.beat_schedule
    assert "sync-quest-sites-full-weekly" not in app.conf.beat_schedule
