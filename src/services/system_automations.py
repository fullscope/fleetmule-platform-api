"""Seeding system automations, scoped to what *this* app can actually run.

``fleetmule_core.services.compliance_service.ensure_system_automations`` creates
the ``ScheduledTask`` rows a carrier gets for free. It does not execute them —
:data:`src.workers.tasks.automation_runner.AUTOMATION_HANDLERS` does — so the
library cannot know, on its own, whether a type it seeds has a handler here.

That gap is not theoretical. A cross-repo feature lands as: core adds the enum
and the seeder, core is tagged, this app bumps the pin, and only then does the
PR carrying the handler merge. Between the pin bump and that merge, every
carrier holds a row for something nothing can run — described in the
automations list as a working feature, and one click from recording a failed
run on the schedule it advertises.

So the answer is passed in rather than assumed, from the registry itself. A
handler added to ``AUTOMATION_HANDLERS`` is what makes its row appear; there is
no second list to keep in step.
"""

from __future__ import annotations

import structlog
from fleetmule_core.services.compliance_service import ensure_system_automations
from sqlalchemy import text
from sqlalchemy.ext.asyncio import AsyncSession

log = structlog.get_logger()

#: First half of the two-int advisory-lock key, so a carrier id here can never
#: collide with another feature's single-int advisory lock on the same number.
#: ("FMET" read as a 32-bit int.)
EVENT_TRIGGER_SEED_LOCK_NAMESPACE = 0x464D4554


def runnable_task_types() -> set[str]:
    """The ``task_type`` values this app has a handler for."""
    # Imported lazily: the endpoints call this, and the runner pulls in the
    # whole worker surface at module scope.
    from src.workers.tasks.automation_runner import AUTOMATION_HANDLERS

    return {task_type.value for task_type in AUTOMATION_HANDLERS}


async def seed_system_automations(
    db: AsyncSession, client_id: int, *, pausable: bool = False
) -> None:
    """Seed a carrier's system automations, minus any this app cannot run.

    The one call site for :func:`ensure_system_automations` in this app. Four
    places seed carriers — carrier create, carrier update, the admin settings
    route and the bootstrap backfill — and each of them passing the registry
    itself would be four chances for one to be missed on the day a new type
    lands, which is exactly the day it matters.

    The shipped event triggers (``readiness_recompute`` and the rest of the
    catalog) are seeded here too, for the same reason: this is the one place
    that runs for every carrier on create, on update, from the admin route and
    in the startup backfill (P4R-04). They used to be seeded only from the
    settings PATCH, which left most carriers with no handler for their events.
    """
    await ensure_system_automations(
        db,
        client_id,
        pausable=pausable,
        runnable_types=runnable_task_types(),
    )
    await seed_default_event_triggers(db, client_id)


async def _lock_event_trigger_seeding(db: AsyncSession, client_id: int) -> None:
    """Serialise concurrent seeders of one carrier's event triggers.

    Seeding is a SELECT-then-INSERT and nothing in the schema stops two api
    replicas inserting the same catalog row (the durable unique index is a
    core follow-up, P4R-12). A transaction-scoped advisory lock keyed on the
    carrier makes the second caller wait for the first one's commit and then
    see its rows. PostgreSQL only: SQLite (tests) has neither the function nor
    concurrent writers.
    """
    bind = db.sync_session.get_bind()
    if bind.dialect.name != "postgresql":
        return
    await db.execute(
        text("SELECT pg_advisory_xact_lock(:ns, :client_id)"),
        {"ns": EVENT_TRIGGER_SEED_LOCK_NAMESPACE, "client_id": client_id},
    )


async def seed_default_event_triggers(db: AsyncSession, client_id: int) -> None:
    """Seed the shipped event triggers for one carrier. Idempotent; flushes only.

    Existing rows are never touched (so a paused trigger stays paused), and
    outward-facing triggers stay behind ``assistant.event_agents_enabled``.

    Skipped, with a warning, until the ``fleetmule-core`` pin carries the
    catalog: this lands in three merges (core, pin bump, this) and nothing
    enforces the order, and a missing module must not turn carrier create or
    update into a 500. ``ModuleNotFoundError`` and not ``ImportError``: a module
    that is there and fails to import is a broken release and must surface.
    """
    try:
        from fleetmule_core.services.agent_trigger_catalog import (
            ensure_default_agent_triggers,
        )

        from src.workers.tasks.event_handlers import EVENT_HANDLERS
    except ModuleNotFoundError:
        log.warning(
            "agent_trigger_catalog_unavailable",
            client_id=client_id,
            remedy=(
                "bump the fleetmule-core pin in pyproject.toml to a release "
                "carrying agent_trigger_catalog; the triggers seed on the "
                "next carrier seeding pass after that"
            ),
        )
        return

    # A deleted or archived carrier gets no triggers (archived implies deleted
    # in the schema). Its rows survive the soft delete, but nothing it owns
    # should start waking handlers.
    from fleetmule_core.models.carrier import Carrier

    carrier = await db.get(Carrier, client_id)
    if carrier is not None and carrier.deleted_at is not None:
        log.info("event_trigger_seeding_skipped_deleted_carrier", client_id=client_id)
        return

    # In a savepoint, and failures are logged, not raised (P4R-04 review): this
    # runs inside ``seed_system_automations``, so an exception here would roll
    # back the carrier's *other* system automations (and a carrier create or
    # update) over a seeding step that is retried on the next startup anyway.
    try:
        async with db.begin_nested():
            await _lock_event_trigger_seeding(db, client_id)
            await ensure_default_agent_triggers(
                db, client_id, available_handlers=frozenset(EVENT_HANDLERS)
            )
    except Exception:
        log.warning("event_trigger_seeding_failed", client_id=client_id, exc_info=True)
