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

from fleetmule_core.services.compliance_service import ensure_system_automations
from sqlalchemy.ext.asyncio import AsyncSession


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
    """
    await ensure_system_automations(
        db,
        client_id,
        pausable=pausable,
        runnable_types=runnable_task_types(),
    )
