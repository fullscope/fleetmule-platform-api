"""P4R-09: ``readiness_recompute`` leaves archived rows alone.

The candidate entity type is gone (a candidate is a ``drivers`` row in a hiring
status), so the handler's driver-only lookup is right; what is left is not
recomputing readiness for a row that has been archived.
"""

from __future__ import annotations

import itertools

import pytest

pytest.importorskip("fleetmule_core.models.domain_event")

from fleetmule_core.models.carrier import Carrier
from fleetmule_core.models.domain_event import DomainEvent
from fleetmule_core.models.driver import Driver, DriverStatus
from fleetmule_core.models.scheduled_task import ScheduledTask, ScheduledTaskType
from sqlmodel.ext.asyncio.session import AsyncSession

from src.workers.tasks import event_handlers
from src.workers.tasks.event_handlers import HandlerContext

_seq = itertools.count(66_000_001)


async def _run(db: AsyncSession, status: DriverStatus) -> dict:
    carrier = Carrier(
        name="Readiness LLC",
        usdot_number=str(next(_seq)),
        driver_count=0,
        vehicle_count=0,
    )
    await carrier.save(db)
    driver = Driver(
        client_id=carrier.id,
        first_name="Cam",
        last_name="Candidate",
        email=f"cam{next(_seq)}@example.com",
        status=status,
    )
    await driver.save(db)
    event = DomainEvent(
        client_id=carrier.id,
        event_type="document_uploaded",
        entity_type="driver",
        entity_id=driver.id,
        source="documents",
    )
    db.add(event)
    await db.flush()
    trigger = ScheduledTask(
        client_id=carrier.id,
        name="T",
        task_type=ScheduledTaskType.event_agent,
        delivery_channels=[],
        next_run_at=None,
        config={},
        is_system=True,
    )
    await trigger.save(db)
    return await event_handlers.readiness_recompute(
        db, HandlerContext(event=event, task=trigger, carrier=carrier)
    )


class TestReadinessRecomputeArchived:
    async def test_an_archived_row_is_skipped(self, db: AsyncSession):
        result = await _run(db, DriverStatus.archived)

        assert result == {"transitions": 0, "skipped": "archived"}

    async def test_a_hiring_row_still_recomputes(self, db: AsyncSession):
        result = await _run(db, DriverStatus.screening)

        assert "skipped" not in result
