"""P4R-02: ``order_failed_task`` guard and the cleanup of its wrong tasks."""

from __future__ import annotations

import itertools

import pytest
from fleetmule_core.models.carrier import Carrier
from fleetmule_core.models.domain_event import DomainEvent
from fleetmule_core.models.driver import Driver
from fleetmule_core.models.scheduled_task import ScheduledTask, ScheduledTaskType
from fleetmule_core.models.task import Task, TaskStatus
from fleetmule_core.services import agent_task_service
from sqlmodel import func, select
from sqlmodel.ext.asyncio.session import AsyncSession

from src.services.order_failed_cleanup import close_misfired_order_failed_tasks
from src.workers.tasks import event_handlers
from src.workers.tasks.event_handlers import HandlerContext

_seq = itertools.count(8000)
SETTINGS = {"assistant": {"agent_tasks_enabled": True, "event_agents_enabled": True}}


async def _setup(db: AsyncSession, **driver_kw):
    carrier = Carrier(
        name="Cleanup LLC",
        usdot_number=str(next(_seq)),
        driver_count=0,
        vehicle_count=0,
        settings=SETTINGS,
    )
    await carrier.save(db)
    driver = Driver(client_id=carrier.id, first_name="A", last_name="B", **driver_kw)
    await driver.save(db)
    return carrier, driver


async def _fire(db, carrier, driver, event_type, **payload) -> dict:
    event = DomainEvent(
        client_id=carrier.id,
        event_type=event_type,
        entity_type="driver",
        entity_id=driver.id,
        source="notify",
        payload=payload,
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
    return await event_handlers.order_failed_task(
        db, HandlerContext(event=event, task=trigger, carrier=carrier)
    )


async def _task_count(db: AsyncSession) -> int:
    return (await db.exec(select(func.count()).select_from(Task))).one()


class TestOrderFailedOnlyActsOnAnOrderFailure:
    @pytest.mark.parametrize(
        "event_type", ["mvr_completed", "psp_completed", "clearinghouse_completed"]
    )
    async def test_a_flagged_result_is_skipped(self, db: AsyncSession, event_type):
        carrier, driver = await _setup(db)

        result = await _fire(
            db, carrier, driver, event_type, passed=False, screening_type="mvr"
        )

        assert result["created"] == 0
        assert result["skipped"] == "screening result event, not an order failure"
        assert await _task_count(db) == 0

    async def test_a_cancelled_mvr_webhook_is_skipped_for_now(self, db: AsyncSession):
        """Pins the accepted interim gap: the webhook's cancelled/error branch
        emits the same ``mvr_completed{passed: False}`` as a flagged result, so
        it opens no task until P4R-12 emits ``screening_order_failed``."""
        carrier, driver = await _setup(db)

        result = await _fire(
            db, carrier, driver, "mvr_completed", passed=False, screening_type="MVR"
        )

        assert result["created"] == 0
        assert await _task_count(db) == 0

    async def test_a_screening_order_failed_event_opens_one_task(
        self, db: AsyncSession
    ):
        carrier, driver = await _setup(db)

        result = await _fire(
            db,
            carrier,
            driver,
            "screening_order_failed",
            screening_type="mvr",
            reason_code="invalid_license",
            provider="starpoint",
        )

        assert result["created"] == 1
        task = (await db.exec(select(Task))).one()
        assert task.ai_dedup_key == f"orderfail:{driver.id}:mvr:invalid_license"

    async def test_redelivery_still_leaves_one_task(self, db: AsyncSession):
        carrier, driver = await _setup(db)
        payload = {"screening_type": "psp", "reason_code": "provider_error"}

        await _fire(db, carrier, driver, "screening_order_failed", **payload)
        again = await _fire(db, carrier, driver, "screening_order_failed", **payload)

        assert again["created"] == 0
        assert await _task_count(db) == 1


async def _open_task(db, carrier, driver, screening, reason=None, key=None):
    task, _ = await agent_task_service.create_or_touch(
        db,
        client_id=carrier.id,
        dedup_key=key
        or agent_task_service.order_failed_key(driver.id, screening, reason),
        title="t",
        description="d",
        module="hiring",
        linked_entity_type="driver",
        linked_entity_id=driver.id,
        source_row="x",
    )
    return task


class TestCloseMisfiredOrderFailedTasks:
    async def test_a_flagged_mvr_task_is_closed(self, db: AsyncSession):
        carrier, driver = await _setup(db, mvr_status="consider")
        task = await _open_task(db, carrier, driver, "mvr")

        assert await close_misfired_order_failed_tasks(db) == 1

        await db.refresh(task)
        assert task.status not in (TaskStatus.todo, TaskStatus.in_progress)

    async def test_a_real_error_stays_open(self, db: AsyncSession):
        carrier, driver = await _setup(db, mvr_status="error")
        task = await _open_task(db, carrier, driver, "mvr")

        assert await close_misfired_order_failed_tasks(db) == 0

        await db.refresh(task)
        assert task.status == TaskStatus.todo

    async def test_uppercase_screening_type_is_matched(self, db: AsyncSession):
        carrier, driver = await _setup(db, psp_status="review")
        await _open_task(db, carrier, driver, "PSP")

        assert await close_misfired_order_failed_tasks(db) == 1

    async def test_an_unknown_screening_type_is_left_alone(self, db: AsyncSession):
        carrier, driver = await _setup(db)
        await _open_task(db, carrier, driver, "drug_test")

        assert await close_misfired_order_failed_tasks(db) == 0

    async def test_it_is_idempotent_and_ignores_other_keys(self, db: AsyncSession):
        carrier, driver = await _setup(db, mvr_status="clear")
        await _open_task(db, carrier, driver, "mvr")
        other = await _open_task(
            db, carrier, driver, "mvr", key=f"screen:{driver.id}:mvr:1"
        )

        assert await close_misfired_order_failed_tasks(db) == 1
        assert await close_misfired_order_failed_tasks(db) == 0

        await db.refresh(other)
        assert other.status == TaskStatus.todo


class TestCleanupLeavesRealFailuresAlone:
    """P4R-12: it runs on every startup, and real failures now exist."""

    async def test_a_task_naming_a_reason_is_never_closed(self, db: AsyncSession):
        # Status says "consider" (flagged), but the task came from a real
        # ``screening_order_failed`` event, which always names why.
        carrier, driver = await _setup(db, mvr_status="consider")
        task = await _open_task(db, carrier, driver, "mvr", reason="cancelled")

        assert await close_misfired_order_failed_tasks(db) == 0

        await db.refresh(task)
        assert task.status == TaskStatus.todo

    async def test_a_cancelled_mvr_is_a_real_failure_not_a_misfire(
        self, db: AsyncSession
    ):
        # TazWorks ``cancelled`` sets mvr_status="cancelled", not "error".
        carrier, driver = await _setup(db, mvr_status="cancelled")
        task = await _open_task(db, carrier, driver, "mvr")

        assert await close_misfired_order_failed_tasks(db) == 0

        await db.refresh(task)
        assert task.status == TaskStatus.todo

    async def test_repeated_startups_keep_a_real_task_open(self, db: AsyncSession):
        carrier, driver = await _setup(db, mvr_status="consider")
        real = await _open_task(db, carrier, driver, "mvr", reason="ttl_expiry")
        for _ in range(3):
            await close_misfired_order_failed_tasks(db)
        await db.refresh(real)
        assert real.status == TaskStatus.todo
