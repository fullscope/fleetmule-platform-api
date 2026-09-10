"""
Integration tests for the proactive follow-up automation handler
(``_handle_proactive_followup`` in ``src/workers/tasks/automation_runner.py``).

Uses a real (in-memory SQLite) database so the signal queries (inspections
with violations, drivers added in window, activity recency, active
vehicles) and the run-history cooldown ledger are exercised — not just
mocked query results.
"""

from contextlib import asynccontextmanager
from datetime import UTC, datetime, timedelta
from unittest.mock import AsyncMock, patch

import pytest
import pytest_asyncio
from fleetmule_core.models.bot_allowed_group import BotAllowedGroup
from fleetmule_core.models.carrier import Activity
from fleetmule_core.models.carrier import Carrier as Client
from fleetmule_core.models.driver import Driver, Vehicle, VehicleStatus
from fleetmule_core.models.fmcsa import FmcsaInspection, FmcsaViolation, ViolationType
from fleetmule_core.models.scheduled_task import (
    RunStatus,
    ScheduledTask,
    ScheduledTaskRun,
    ScheduledTaskType,
)
from sqlalchemy.ext.asyncio import create_async_engine
from sqlalchemy.pool import StaticPool
from sqlmodel import SQLModel
from sqlmodel.ext.asyncio.session import AsyncSession

from src.workers.tasks.automation_runner import (
    _NUDGE_DEFAULTS,
    _execute_automation_async,
    _handle_proactive_followup,
    _nudge_config,
)

NOW = datetime.now(UTC)

# ---------------------------------------------------------------------------
# Fixtures
# ---------------------------------------------------------------------------


@pytest_asyncio.fixture
async def sqlmodel_engine():
    """A dedicated, disposable in-memory engine per test."""
    engine = create_async_engine(
        "sqlite+aiosqlite:///:memory:",
        connect_args={"check_same_thread": False},
        poolclass=StaticPool,
    )
    async with engine.begin() as conn:
        await conn.run_sync(SQLModel.metadata.create_all)

    yield engine

    await engine.dispose()


@pytest_asyncio.fixture
async def sqlmodel_db(sqlmodel_engine):
    async with AsyncSession(sqlmodel_engine, expire_on_commit=False) as session:
        yield session


# ---------------------------------------------------------------------------
# Helpers
# ---------------------------------------------------------------------------


async def _make_carrier(
    db: AsyncSession,
    *,
    enabled: bool = True,
    age_days: int = 90,
    usdot: str = "8881001",
) -> Client:
    carrier = Client(
        name="Followup Test Carrier LLC",
        usdot_number=usdot,
        driver_count=0,
        vehicle_count=0,
        settings={"assistant": {"proactive_followups_enabled": enabled}},
    )
    await carrier.save(db)
    carrier.created_at = NOW - timedelta(days=age_days)
    await carrier.save(db)
    return carrier


async def _make_task(db: AsyncSession, client_id: int) -> ScheduledTask:
    task = ScheduledTask(
        client_id=client_id,
        name="Molly Follow-Ups",
        task_type=ScheduledTaskType.proactive_followup,
        interval_minutes=1440,
        delivery_channels=["in_app", "telegram"],
        is_system=True,
    )
    await task.save(db)
    return task


async def _make_run(db: AsyncSession, task: ScheduledTask) -> ScheduledTaskRun:
    run = ScheduledTaskRun(scheduled_task_id=task.id, client_id=task.client_id)
    await run.save(db)
    return run


async def _make_past_send(
    db: AsyncSession,
    task: ScheduledTask,
    nudge_type: str,
    days_ago: int,
    *,
    delivered: bool = True,
) -> ScheduledTaskRun:
    """A historical successful run that (maybe) delivered a nudge."""
    run = ScheduledTaskRun(
        scheduled_task_id=task.id,
        client_id=task.client_id,
        status=RunStatus.success,
        output_data={"nudge_type": nudge_type},
        delivered_channels=["telegram"] if delivered else [],
        started_at=NOW - timedelta(days=days_ago),
    )
    await run.save(db)
    run.created_at = NOW - timedelta(days=days_ago)
    await run.save(db)
    return run


async def _make_inspection(
    db: AsyncSession,
    client_id: int,
    *,
    report: str,
    days_ago: int = 5,
    violations: int = 0,
    basic_category: str | None = None,
) -> FmcsaInspection:
    inspection = FmcsaInspection(
        client_id=client_id,
        carrier_usdot="8881001",
        report_number=report,
        inspection_date=(NOW - timedelta(days=days_ago)).date(),
        total_violations_count=violations,
    )
    await inspection.save(db)
    if violations and basic_category:
        violation = FmcsaViolation(
            inspection_id=inspection.id,
            violation_code="395.8",
            violation_type=ViolationType.driver,
            basic_category=basic_category,
        )
        await violation.save(db)
    return inspection


async def _make_recent_activity(db: AsyncSession, client_id: int) -> None:
    activity = Activity(client_id=client_id, text="Updated a driver", type="driver")
    await activity.save(db)


async def _make_vehicle(db: AsyncSession, client_id: int) -> Vehicle:
    vehicle = Vehicle(
        client_id=client_id, unit_number="T-100", status=VehicleStatus.active
    )
    await vehicle.save(db)
    return vehicle


async def _make_recent_driver(db: AsyncSession, client_id: int) -> Driver:
    driver = Driver(client_id=client_id, first_name="New", last_name="Hire")
    await driver.save(db)
    return driver


# ---------------------------------------------------------------------------
# Tests
# ---------------------------------------------------------------------------


def test_nudge_config_ignores_malformed_values():
    """The config JSON is hand-editable; a wrong-typed value must fall back
    to the default rather than fail the run daily and silence the feature."""
    assert _nudge_config(None) == _NUDGE_DEFAULTS
    assert _nudge_config({}) == _NUDGE_DEFAULTS
    assert (
        _nudge_config(
            {
                "inspection_lookback_days": "30",
                "quiet_after_days": -1,
                "min_days_between_nudges": True,
                "unknown_key": 5,
            }
        )
        == _NUDGE_DEFAULTS
    )

    overridden = _nudge_config({"quiet_after_days": 21})
    assert overridden["quiet_after_days"] == 21
    assert overridden["inspection_lookback_days"] == 30

    # Oversized values are clamped so the run-history ledger window they
    # drive stays a bounded, fully-covering fetch.
    clamped = _nudge_config({"inspection_cooldown_days": 10_000})
    assert clamped["inspection_cooldown_days"] == 365


@pytest.mark.asyncio
async def test_malformed_config_still_evaluates_signals(sqlmodel_db):
    db = sqlmodel_db
    carrier = await _make_carrier(db)
    task = await _make_task(db, carrier.id)
    task.config = {"inspection_lookback_days": "not-a-number"}
    await task.save(db)
    run = await _make_run(db, task)
    await _make_inspection(db, carrier.id, report="CFG-1", violations=1)

    result = await _handle_proactive_followup(db, task, run)

    assert result["output_data"]["nudge_type"] == "inspections"


@pytest.mark.asyncio
async def test_every_nudge_names_the_words_that_act_on_it(sqlmodel_db):
    """A nudge is delivered straight to Telegram, so it never lands in the
    assistant's conversation history — a reply of "yes please" would arrive
    with nothing attached. Each nudge must quote the phrase to send back."""
    db = sqlmodel_db
    carrier = await _make_carrier(db)
    task = await _make_task(db, carrier.id)
    await _make_vehicle(db, carrier.id)
    await _make_inspection(db, carrier.id, report="CTA-1", violations=1)

    seen = set()
    for _ in range(3):
        run = await _make_run(db, task)
        result = await _handle_proactive_followup(db, task, run)
        nudge_type = result["output_data"]["nudge_type"]
        if nudge_type is None:
            break
        seen.add(nudge_type)
        assert 'Reply "' in result["output_text"], nudge_type
        # Record the send so the next iteration moves to the next signal.
        await _make_past_send(db, task, nudge_type, days_ago=0)
        task.config = {"min_days_between_nudges": 0}
        await task.save(db)

    assert seen == {"inspections", "recruiting", "quiet_carrier"}


@pytest.mark.asyncio
async def test_disabled_carrier_skips_delivery(sqlmodel_db):
    db = sqlmodel_db
    carrier = await _make_carrier(db, enabled=False)
    task = await _make_task(db, carrier.id)
    run = await _make_run(db, task)

    result = await _handle_proactive_followup(db, task, run)

    assert result["skip_delivery"] is True
    assert result["output_data"]["reason"] == "disabled_for_carrier"


@pytest.mark.asyncio
async def test_inspection_nudge_fires_with_counts_and_category(sqlmodel_db):
    db = sqlmodel_db
    carrier = await _make_carrier(db)
    task = await _make_task(db, carrier.id)
    run = await _make_run(db, task)
    await _make_recent_activity(db, carrier.id)  # not quiet
    await _make_recent_driver(db, carrier.id)  # recruiting healthy
    await _make_inspection(db, carrier.id, report="INSP-1", violations=0)
    await _make_inspection(
        db,
        carrier.id,
        report="INSP-2",
        violations=2,
        basic_category="Hours of Service",
    )

    result = await _handle_proactive_followup(db, task, run)

    assert result.get("skip_delivery") is None
    assert result["output_data"]["nudge_type"] == "inspections"
    assert result["output_data"]["inspections"] == 2
    assert result["output_data"]["with_violations"] == 1
    assert "2 roadside inspections" in result["output_text"]
    assert "Hours of Service" in result["output_text"]


@pytest.mark.asyncio
async def test_old_inspections_do_not_fire(sqlmodel_db):
    db = sqlmodel_db
    carrier = await _make_carrier(db)
    task = await _make_task(db, carrier.id)
    run = await _make_run(db, task)
    await _make_recent_activity(db, carrier.id)
    await _make_recent_driver(db, carrier.id)
    await _make_inspection(db, carrier.id, report="OLD-1", days_ago=45, violations=3)

    result = await _handle_proactive_followup(db, task, run)

    assert result["skip_delivery"] is True
    assert result["output_data"]["reason"] == "no_signal"


@pytest.mark.asyncio
async def test_recruiting_nudge_fires_when_no_drivers_added(sqlmodel_db):
    db = sqlmodel_db
    carrier = await _make_carrier(db)
    task = await _make_task(db, carrier.id)
    run = await _make_run(db, task)
    await _make_recent_activity(db, carrier.id)  # not quiet

    result = await _handle_proactive_followup(db, task, run)

    assert result["output_data"]["nudge_type"] == "recruiting"
    assert 'Reply "send my application link"' in result["output_text"]


@pytest.mark.asyncio
async def test_young_carrier_gets_no_recruiting_or_quiet_nudge(sqlmodel_db):
    db = sqlmodel_db
    carrier = await _make_carrier(db, age_days=3)
    task = await _make_task(db, carrier.id)
    run = await _make_run(db, task)
    await _make_vehicle(db, carrier.id)

    result = await _handle_proactive_followup(db, task, run)

    assert result["skip_delivery"] is True
    assert result["output_data"]["reason"] == "no_signal"


@pytest.mark.asyncio
async def test_quiet_nudge_fires_only_with_active_vehicles(sqlmodel_db):
    db = sqlmodel_db
    carrier = await _make_carrier(db)
    task = await _make_task(db, carrier.id)
    await _make_recent_driver(db, carrier.id)  # recruiting healthy

    # No vehicles → quiet signal is true but the permit-check offer makes
    # no sense, so nothing fires.
    run = await _make_run(db, task)
    result = await _handle_proactive_followup(db, task, run)
    assert result["skip_delivery"] is True
    assert result["output_data"]["reason"] == "no_signal"

    await _make_vehicle(db, carrier.id)
    run = await _make_run(db, task)
    result = await _handle_proactive_followup(db, task, run)
    assert result["output_data"]["nudge_type"] == "quiet_carrier"
    assert 'Reply "check my permits"' in result["output_text"]


@pytest.mark.asyncio
async def test_recent_activity_prevents_quiet_nudge(sqlmodel_db):
    db = sqlmodel_db
    carrier = await _make_carrier(db)
    task = await _make_task(db, carrier.id)
    run = await _make_run(db, task)
    await _make_recent_driver(db, carrier.id)
    await _make_vehicle(db, carrier.id)
    await _make_recent_activity(db, carrier.id)

    result = await _handle_proactive_followup(db, task, run)

    assert result["skip_delivery"] is True
    assert result["output_data"]["reason"] == "no_signal"


@pytest.mark.asyncio
async def test_inspections_win_over_other_signals(sqlmodel_db):
    db = sqlmodel_db
    carrier = await _make_carrier(db)
    task = await _make_task(db, carrier.id)
    run = await _make_run(db, task)
    # All three signals fire: violations, no drivers, quiet with vehicles.
    await _make_inspection(db, carrier.id, report="INSP-9", violations=1)
    await _make_vehicle(db, carrier.id)

    result = await _handle_proactive_followup(db, task, run)

    assert result["output_data"]["nudge_type"] == "inspections"


@pytest.mark.asyncio
async def test_min_gap_holds_off_after_any_recent_nudge(sqlmodel_db):
    db = sqlmodel_db
    carrier = await _make_carrier(db)
    task = await _make_task(db, carrier.id)
    await _make_past_send(db, task, "recruiting", days_ago=2)
    await _make_inspection(db, carrier.id, report="INSP-3", violations=1)
    run = await _make_run(db, task)

    result = await _handle_proactive_followup(db, task, run)

    assert result["skip_delivery"] is True
    assert result["output_data"]["reason"] == "min_gap"


@pytest.mark.asyncio
async def test_min_gap_enforced_even_with_short_cooldowns(sqlmodel_db):
    """The ledger window must cover the min gap even when every per-topic
    cooldown is configured shorter than it — otherwise the earlier send
    falls outside the fetched history and the gap is silently ignored."""
    db = sqlmodel_db
    carrier = await _make_carrier(db)
    task = await _make_task(db, carrier.id)
    task.config = {
        "inspection_cooldown_days": 1,
        "recruiting_cooldown_days": 1,
        "quiet_cooldown_days": 1,
    }
    await task.save(db)
    await _make_past_send(db, task, "inspections", days_ago=3)
    await _make_inspection(db, carrier.id, report="GAP-1", violations=1)
    run = await _make_run(db, task)

    result = await _handle_proactive_followup(db, task, run)

    assert result["skip_delivery"] is True
    assert result["output_data"]["reason"] == "min_gap"


@pytest.mark.asyncio
async def test_cooldown_blocks_same_nudge_but_not_others(sqlmodel_db):
    db = sqlmodel_db
    carrier = await _make_carrier(db)
    task = await _make_task(db, carrier.id)
    # Inspections nudge sent 10 days ago (inside its 30-day cooldown but
    # outside the 7-day min gap) — the recruiting signal may still fire.
    await _make_past_send(db, task, "inspections", days_ago=10)
    await _make_inspection(db, carrier.id, report="INSP-4", violations=1)
    await _make_recent_activity(db, carrier.id)
    run = await _make_run(db, task)

    result = await _handle_proactive_followup(db, task, run)

    assert result["output_data"]["nudge_type"] == "recruiting"


@pytest.mark.asyncio
async def test_failed_delivery_does_not_consume_cooldown(sqlmodel_db):
    db = sqlmodel_db
    carrier = await _make_carrier(db)
    task = await _make_task(db, carrier.id)
    # A nudge was composed 2 days ago but nothing delivered — it must not
    # count against the min gap or the per-nudge cooldown.
    await _make_past_send(db, task, "inspections", days_ago=2, delivered=False)
    await _make_inspection(db, carrier.id, report="INSP-5", violations=1)
    run = await _make_run(db, task)

    result = await _handle_proactive_followup(db, task, run)

    assert result["output_data"]["nudge_type"] == "inspections"


@pytest.mark.asyncio
async def test_runner_persists_ledger_and_second_run_holds_off(
    sqlmodel_engine, sqlmodel_db
):
    """End-to-end through the runner: the first run's delivery must be
    durable in a fresh session (it is the send ledger), and the next day's
    run must hold off via the min gap instead of re-sending."""
    db = sqlmodel_db
    carrier = await _make_carrier(db)
    task = await _make_task(db, carrier.id)
    task.delivery_channels = ["telegram"]
    await task.save(db)
    group = BotAllowedGroup(
        telegram_group_id="-100200300", client_id=carrier.id, is_active=True
    )
    await group.save(db)
    await _make_inspection(db, carrier.id, report="E2E-1", violations=1)
    run1 = await _make_run(db, task)
    run2_id = None

    @asynccontextmanager
    async def _fake_get_async_db():
        async with AsyncSession(sqlmodel_engine, expire_on_commit=False) as session:
            yield session

    with (
        patch(
            "src.workers.tasks.automation_runner.get_async_db",
            _fake_get_async_db,
        ),
        patch(
            "fleetmule_core.services.tasks_service._deliver_telegram",
            new_callable=AsyncMock,
            return_value=True,
        ) as mock_telegram,
    ):
        await _execute_automation_async(task.id, run1.id)

        run2 = await _make_run(db, task)
        run2_id = run2.id
        await _execute_automation_async(task.id, run2_id)

    assert mock_telegram.await_count == 1

    # Verify from a completely fresh session — flushed-but-uncommitted state
    # would be invisible here.
    async with AsyncSession(sqlmodel_engine, expire_on_commit=False) as check:
        first = await check.get(ScheduledTaskRun, run1.id)
        assert first.status == RunStatus.success
        assert first.delivered_channels == ["telegram"]
        assert first.output_data["nudge_type"] == "inspections"

        fresh_task = await check.get(ScheduledTask, task.id)
        assert fresh_task.telegram_chat_ids == ["-100200300"]

        second = await check.get(ScheduledTaskRun, run2_id)
        assert second.status == RunStatus.success
        assert second.output_data["nudge_type"] is None
        assert second.output_data["reason"] == "min_gap"
        assert not second.delivered_channels


@pytest.mark.asyncio
async def test_telegram_targets_refresh_from_active_groups(sqlmodel_db):
    db = sqlmodel_db
    carrier = await _make_carrier(db)
    task = await _make_task(db, carrier.id)
    run = await _make_run(db, task)
    await _make_inspection(db, carrier.id, report="INSP-6", violations=1)

    active = BotAllowedGroup(
        telegram_group_id="-100200300", client_id=carrier.id, is_active=True
    )
    inactive = BotAllowedGroup(
        telegram_group_id="-100999999", client_id=carrier.id, is_active=False
    )
    await active.save(db)
    await inactive.save(db)

    result = await _handle_proactive_followup(db, task, run)

    assert result["output_data"]["nudge_type"] == "inspections"
    assert task.telegram_chat_ids == ["-100200300"]
