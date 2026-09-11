"""The daily permit inventory sweep automation handler.

The handler only queues work, so what is worth pinning is what it refuses to
queue. The ``permits`` queue is served by one solo-pool browser worker shared
with Clearinghouse and each fetch carries a one-hour limit, so a sweep that
queued indiscriminately would bury interactive permit work for the rest of the
night.
"""

from __future__ import annotations

from datetime import UTC, datetime
from unittest.mock import AsyncMock, MagicMock, patch

import pytest
from fleetmule_core.models.carrier import Carrier as Client
from fleetmule_core.models.carrier_permit_config import CarrierPermitConfig
from fleetmule_core.models.permit import (
    PermitFetchStatus,
    PermitInventoryFetch,
    PermitType,
)
from fleetmule_core.models.scheduled_task import ScheduledTask, ScheduledTaskType
from sqlalchemy.ext.asyncio import AsyncSession

from src.workers.tasks.automation_runner import (
    AUTOMATION_HANDLERS,
    _handle_permit_inventory_fetch,
)

DISPATCH = "src.workers.celery_app.app.send_task"
CREDENTIAL = "src.services.permit_credential_service.resolve_permit_credential"
IN_WINDOW = "fleetmule_core.services.permit_automation_service.in_sweep_window"


@pytest.fixture(autouse=True)
def _inside_the_night_window():
    """Every test here is about what the sweep queues, not about when it may.
    The window itself is covered by the core schedule tests."""
    with patch(IN_WINDOW, return_value=True):
        yield


async def _carrier(db: AsyncSession, *, usdot: str) -> Client:
    carrier = Client(name="Sweep Co", usdot_number=usdot)
    await carrier.save(db)
    return carrier


async def _config(
    db: AsyncSession,
    carrier: Client,
    permit_type: PermitType,
    *,
    is_active: bool = True,
    verified: bool = True,
) -> CarrierPermitConfig:
    cfg = CarrierPermitConfig(
        client_id=carrier.id,
        permit_type=permit_type,
        is_active=is_active,
        credential_verified=verified,
    )
    await cfg.save(db)
    return cfg


async def _task(db: AsyncSession, carrier: Client) -> ScheduledTask:
    task = ScheduledTask(
        client_id=carrier.id,
        name="Permit Inventory Sweep",
        task_type=ScheduledTaskType.permit_inventory_fetch,
        interval_minutes=1440,
        is_system=True,
    )
    await task.save(db)
    return task


def _credential_ok():
    return patch(CREDENTIAL, AsyncMock(return_value=MagicMock(id=1)))


def test_handler_is_registered():
    """A handler missing from the table makes every run fail at dispatch."""
    assert (
        AUTOMATION_HANDLERS[ScheduledTaskType.permit_inventory_fetch]
        is _handle_permit_inventory_fetch
    )


@pytest.mark.asyncio
async def test_queues_a_fetch_per_configured_portal(db: AsyncSession):
    carrier = await _carrier(db, usdot="PIS00001")
    await _config(db, carrier, PermitType.kentucky)
    await _config(db, carrier, PermitType.oregon)
    task = await _task(db, carrier)

    with _credential_ok(), patch(DISPATCH) as send_task:
        send_task.return_value = MagicMock(id="t1")
        result = await _handle_permit_inventory_fetch(db, task, None)

    assert sorted(result["output_data"]["queued"]) == ["Kentucky KYU", "Oregon WMT"]
    assert send_task.call_count == 2
    for call in send_task.call_args_list:
        assert call.kwargs["queue"] == "permits"


@pytest.mark.asyncio
async def test_every_queued_row_is_marked_for_audit(db: AsyncSession):
    """``audit_on_complete`` is the only thing separating a sweep fetch from a
    manual one — without it the run pulls the inventory and reports nothing."""
    carrier = await _carrier(db, usdot="PIS00002")
    await _config(db, carrier, PermitType.kentucky)
    task = await _task(db, carrier)

    with _credential_ok(), patch(DISPATCH) as send_task:
        send_task.return_value = MagicMock(id="t1")
        await _handle_permit_inventory_fetch(db, task, None)

    from sqlmodel import select

    rows = (
        (
            await db.execute(
                select(PermitInventoryFetch).where(
                    PermitInventoryFetch.client_id == carrier.id
                )
            )
        )
        .scalars()
        .all()
    )
    assert len(rows) == 1
    assert rows[0].audit_on_complete is True
    # Nobody clicked it.
    assert rows[0].requested_by is None


@pytest.mark.asyncio
async def test_fetches_are_queued_without_an_eta(db: AsyncSession):
    """``fetch_full_inventory`` runs with ``acks_late=False``: a countdown'd
    message is acked on receipt and held in the worker's memory, so every
    not-yet-due fetch is silently lost on a deploy. Carriers are spread by
    their own schedule slot instead."""
    carrier = await _carrier(db, usdot="PIS00003")
    await _config(db, carrier, PermitType.kentucky)
    await _config(db, carrier, PermitType.oregon)
    task = await _task(db, carrier)

    with _credential_ok(), patch(DISPATCH) as send_task:
        send_task.return_value = MagicMock(id="t1")
        await _handle_permit_inventory_fetch(db, task, None)

    assert send_task.call_count == 2
    for call in send_task.call_args_list:
        assert "countdown" not in call.kwargs
        assert "eta" not in call.kwargs


@pytest.mark.asyncio
async def test_running_outside_the_window_queues_nothing(db: AsyncSession):
    """The automation queue can back up, or a restarted worker can drain a
    backlog hours late — queueing browser work into the working day is exactly
    what the overnight window exists to prevent."""
    carrier = await _carrier(db, usdot="PIS00030")
    await _config(db, carrier, PermitType.kentucky)
    task = await _task(db, carrier)

    with (
        patch(IN_WINDOW, return_value=False),
        _credential_ok(),
        patch(DISPATCH) as send_task,
    ):
        result = await _handle_permit_inventory_fetch(db, task, None)

    send_task.assert_not_called()
    assert result["output_data"]["reason"] == "outside_window"


@pytest.mark.asyncio
async def test_a_live_run_blocks_a_second_one(db: AsyncSession):
    carrier = await _carrier(db, usdot="PIS00004")
    await _config(db, carrier, PermitType.kentucky)
    task = await _task(db, carrier)
    live = PermitInventoryFetch(
        client_id=carrier.id,
        permit_type=PermitType.kentucky,
        status=PermitFetchStatus.in_progress,
        started_at=datetime.now(UTC),
    )
    await live.save(db)

    with _credential_ok(), patch(DISPATCH) as send_task:
        result = await _handle_permit_inventory_fetch(db, task, None)

    send_task.assert_not_called()
    assert result["output_data"]["queued"] == []
    assert "already running" in result["output_data"]["skipped"]["Kentucky KYU"]


@pytest.mark.asyncio
async def test_a_recent_run_is_skipped_by_the_cooldown(db: AsyncSession):
    carrier = await _carrier(db, usdot="PIS00005")
    await _config(db, carrier, PermitType.kentucky)
    task = await _task(db, carrier)
    recent = PermitInventoryFetch(
        client_id=carrier.id,
        permit_type=PermitType.kentucky,
        status=PermitFetchStatus.completed,
        started_at=datetime.now(UTC),
    )
    await recent.save(db)

    with _credential_ok(), patch(DISPATCH) as send_task:
        result = await _handle_permit_inventory_fetch(db, task, None)

    send_task.assert_not_called()
    assert "10 minutes" in result["output_data"]["skipped"]["Kentucky KYU"]


@pytest.mark.asyncio
async def test_an_unverified_credential_is_not_dispatched(db: AsyncSession):
    """A fetch with no working credential occupies the browser queue only to
    fail, and writes an outage-looking error onto the portal card."""
    carrier = await _carrier(db, usdot="PIS00006")
    await _config(db, carrier, PermitType.kentucky, verified=False)
    task = await _task(db, carrier)

    with _credential_ok(), patch(DISPATCH) as send_task:
        result = await _handle_permit_inventory_fetch(db, task, None)

    send_task.assert_not_called()
    assert result["output_data"]["skipped"]["Kentucky KYU"] == "credential not verified"


@pytest.mark.asyncio
async def test_a_missing_credential_is_not_dispatched(db: AsyncSession):
    carrier = await _carrier(db, usdot="PIS00007")
    await _config(db, carrier, PermitType.kentucky)
    task = await _task(db, carrier)

    with patch(CREDENTIAL, AsyncMock(return_value=None)), patch(DISPATCH) as send_task:
        result = await _handle_permit_inventory_fetch(db, task, None)

    send_task.assert_not_called()
    assert (
        result["output_data"]["skipped"]["Kentucky KYU"] == "no credential configured"
    )


@pytest.mark.asyncio
async def test_an_inactive_config_is_ignored(db: AsyncSession):
    carrier = await _carrier(db, usdot="PIS00008")
    await _config(db, carrier, PermitType.kentucky, is_active=False)
    task = await _task(db, carrier)

    with _credential_ok(), patch(DISPATCH) as send_task:
        result = await _handle_permit_inventory_fetch(db, task, None)

    send_task.assert_not_called()
    assert result["output_data"]["configs"] == 0


@pytest.mark.asyncio
async def test_a_carrier_with_no_portal_is_a_clean_no_op(db: AsyncSession):
    carrier = await _carrier(db, usdot="PIS00009")
    task = await _task(db, carrier)

    with patch(DISPATCH) as send_task:
        result = await _handle_permit_inventory_fetch(db, task, None)

    send_task.assert_not_called()
    assert result["output_data"]["status"] == "success"
    assert "no active permit portal" in result["output_text"]


@pytest.mark.asyncio
async def test_new_york_uses_its_two_phase_task(db: AsyncSession):
    """OSCAR returns its inventory as an emailed CSV, so phase 1 is a different
    task name entirely."""
    carrier = await _carrier(db, usdot="PIS00010")
    await _config(db, carrier, PermitType.new_york)
    task = await _task(db, carrier)

    with _credential_ok(), patch(DISPATCH) as send_task:
        send_task.return_value = MagicMock(id="t1")
        await _handle_permit_inventory_fetch(db, task, None)

    assert (
        send_task.call_args.args[0]
        == "src.workers.tasks.permit_sync.request_hut_vehicle_list"
    )


# ---------------------------------------------------------------------------
# Provisioning
# ---------------------------------------------------------------------------


@pytest.mark.asyncio
async def test_first_portal_config_provisions_the_sweep(
    client, db: AsyncSession, admin_user, admin_token: str
):
    """Without this the automation only appears at the next bulk
    ensure-system-automations pass, so a carrier that just set up a portal
    would not be swept that night."""
    from fleetmule_core.models.carrier import UserClientMembership
    from fleetmule_core.rbac.carrier_role_service import auto_assign_carrier_owner
    from sqlmodel import select

    carrier = await _carrier(db, usdot="PIS00020")
    await UserClientMembership(
        user_id=admin_user.id, client_id=carrier.id, access_scope="full"
    ).save(db)
    await auto_assign_carrier_owner(db, user=admin_user, carrier=carrier)

    response = await client.post(
        f"/api/v1/carriers/{carrier.id}/permits/config",
        json={"permit_type": "kentucky"},
        headers={"Authorization": f"Bearer {admin_token}"},
    )
    assert response.status_code == 201, response.text

    # Discard anything merely *flushed* by the request. The endpoint shares this
    # very session (``conftest.override_get_db`` yields it), so an uncommitted
    # row would otherwise still be visible here and the assertion below would
    # pass against work that request teardown throws away.
    await db.rollback()

    rows = (
        (
            await db.execute(
                select(ScheduledTask).where(
                    ScheduledTask.client_id == carrier.id,
                    ScheduledTask.task_type == ScheduledTaskType.permit_inventory_fetch,
                )
            )
        )
        .scalars()
        .all()
    )
    from fleetmule_core.models.scheduled_task import ScheduleType
    from fleetmule_core.services.permit_automation_service import (
        SWEEP_TIMEZONE,
        SWEEP_WINDOW_END_HOUR,
        SWEEP_WINDOW_START_HOUR,
        sweep_slot,
    )

    assert len(rows) == 1
    row = rows[0]
    assert row.is_system is True
    # Daily at a fixed local time, not an interval from creation — an interval
    # would run at whatever time of day this carrier happened to add a portal,
    # which for most carriers is the middle of their working day.
    assert row.schedule_type == ScheduleType.daily
    assert row.timezone == SWEEP_TIMEZONE
    assert row.interval_minutes is None
    assert row.run_at_time == sweep_slot(carrier.id)
    hour = int(row.run_at_time[:2])
    assert hour >= SWEEP_WINDOW_START_HOUR or hour < SWEEP_WINDOW_END_HOUR
    assert row.next_run_at is not None


@pytest.mark.asyncio
async def test_a_second_portal_does_not_add_a_second_sweep(
    client, db: AsyncSession, admin_user, admin_token: str
):
    from fleetmule_core.models.carrier import UserClientMembership
    from fleetmule_core.rbac.carrier_role_service import auto_assign_carrier_owner
    from sqlmodel import select

    carrier = await _carrier(db, usdot="PIS00021")
    await UserClientMembership(
        user_id=admin_user.id, client_id=carrier.id, access_scope="full"
    ).save(db)
    await auto_assign_carrier_owner(db, user=admin_user, carrier=carrier)
    headers = {"Authorization": f"Bearer {admin_token}"}

    for permit_type in ("kentucky", "oregon"):
        response = await client.post(
            f"/api/v1/carriers/{carrier.id}/permits/config",
            json={"permit_type": permit_type},
            headers=headers,
        )
        assert response.status_code == 201, response.text

    rows = (
        (
            await db.execute(
                select(ScheduledTask).where(
                    ScheduledTask.client_id == carrier.id,
                    ScheduledTask.task_type == ScheduledTaskType.permit_inventory_fetch,
                )
            )
        )
        .scalars()
        .all()
    )
    assert len(rows) == 1
