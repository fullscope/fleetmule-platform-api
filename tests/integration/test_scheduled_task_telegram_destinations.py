"""Scheduled-task Telegram output goes only to chats the carrier connected.

The bot sits in every carrier's groups, so a typed-in ``telegram_chat_ids``
entry can name another carrier's room. Writes refuse a newly added
unconnected id; delivery drops one, which covers rows written before the
check and groups disconnected since.
"""

from contextlib import asynccontextmanager
from unittest.mock import AsyncMock, patch

import pytest
from fleetmule_core.models.bot_allowed_group import BotAllowedGroup
from fleetmule_core.models.carrier import Carrier as Client
from fleetmule_core.models.scheduled_task import (
    RunStatus,
    ScheduledTask,
    ScheduledTaskRun,
    ScheduledTaskType,
)
from fleetmule_core.models.user import User
from httpx import AsyncClient
from sqlalchemy.ext.asyncio import create_async_engine
from sqlalchemy.pool import StaticPool
from sqlmodel import SQLModel, select
from sqlmodel.ext.asyncio.session import AsyncSession

from tests.integration.test_scheduled_tasks import _add_membership, _make_carrier

MINE = "-1001111111111"
THEIRS = "-1002222222222"


async def _connect(db: AsyncSession, carrier: Client, chat_id: str) -> None:
    await BotAllowedGroup(
        telegram_group_id=chat_id,
        telegram_group_title="Ops Group",
        client_id=carrier.id,
        is_active=True,
    ).save(db)


def _url(carrier_id: int, suffix: str = "") -> str:
    return f"/api/v1/carriers/{carrier_id}/scheduled-tasks/{suffix}"


def _body(**overrides) -> dict:
    return {
        "name": "Weekly KPIs",
        "task_type": "weekly_kpi_report",
        "interval_minutes": 10080,
        "delivery_channels": ["telegram"],
        **overrides,
    }


async def _stored_task(db: AsyncSession, carrier: Client, chat_ids: list[str]):
    task = ScheduledTask(
        client_id=carrier.id,
        name="Weekly KPIs",
        task_type=ScheduledTaskType.weekly_kpi_report,
        interval_minutes=10080,
        delivery_channels=["telegram"],
        telegram_chat_ids=chat_ids,
    )
    await task.save(db)
    return task


class TestWrites:
    @pytest.mark.asyncio
    async def test_create_refuses_a_chat_the_carrier_has_not_connected(
        self, client: AsyncClient, db: AsyncSession, admin_user: User, admin_token: str
    ):
        carrier = await _make_carrier(db, "1239101")
        await _add_membership(db, admin_user, carrier)
        await _connect(db, carrier, MINE)

        response = await client.post(
            _url(carrier.id),
            headers={"Authorization": f"Bearer {admin_token}"},
            json=_body(telegram_chat_ids=[MINE, THEIRS]),
        )

        assert response.status_code == 422
        assert THEIRS in response.json()["detail"]
        rows = await db.exec(
            select(ScheduledTask).where(ScheduledTask.client_id == carrier.id)
        )
        assert rows.all() == []

    @pytest.mark.asyncio
    async def test_create_accepts_a_connected_chat(
        self, client: AsyncClient, db: AsyncSession, admin_user: User, admin_token: str
    ):
        carrier = await _make_carrier(db, "1239102")
        await _add_membership(db, admin_user, carrier)
        await _connect(db, carrier, MINE)

        response = await client.post(
            _url(carrier.id),
            headers={"Authorization": f"Bearer {admin_token}"},
            json=_body(telegram_chat_ids=[MINE]),
        )

        assert response.status_code == 201
        assert response.json()["telegram_chat_ids"] == [MINE]

    @pytest.mark.asyncio
    async def test_update_refuses_adding_an_unconnected_chat(
        self, client: AsyncClient, db: AsyncSession, admin_user: User, admin_token: str
    ):
        carrier = await _make_carrier(db, "1239103")
        await _add_membership(db, admin_user, carrier)
        await _connect(db, carrier, MINE)
        task = await _stored_task(db, carrier, [MINE])

        response = await client.patch(
            _url(carrier.id, str(task.id)),
            headers={"Authorization": f"Bearer {admin_token}"},
            json={"telegram_chat_ids": [MINE, THEIRS]},
        )

        assert response.status_code == 422

    @pytest.mark.asyncio
    async def test_update_resending_a_stale_stored_chat_still_saves(
        self, client: AsyncClient, db: AsyncSession, admin_user: User, admin_token: str
    ):
        """The form resends the stored list; an id stored before this check
        must not make a rename fail. Delivery drops it instead."""
        carrier = await _make_carrier(db, "1239104")
        await _add_membership(db, admin_user, carrier)
        task = await _stored_task(db, carrier, [THEIRS])

        response = await client.patch(
            _url(carrier.id, str(task.id)),
            headers={"Authorization": f"Bearer {admin_token}"},
            json={"name": "Renamed", "telegram_chat_ids": [THEIRS]},
        )

        assert response.status_code == 200
        assert response.json()["name"] == "Renamed"


class TestDelivery:
    @pytest.mark.asyncio
    async def test_runner_delivers_only_to_connected_chats_and_keeps_the_row(self):
        """Run through the real runner on an engine of its own: its SQLite
        fallback rolls back, which on the shared test session would unwind
        the fixtures too."""
        engine = create_async_engine(
            "sqlite+aiosqlite:///:memory:",
            connect_args={"check_same_thread": False},
            poolclass=StaticPool,
        )
        async with engine.begin() as conn:
            await conn.run_sync(SQLModel.metadata.create_all)

        async with AsyncSession(engine, expire_on_commit=False) as db:
            carrier = await _make_carrier(db, "1239110")
            await _connect(db, carrier, MINE)
            task = await _stored_task(db, carrier, [MINE, THEIRS])
            run = ScheduledTaskRun(
                scheduled_task_id=task.id,
                client_id=carrier.id,
                status=RunStatus.pending,
            )
            await run.save(db)
            await db.commit()
            task_id, run_id = task.id, run.id

        seen: list[list[str] | None] = []

        async def _capture(_db, delivered_task, _run, **_kwargs):
            seen.append(delivered_task.telegram_chat_ids)

        @asynccontextmanager
        async def _worker_session():
            async with AsyncSession(engine, expire_on_commit=False) as session:
                yield session

        handler = AsyncMock(return_value={"output_text": "ok", "output_data": None})
        with (
            patch("src.workers.tasks.automation_runner.get_async_db", _worker_session),
            patch(
                "src.workers.tasks.automation_runner.AUTOMATION_HANDLERS",
                {ScheduledTaskType.weekly_kpi_report: handler},
            ),
            patch(
                "fleetmule_core.services.tasks_service.deliver_output",
                new=AsyncMock(side_effect=_capture),
            ),
        ):
            from src.workers.tasks.automation_runner import _execute_automation_async

            await _execute_automation_async(task_id=task_id, run_id=run_id)

        try:
            assert seen == [[MINE]]
            # Filtered for the delivery only: the stored destinations are
            # unchanged, so a group reconnected later is reached again.
            async with AsyncSession(engine) as check:
                stored = await check.get(ScheduledTask, task_id)
                assert stored.telegram_chat_ids == [MINE, THEIRS]
        finally:
            await engine.dispose()

    @pytest.mark.asyncio
    async def test_the_cron_agent_runner_delivers_only_to_connected_chats(self):
        """The second runner that delivers output: ``agent_runner._deliver``
        drops an unconnected chat too, and leaves the stored row alone."""
        engine = create_async_engine(
            "sqlite+aiosqlite:///:memory:",
            connect_args={"check_same_thread": False},
            poolclass=StaticPool,
        )
        async with engine.begin() as conn:
            await conn.run_sync(SQLModel.metadata.create_all)

        seen: list[list[str] | None] = []

        async def _capture(_db, delivered_task, _run, **_kwargs):
            seen.append(delivered_task.telegram_chat_ids)

        try:
            async with AsyncSession(engine, expire_on_commit=False) as db:
                carrier = await _make_carrier(db, "1239111")
                await _connect(db, carrier, MINE)
                task = await _stored_task(db, carrier, [MINE, THEIRS])
                run = ScheduledTaskRun(
                    scheduled_task_id=task.id,
                    client_id=carrier.id,
                    status=RunStatus.success,
                )
                await run.save(db)
                task_id = task.id

                with patch(
                    "fleetmule_core.services.tasks_service.deliver_output",
                    new=AsyncMock(side_effect=_capture),
                ):
                    from src.workers.tasks.agent_runner import _deliver

                    await _deliver(db, task, run)

            assert seen == [[MINE]]
            async with AsyncSession(engine) as check:
                stored = await check.get(ScheduledTask, task_id)
                assert stored.telegram_chat_ids == [MINE, THEIRS]
        finally:
            await engine.dispose()
