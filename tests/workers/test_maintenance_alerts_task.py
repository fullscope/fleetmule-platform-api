"""The daily maintenance-alert sync: one carrier's failure costs only that
carrier, and a core pin without the sync makes the pass a logged no-op."""

from contextlib import asynccontextmanager
from types import SimpleNamespace
from unittest.mock import AsyncMock, patch

import pytest

from src.workers.tasks import maintenance_alerts


def _fake_db_factory(sessions: list):
    @asynccontextmanager
    async def _get_async_db():
        session = SimpleNamespace(commit=AsyncMock())
        sessions.append(session)
        yield session

    return _get_async_db


@pytest.mark.asyncio
async def test_one_carrier_failing_does_not_stop_the_others():
    sessions: list = []

    async def _sync(db, *, client_id):
        if client_id == 2:
            raise RuntimeError("boom")

    fake_service = SimpleNamespace(sync_maintenance_alerts=AsyncMock(side_effect=_sync))
    with (
        patch.object(
            maintenance_alerts, "_carrier_ids", AsyncMock(return_value=[1, 2, 3])
        ),
        patch.object(maintenance_alerts, "get_async_db", _fake_db_factory(sessions)),
        patch("fleetmule_core.services.fleet_service", fake_service),
        patch.dict(
            "sys.modules", {"fleetmule_core.services.fleet_service": fake_service}
        ),
    ):
        totals = await maintenance_alerts._async_sync()

    assert totals == {"synced": 2, "failed": 1}
    assert [s.commit.await_count for s in sessions] == [1, 0, 1]


@pytest.mark.asyncio
async def test_core_pin_without_the_sync_is_a_no_op():
    carrier_ids = AsyncMock(return_value=[1])
    fake_service = SimpleNamespace()  # no sync_maintenance_alerts
    with (
        patch.object(maintenance_alerts, "_carrier_ids", carrier_ids),
        patch("fleetmule_core.services.fleet_service", fake_service),
        patch.dict(
            "sys.modules", {"fleetmule_core.services.fleet_service": fake_service}
        ),
    ):
        totals = await maintenance_alerts._async_sync()

    assert totals["skipped"] == "core_pin"
    carrier_ids.assert_not_awaited()
