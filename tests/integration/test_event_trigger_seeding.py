"""P4R-04: the shipped event triggers are seeded for every carrier.

They used to be seeded only from the settings PATCH, so most carriers had no
handler for their hiring events. The seeding now lives in
``seed_system_automations`` — the call site shared by carrier create, carrier
update, the admin route and the startup backfill.
"""

from unittest.mock import AsyncMock, MagicMock

import pytest
from fleetmule_core.models.carrier import Carrier
from fleetmule_core.models.scheduled_task import (
    ScheduledTask,
    ScheduledTaskStatus,
    ScheduledTaskType,
)
from fleetmule_core.services.agent_trigger_catalog import CATALOG
from httpx import AsyncClient
from sqlalchemy.ext.asyncio import AsyncSession
from sqlmodel import select

from src.bootstrap.data_seeder import ensure_system_automations_for_existing_carriers
from src.services import system_automations
from src.services.system_automations import (
    EVENT_TRIGGER_SEED_LOCK_NAMESPACE,
    seed_system_automations,
)
from src.workers.tasks.event_handlers import EVENT_HANDLERS


def _expected_keys() -> set[str]:
    """Every catalog row this deploy can run (LLM rows name no handler)."""
    return {
        e.key
        for e in CATALOG
        if not e.config.handler or e.config.handler in EVENT_HANDLERS
    }


async def _triggers(db: AsyncSession, client_id: int) -> list[ScheduledTask]:
    return list(
        (
            await db.exec(
                select(ScheduledTask).where(
                    ScheduledTask.client_id == client_id,
                    ScheduledTask.task_type == ScheduledTaskType.event_agent,
                    ScheduledTask.is_system.is_(True),
                )
            )
        ).all()
    )


async def _carrier(db: AsyncSession, usdot: str) -> Carrier:
    carrier = Carrier(
        name=f"Seed Co {usdot}",
        usdot_number=usdot,
        driver_count=0,
        vehicle_count=0,
    )
    await carrier.save(db)
    return carrier


class TestSeedingOnCarrierCreate:
    @pytest.mark.asyncio
    async def test_a_new_carrier_gets_every_runnable_catalog_row(
        self, client: AsyncClient, db: AsyncSession, admin_token: str
    ):
        resp = await client.post(
            "/api/v1/carriers/",
            headers={"Authorization": f"Bearer {admin_token}"},
            json={"name": "Fresh Fleet", "usdot_number": "7770001"},
        )
        assert resp.status_code == 201

        rows = await _triggers(db, resp.json()["id"])
        keys = {(r.config or {}).get("catalog_key") for r in rows}
        assert keys == _expected_keys()
        assert "readiness_recompute" in keys

    @pytest.mark.asyncio
    async def test_the_carrier_update_route_seeds_a_carrier_that_had_none(
        self, client: AsyncClient, db: AsyncSession, admin_token: str
    ):
        created = await client.post(
            "/api/v1/carriers/",
            headers={"Authorization": f"Bearer {admin_token}"},
            json={"name": "Old Fleet", "usdot_number": "7770002"},
        )
        carrier_id = created.json()["id"]
        for row in await _triggers(db, carrier_id):
            await db.delete(row)
        await db.flush()

        resp = await client.patch(
            f"/api/v1/carriers/{carrier_id}",
            headers={"Authorization": f"Bearer {admin_token}"},
            json={"name": "Old Fleet 2"},
        )
        assert resp.status_code == 200, resp.text

        keys = {
            (r.config or {}).get("catalog_key") for r in await _triggers(db, carrier_id)
        }
        assert keys == _expected_keys()


class TestStartupBackfill:
    @pytest.mark.asyncio
    async def test_it_seeds_a_carrier_that_had_none(self, db: AsyncSession):
        carrier = await _carrier(db, "7771001")
        assert await _triggers(db, carrier.id) == []

        await ensure_system_automations_for_existing_carriers(db)

        keys = {
            (r.config or {}).get("catalog_key") for r in await _triggers(db, carrier.id)
        }
        assert keys == _expected_keys()

    @pytest.mark.asyncio
    async def test_a_second_run_changes_nothing(self, db: AsyncSession):
        carrier = await _carrier(db, "7771002")
        await ensure_system_automations_for_existing_carriers(db)
        first = sorted(r.id for r in await _triggers(db, carrier.id))

        await ensure_system_automations_for_existing_carriers(db)

        assert sorted(r.id for r in await _triggers(db, carrier.id)) == first

    @pytest.mark.asyncio
    async def test_a_paused_row_stays_paused_and_a_resumed_one_stays_active(
        self, db: AsyncSession
    ):
        carrier = await _carrier(db, "7771003")
        await seed_system_automations(db, carrier.id)
        rows = {
            (r.config or {}).get("catalog_key"): r
            for r in await _triggers(db, carrier.id)
        }
        paused_before = {
            k for k, r in rows.items() if r.status == ScheduledTaskStatus.paused
        }
        assert paused_before, "the catalog ships a paused row, so this proves something"
        # A carrier pauses an active trigger by hand.
        victim = rows["readiness_recompute"]
        victim.status = ScheduledTaskStatus.paused
        await victim.save(db)

        await ensure_system_automations_for_existing_carriers(db)

        after = {
            (r.config or {}).get("catalog_key"): r
            for r in await _triggers(db, carrier.id)
        }
        assert after["readiness_recompute"].status == ScheduledTaskStatus.paused
        assert {
            k for k, r in after.items() if r.status == ScheduledTaskStatus.paused
        } == paused_before | {"readiness_recompute"}


class TestTheAdvisoryLock:
    @pytest.mark.asyncio
    async def test_sqlite_skips_the_lock(self, db: AsyncSession):
        carrier = await _carrier(db, "7772001")
        executed: list[str] = []
        real_execute = db.execute

        async def spy(statement, *a, **kw):
            executed.append(str(statement))
            return await real_execute(statement, *a, **kw)

        db.execute = spy  # type: ignore[method-assign]
        try:
            await seed_system_automations(db, carrier.id)
        finally:
            db.execute = real_execute  # type: ignore[method-assign]

        assert not any("pg_advisory_xact_lock" in s for s in executed)

    @pytest.mark.asyncio
    async def test_postgres_takes_a_transaction_lock_keyed_on_the_carrier(self):
        db = MagicMock()
        db.sync_session.get_bind.return_value.dialect.name = "postgresql"
        db.execute = AsyncMock()

        await system_automations._lock_event_trigger_seeding(db, 42)

        db.execute.assert_awaited_once()
        statement, params = db.execute.await_args.args
        assert "pg_advisory_xact_lock" in str(statement)
        assert params == {"ns": EVENT_TRIGGER_SEED_LOCK_NAMESPACE, "client_id": 42}


class TestTheOperatorScript:
    @pytest.mark.asyncio
    async def test_dry_run_reports_without_seeding_and_execute_seeds(
        self, db: AsyncSession
    ):
        from scripts.backfill_event_triggers import backfill

        carrier = await _carrier(db, "7773001")

        report = await backfill(db, client_id=carrier.id, execute=False)
        assert report == {carrier.id: _expected_keys()}
        assert await _triggers(db, carrier.id) == []

        await backfill(db, client_id=carrier.id, execute=True)
        keys = {
            (r.config or {}).get("catalog_key") for r in await _triggers(db, carrier.id)
        }
        assert keys == _expected_keys()
        assert await backfill(db, client_id=carrier.id, execute=False) == {}


class TestTriggerSeedingIsIsolated:
    """P4R-04 review: a failure seeding triggers must not cost the rest."""

    @pytest.mark.asyncio
    async def test_a_trigger_failure_keeps_the_other_system_automations(
        self, db: AsyncSession
    ):
        from unittest.mock import patch

        carrier = await _carrier(db, "7773001")

        async def boom(*args, **kwargs):
            # Writes something first, so a missing savepoint would leave it.
            db.add(
                ScheduledTask(
                    client_id=carrier.id,
                    name="half-written",
                    task_type=ScheduledTaskType.event_agent,
                    delivery_channels=[],
                    config={"catalog_key": "half"},
                    is_system=True,
                )
            )
            await db.flush()
            raise RuntimeError("catalog exploded")

        with patch(
            "fleetmule_core.services.agent_trigger_catalog.ensure_default_agent_triggers",
            new=boom,
        ):
            await seed_system_automations(db, carrier.id)  # does not raise

        others = (
            await db.exec(
                select(ScheduledTask).where(
                    ScheduledTask.client_id == carrier.id,
                    ScheduledTask.task_type != ScheduledTaskType.event_agent,
                )
            )
        ).all()
        assert others, "the carrier's other system automations were lost"
        assert await _triggers(db, carrier.id) == [], "the half-write survived"

    @pytest.mark.asyncio
    async def test_a_soft_deleted_carrier_gets_no_triggers(self, db: AsyncSession):
        from datetime import UTC, datetime

        carrier = await _carrier(db, "7773002")
        carrier.deleted_at = datetime.now(UTC)
        await carrier.save(db)

        await seed_system_automations(db, carrier.id)

        assert await _triggers(db, carrier.id) == []

    @pytest.mark.asyncio
    async def test_an_archived_carrier_gets_no_triggers_from_the_backfill(
        self, db: AsyncSession
    ):
        from datetime import UTC, datetime

        archived = await _carrier(db, "7773003")
        archived.deleted_at = archived.archived_at = datetime.now(UTC)
        await archived.save(db)
        live = await _carrier(db, "7773004")

        await ensure_system_automations_for_existing_carriers(db)

        assert await _triggers(db, archived.id) == []
        assert {
            (r.config or {}).get("catalog_key") for r in await _triggers(db, live.id)
        } == _expected_keys()
