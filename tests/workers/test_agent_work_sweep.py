"""The daily sweep: who it considers, and what one bad carrier costs the rest."""

from datetime import UTC, datetime

import pytest
import pytest_asyncio
from fleetmule_core.models.carrier import Carrier as Client
from fleetmule_core.models.driver import Driver, DriverStatus
from fleetmule_core.models.task import Task, TaskStatus
from sqlalchemy.ext.asyncio import create_async_engine
from sqlmodel import SQLModel, select
from sqlmodel.ext.asyncio.session import AsyncSession

from src.services import agent_work
from src.workers.tasks import agent_work_sweep

ENABLED = {"assistant": {"agent_tasks_enabled": True}}
EVENTS_ONLY = {"assistant": {"event_agents_enabled": True}}


async def _carrier(db: AsyncSession, *, usdot: str, **overrides) -> Client:
    fields = {
        "name": "Sweep Carrier",
        "usdot_number": usdot,
        "driver_count": 0,
        "vehicle_count": 0,
        "settings": ENABLED,
    }
    fields.update(overrides)
    carrier = Client(**fields)
    await carrier.save(db)
    return carrier


async def _candidate(db: AsyncSession, carrier_id: int) -> Driver:
    candidate = Driver(
        client_id=carrier_id,
        first_name="Dana",
        last_name="Reyes",
        status=DriverStatus.lead,
    )
    await candidate.save(db)
    return candidate


async def _tasks_for(db: AsyncSession, carrier_id: int) -> list[Task]:
    result = await db.exec(select(Task).where(Task.client_id == carrier_id))
    return list(result.all())


class TestSweepScope:
    @pytest.mark.asyncio
    async def test_a_soft_deleted_carrier_is_skipped(self, db: AsyncSession):
        """Its people still exist, so nothing else would exclude it.

        Without this the sweep creates and assigns work for a carrier somebody
        deleted — the same reason the scheduler filters on ``deleted_at``.
        """
        live = await _carrier(db, usdot="SW100001")
        deleted = await _carrier(db, usdot="SW100002", deleted_at=datetime.now(UTC))
        await _candidate(db, live.id)
        await _candidate(db, deleted.id)

        await agent_work_sweep.sweep_carriers(db)

        assert await _tasks_for(db, deleted.id) == []
        # ...and the live carrier alongside it was still swept.
        assert await _tasks_for(db, live.id) != []

    @pytest.mark.asyncio
    async def test_a_carrier_that_has_not_opted_in_gets_nothing(self, db: AsyncSession):
        off = await _carrier(db, usdot="SW100003", settings=None)
        await _candidate(db, off.id)

        await agent_work_sweep.sweep_carriers(db)

        assert await _tasks_for(db, off.id) == []


class TestSyncOneCarrier:
    """The fast path the post-save hook takes."""

    @pytest.mark.asyncio
    async def test_it_reconciles_the_named_carrier(self, db: AsyncSession):
        carrier = await _carrier(db, usdot="SW100010")
        await _candidate(db, carrier.id)

        await agent_work_sweep.sync_one_carrier(db, carrier.id)

        assert await _tasks_for(db, carrier.id) != []

    @pytest.mark.asyncio
    async def test_a_soft_deleted_carrier_is_skipped_here_too(self, db: AsyncSession):
        """The hook fires on any driver edit, including one on a deleted carrier."""
        carrier = await _carrier(db, usdot="SW100011", deleted_at=datetime.now(UTC))
        await _candidate(db, carrier.id)

        await agent_work_sweep.sync_one_carrier(db, carrier.id)

        assert await _tasks_for(db, carrier.id) == []

    @pytest.mark.asyncio
    async def test_an_unknown_carrier_is_a_no_op(self, db: AsyncSession):
        """A queued job can outlive the row it names."""
        await agent_work_sweep.sync_one_carrier(db, 987_654)


class TestSweepResilience:
    """One carrier's bad data must not cost the rest their sweep.

    This uses its own engine rather than the shared ``db`` fixture. That
    fixture keeps everything in one uncommitted transaction, and the recovery
    under test *rolls back* — which would discard the carriers the test just
    created and make the sweep look like it stopped early. Real commits are
    what production has, and the only way the assertion means anything.
    """

    @pytest_asyncio.fixture()
    async def committed_db(self):
        engine = create_async_engine(
            "sqlite+aiosqlite:///:memory:", connect_args={"check_same_thread": False}
        )
        async with engine.begin() as conn:
            await conn.run_sync(SQLModel.metadata.create_all)
        async with AsyncSession(engine, expire_on_commit=False) as session:
            yield session
        await engine.dispose()

    @pytest.mark.asyncio
    async def test_one_carriers_failure_does_not_stop_the_rest(
        self, committed_db: AsyncSession, monkeypatch: pytest.MonkeyPatch
    ):
        from src.services import agent_work

        first = await _carrier(committed_db, usdot="SW100004")
        second = await _carrier(committed_db, usdot="SW100005")
        await _candidate(committed_db, first.id)
        await _candidate(committed_db, second.id)
        first_id, second_id = first.id, second.id

        real = agent_work.sync_blocked_candidate_tasks
        seen: list[int] = []

        async def explode_for_first(db_arg, *, carrier, **kwargs):
            seen.append(carrier.id)
            if carrier.id == first_id:
                raise RuntimeError("bad data for this carrier")
            return await real(db_arg, carrier=carrier, **kwargs)

        monkeypatch.setattr(
            agent_work, "sync_blocked_candidate_tasks", explode_for_first
        )

        totals = await agent_work_sweep.sweep_carriers(committed_db)

        # It reached the second carrier and did its work there.
        assert seen == [first_id, second_id]
        assert totals["created"] >= 1
        assert await _tasks_for(committed_db, second_id) != []
        assert await _tasks_for(committed_db, first_id) == []


class TestCandidatesWhoLeaveThePipeline:
    """The tasks nothing else was closing.

    ``hiring_service.list_for_client`` returns only non-archived candidates in
    a hiring stage, so a hired or archived person stops being returned — and a
    close pass that only considers the candidates it evaluated can never reach
    their tasks again. What is left is assigned, permanently open work about
    somebody nobody is hiring, which is the failure this module exists to
    prevent rather than create.
    """

    @staticmethod
    async def _blocked(db: AsyncSession, carrier_id: int) -> Driver:
        """A candidate with at least one carrier-owned blocked reason."""
        candidate = await _candidate(db, carrier_id)
        await agent_work_sweep.sync_one_carrier(db, carrier_id)
        assert await _tasks_for(db, carrier_id), "fixture must produce work to close"
        return candidate

    @pytest.mark.asyncio
    async def test_the_sweep_closes_work_for_a_hired_candidate(self, db: AsyncSession):
        carrier = await _carrier(db, usdot="SW100020")
        candidate = await self._blocked(db, carrier.id)

        candidate.status = DriverStatus.active
        await candidate.save(db)
        await agent_work_sweep.sync_one_carrier(db, carrier.id)

        assert all(
            t.status == TaskStatus.done for t in await _tasks_for(db, carrier.id)
        )

    @pytest.mark.asyncio
    async def test_the_sweep_closes_work_for_an_archived_candidate(
        self, db: AsyncSession
    ):
        carrier = await _carrier(db, usdot="SW100021")
        candidate = await self._blocked(db, carrier.id)

        candidate.status = DriverStatus.archived
        await candidate.save(db)
        await agent_work_sweep.sync_one_carrier(db, carrier.id)

        assert all(
            t.status == TaskStatus.done for t in await _tasks_for(db, carrier.id)
        )

    @pytest.mark.asyncio
    async def test_it_closes_them_even_when_the_pipeline_empties(
        self, db: AsyncSession
    ):
        """The extreme case, and the one an early return used to swallow.

        When the departing candidate was the carrier's only one, the sweep has
        nothing left to evaluate — and returning there skips the close pass
        that is now the whole reason for getting this far.
        """
        carrier = await _carrier(db, usdot="SW100022")
        candidate = await self._blocked(db, carrier.id)

        candidate.status = DriverStatus.archived
        await candidate.save(db)
        await agent_work_sweep.sync_one_carrier(db, carrier.id)

        assert all(
            t.status == TaskStatus.done for t in await _tasks_for(db, carrier.id)
        )

    @pytest.mark.asyncio
    async def test_the_post_save_hook_closes_them_immediately(self, db: AsyncSession):
        """The timely half: archiving is itself a driver edit, so the hook runs.

        Waiting for the next morning's sweep would leave the recruiter looking
        at work for somebody they just archived.
        """
        carrier = await _carrier(db, usdot="SW100023")
        candidate = await self._blocked(db, carrier.id)

        candidate.status = DriverStatus.archived
        await candidate.save(db)
        await agent_work_sweep.sync_one_carrier(db, carrier.id, driver_id=candidate.id)

        assert all(
            t.status == TaskStatus.done for t in await _tasks_for(db, carrier.id)
        )

    @pytest.mark.asyncio
    async def test_the_hook_does_not_re_create_work_for_a_departed_candidate(
        self, db: AsyncSession
    ):
        """A single-candidate reconcile bypasses the pipeline query.

        Handing the archived driver to ``sync_blocked_candidate_tasks`` as a
        candidate would evaluate them and open the very tasks their departure
        should retire — so the hook has to ask whether they are still in the
        pipeline before treating them as one.
        """
        carrier = await _carrier(db, usdot="SW100024")
        candidate = await self._blocked(db, carrier.id)
        for task in await _tasks_for(db, carrier.id):
            task.status = TaskStatus.done
            await task.save(db)

        candidate.status = DriverStatus.archived
        await candidate.save(db)
        await agent_work_sweep.sync_one_carrier(db, carrier.id, driver_id=candidate.id)

        assert all(
            t.status == TaskStatus.done for t in await _tasks_for(db, carrier.id)
        )

    @pytest.mark.asyncio
    async def test_a_single_candidate_run_leaves_everybody_elses_work_alone(
        self, db: AsyncSession
    ):
        """The guard the widened close scope must not repeal.

        A hook firing for one candidate has looked at one candidate; closing on
        that basis would retire the rest of the carrier's work for no reason.
        """
        carrier = await _carrier(db, usdot="SW100025")
        stays = await self._blocked(db, carrier.id)
        leaves = await _candidate(db, carrier.id)
        await agent_work_sweep.sync_one_carrier(db, carrier.id)

        leaves.status = DriverStatus.archived
        await leaves.save(db)
        await agent_work_sweep.sync_one_carrier(db, carrier.id, driver_id=leaves.id)

        others = [
            t
            for t in await _tasks_for(db, carrier.id)
            if t.linked_entity_id == stays.id
        ]
        assert others and all(t.status != TaskStatus.done for t in others)


class TestHandlerWorkWithAgentTasksOff:
    """ISSUE-06, through the two entry points a carrier actually hits."""

    @staticmethod
    async def _stalled(db: AsyncSession, carrier_id: int) -> tuple[Driver, Task]:
        from fleetmule_core.services import agent_task_service

        candidate = await _candidate(db, carrier_id)
        task, _ = await agent_task_service.create_or_touch(
            db,
            client_id=carrier_id,
            dedup_key=agent_work.stall_key(
                candidate.id, "application", datetime.now(UTC)
            ),
            title="Reach out to Dana Reyes",
            description="",
            module="hiring",
            linked_entity_type="driver",
            linked_entity_id=candidate.id,
        )
        return candidate, task

    @pytest.mark.asyncio
    async def test_the_post_save_hook_closes_it_once_the_step_moves(
        self, db: AsyncSession
    ):
        carrier = await _carrier(db, usdot="SW100030", settings=EVENTS_ONLY)
        candidate, task = await self._stalled(db, carrier.id)

        await agent_work_sweep.sync_one_carrier(db, carrier.id, driver_id=candidate.id)
        await db.refresh(task)
        assert task.status != TaskStatus.done

        candidate.license_number = "D1234567"
        candidate.license_state = "IL"
        candidate.date_of_birth = datetime(1990, 4, 2).date()
        await candidate.save(db)
        await agent_work_sweep.sync_one_carrier(db, carrier.id, driver_id=candidate.id)

        await db.refresh(task)
        assert task.status == TaskStatus.done

    @pytest.mark.asyncio
    async def test_the_daily_sweep_closes_it_too(self, db: AsyncSession):
        carrier = await _carrier(db, usdot="SW100031", settings=EVENTS_ONLY)
        candidate, task = await self._stalled(db, carrier.id)

        candidate.license_number = "D1234567"
        candidate.license_state = "IL"
        candidate.date_of_birth = datetime(1990, 4, 2).date()
        await candidate.save(db)
        await agent_work_sweep.sweep_carriers(db)

        await db.refresh(task)
        assert task.status == TaskStatus.done

    @pytest.mark.asyncio
    async def test_a_departed_candidates_reach_out_task_closes_at_once(
        self, db: AsyncSession
    ):
        carrier = await _carrier(db, usdot="SW100032", settings=EVENTS_ONLY)
        candidate, task = await self._stalled(db, carrier.id)

        candidate.status = DriverStatus.archived
        await candidate.save(db)
        await agent_work_sweep.sync_one_carrier(db, carrier.id, driver_id=candidate.id)

        await db.refresh(task)
        assert task.status == TaskStatus.done
