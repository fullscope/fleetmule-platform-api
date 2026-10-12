"""Who a headless run acts as, and the three cases where that must not change.

A ``cron_agent`` run has always acted as the automation's *creator*, so an
owner who saved an automation in March was lending Molly owner-level authority
unattended and indefinitely. This is the switch away from that — and the switch
has to arrive **per carrier**, alongside the policy that grants Molly the
``molly_agent`` role, not with the release. Flipping it globally would leave her
acting with no permissions at all on every carrier that has not opted in, which
is every carrier on merge day.

Driven against a real session rather than a mock, deliberately: a mocked double
that answers the resolver's query with the wrong shape makes it raise, and a
test expecting "no Molly" would then be measuring the failure path instead.
Only a real query tells a working resolver from a broken one.

The event-driven runner makes the same switch from the same resolver;
``tests/workers/test_event_runners.py`` drives that one.

Skipped until the pinned ``fleetmule-core`` carries the identity service.
"""

from contextlib import asynccontextmanager
from unittest.mock import AsyncMock, MagicMock, patch

import pytest

pytest.importorskip(
    "fleetmule_core.services.agent_identity_service",
    reason="fleetmule-core pin predates Molly's service identity",
)

from fleetmule_agents import NeedsHuman  # noqa: E402
from fleetmule_agents.unattended import Done as DoneOutcome  # noqa: E402
from fleetmule_core.models.carrier import Carrier as Client  # noqa: E402
from fleetmule_core.models.user import User  # noqa: E402
from fleetmule_core.services.agent_identity_service import (  # noqa: E402
    ensure_molly_membership,
)
from sqlalchemy.ext.asyncio import AsyncSession  # noqa: E402

from src.workers.headless_run import (  # noqa: E402
    MollyActorUnresolved,
    resolve_molly_actor,
)
from tests.conftest import give_carrier_access  # noqa: E402
from tests.workers.unattended_stub import (  # noqa: E402
    REPORT,
    fake_molly,
    request_of,
    turn_done,
    turn_failed,
)


async def _carrier(db: AsyncSession, *, usdot: str) -> Client:
    carrier = Client(
        name="Runner Carrier", usdot_number=usdot, driver_count=0, vehicle_count=0
    )
    await carrier.save(db)
    return carrier


@asynccontextmanager
async def _session(db):
    """Hand the runner the test's own session instead of opening its own."""
    yield db


async def _drive_run(db, *, task_id: int, run_id: int, end=None):
    """Drive a real ``cron_agent`` run and return the ``Molly`` double.

    Only Molly's one ``run_unattended`` call, the credit check and the delivery
    are stubbed. Everything that decides *identity* - the creator preflight, the
    membership lookup, the resolver - runs against the real session, which is
    the point: a mocked session answers the resolver's query with a Mock, the
    resolver raises on it, and the run fails for a reason that has nothing to do
    with the carrier.
    """
    molly = fake_molly(end if end is not None else turn_done())

    # The runner takes a ``SELECT ... FOR UPDATE`` lock on the run row and
    # falls back to a plain read on engines that cannot - SQLite - rolling
    # back first so a failed statement does not poison the transaction. Here
    # that rollback would discard the fixture's own rows, and the run would
    # abort on "missing records" before it ever built any deps. Neutralised
    # for the duration: the lock is not what this test is about, and the guard
    # after the block is what stops a silently-aborted run passing anyway.
    original_rollback = db.rollback
    db.rollback = AsyncMock()

    with (
        patch(
            "src.workers.tasks.agent_runner.get_async_db",
            return_value=_session(db),
        ),
        patch("src.workers.tasks.agent_runner.ensure_worker_agents_configured"),
        patch(
            "fleetmule_core.services.usage.usage_service.check_credit_limit",
            new_callable=AsyncMock,
            return_value=(True, 0, 500_000),
        ),
        patch(
            "src.workers.tasks.agent_runner.get_unattended_molly", return_value=molly
        ),
        patch(
            "fleetmule_core.services.tasks_service.deliver_output",
            new_callable=AsyncMock,
        ),
    ):
        from src.workers.tasks.agent_runner import _execute_cron_agent_async

        try:
            await _execute_cron_agent_async(task_id=task_id, run_id=run_id)
        finally:
            db.rollback = original_rollback

    return molly


async def _run_and_capture_deps(db, *, task_id: int, run_id: int):
    """The deps a real run built, asserting it got far enough to build them."""
    molly = await _drive_run(db, task_id=task_id, run_id=run_id)
    return request_of(molly).deps


class TestResolveMollyActor:
    @pytest.mark.asyncio
    async def test_no_service_user_keeps_the_creator(self, db: AsyncSession):
        """The state of every carrier the day this deploys."""
        carrier = await _carrier(db, usdot="MI100001")

        assert await resolve_molly_actor(db, carrier.id) is None

    @pytest.mark.asyncio
    async def test_a_carrier_that_has_not_opted_in_keeps_the_creator(
        self, db: AsyncSession
    ):
        """She exists — another carrier enabled the policy — but not here.

        This is the case that would break every automation if the switch were
        global: acting as Molly on a carrier where she holds no ``molly_agent``
        row gives her no permissions at all, so every tool call 403s.
        """
        enabled = await _carrier(db, usdot="MI100002")
        not_enabled = await _carrier(db, usdot="MI100003")
        await ensure_molly_membership(db, enabled.id)

        assert await resolve_molly_actor(db, not_enabled.id) is None

    @pytest.mark.asyncio
    async def test_a_membership_under_another_role_does_not_select_molly(
        self, db: AsyncSession
    ):
        """Only the role the identity service grants makes her the actor.

        Both invite routes refuse her address, but a membership row can still
        be written by hand. Presence on the carrier is not the same fact as
        "this carrier enabled the policy".
        """
        from fleetmule_core.models.carrier_role import CarrierRole
        from fleetmule_core.models.user_carrier_role import UserCarrierRole
        from sqlmodel import select

        enabled = await _carrier(db, usdot="MI100006")
        other = await _carrier(db, usdot="MI100007")
        molly = await ensure_molly_membership(db, enabled.id)
        viewer = (
            await db.exec(
                select(CarrierRole).where(
                    CarrierRole.name == "viewer", CarrierRole.carrier_id.is_(None)
                )
            )
        ).first()
        await UserCarrierRole(
            user_id=molly.id, carrier_id=other.id, carrier_role_id=viewer.id
        ).save(db)

        assert await resolve_molly_actor(db, other.id) is None

    @pytest.mark.asyncio
    async def test_an_opted_in_carrier_acts_as_molly(self, db: AsyncSession):
        """The exempt side of the guard — it must not refuse everybody."""
        carrier = await _carrier(db, usdot="MI100004")
        molly = await ensure_molly_membership(db, carrier.id)

        actor = await resolve_molly_actor(db, carrier.id)

        assert actor is not None
        assert actor.id == molly.id
        assert actor.is_service is True

    @pytest.mark.asyncio
    async def test_a_lookup_failure_refuses_rather_than_keep_the_creator(
        self, db: AsyncSession, monkeypatch
    ):
        """ "Could not tell" is not "has not opted in".

        Answering with the creator here widens authority on exactly the carrier
        that enabled the policy to narrow it, silently, for as long as the
        failure lasts — so the resolver raises instead of returning ``None``.
        """
        carrier = await _carrier(db, usdot="MI100005")
        await ensure_molly_membership(db, carrier.id)

        async def _boom(*_args, **_kwargs):
            raise RuntimeError("the database went away")

        monkeypatch.setattr(
            "fleetmule_core.services.agent_identity_service.get_molly_user", _boom
        )

        with pytest.raises(MollyActorUnresolved):
            await resolve_molly_actor(db, carrier.id)


class TestTheIdentityActuallyReachesTheAgent:
    """``deps.user`` alone would move the label and leave the authority.

    ``external_user_id`` is what the Tier-2 REST tools send back to the API and
    what the bot-auth middleware turns into the JWT every permission check then
    reads. A change that set one and not the other would pass a test asserting
    ``deps.user`` and change nothing about what Molly may do — so both halves
    are asserted, off a real run rather than off deps this test built itself.
    """

    @pytest.mark.asyncio
    async def test_an_opted_in_carrier_runs_as_molly_for_the_creator(
        self, db: AsyncSession
    ):
        from fleetmule_core.models.scheduled_task import (
            ScheduledTask,
            ScheduledTaskRun,
            ScheduledTaskType,
            ScheduleType,
        )

        carrier = await _carrier(db, usdot="MI200001")
        creator = User(email="owner@runner.test", first_name="Owner", is_active=True)
        await creator.save(db)
        await give_carrier_access(db, creator, carrier)
        molly = await ensure_molly_membership(db, carrier.id)

        task = ScheduledTask(
            client_id=carrier.id,
            created_by=creator.id,
            name="Nightly driver summary",
            task_type=ScheduledTaskType.cron_agent,
            schedule_type=ScheduleType.interval,
            interval_minutes=1440,
            agent_prompt="Summarise driver status",
            delivery_channels=["in_app"],
        )
        await task.save(db)
        run = ScheduledTaskRun(scheduled_task_id=task.id, client_id=carrier.id)
        await run.save(db)

        deps = await _run_and_capture_deps(db, task_id=task.id, run_id=run.id)

        assert deps.user.id == molly.id
        assert deps.external_user_id == str(molly.id)
        assert deps.external_user_id != str(creator.id)
        # The creator is intent, not authority — still recorded, so the
        # activity log can say whose automation this was.
        assert deps.metadata["requested_by_user_id"] == creator.id

    @pytest.mark.asyncio
    async def test_a_carrier_that_has_not_opted_in_still_runs_as_the_creator(
        self, db: AsyncSession
    ):
        """The regression that would break every automation on merge day."""
        from fleetmule_core.models.scheduled_task import (
            ScheduledTask,
            ScheduledTaskRun,
            ScheduledTaskType,
            ScheduleType,
        )

        carrier = await _carrier(db, usdot="MI200002")
        creator = User(email="owner2@runner.test", first_name="Owner", is_active=True)
        await creator.save(db)
        await give_carrier_access(db, creator, carrier)

        task = ScheduledTask(
            client_id=carrier.id,
            created_by=creator.id,
            name="Nightly driver summary",
            task_type=ScheduledTaskType.cron_agent,
            schedule_type=ScheduleType.interval,
            interval_minutes=1440,
            agent_prompt="Summarise driver status",
            delivery_channels=["in_app"],
        )
        await task.save(db)
        run = ScheduledTaskRun(scheduled_task_id=task.id, client_id=carrier.id)
        await run.save(db)

        deps = await _run_and_capture_deps(db, task_id=task.id, run_id=run.id)

        assert deps.user.id == creator.id
        assert deps.external_user_id == str(creator.id)
        assert deps.metadata["requested_by_user_id"] is None

    @pytest.mark.asyncio
    async def test_a_failed_identity_lookup_fails_the_run_and_never_runs_it(
        self, db: AsyncSession, monkeypatch
    ):
        """The refusal reaches the run row, and no identity is ever handed on.

        A resolver that raised into a runner which then carried on as the
        creator would be the old fallback with extra steps — so this drives the
        whole run and checks both halves: failed, and the orchestrator untouched.
        """
        from fleetmule_core.models.scheduled_task import (
            ScheduledTask,
            ScheduledTaskRun,
            ScheduledTaskType,
            ScheduleType,
        )

        carrier = await _carrier(db, usdot="MI200003")
        creator = User(email="owner3@runner.test", first_name="Owner", is_active=True)
        await creator.save(db)
        await give_carrier_access(db, creator, carrier)
        await ensure_molly_membership(db, carrier.id)

        task = ScheduledTask(
            client_id=carrier.id,
            created_by=creator.id,
            name="Nightly driver summary",
            task_type=ScheduledTaskType.cron_agent,
            schedule_type=ScheduleType.interval,
            interval_minutes=1440,
            agent_prompt="Summarise driver status",
            delivery_channels=["in_app"],
        )
        await task.save(db)
        run = ScheduledTaskRun(scheduled_task_id=task.id, client_id=carrier.id)
        await run.save(db)

        async def _boom(*_args, **_kwargs):
            raise RuntimeError("the database went away")

        monkeypatch.setattr(
            "fleetmule_core.services.agent_identity_service.get_molly_user", _boom
        )

        molly_double = await _drive_run(db, task_id=task.id, run_id=run.id)

        molly_double.run_unattended.assert_not_awaited()
        await db.refresh(run)
        assert str(getattr(run.status, "value", run.status)) == "failed"
        assert "which identity this run acts as" in (run.error_message or "")


class TestARunThatHitsItsBudget:
    @pytest.mark.asyncio
    async def test_a_cron_run_stopped_at_budget_is_delivered_not_failed(
        self, db: AsyncSession
    ):
        from fleetmule_core.models.scheduled_task import (
            RunStatus,
            ScheduledTask,
            ScheduledTaskRun,
            ScheduledTaskType,
            ScheduleType,
        )

        carrier = await _carrier(db, usdot="MI200077")
        creator = User(email="owner@budget.test", first_name="Owner", is_active=True)
        await creator.save(db)
        await give_carrier_access(db, creator, carrier)
        task = ScheduledTask(
            client_id=carrier.id,
            created_by=creator.id,
            name="Nightly driver summary",
            task_type=ScheduledTaskType.cron_agent,
            schedule_type=ScheduleType.interval,
            interval_minutes=1440,
            agent_prompt="Summarise driver status",
            delivery_channels=["in_app"],
        )
        await task.save(db)
        run = ScheduledTaskRun(scheduled_task_id=task.id, client_id=carrier.id)
        await run.save(db)

        await _drive_run(
            db,
            task_id=task.id,
            run_id=run.id,
            end=turn_done(
                DoneOutcome(report="Stopped at budget: partial report follows."),
                stopped_at_budget=True,
            ),
        )

        await db.refresh(run)
        assert run.status is RunStatus.success
        assert run.output_text.startswith("Stopped at budget")
        assert run.output_data["stopped_at_budget"] is True
        assert run.output_data["outcome"] == "done"


async def _cron_task(db: AsyncSession, *, usdot: str, agent_tasks: bool = False):
    """A carrier, its owner-creator and a due ``cron_agent`` run."""
    from fleetmule_core.models.scheduled_task import (
        ScheduledTask,
        ScheduledTaskRun,
        ScheduledTaskType,
        ScheduleType,
    )

    carrier = await _carrier(db, usdot=usdot)
    if agent_tasks:
        carrier.settings = {"assistant": {"agent_tasks_enabled": True}}
        await carrier.save(db)
    creator = User(email=f"owner@{usdot}.test", first_name="Owner", is_active=True)
    await creator.save(db)
    await give_carrier_access(db, creator, carrier)
    task = ScheduledTask(
        client_id=carrier.id,
        created_by=creator.id,
        name="Nightly driver summary",
        task_type=ScheduledTaskType.cron_agent,
        schedule_type=ScheduleType.interval,
        interval_minutes=1440,
        agent_prompt="Summarise driver status",
        delivery_channels=["in_app"],
    )
    await task.save(db)
    run = ScheduledTaskRun(scheduled_task_id=task.id, client_id=carrier.id)
    await run.save(db)
    return carrier, creator, task, run


class TestCronRunnerSmoke:
    """The three ways a scheduled run ends, through the real run row.

    Only ``Molly.run_unattended`` is stubbed (CS-20): the preflight, the run
    row, the owned task and the failure path are the runner's own.
    """

    @pytest.mark.asyncio
    async def test_done_records_the_report_and_succeeds(self, db: AsyncSession):
        from fleetmule_core.models.scheduled_task import RunStatus

        _carrier_row, _creator, task, run = await _cron_task(db, usdot="MI200101")

        molly = await _drive_run(
            db, task_id=task.id, run_id=run.id, end=turn_done(output_tokens=7)
        )

        molly.run_unattended.assert_awaited_once()
        await db.refresh(run)
        assert run.status is RunStatus.success
        assert run.output_text == REPORT
        assert run.output_data["outcome"] == "done"
        assert run.output_tokens == 7
        assert run.finished_at is not None

    @pytest.mark.asyncio
    async def test_needs_human_creates_an_owned_task(self, db: AsyncSession):
        from fleetmule_core.models.scheduled_task import RunStatus
        from fleetmule_core.models.task import Task

        _carrier_row, creator, task, run = await _cron_task(
            db, usdot="MI200102", agent_tasks=True
        )
        outcome = NeedsHuman(
            question="Which contact should get the renewal notice?",
            why="Two people are on file and the records disagree.",
            entity_type="driver",
            entity_id=3,
        )

        await _drive_run(db, task_id=task.id, run_id=run.id, end=turn_done(outcome))

        await db.refresh(run)
        assert run.status is RunStatus.success
        assert run.output_data["outcome"] == "needs_human"
        opened = await db.get(Task, run.output_data["task_id"])
        assert opened is not None
        assert opened.ai_dedup_key == f"molly_ask:{task.id}:driver:3"
        assert opened.assignee_ids == [creator.id]
        assert "Which contact" in run.output_text

    @pytest.mark.asyncio
    async def test_failed_fails_the_run_with_the_tag_and_detail(self, db: AsyncSession):
        from fleetmule_core.models.scheduled_task import RunStatus

        _carrier_row, _creator, task, run = await _cron_task(db, usdot="MI200103")

        await _drive_run(
            db,
            task_id=task.id,
            run_id=run.id,
            end=turn_failed("model_error", "provider fell over"),
        )

        await db.refresh(run)
        assert run.status is RunStatus.failed
        assert run.error_message == "model_error: provider fell over"
        assert run.output_text is None
