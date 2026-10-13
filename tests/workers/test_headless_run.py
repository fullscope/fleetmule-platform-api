"""What every unattended Molly run needs, whoever started it.

Two callers: ``agent_runner`` on a schedule and ``event_agent_runner`` on a
domain event. They differ on *when* a run happens and on nothing else that
matters, so the answers to "may this run", "whose access does it use" and
"is this output worth recording" live here and are tested here.

Running the model is not here (CS-20): that is one ``Molly.run_unattended`` call,
tested through each runner.

asyncio_mode = "auto" — bare ``async def test_*`` needs no decorator.
"""

from __future__ import annotations

import contextlib
import itertools
from datetime import UTC, datetime, timedelta
from unittest.mock import AsyncMock, MagicMock, patch

import pytest
from fleetmule_agents import NeedsHuman
from fleetmule_core.models.carrier import Carrier
from fleetmule_core.models.carrier_role import CarrierRole
from fleetmule_core.models.scheduled_task import (
    ScheduledTask,
    ScheduledTaskStatus,
    ScheduledTaskType,
)
from fleetmule_core.models.user import User, UserRole
from fleetmule_core.models.user_carrier_role import UserCarrierRole
from pydantic_ai import Agent
from pydantic_ai.messages import ModelMessage, ModelResponse, ToolCallPart
from pydantic_ai.models.function import FunctionModel
from pydantic_ai.usage import RunUsage
from sqlmodel import col, select
from sqlmodel.ext.asyncio.session import AsyncSession

from src.workers.headless_outcome import open_question_task
from src.workers.headless_run import (
    HeadlessPreflightError,
    build_headless_deps,
    preflight_headless_run,
    resolve_system_run_identity,
)
from tests.conftest import requires_event_agents

_seq = itertools.count(55_000_001)


async def _carrier(db: AsyncSession) -> Carrier:
    carrier = Carrier(
        name="Headless LLC",
        usdot_number=str(next(_seq)),
        driver_count=0,
        vehicle_count=0,
    )
    await carrier.save(db)
    return carrier


async def _user(db: AsyncSession, *, active: bool = True) -> User:
    user = User(
        email=f"h{next(_seq)}@example.com",
        hashed_password="x",
        first_name="Hal",
        last_name="Headless",
        role=UserRole.manager,
        is_active=active,
    )
    await user.save(db)
    return user


async def _member(db: AsyncSession, carrier: Carrier, user: User, role="carrier_owner"):
    row = (
        await db.exec(select(CarrierRole).where(col(CarrierRole.name) == role))
    ).first()
    if row is None:
        row = CarrierRole(name=role, description=role)
        await row.save(db)
    await UserCarrierRole(
        user_id=user.id, carrier_id=carrier.id, carrier_role_id=row.id
    ).save(db)


async def _task(
    db: AsyncSession, carrier: Carrier, *, created_by=None
) -> ScheduledTask:
    task = ScheduledTask(
        client_id=carrier.id,
        name="t",
        task_type=ScheduledTaskType.event_agent,
        status=ScheduledTaskStatus.active,
        created_by=created_by,
        config={},
    )
    await task.save(db)
    return task


class TestQuestionTask:
    async def _ready(self, db: AsyncSession):
        carrier = await _carrier(db)
        carrier.settings = {"assistant": {"agent_tasks_enabled": True}}
        await carrier.save(db)
        task = await _task(db, carrier)
        return carrier, task

    async def test_the_question_becomes_a_task_for_the_suggested_role(
        self, db: AsyncSession
    ):
        from fleetmule_core.models.task import Task

        carrier, task = await self._ready(db)
        ops = await _user(db)
        await _member(db, carrier, ops, role="driver_ops")
        owner = await _user(db)
        await _member(db, carrier, owner)

        task_id = await open_question_task(
            db,
            outcome=NeedsHuman(
                question="Who renews?",
                why="Unclear.",
                suggested_assignee_role="driver_ops",
                entity_type="driver",
                entity_id=4,
            ),
            client_id=carrier.id,
            automation_id=task.id,
            run_id=1,
            source="test",
        )

        row = await db.get(Task, task_id)
        assert row.assignee_ids == [ops.id]
        assert row.linked_entity_type == "driver" and row.linked_entity_id == 4
        assert row.ai_dedup_key == f"molly_ask:{task.id}:driver:4"

    async def test_without_a_role_holder_it_falls_back_to_the_owner(
        self, db: AsyncSession
    ):
        from fleetmule_core.models.task import Task

        carrier, task = await self._ready(db)
        owner = await _user(db)
        await _member(db, carrier, owner)

        task_id = await open_question_task(
            db,
            outcome=NeedsHuman(
                question="Who?", why="Unclear.", suggested_assignee_role="recruiter"
            ),
            client_id=carrier.id,
            automation_id=task.id,
            run_id=1,
            source="test",
        )

        assert (await db.get(Task, task_id)).assignee_ids == [owner.id]

    async def test_with_nobody_at_all_it_is_unassigned_and_names_the_role(
        self, db: AsyncSession
    ):
        from fleetmule_core.models.task import Task

        carrier, task = await self._ready(db)

        task_id = await open_question_task(
            db,
            outcome=NeedsHuman(
                question="Who?", why="Unclear.", suggested_assignee_role="recruiter"
            ),
            client_id=carrier.id,
            automation_id=task.id,
            run_id=1,
            source="test",
        )

        row = await db.get(Task, task_id)
        assert row.assignee_ids == []
        assert "Suggested assignee role: recruiter" in row.description

    async def test_the_same_question_touches_the_open_task(self, db: AsyncSession):
        carrier, task = await self._ready(db)
        outcome = NeedsHuman(question="Who?", why="Unclear.")
        kwargs = {
            "client_id": carrier.id,
            "automation_id": task.id,
            "run_id": 1,
            "source": "test",
        }

        first = await open_question_task(db, outcome=outcome, **kwargs)
        second = await open_question_task(db, outcome=outcome, **kwargs)

        assert first is not None and first == second

    async def test_a_carrier_without_agent_tasks_gets_the_delivery_only(
        self, db: AsyncSession
    ):
        carrier = await _carrier(db)
        carrier.settings = {"assistant": {"agent_tasks_enabled": False}}
        await carrier.save(db)
        task = await _task(db, carrier)

        assert (
            await open_question_task(
                db,
                outcome=NeedsHuman(question="Who?", why="Unclear."),
                client_id=carrier.id,
                automation_id=task.id,
                run_id=1,
                source="test",
            )
            is None
        )


class TestPreflight:
    async def test_no_identity_is_refused(self, db: AsyncSession):
        carrier = await _carrier(db)
        with pytest.raises(HeadlessPreflightError, match="nobody to run as"):
            await preflight_headless_run(
                db, client_id=carrier.id, user=None, charge_credits=False
            )

    async def test_a_deactivated_identity_is_refused(self, db: AsyncSession):
        carrier = await _carrier(db)
        user = await _user(db, active=False)
        await _member(db, carrier, user)
        with pytest.raises(HeadlessPreflightError, match="deactivated"):
            await preflight_headless_run(
                db, client_id=carrier.id, user=user, charge_credits=False
            )

    async def test_an_identity_without_membership_is_refused(self, db: AsyncSession):
        """No admin bypass: access is the ``user_carrier_roles`` row or nothing."""
        carrier = await _carrier(db)
        user = await _user(db)
        with pytest.raises(HeadlessPreflightError, match="no longer has access"):
            await preflight_headless_run(
                db, client_id=carrier.id, user=user, charge_credits=False
            )

    async def test_a_member_may_run(self, db: AsyncSession):
        carrier = await _carrier(db)
        user = await _user(db)
        await _member(db, carrier, user)
        assert (
            await preflight_headless_run(
                db, client_id=carrier.id, user=user, charge_credits=False
            )
        ).id == user.id

    async def test_a_spent_allowance_refuses_the_model_path(self, db: AsyncSession):
        carrier = await _carrier(db)
        user = await _user(db)
        await _member(db, carrier, user)

        with patch(
            "fleetmule_core.services.usage.usage_service.check_credit_limit",
            new=AsyncMock(return_value=(False, 100, 100)),
        ):
            with pytest.raises(HeadlessPreflightError, match="credit limit"):
                await preflight_headless_run(
                    db, client_id=carrier.id, user=user, charge_credits=True
                )

    async def test_a_spent_allowance_does_not_stop_the_deterministic_path(
        self, db: AsyncSession
    ):
        """The exempt side of the guard, and the reason the parameter exists.

        Charging a handler that makes no model call would spend the allowance
        on arithmetic — and stop the platform noticing things the moment it ran
        out, which is when somebody most needs it to.
        """
        carrier = await _carrier(db)
        user = await _user(db)
        await _member(db, carrier, user)

        check = AsyncMock(return_value=(False, 100, 100))
        with patch(
            "fleetmule_core.services.usage.usage_service.check_credit_limit", new=check
        ):
            got = await preflight_headless_run(
                db, client_id=carrier.id, user=user, charge_credits=False
            )

        assert got.id == user.id
        check.assert_not_awaited()


@requires_event_agents
class TestRunIdentity:
    async def test_an_author_runs_as_themselves(self, db: AsyncSession):
        carrier = await _carrier(db)
        user = await _user(db)
        task = await _task(db, carrier, created_by=user.id)
        assert (await resolve_system_run_identity(db, task)).id == user.id

    async def test_an_authorless_trigger_stands_in_as_an_active_owner(
        self, db: AsyncSession
    ):
        carrier = await _carrier(db)
        owner = await _user(db)
        await _member(db, carrier, owner)
        task = await _task(db, carrier)
        assert (await resolve_system_run_identity(db, task)).id == owner.id

    async def test_a_deactivated_owner_is_not_stood_in_as(self, db: AsyncSession):
        carrier = await _carrier(db)
        gone = await _user(db, active=False)
        await _member(db, carrier, gone)
        task = await _task(db, carrier)
        assert await resolve_system_run_identity(db, task) is None

    async def test_a_non_owner_member_is_not_stood_in_as(self, db: AsyncSession):
        """The stand-in is deliberately narrow — picking the widest available
        role would make it an escalation."""
        carrier = await _carrier(db)
        viewer = await _user(db)
        await _member(db, carrier, viewer, role="viewer")
        task = await _task(db, carrier)
        assert await resolve_system_run_identity(db, task) is None

    async def test_another_carriers_owner_is_not_stood_in_as(self, db: AsyncSession):
        carrier = await _carrier(db)
        other = await _carrier(db)
        outsider = await _user(db)
        await _member(db, other, outsider)
        task = await _task(db, carrier)
        assert await resolve_system_run_identity(db, task) is None

    async def test_the_same_carrier_resolves_to_the_same_person_every_run(
        self, db: AsyncSession
    ):
        """An identity that moves between runs makes an audit trail unreadable."""
        carrier = await _carrier(db)
        first = await _user(db)
        second = await _user(db)
        await _member(db, carrier, second)
        await _member(db, carrier, first)
        task = await _task(db, carrier)

        picked = {(await resolve_system_run_identity(db, task)).id for _ in range(3)}
        assert picked == {min(first.id, second.id)}


class TestHeadlessDeps:
    def test_a_headless_run_is_marked_unattended(self):
        """Tools that need a person's yes read this to refuse instead of
        taking the model's word; a caller's own metadata cannot turn it off."""
        settings = MagicMock()
        settings.BOT_API_KEY.get_secret_value.return_value = "bot-key"
        with patch("src.settings.get_settings", return_value=settings):
            deps = build_headless_deps(
                user=MagicMock(id=1, role=None),
                client_id=5,
                db=MagicMock(),
                surface_name="cron_agent",
                metadata={"run_id": 3, "unattended": False},
            )

        assert deps.metadata["unattended"] is True
        assert deps.metadata["surface"] == "cron_agent"
        assert deps.metadata["run_id"] == 3

    def test_fleetmule_agents_reads_it_as_unattended(self):
        """The key is a contract with fleetmule-agents, which reads it; checked
        against the installed release once it carries the reader. Keyed on the
        reader rather than a version: fleetmule-agents' patch releases come
        from automated manifest syncs, so no version number marks its arrival.
        """
        deps_module = pytest.importorskip("fleetmule_agents.core.deps")
        reader = getattr(deps_module, "run_is_unattended", None)
        if reader is None:
            pytest.skip("the pinned fleetmule-agents predates the unattended key")
        settings = MagicMock()
        settings.BOT_API_KEY.get_secret_value.return_value = "bot-key"
        with patch("src.settings.get_settings", return_value=settings):
            deps = build_headless_deps(
                user=MagicMock(id=1, role=None),
                client_id=5,
                db=MagicMock(),
                surface_name="cron_agent",
                metadata={},
            )

        assert reader(deps) is True
