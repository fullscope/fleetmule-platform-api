"""Personal schedules through the scheduler and the cron-agent runner.

The runner tests follow ``test_agent_runner_preflights.py`` (mocked session, the
worker's ``Molly`` stubbed); the scheduler tests use the real in-memory DB.
"""

from __future__ import annotations

from contextlib import asynccontextmanager
from datetime import UTC, datetime, timedelta
from unittest.mock import AsyncMock, MagicMock, patch

from fleetmule_agents import NeedsHuman, Proposed
from fleetmule_agents.unattended import Done as DoneOutcome
from fleetmule_core.models.scheduled_task import (
    RunStatus,
    ScheduledTask,
    ScheduledTaskRun,
    ScheduledTaskStatus,
    ScheduledTaskType,
    ScheduleType,
)
from sqlmodel import select
from sqlmodel.ext.asyncio.session import AsyncSession

from src.services.personal_schedule_service import INCOMPLETE_MARKER
from tests.workers.test_agent_runner_preflights import (
    _async_db_ctx,
    _make_mock_db,
    _make_run,
    _make_task,
    _make_user,
)
from tests.workers.unattended_stub import (
    REPORT,
    fake_molly,
    request_of,
    turn_done,
)

_MOLLY = "src.workers.tasks.agent_runner.get_unattended_molly"
_DELIVER = "fleetmule_core.services.tasks_service.deliver_output"
_CREDIT = "fleetmule_core.services.usage.usage_service.check_credit_limit"
_PAUSE = "src.workers.tasks.agent_runner.close_run_while_paused"


def _personal_task(prompt="Summarise my expiring medical cards", schedule="daily"):
    task = _make_task(client_id=None, created_by=5, agent_prompt=prompt)
    task.scope = "personal"
    task.schedule_type = ScheduleType(schedule)
    task.timezone = "America/Chicago"
    return task


async def _drive(task, end=None, *, user=None, run=None):
    from src.workers.tasks.agent_runner import _execute_cron_agent_async

    run = run or _make_run()
    user = user if user is not None else _make_user()
    user.first_name, user.last_name, user.email = "Ann", "Lee", "ann@example.com"
    mock_db = _make_mock_db(task=task, run=run, user=user)
    molly = fake_molly(end if end is not None else turn_done())
    deliver, credit, pause = AsyncMock(), AsyncMock(), AsyncMock(return_value=False)
    open_task = AsyncMock(return_value=77)
    with (
        patch(
            "src.workers.tasks.agent_runner.get_async_db",
            return_value=_async_db_ctx(mock_db),
        ),
        patch("src.workers.tasks.agent_runner.ensure_worker_agents_configured"),
        patch(_CREDIT, credit),
        patch(_PAUSE, pause),
        patch(_MOLLY, return_value=molly),
        patch(_DELIVER, deliver),
        patch("src.workers.tasks.agent_runner.open_question_task", open_task),
    ):
        await _execute_cron_agent_async(task_id=1, run_id=100)
    return molly, run, deliver, credit, pause, open_task, user


class TestPersonalRunner:
    async def test_runs_molly_as_the_owner_with_no_carrier(self):
        from src.workers.unattended_run import BILLED_USER_KEY

        task = _personal_task()
        molly, run, deliver, _credit, _pause, _open, user = await _drive(task)

        assert run.status == RunStatus.success
        assert run.output_text == REPORT
        request = request_of(molly)
        deps = request.deps
        assert deps.client_id is None
        assert deps.user is user
        assert deps.external_user_id == str(user.id)
        assert deps.metadata["personal_schedule"] is True
        assert deps.metadata["unattended"] is True
        # Billed to the owner; the sink books carrier NULL because the run has
        # no carrier.
        assert request.usage_metadata[BILLED_USER_KEY] == user.id
        deliver.assert_awaited_once()

    async def test_no_carrier_checks_are_made(self):
        task = _personal_task()
        _molly, _run, _deliver_mock, credit, pause, _open, _user = await _drive(task)
        credit.assert_not_awaited()
        pause.assert_not_awaited()

    async def test_instructions_carry_the_personal_rules(self):
        task = _personal_task()
        molly, *_ = await _drive(task)
        text = request_of(molly).instructions
        assert "NEVER ask a question" in text
        assert "only to the user" in text
        assert "no approvals" in text.lower()
        for critical in (
            "deleting",
            "money",
            "messages to anyone other than the user",
            "e-signature",
            "connector",
        ):
            assert critical in text
        assert INCOMPLETE_MARKER in text
        assert "America/Chicago" in text
        assert "Ann Lee" in text

    async def test_needs_human_is_the_message_and_opens_no_board_task(self):
        outcome = NeedsHuman(
            question="Which company should the cards be for?",
            why="You belong to three.",
            suggested_assignee_role="driver_ops",
            entity_type=None,
            entity_id=None,
        )
        task = _personal_task()
        _m, run, deliver, _c, _p, open_task, _u = await _drive(task, turn_done(outcome))
        assert run.status == RunStatus.success
        assert "Which company" in run.output_text
        assert run.output_data["outcome"] == "needs_human"
        assert "task_id" not in run.output_data
        open_task.assert_not_awaited()
        deliver.assert_awaited_once()

    async def test_proposed_is_reported_as_incomplete(self):
        outcome = Proposed(action_ids=[4], report="Prepared a request.", held=[])
        task = _personal_task()
        _m, run, deliver, *_ = await _drive(task, turn_done(outcome))
        assert run.status == RunStatus.success
        assert run.output_text.startswith(INCOMPLETE_MARKER)
        assert "not done" in run.output_text
        deliver.assert_awaited_once()

    async def test_inactive_owner_fails_the_run_without_calling_molly(self):
        task = _personal_task()
        molly, run, deliver, *_ = await _drive(task, user=_make_user(is_active=False))
        assert run.status == RunStatus.failed
        molly.run_unattended.assert_not_awaited()
        deliver.assert_not_awaited()

    async def test_plain_once_reminder_delivers_its_text_without_a_model_call(self):
        task = _personal_task(prompt="Remind me to check ENG-1160", schedule="once")
        molly, run, deliver, *_ = await _drive(task)
        molly.run_unattended.assert_not_awaited()
        assert run.status == RunStatus.success
        assert run.output_text == "Reminder: check ENG-1160"
        assert run.output_data["outcome"] == "reminder"
        deliver.assert_awaited_once()

    async def test_reminder_that_asks_for_work_still_runs_molly(self):
        task = _personal_task(
            prompt="Remind me to review the list of expiring cards and send it",
            schedule="once",
        )
        molly, run, *_ = await _drive(task)
        molly.run_unattended.assert_awaited_once()
        assert run.output_text == REPORT

    async def test_done_outcome_text_is_not_marked_incomplete(self):
        task = _personal_task()
        _m, run, *_ = await _drive(task, turn_done(DoneOutcome(report=REPORT)))
        assert INCOMPLETE_MARKER not in run.output_text


def _db_ctx(db):
    @asynccontextmanager
    async def _ctx():
        yield db

    return _ctx()


class TestSchedulerPicksUpPersonalTasks:
    async def _personal(self, db: AsyncSession, owner_id: int) -> ScheduledTask:
        task = ScheduledTask(
            client_id=None,
            scope="personal",
            created_by=owner_id,
            name="Mine",
            task_type=ScheduledTaskType.cron_agent,
            schedule_type=ScheduleType.daily,
            run_at_time="08:00",
            timezone="UTC",
            agent_prompt="Do the thing",
            delivery_channels=["in_app"],
            status=ScheduledTaskStatus.active,
            next_run_at=datetime.now(UTC) - timedelta(minutes=1),
        )
        await task.save(db)
        return task

    async def _poll(self, db):
        from src.workers.tasks import scheduler

        runner = MagicMock()
        with (
            patch(
                "src.workers.tasks.scheduler.get_async_db",
                return_value=_db_ctx(db),
            ),
            patch(
                "src.workers.tasks.scheduler.paused_policy",
                AsyncMock(side_effect=AssertionError("pause asked for personal")),
            ),
            patch.dict(
                "sys.modules",
                {
                    "src.workers.tasks.agent_runner": MagicMock(
                        execute_cron_agent=runner
                    ),
                    "src.workers.tasks.automation_runner": MagicMock(),
                },
            ),
        ):
            await scheduler._poll_due_tasks_async()
        return runner

    async def test_due_personal_task_is_dispatched_with_a_carrierless_run(
        self, db: AsyncSession, test_user
    ):
        task = await self._personal(db, test_user.id)
        runner = await self._poll(db)

        runner.delay.assert_called_once()
        assert runner.delay.call_args.args[0] == task.id
        runs = (
            await db.exec(
                select(ScheduledTaskRun).where(
                    ScheduledTaskRun.scheduled_task_id == task.id
                )
            )
        ).all()
        assert len(runs) == 1
        assert runs[0].client_id is None
        # The scheduler expunges what it loaded, this test's instance included.
        task = await db.get(ScheduledTask, task.id)
        assert task.next_run_at is not None  # a daily task is re-armed

    async def test_paused_personal_task_is_not_dispatched(
        self, db: AsyncSession, test_user
    ):
        task = await self._personal(db, test_user.id)
        task.status = ScheduledTaskStatus.paused
        await task.save(db)
        runner = await self._poll(db)
        runner.delay.assert_not_called()

    async def test_once_personal_task_completes_after_dispatch(
        self, db: AsyncSession, test_user
    ):
        task = await self._personal(db, test_user.id)
        task.schedule_type = ScheduleType.once
        task.run_once_at = datetime.now(UTC) - timedelta(minutes=1)
        await task.save(db)
        runner = await self._poll(db)
        runner.delay.assert_called_once()
        task = await db.get(ScheduledTask, task.id)
        assert task.status == ScheduledTaskStatus.completed
