"""Unit tests for _execute_cron_agent_async(): preflights, the one
``Molly.run_unattended`` call, and the outcomes it records.

Strategy mirrors tests/workers/test_automation_runner_unit.py — pure mock/patch
testing against a mocked AsyncSession, no real DB/Redis/LLM calls.
"""

from __future__ import annotations

from contextlib import asynccontextmanager
from unittest.mock import AsyncMock, MagicMock, patch

from fleetmule_agents import NeedsHuman, Proposed
from fleetmule_agents.unattended import Done as DoneOutcome

from tests.conftest import AGENT_POLICY_IN_CORE
from tests.workers.unattended_stub import (
    REPORT,
    fake_molly,
    request_of,
    turn_done,
    turn_failed,
)

# ---------------------------------------------------------------------------
# Helpers
# ---------------------------------------------------------------------------


def _make_task(
    task_id: int = 1,
    client_id: int = 10,
    created_by: int | None = 5,
    agent_prompt: str = "Summarise driver status",
    delivery_channels=None,
):
    task = MagicMock()
    task.id = task_id
    task.client_id = client_id
    task.created_by = created_by
    task.agent_prompt = agent_prompt
    task.delivery_channels = (
        delivery_channels if delivery_channels is not None else ["in_app"]
    )
    task.run_count = 0
    task.last_run_at = None
    return task


def _make_run(run_id: int = 100, status=None, started_at=None):
    from fleetmule_core.models.scheduled_task import RunStatus

    run = MagicMock()
    run.id = run_id
    run.status = status or RunStatus.pending
    run.started_at = started_at
    run.finished_at = None
    run.duration_ms = None
    run.output_text = None
    run.input_tokens = None
    run.output_tokens = None
    run.error_message = None
    return run


def _make_user(user_id: int = 5, is_active: bool = True):
    user = MagicMock()
    user.id = user_id
    user.is_active = is_active
    user.role = None
    return user


def _make_client(client_id: int = 10, name: str = "Acme Trucking"):
    client = MagicMock()
    client.id = client_id
    client.name = name
    return client


def _async_db_ctx(mock_db):
    @asynccontextmanager
    async def _ctx():
        yield mock_db

    return _ctx()


def _selects_users(statement) -> bool:
    """Whether *statement* reads ``users`` rows: the Molly lookup, not a membership."""
    from fleetmule_core.models.user import User

    return statement.column_descriptions[0].get("entity") is User


def _make_mock_db(
    *,
    task,
    run,
    client=None,
    user=None,
    idempotency_status=None,
    membership_found: bool = True,
    molly=None,
):
    from fleetmule_core.models.carrier import Carrier as Client
    from fleetmule_core.models.scheduled_task import (
        RunStatus,
        ScheduledTask,
        ScheduledTaskRun,
    )
    from fleetmule_core.models.user import User

    if idempotency_status is None:
        idempotency_status = RunStatus.pending

    def _get_side_effect(model_class, obj_id):
        if model_class is ScheduledTask:
            return task
        if model_class is ScheduledTaskRun:
            return run
        if model_class is Client:
            return client
        if model_class is User:
            return user
        return None

    mock_db = AsyncMock()
    mock_db.get = AsyncMock(side_effect=_get_side_effect)

    mock_result = MagicMock()
    mock_result.fetchone.return_value = (idempotency_status,)
    mock_result.first.return_value = MagicMock() if membership_found else None
    mock_db.execute = AsyncMock(return_value=mock_result)
    # SQLModel sessions answer both; the preflight uses ``exec``, and an
    # AsyncMock would otherwise invent a truthy row for it and report a
    # membership that is not there.
    mock_db.exec = AsyncMock(return_value=mock_result)

    # ``db.exec`` answers two lookups on this path: the preflight's membership
    # above, and ``agent_identity_service.get_molly_user``. Each is handed its
    # own row by what the statement selects, so neither reads the other's: a
    # membership check given the Molly row sees no membership at all. Set
    # explicitly rather than left to AsyncMock's auto-attribute: an
    # unconfigured ``exec`` returns a coroutine whose ``.first()`` is a Mock,
    # the resolver then raises on it, and its own broad ``except`` swallows
    # that into "no Molly" — so every assertion about the creator identity
    # below would pass over a resolver that was in fact broken.
    molly_result = MagicMock()
    molly_result.first.return_value = molly

    async def _exec(statement, *args, **kwargs):
        return molly_result if _selects_users(statement) else mock_result

    mock_db.exec = AsyncMock(side_effect=_exec)

    # The resolver opens a savepoint around its lookup. Left to AsyncMock,
    # ``begin_nested()`` returns a coroutine, which is not an async context
    # manager — the resolver's own ``except`` would swallow that TypeError and
    # report "no Molly" without ever reaching the query.
    savepoint = MagicMock()
    savepoint.__aenter__ = AsyncMock(return_value=None)
    savepoint.__aexit__ = AsyncMock(return_value=False)
    mock_db.begin_nested = MagicMock(return_value=savepoint)

    mock_db.add = MagicMock()
    mock_db.commit = AsyncMock()
    mock_db.rollback = AsyncMock()
    return mock_db


# ---------------------------------------------------------------------------
# Preflight: fleetmule_agents not configured
# ---------------------------------------------------------------------------


class TestPreflightAgentsNotConfigured:
    async def test_agents_not_configured_fails_run_with_actionable_message(self):
        """When configure_agents() returns False, the run fails with a clear
        message and no LLM call is attempted."""
        from fleetmule_core.models.scheduled_task import RunStatus

        task = _make_task()
        run = _make_run()
        mock_db = _make_mock_db(task=task, run=run)

        with (
            patch(
                "src.workers.tasks.agent_runner.get_async_db",
                return_value=_async_db_ctx(mock_db),
            ),
            patch("src.agents_setup.is_agents_configured", return_value=False),
            patch("src.agents_setup.configure_agents", return_value=False),
        ):
            from src.workers.tasks.agent_runner import _execute_cron_agent_async

            await _execute_cron_agent_async(task_id=1, run_id=100)

        assert run.status == RunStatus.failed
        assert "not configured" in run.error_message.lower()


# ---------------------------------------------------------------------------
# Preflight: run identity (task.created_by)
# ---------------------------------------------------------------------------


class TestPreflightIdentity:
    async def test_missing_creator_fails_run(self):
        """task.created_by is None — run fails with an actionable message."""
        from fleetmule_core.models.scheduled_task import RunStatus

        task = _make_task(created_by=None)
        run = _make_run()
        mock_db = _make_mock_db(task=task, run=run, user=None)

        with (
            patch(
                "src.workers.tasks.agent_runner.get_async_db",
                return_value=_async_db_ctx(mock_db),
            ),
            patch("src.workers.tasks.agent_runner.ensure_worker_agents_configured"),
        ):
            from src.workers.tasks.agent_runner import _execute_cron_agent_async

            await _execute_cron_agent_async(task_id=1, run_id=100)

        assert run.status == RunStatus.failed
        assert "creator" in run.error_message.lower()

    async def test_deactivated_creator_fails_run(self):
        """The creator user exists but is_active=False — run fails."""
        from fleetmule_core.models.scheduled_task import RunStatus

        task = _make_task(created_by=5)
        run = _make_run()
        user = _make_user(user_id=5, is_active=False)
        mock_db = _make_mock_db(task=task, run=run, user=user)

        with (
            patch(
                "src.workers.tasks.agent_runner.get_async_db",
                return_value=_async_db_ctx(mock_db),
            ),
            patch("src.workers.tasks.agent_runner.ensure_worker_agents_configured"),
        ):
            from src.workers.tasks.agent_runner import _execute_cron_agent_async

            await _execute_cron_agent_async(task_id=1, run_id=100)

        assert run.status == RunStatus.failed
        assert (
            "deactivated" in run.error_message.lower()
            or "missing" in run.error_message.lower()
        )

    async def test_creator_without_carrier_membership_fails_run(self):
        """The creator exists and is active but has no UserCarrierRole for
        this carrier — run fails."""
        from fleetmule_core.models.scheduled_task import RunStatus

        task = _make_task(created_by=5, client_id=10)
        run = _make_run()
        user = _make_user(user_id=5, is_active=True)
        mock_db = _make_mock_db(task=task, run=run, user=user, membership_found=False)

        with (
            patch(
                "src.workers.tasks.agent_runner.get_async_db",
                return_value=_async_db_ctx(mock_db),
            ),
            patch("src.workers.tasks.agent_runner.ensure_worker_agents_configured"),
        ):
            from src.workers.tasks.agent_runner import _execute_cron_agent_async

            await _execute_cron_agent_async(task_id=1, run_id=100)

        assert run.status == RunStatus.failed
        assert "access" in run.error_message.lower()


# ---------------------------------------------------------------------------
# Preflight: monthly AI agent credit limit
# ---------------------------------------------------------------------------


class TestPreflightCreditLimit:
    async def test_credit_limit_reached_fails_run(self):
        from fleetmule_core.models.scheduled_task import RunStatus

        task = _make_task()
        run = _make_run()
        user = _make_user()
        client = _make_client()
        mock_db = _make_mock_db(task=task, run=run, user=user, client=client)

        with (
            patch(
                "src.workers.tasks.agent_runner.get_async_db",
                return_value=_async_db_ctx(mock_db),
            ),
            patch("src.workers.tasks.agent_runner.ensure_worker_agents_configured"),
            patch(
                "fleetmule_core.services.usage.usage_service.check_credit_limit",
                new_callable=AsyncMock,
                return_value=(False, 500_000, 500_000),
            ),
        ):
            from src.workers.tasks.agent_runner import _execute_cron_agent_async

            await _execute_cron_agent_async(task_id=1, run_id=100)

        assert run.status == RunStatus.failed
        assert "credit limit" in run.error_message.lower()


# ---------------------------------------------------------------------------
# Molly paused for this carrier
# ---------------------------------------------------------------------------


class TestPausedMolly:
    """A paused Molly's run is closed before it is marked running.

    Closed the way the dispatcher closes a run a cooldown coalesced away — one
    instant as both its start and its finish — which is how the activity feed
    tells work nobody did from work that failed.
    """

    async def test_the_run_is_closed_before_anything_else_is_asked(self):
        from fleetmule_core.models.scheduled_task import RunStatus

        task = _make_task()
        run = _make_run()
        mock_db = _make_mock_db(
            task=task, run=run, user=_make_user(), client=_make_client()
        )

        with (
            patch(
                "src.workers.tasks.agent_runner.get_async_db",
                return_value=_async_db_ctx(mock_db),
            ),
            patch(
                "src.workers.headless_run.paused_policy",
                new_callable=AsyncMock,
                return_value=MagicMock(pause_reason="Audit week"),
            ) as asked,
            patch(
                "src.workers.tasks.agent_runner.ensure_worker_agents_configured"
            ) as configured,
            patch(
                "fleetmule_core.services.usage.usage_service.check_credit_limit",
                new_callable=AsyncMock,
            ) as credit,
            patch("src.workers.tasks.agent_runner.get_unattended_molly") as get_molly,
        ):
            from src.workers.tasks.agent_runner import _execute_cron_agent_async

            await _execute_cron_agent_async(task_id=1, run_id=100)

        asked.assert_awaited_once_with(mock_db, task.client_id)
        assert run.status == RunStatus.failed
        assert run.error_message == (
            "Molly is paused for this carrier (Audit week), so this run did not go "
            "ahead."
        )
        assert run.started_at is not None
        assert run.started_at == run.finished_at
        # One commit, the close: the run was never marked running first.
        assert mock_db.commit.await_count == 1
        configured.assert_not_called()
        credit.assert_not_awaited()
        get_molly.assert_not_called()

    async def test_a_check_that_fails_closes_the_run_instead_of_starting_it(self):
        """Starting it would run Molly straight through a pause.

        On PostgreSQL the failed check would abort the transaction the close is
        written in, which is what its savepoint is for. A mock session stays
        usable after a failure, as SQLite does, so this pins the failure ending
        in that savepoint rather than the abort the savepoint prevents.
        """
        from fleetmule_core.models.scheduled_task import RunStatus

        task = _make_task()
        run = _make_run()
        mock_db = _make_mock_db(
            task=task, run=run, user=_make_user(), client=_make_client()
        )

        with (
            patch(
                "src.workers.tasks.agent_runner.get_async_db",
                return_value=_async_db_ctx(mock_db),
            ),
            patch(
                "src.workers.headless_run.paused_policy",
                new_callable=AsyncMock,
                side_effect=RuntimeError("policy lookup failed"),
            ),
            patch(
                "src.workers.tasks.agent_runner.ensure_worker_agents_configured"
            ) as configured,
        ):
            from src.workers.tasks.agent_runner import _execute_cron_agent_async

            await _execute_cron_agent_async(task_id=1, run_id=100)

        assert run.status == RunStatus.failed
        assert run.error_message.startswith("Could not check whether Molly is paused")
        configured.assert_not_called()
        endings = mock_db.begin_nested.return_value.__aexit__.await_args_list
        assert [ending.args[0] for ending in endings] == [RuntimeError]

    async def test_a_run_nothing_pauses_goes_on_to_the_other_preflights(self):
        from fleetmule_core.models.scheduled_task import RunStatus

        task = _make_task()
        run = _make_run()
        mock_db = _make_mock_db(
            task=task, run=run, user=_make_user(), client=_make_client()
        )

        with (
            patch(
                "src.workers.tasks.agent_runner.get_async_db",
                return_value=_async_db_ctx(mock_db),
            ),
            patch(
                "src.workers.headless_run.paused_policy",
                new_callable=AsyncMock,
                return_value=None,
            ),
            patch("src.workers.tasks.agent_runner.ensure_worker_agents_configured"),
            patch(
                "fleetmule_core.services.usage.usage_service.check_credit_limit",
                new_callable=AsyncMock,
                return_value=(False, 500_000, 500_000),
            ),
        ):
            from src.workers.tasks.agent_runner import _execute_cron_agent_async

            await _execute_cron_agent_async(task_id=1, run_id=100)

        assert run.status == RunStatus.failed
        assert "credit limit" in run.error_message.lower()


# ---------------------------------------------------------------------------
# Success path - the one Molly call, delivery
# ---------------------------------------------------------------------------


_MOLLY = "src.workers.tasks.agent_runner.get_unattended_molly"
_DELIVER = "fleetmule_core.services.tasks_service.deliver_output"
_CREDIT = "fleetmule_core.services.usage.usage_service.check_credit_limit"


class TestSuccessPath:
    async def test_success_runs_molly_once_and_delivers(self):
        from fleetmule_core.models.scheduled_task import RunStatus

        from src.workers.unattended_run import BILLED_USER_KEY, RUN_BUDGET_SECONDS

        task = _make_task(client_id=10, agent_prompt="List expiring CDLs")
        run = _make_run()
        user = _make_user()
        client = _make_client(client_id=10, name="Acme Trucking")
        mock_db = _make_mock_db(task=task, run=run, user=user, client=client)
        molly = fake_molly(turn_done(input_tokens=10, output_tokens=20))
        mock_deliver = AsyncMock()

        with (
            patch(
                "src.workers.tasks.agent_runner.get_async_db",
                return_value=_async_db_ctx(mock_db),
            ),
            patch("src.workers.tasks.agent_runner.ensure_worker_agents_configured"),
            patch(_CREDIT, new_callable=AsyncMock, return_value=(True, 0, 500_000)),
            patch(_MOLLY, return_value=molly) as get_molly,
            patch(_DELIVER, mock_deliver),
        ):
            from src.workers.tasks.agent_runner import _execute_cron_agent_async

            await _execute_cron_agent_async(task_id=1, run_id=100)

        get_molly.assert_called_once_with("cron_agent")
        molly.run_unattended.assert_awaited_once()
        assert run.status == RunStatus.success
        assert run.output_text == REPORT
        assert run.output_data["outcome"] == "done"
        assert run.input_tokens == 10
        assert run.output_tokens == 20

        request = request_of(molly)
        assert request.task == "List expiring CDLs"
        # The cron prefix, not the web chat one.
        assert "UNATTENDED" in request.instructions
        assert "Acme Trucking" in request.instructions
        assert "client_id=10" in request.instructions
        assert request.budget_seconds == RUN_BUDGET_SECONDS
        assert request.conversation_key == f"run:{run.id}"
        # The usage row is booked to the automation's author.
        assert request.usage_metadata[BILLED_USER_KEY] == task.created_by
        assert request.usage_metadata["run_id"] == run.id

        # Tenant isolation: the deps scope the run to the task's carrier, the
        # creator's identity and the worker DB session - what the delegation
        # hard-guard and every direct-DB sub-agent tool key off.
        run_deps = request.deps
        assert run_deps.client_id == task.client_id
        assert run_deps.db is mock_db
        assert run_deps.external_user_id == str(user.id)
        assert run_deps.user is user
        # No Molly service user exists for this carrier, so the run keeps
        # acting as the automation's creator.
        assert run_deps.metadata["requested_by_user_id"] is None
        molly_lookups = [
            call
            for call in mock_db.exec.await_args_list
            if _selects_users(call.args[0])
        ]
        assert bool(molly_lookups) is AGENT_POLICY_IN_CORE
        assert run_deps.metadata["scheduled_task_id"] == task.id
        assert run_deps.metadata["run_id"] == run.id
        assert run_deps.metadata["unattended"] is True

        mock_deliver.assert_awaited_once()
        deliver_args = mock_deliver.await_args.args
        assert deliver_args[1] is task
        assert deliver_args[2] is run

    async def test_a_failed_run_started_over_keeps_nothing_of_its_failure(self):
        """A trigger that could not confirm its run was queued closes it failed,
        and a runner can still receive it. Run to success, it carries no
        failure message - which the read schema would show as a failure."""
        from datetime import UTC, datetime, timedelta

        from fleetmule_core.models.scheduled_task import RunStatus

        closed = datetime.now(UTC) - timedelta(minutes=1)
        task = _make_task(client_id=10, agent_prompt="List expiring CDLs")
        run = _make_run(status=RunStatus.failed, started_at=closed)
        run.finished_at = closed
        run.duration_ms = 0
        run.error_message = "Couldn't confirm this run was queued."
        mock_db = _make_mock_db(
            task=task,
            run=run,
            user=_make_user(),
            client=_make_client(client_id=10),
            idempotency_status=RunStatus.failed,
        )
        written: list = []

        async def _commit():
            written.append(
                (run.status, run.error_message, run.finished_at, run.duration_ms)
            )

        mock_db.commit = AsyncMock(side_effect=_commit)

        with (
            patch(
                "src.workers.tasks.agent_runner.get_async_db",
                return_value=_async_db_ctx(mock_db),
            ),
            patch("src.workers.tasks.agent_runner.ensure_worker_agents_configured"),
            patch(_CREDIT, new_callable=AsyncMock, return_value=(True, 0, 500_000)),
            patch(_MOLLY, return_value=fake_molly(turn_done())),
            patch(_DELIVER, new_callable=AsyncMock),
        ):
            from src.workers.tasks.agent_runner import _execute_cron_agent_async

            await _execute_cron_agent_async(task_id=1, run_id=100)

        # Written running with no finish or message, and ended without one.
        assert (RunStatus.running, None, None, None) in written
        assert run.status == RunStatus.success
        assert run.error_message is None


# ---------------------------------------------------------------------------
# Structured outcomes
# ---------------------------------------------------------------------------


class TestStructuredOutcomes:
    """One run, one outcome - the model chooses it, the runner records it."""

    async def _drive(self, end, *, open_task=None):
        from src.workers.tasks.agent_runner import _execute_cron_agent_async

        task = _make_task()
        run = _make_run()
        mock_db = _make_mock_db(
            task=task, run=run, user=_make_user(), client=_make_client()
        )
        molly = fake_molly(end)
        mock_deliver = AsyncMock()
        mock_open = open_task or AsyncMock(return_value=77)

        with (
            patch(
                "src.workers.tasks.agent_runner.get_async_db",
                return_value=_async_db_ctx(mock_db),
            ),
            patch("src.workers.tasks.agent_runner.ensure_worker_agents_configured"),
            patch(_CREDIT, new_callable=AsyncMock, return_value=(True, 0, 500_000)),
            patch(_MOLLY, return_value=molly),
            patch(_DELIVER, mock_deliver),
            patch("src.workers.tasks.agent_runner.open_question_task", mock_open),
        ):
            await _execute_cron_agent_async(task_id=1, run_id=100)

        return molly, run, mock_deliver, mock_open

    async def test_done_is_delivered_after_a_single_run(self):
        from fleetmule_core.models.scheduled_task import RunStatus

        report = "Final report: 3 drivers need attention this week, see below."
        molly, run, deliver, open_task = await self._drive(
            turn_done(DoneOutcome(report=report), input_tokens=5, output_tokens=8)
        )

        assert molly.run_unattended.await_count == 1
        assert run.status == RunStatus.success
        assert run.output_text == report
        assert run.output_data["outcome"] == "done"
        assert (run.input_tokens, run.output_tokens) == (5, 8)
        deliver.assert_awaited_once()
        open_task.assert_not_awaited()

    async def test_needs_human_is_delivered_and_opens_an_owned_task(self):
        from fleetmule_core.models.scheduled_task import RunStatus

        outcome = NeedsHuman(
            question="Which carrier contact should get the renewal notice?",
            why="Two people are listed and the records disagree.",
            suggested_assignee_role="driver_ops",
            entity_type="driver",
            entity_id=9,
        )
        molly, run, deliver, open_task = await self._drive(turn_done(outcome))

        assert molly.run_unattended.await_count == 1
        assert run.status == RunStatus.success
        assert "Which carrier contact" in run.output_text
        assert run.output_data == {"outcome": "needs_human", "task_id": 77}
        open_task.assert_awaited_once()
        assert open_task.await_args.kwargs["outcome"] is outcome
        assert open_task.await_args.kwargs["source"] == "cron_agent"
        deliver.assert_awaited_once()

    async def test_proposed_records_the_action_ids(self):
        outcome = Proposed(
            action_ids=[4, 5],
            report="Proposed two document requests; both await approval.",
            held=["order_mvr"],
        )
        _, run, deliver, open_task = await self._drive(turn_done(outcome))

        assert run.output_data == {
            "outcome": "proposed",
            "action_ids": [4, 5],
            "held": ["order_mvr"],
        }
        open_task.assert_not_awaited()
        deliver.assert_awaited_once()

    async def test_a_run_stopped_at_budget_is_delivered_and_flagged(self):
        from fleetmule_core.models.scheduled_task import RunStatus

        _, run, deliver, _ = await self._drive(
            turn_done(
                DoneOutcome(report="Stopped at budget: partial report follows."),
                stopped_at_budget=True,
            )
        )

        assert run.status == RunStatus.success
        assert run.output_data["stopped_at_budget"] is True
        deliver.assert_awaited_once()

    async def test_a_failed_turn_fails_the_run_and_delivers_nothing(self):
        from fleetmule_core.models.scheduled_task import RunStatus

        _, run, deliver, open_task = await self._drive(
            turn_failed("model_error", "provider fell over")
        )

        assert run.status == RunStatus.failed
        assert run.error_message == "model_error: provider fell over"
        deliver.assert_not_awaited()
        open_task.assert_not_awaited()


# ---------------------------------------------------------------------------
# Preflight failures never reach Molly
# ---------------------------------------------------------------------------


class TestPreflightNeverReachesMolly:
    async def test_preflight_failure_runs_no_model_and_books_no_usage(self):
        """The usage row is the turn's own, so a run that fails its preflight
        before the model books nothing."""
        from fleetmule_core.models.scheduled_task import RunStatus

        task = _make_task(created_by=None)
        run = _make_run()
        mock_db = _make_mock_db(task=task, run=run, user=None)
        molly = fake_molly(turn_done())

        with (
            patch(
                "src.workers.tasks.agent_runner.get_async_db",
                return_value=_async_db_ctx(mock_db),
            ),
            patch("src.workers.tasks.agent_runner.ensure_worker_agents_configured"),
            patch(_MOLLY, return_value=molly),
            patch(
                "fleetmule_core.services.usage.usage_service.record_usage",
                new_callable=AsyncMock,
            ) as mock_usage,
        ):
            from src.workers.tasks.agent_runner import _execute_cron_agent_async

            await _execute_cron_agent_async(task_id=1, run_id=100)

        assert run.status == RunStatus.failed
        molly.run_unattended.assert_not_awaited()
        mock_usage.assert_not_awaited()
