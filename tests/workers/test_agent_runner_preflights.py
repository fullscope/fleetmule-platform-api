"""Unit tests for _execute_cron_agent_async(): preflights, Molly orchestrator
wiring, and the one-shot output guard.

Strategy mirrors tests/workers/test_automation_runner_unit.py — pure mock/patch
testing against a mocked AsyncSession, no real DB/Redis/LLM calls.
"""

from __future__ import annotations

from contextlib import asynccontextmanager
from unittest.mock import AsyncMock, MagicMock, patch

from tests.conftest import AGENT_POLICY_IN_CORE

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


def _make_agent_result(
    output_text: str, input_tokens: int = 10, output_tokens: int = 20
):
    result = MagicMock()
    result.output = output_text
    usage = MagicMock()
    usage.input_tokens = input_tokens
    usage.output_tokens = output_tokens
    result.usage.return_value = usage
    result.all_messages.return_value = ["<prior turn messages>"]
    return result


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
            patch(
                "src.workers.tasks.agent_runner._record_usage_and_deliver",
                new_callable=AsyncMock,
            ) as usage_and_delivery,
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
        usage_and_delivery.assert_not_awaited()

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
# Success path — orchestrator wiring, delivery, usage recording
# ---------------------------------------------------------------------------


class TestSuccessPath:
    async def test_success_calls_deliver_output_and_records_usage(self):
        from fleetmule_core.models.scheduled_task import RunStatus

        task = _make_task(client_id=10, agent_prompt="List expiring CDLs")
        run = _make_run()
        user = _make_user()
        client = _make_client(client_id=10, name="Acme Trucking")
        mock_db = _make_mock_db(task=task, run=run, user=user, client=client)

        mock_orchestrator = MagicMock()
        clean_result = _make_agent_result(
            "Driver report: all CDLs current, no expirations found this period."
        )
        mock_orchestrator.run = AsyncMock(return_value=clean_result)

        mock_deliver = AsyncMock()
        mock_record_usage = AsyncMock()

        with (
            patch(
                "src.workers.tasks.agent_runner.get_async_db",
                return_value=_async_db_ctx(mock_db),
            ),
            patch("src.workers.tasks.agent_runner.ensure_worker_agents_configured"),
            patch(
                "fleetmule_core.services.usage.usage_service.check_credit_limit",
                new_callable=AsyncMock,
                return_value=(True, 0, 500_000),
            ),
            patch(
                "fleetmule_agents.orchestrator.build_orchestrator",
                return_value=(mock_orchestrator, {}),
            ) as mock_build_orchestrator,
            patch(
                "src.workers.tasks.agent_runner.build_unattended_run_model",
                return_value=MagicMock(name="run_model"),
            ) as mock_build_run_model,
            patch(
                "fleetmule_agents.core.limits.default_usage_limits",
                return_value=MagicMock(name="usage_limits"),
            ),
            patch(
                "fleetmule_core.services.tasks_service.deliver_output",
                mock_deliver,
            ),
            patch(
                "fleetmule_core.services.usage.usage_service.record_usage",
                mock_record_usage,
            ),
        ):
            from src.workers.tasks.agent_runner import _execute_cron_agent_async

            await _execute_cron_agent_async(task_id=1, run_id=100)

        assert run.status == RunStatus.success
        assert (
            run.output_text
            == "Driver report: all CDLs current, no expirations found this period."
        )
        assert run.input_tokens == 10
        assert run.output_tokens == 20

        # build_orchestrator receives the cron prefix (not the web chat one).
        _, build_kwargs = mock_build_orchestrator.call_args
        prefix = build_kwargs["system_prompt_prefix"]
        assert "UNATTENDED" in prefix
        assert "Acme Trucking" in prefix
        assert "client_id=10" in prefix
        assert build_kwargs["surface"] == "web"
        assert build_kwargs["user_id"] is None

        # orchestrator.run() receives the model= override built for this run.
        _, run_kwargs = mock_orchestrator.run.call_args
        assert run_kwargs["model"] is mock_build_run_model.return_value
        assert run_kwargs["message_history"] == []

        # Tenant isolation: the PlatformDeps handed to the orchestrator must
        # scope the run to the task's carrier, the creator's identity, and the
        # worker DB session — this is what the delegation hard-guard and every
        # direct-DB sub-agent tool key off.
        run_deps = run_kwargs["deps"]
        assert run_deps.client_id == task.client_id
        assert run_deps.db is mock_db
        assert run_deps.external_user_id == str(user.id)
        assert run_deps.user is user
        # No Molly service user exists for this carrier, so the run keeps
        # acting as the automation's creator — the behaviour every carrier
        # that has not enabled the autonomy policy must keep.
        assert run_deps.metadata["requested_by_user_id"] is None
        # ...and it got there the right way for the core this repo is pinned
        # to. With the identity service installed the resolver has to *ask* —
        # a lookup that never ran would mean an exception swallowed on the way.
        # Without it the resolver must bail at the import, before looking her up:
        # asserting a lookup there would fail on exactly the pin that is
        # correct to skip it.
        molly_lookups = [
            call
            for call in mock_db.exec.await_args_list
            if _selects_users(call.args[0])
        ]
        assert bool(molly_lookups) is AGENT_POLICY_IN_CORE
        assert run_deps.surface == "web"
        assert run_deps.progress_callback is None
        assert run_deps.metadata["scheduled_task_id"] == task.id
        assert run_deps.metadata["run_id"] == run.id

        mock_deliver.assert_awaited_once()
        deliver_args = mock_deliver.await_args.args
        assert deliver_args[1] is task
        assert deliver_args[2] is run

        mock_record_usage.assert_awaited_once()
        _, record_kwargs = mock_record_usage.call_args
        assert record_kwargs["source"] == "cron_agent"
        assert record_kwargs["carrier_id"] == 10
        assert record_kwargs["input_tokens"] == 10
        assert record_kwargs["output_tokens"] == 20

    async def test_a_failed_run_started_over_keeps_nothing_of_its_failure(self):
        """A trigger that could not confirm its run was queued closes it failed,
        and a runner can still receive it. Run to success, it carries no
        failure message — which the read schema would show as a failure."""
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
        orchestrator = MagicMock()
        orchestrator.run = AsyncMock(
            return_value=_make_agent_result(
                "Driver report: all CDLs current, no expirations found this period."
            )
        )

        with (
            patch(
                "src.workers.tasks.agent_runner.get_async_db",
                return_value=_async_db_ctx(mock_db),
            ),
            patch("src.workers.tasks.agent_runner.ensure_worker_agents_configured"),
            patch(
                "fleetmule_core.services.usage.usage_service.check_credit_limit",
                new_callable=AsyncMock,
                return_value=(True, 0, 500_000),
            ),
            patch(
                "fleetmule_agents.orchestrator.build_orchestrator",
                return_value=(orchestrator, {}),
            ),
            patch(
                "src.workers.tasks.agent_runner.build_unattended_run_model",
                return_value=MagicMock(name="run_model"),
            ),
            patch(
                "fleetmule_agents.core.limits.default_usage_limits",
                return_value=MagicMock(name="usage_limits"),
            ),
            patch(
                "fleetmule_core.services.tasks_service.deliver_output",
                new_callable=AsyncMock,
            ),
            patch(
                "fleetmule_core.services.usage.usage_service.record_usage",
                new_callable=AsyncMock,
            ),
        ):
            from src.workers.tasks.agent_runner import _execute_cron_agent_async

            await _execute_cron_agent_async(task_id=1, run_id=100)

        # Written running with no finish or message, and ended without one.
        assert (RunStatus.running, None, None, None) in written
        assert run.status == RunStatus.success
        assert run.error_message is None


# ---------------------------------------------------------------------------
# One-shot output guard
# ---------------------------------------------------------------------------


class TestOutputGuard:
    async def test_interactive_first_turn_triggers_one_corrective_turn(self):
        """An interactive first turn triggers exactly one corrective turn with
        message_history continuation, then succeeds with the clean output."""
        from fleetmule_core.models.scheduled_task import RunStatus

        from src.workers.tasks.agent_runner import _CORRECTIVE_MESSAGE

        task = _make_task()
        run = _make_run()
        user = _make_user()
        client = _make_client()
        mock_db = _make_mock_db(task=task, run=run, user=user, client=client)

        mock_orchestrator = MagicMock()
        interactive_result = _make_agent_result(
            "Would you like me to include archived drivers too?",
            input_tokens=5,
            output_tokens=8,
        )
        clean_result = _make_agent_result(
            "Final report: 3 drivers need attention this week, see details above.",
            input_tokens=7,
            output_tokens=15,
        )
        mock_orchestrator.run = AsyncMock(
            side_effect=[interactive_result, clean_result]
        )

        mock_deliver = AsyncMock()

        with (
            patch(
                "src.workers.tasks.agent_runner.get_async_db",
                return_value=_async_db_ctx(mock_db),
            ),
            patch("src.workers.tasks.agent_runner.ensure_worker_agents_configured"),
            patch(
                "fleetmule_core.services.usage.usage_service.check_credit_limit",
                new_callable=AsyncMock,
                return_value=(True, 0, 500_000),
            ),
            patch(
                "fleetmule_agents.orchestrator.build_orchestrator",
                return_value=(mock_orchestrator, {}),
            ),
            patch(
                "src.workers.tasks.agent_runner.build_unattended_run_model",
                return_value=MagicMock(name="run_model"),
            ),
            patch(
                "fleetmule_agents.core.limits.default_usage_limits",
                return_value=MagicMock(name="usage_limits"),
            ),
            patch(
                "fleetmule_core.services.tasks_service.deliver_output",
                mock_deliver,
            ),
            patch(
                "fleetmule_core.services.usage.usage_service.record_usage",
                new_callable=AsyncMock,
            ),
        ):
            from src.workers.tasks.agent_runner import _execute_cron_agent_async

            await _execute_cron_agent_async(task_id=1, run_id=100)

        assert mock_orchestrator.run.await_count == 2
        # Second (corrective) call continues message_history from the first result.
        second_call_kwargs = mock_orchestrator.run.await_args_list[1].kwargs
        first_call_args = mock_orchestrator.run.await_args_list[1].args
        assert first_call_args[0] == _CORRECTIVE_MESSAGE
        assert second_call_kwargs["message_history"] == ["<prior turn messages>"]

        assert run.status == RunStatus.success
        assert (
            run.output_text
            == "Final report: 3 drivers need attention this week, see details above."
        )
        # Tokens summed across both turns.
        assert run.input_tokens == 5 + 7
        assert run.output_tokens == 8 + 15
        mock_deliver.assert_awaited_once()

    async def test_still_interactive_after_corrective_turn_fails_run_and_skips_delivery(
        self,
    ):
        """If the corrective turn STILL looks interactive, the run fails and
        deliver_output is never called — no junk is sent to any channel."""
        from fleetmule_core.models.scheduled_task import RunStatus

        task = _make_task()
        run = _make_run()
        user = _make_user()
        client = _make_client()
        mock_db = _make_mock_db(task=task, run=run, user=user, client=client)

        mock_orchestrator = MagicMock()
        interactive_result_1 = _make_agent_result("Which company should I check?")
        interactive_result_2 = _make_agent_result("Please confirm before I proceed.")
        mock_orchestrator.run = AsyncMock(
            side_effect=[interactive_result_1, interactive_result_2]
        )

        mock_deliver = AsyncMock()

        with (
            patch(
                "src.workers.tasks.agent_runner.get_async_db",
                return_value=_async_db_ctx(mock_db),
            ),
            patch("src.workers.tasks.agent_runner.ensure_worker_agents_configured"),
            patch(
                "fleetmule_core.services.usage.usage_service.check_credit_limit",
                new_callable=AsyncMock,
                return_value=(True, 0, 500_000),
            ),
            patch(
                "fleetmule_agents.orchestrator.build_orchestrator",
                return_value=(mock_orchestrator, {}),
            ),
            patch(
                "src.workers.tasks.agent_runner.build_unattended_run_model",
                return_value=MagicMock(name="run_model"),
            ),
            patch(
                "fleetmule_agents.core.limits.default_usage_limits",
                return_value=MagicMock(name="usage_limits"),
            ),
            patch(
                "fleetmule_core.services.tasks_service.deliver_output",
                mock_deliver,
            ),
            patch(
                "fleetmule_core.services.usage.usage_service.record_usage",
                new_callable=AsyncMock,
            ) as mock_record_usage,
        ):
            from src.workers.tasks.agent_runner import _execute_cron_agent_async

            await _execute_cron_agent_async(task_id=1, run_id=100)

        assert mock_orchestrator.run.await_count == 2
        assert run.status == RunStatus.failed
        assert "report" in run.error_message.lower()
        mock_deliver.assert_not_called()
        # A failed run books no tokens but must still leave a countable row —
        # otherwise cron failures are invisible to per-carrier failure counts.
        mock_record_usage.assert_awaited_once()
        usage_kwargs = mock_record_usage.call_args.kwargs
        assert usage_kwargs["input_tokens"] == 0
        assert usage_kwargs["output_tokens"] == 0
        assert usage_kwargs["metadata"]["error"] == "run_failed"


# ---------------------------------------------------------------------------
# Preflight failures still book a usage row
# ---------------------------------------------------------------------------


class TestPreflightUsageRow:
    async def test_preflight_failure_books_zero_token_usage_row(self):
        """A run that failed preflight — before the agent ever ran — still
        books its zero-token usage row; unbooked failures are invisible to
        per-carrier failure counts."""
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
            patch(
                "fleetmule_core.services.usage.usage_service.record_usage",
                new_callable=AsyncMock,
            ) as mock_usage,
        ):
            from src.workers.tasks.agent_runner import _execute_cron_agent_async

            await _execute_cron_agent_async(task_id=1, run_id=100)

        assert run.status == RunStatus.failed
        mock_usage.assert_awaited_once()
        usage_kwargs = mock_usage.await_args.kwargs
        assert usage_kwargs["input_tokens"] == 0
        assert usage_kwargs["output_tokens"] == 0
        assert usage_kwargs["metadata"]["error"] == "run_failed"
