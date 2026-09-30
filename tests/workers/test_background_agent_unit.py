"""Unit tests for _execute_background_agent_async(): idempotency, preflights,
delivery, and job-state transitions.

Strategy mirrors tests/workers/test_agent_runner_preflights.py — pure
mock/patch testing against a mocked AsyncSession and an in-memory Redis
stand-in; no real DB/Redis/LLM calls.
"""

from __future__ import annotations

import json
from contextlib import ExitStack, asynccontextmanager
from datetime import UTC, datetime
from types import SimpleNamespace
from unittest.mock import AsyncMock, MagicMock, patch

import fleetmule_agents.background  # noqa: F401 — registers submodule for patch()
import fleetmule_agents.core.turn_note  # noqa: F401
import fleetmule_agents.orchestrator  # noqa: F401
import pytest
from fleetmule_agents.core.config import AgentsConfig, configure

from src.services.chat import background_tasks as store
from src.workers.tasks.background_agent import _execute_background_agent_async
from tests.fakes import FakeRedis

# ---------------------------------------------------------------------------
# Helpers
# ---------------------------------------------------------------------------


@pytest.fixture(autouse=True)
def _agents_config() -> AgentsConfig:
    """Register a minimal AgentsConfig so _current_config() never raises —
    the run path reads it for usage limits and the API base URL."""
    cfg = AgentsConfig(
        orchestrator_models=["google-gla:gemini-2.5-flash"],
        domain_models=["google-gla:gemini-2.5-flash"],
        vision_models=["google-gla:gemini-2.5-flash"],
        audio_models=["google-gla:gemini-2.5-flash"],
        enforce_models=["google-gla:gemini-2.5-flash"],
        google_api_key="test",
    )
    configure(cfg)
    return cfg


def _seed_job(
    redis: FakeRedis,
    *,
    job_id: str = "job1",
    status: str = store.STATUS_QUEUED,
    started_at: str | None = None,
) -> dict:
    job = {
        "job_id": job_id,
        "status": status,
        "title": "Fleet audit",
        "task": "Audit every vehicle for missing documents.",
        "user_id": 5,
        "client_id": 10,
        "conversation_id": "aaaaaaaa-bbbb-cccc-dddd-eeeeeeeeffff",
        "created_at": datetime.now(UTC).isoformat(),
        "started_at": started_at,
        "finished_at": None,
        "error": None,
    }
    redis.kv[store.JOB_KEY.format(job_id=job_id)] = json.dumps(job)
    return job


def _job_state(redis: FakeRedis, job_id: str = "job1") -> dict:
    return json.loads(redis.kv[store.JOB_KEY.format(job_id=job_id)])


def _make_mock_db(
    *,
    conversation=...,
    user=...,
    membership_found: bool = True,
):
    from fleetmule_core.models.carrier import Carrier as Client
    from fleetmule_core.models.chat import ChatConversation
    from fleetmule_core.models.user import User

    if conversation is ...:
        conversation = MagicMock()
        conversation.client_id = 10
    if user is ...:
        user = MagicMock()
        user.id = 5
        user.is_active = True
        user.role = None

    client = MagicMock()
    client.name = "Acme Trucking"

    def _get_side_effect(model_class, obj_id):
        if model_class is ChatConversation:
            return conversation
        if model_class is User:
            return user
        if model_class is Client:
            return client
        return None

    mock_db = AsyncMock()
    mock_db.get = AsyncMock(side_effect=_get_side_effect)
    mock_result = MagicMock()
    mock_result.first.return_value = MagicMock() if membership_found else None
    mock_db.execute = AsyncMock(return_value=mock_result)
    mock_db.add = MagicMock()
    mock_db.commit = AsyncMock()
    mock_db.refresh = AsyncMock()
    mock_db.rollback = AsyncMock()
    return mock_db


def _async_db_ctx(mock_db):
    @asynccontextmanager
    async def _ctx():
        yield mock_db

    return _ctx()


def _outcome(
    *,
    output: str = "All 12 vehicles audited; 2 are missing insurance documents.",
    validated: bool = True,
    attempts: int = 1,
) -> SimpleNamespace:
    return SimpleNamespace(
        output=output,
        validated=validated,
        attempts=attempts,
        input_tokens=100,
        output_tokens=50,
        feedback=None,
        messages=["<messages>"],
    )


def _patch_stack(
    mock_db,
    redis,
    *,
    outcome=None,
    run_side_effect=None,
    pause_refusal: str | None = None,
) -> ExitStack:
    """Enter the full patch stack for a run that reaches the orchestrator.

    Molly is not paused unless *pause_refusal* says why she is.
    """
    run_mock = AsyncMock(return_value=outcome)
    if run_side_effect is not None:
        run_mock = AsyncMock(side_effect=run_side_effect)
    patches = [
        patch(
            "src.workers.tasks.background_agent.get_async_db",
            MagicMock(return_value=_async_db_ctx(mock_db)),
        ),
        patch(
            "src.workers.headless_run.pause_refusal",
            AsyncMock(return_value=pause_refusal),
        ),
        patch("src.workers.tasks.background_agent.make_redis", return_value=redis),
        patch("src.workers.tasks.background_agent.ensure_worker_agents_configured"),
        patch(
            "src.workers.tasks.background_agent.build_unattended_run_model",
            return_value=MagicMock(),
        ),
        patch(
            "src.workers.tasks.background_agent.build_enforce_model",
            return_value=None,
        ),
        patch(
            "fleetmule_core.services.usage.usage_service.record_usage",
            AsyncMock(),
        ),
        patch(
            "fleetmule_agents.orchestrator.build_orchestrator",
            return_value=(MagicMock(), {}),
        ),
        patch("fleetmule_agents.background.run_background_task", run_mock),
        patch("fleetmule_agents.background.build_validator_agent", MagicMock()),
        patch("fleetmule_agents.core.turn_note.molly_turn_span", MagicMock()),
        patch("fleetmule_agents.core.turn_note.build_turn_note", return_value={}),
        patch(
            "fleetmule_agents.core.turn_note.current_trace_id", return_value="trace1"
        ),
    ]
    stack = ExitStack()
    for p in patches:
        stack.enter_context(p)
    return stack


def _added_models(mock_db, model_class) -> list:
    return [
        c.args[0]
        for c in mock_db.add.call_args_list
        if isinstance(c.args[0], model_class)
    ]


# ---------------------------------------------------------------------------
# Unattended-run policy
# ---------------------------------------------------------------------------


class TestPromptPrefixPolicy:
    """The prefix is this run's only restraint on an unsupervised agent that
    holds the full write-capable toolset, so its clauses are pinned here."""

    def _prefix(self) -> str:
        from src.workers.tasks.background_agent import (
            _build_background_prompt_prefix,
        )

        return _build_background_prompt_prefix("Acme Trucking", 10, "Fleet audit")

    def test_scopes_writes_to_what_the_task_asked_for(self):
        """Without this the agent may act on instructions embedded in the
        records it reads, with nobody watching — the same restraint the
        scheduled runner carries."""
        prefix = self._prefix()
        assert "read-only" in prefix
        assert "ONLY where the task below explicitly asks for it" in prefix

    def test_forbids_delivery_tools_and_recursion(self):
        prefix = self._prefix()
        assert "Do NOT use messaging/delivery tools" in prefix
        assert "do NOT call start_background_task" in prefix

    def test_states_the_carrier_and_forbids_questions(self):
        prefix = self._prefix()
        assert "client_id=10" in prefix
        assert "Acme Trucking" in prefix
        assert "NEVER ask a question" in prefix


# ---------------------------------------------------------------------------
# Idempotency / job-state guards
# ---------------------------------------------------------------------------


class TestJobStateGuards:
    async def test_missing_job_is_a_noop(self):
        redis = FakeRedis()
        db_factory = MagicMock()
        with (
            patch("src.workers.tasks.background_agent.make_redis", return_value=redis),
            patch("src.workers.tasks.background_agent.get_async_db", db_factory),
        ):
            await _execute_background_agent_async("missing")
        db_factory.assert_not_called()

    async def test_finished_job_is_not_rerun(self):
        redis = FakeRedis()
        _seed_job(redis, status=store.STATUS_SUCCEEDED)
        db_factory = MagicMock()
        with (
            patch("src.workers.tasks.background_agent.make_redis", return_value=redis),
            patch("src.workers.tasks.background_agent.get_async_db", db_factory),
        ):
            await _execute_background_agent_async("job1")
        db_factory.assert_not_called()
        assert _job_state(redis)["status"] == store.STATUS_SUCCEEDED

    async def test_failed_job_is_not_rerun(self):
        """The failure notice was already posted; a re-run would post a
        second message for the same job."""
        redis = FakeRedis()
        _seed_job(redis, status=store.STATUS_FAILED)
        db_factory = MagicMock()
        with (
            patch("src.workers.tasks.background_agent.make_redis", return_value=redis),
            patch("src.workers.tasks.background_agent.get_async_db", db_factory),
        ):
            await _execute_background_agent_async("job1")
        db_factory.assert_not_called()

    async def test_running_job_is_reclaimed_rather_than_abandoned(self):
        """Reaching this coroutine with the job already ``running`` means the
        broker redelivered it, which only happens after the previous worker
        died. Skipping would strand the job in ``running`` forever and the
        user would never receive the result they were promised."""
        from fleetmule_core.models.chat import ChatMessage

        redis = FakeRedis()
        _seed_job(
            redis,
            status=store.STATUS_RUNNING,
            started_at=datetime.now(UTC).isoformat(),
        )
        mock_db = _make_mock_db()
        with _patch_stack(mock_db, redis, outcome=_outcome()):
            await _execute_background_agent_async("job1")
        assert _job_state(redis)["status"] == store.STATUS_SUCCEEDED
        assert _added_models(mock_db, ChatMessage)

    async def test_unknown_status_is_refused(self):
        redis = FakeRedis()
        _seed_job(redis, status="bogus")
        db_factory = MagicMock()
        with (
            patch("src.workers.tasks.background_agent.make_redis", return_value=redis),
            patch("src.workers.tasks.background_agent.get_async_db", db_factory),
        ):
            await _execute_background_agent_async("job1")
        db_factory.assert_not_called()


# ---------------------------------------------------------------------------
# Submit → execute, across the real store
# ---------------------------------------------------------------------------


class TestSubmitToDelivery:
    async def test_a_submitted_job_is_executed_and_delivered(self):
        """Walks the promise the feature makes: what the chat turn queues is
        what the worker runs, and its result lands in the conversation.

        Both halves share one Redis and neither uses a hand-built job dict,
        so a change to the job's shape on either side fails here — the unit
        tests on each side would happily keep agreeing with their own fake.
        """
        from fleetmule_core.models.chat import ChatMessage

        redis = FakeRedis()
        conversation_id = "aaaaaaaa-bbbb-cccc-dddd-eeeeeeeeffff"
        enqueued = MagicMock()

        with (
            patch("src.services.chat.background_tasks.make_redis", return_value=redis),
            patch.object(store, "_within_credit_limit", AsyncMock(return_value=True)),
            patch(
                "src.workers.tasks.background_agent.execute_background_agent",
                enqueued,
            ),
        ):
            ack = await store.submit_background_task(
                user_id=5,
                client_id=10,
                conversation_id=conversation_id,
                title="Fleet audit",
                task="Audit every vehicle for missing documents.",
            )

        assert not ack.startswith("[ERROR:")
        (job_id,) = enqueued.delay.call_args[0]

        mock_db = _make_mock_db()
        outcome = _outcome()
        with _patch_stack(mock_db, redis, outcome=outcome):
            await _execute_background_agent_async(job_id)

        (message,) = _added_models(mock_db, ChatMessage)
        assert outcome.output in message.content
        assert str(message.conversation_id) == conversation_id
        assert _job_state(redis, job_id)["status"] == store.STATUS_SUCCEEDED

    async def test_the_task_text_reaches_the_run_unaltered(self):
        """The submitted instructions are what the agent is asked to do."""
        redis = FakeRedis()
        enqueued = MagicMock()
        task_text = "Audit every vehicle for missing insurance documents."

        with (
            patch("src.services.chat.background_tasks.make_redis", return_value=redis),
            patch.object(store, "_within_credit_limit", AsyncMock(return_value=True)),
            patch(
                "src.workers.tasks.background_agent.execute_background_agent",
                enqueued,
            ),
        ):
            await store.submit_background_task(
                user_id=5,
                client_id=10,
                conversation_id="aaaaaaaa-bbbb-cccc-dddd-eeeeeeeeffff",
                title="Fleet audit",
                task=task_text,
            )
        (job_id,) = enqueued.delay.call_args[0]

        with _patch_stack(_make_mock_db(), redis, outcome=_outcome()):
            await _execute_background_agent_async(job_id)
            # Read inside the block: the patch is undone on exit.
            _orchestrator, submitted_task = (
                fleetmule_agents.background.run_background_task.await_args[0]
            )

        assert submitted_task == task_text


# ---------------------------------------------------------------------------
# Success path
# ---------------------------------------------------------------------------


class TestSuccessPath:
    async def test_result_delivered_and_job_succeeded(self):
        from fleetmule_core.models.chat import ChatMessage
        from fleetmule_core.models.notification import UserNotification

        redis = FakeRedis()
        _seed_job(redis)
        mock_db = _make_mock_db()
        outcome = _outcome()
        with _patch_stack(mock_db, redis, outcome=outcome):
            await _execute_background_agent_async("job1")

        messages = _added_models(mock_db, ChatMessage)
        assert len(messages) == 1
        assert messages[0].role == "assistant"
        assert "Fleet audit" in messages[0].content
        assert outcome.output in messages[0].content
        assert messages[0].input_tokens == 100

        notifications = _added_models(mock_db, UserNotification)
        assert len(notifications) == 1
        assert notifications[0].user_id == 5
        assert "?c=" in notifications[0].action_url

        job = _job_state(redis)
        assert job["status"] == store.STATUS_SUCCEEDED
        assert job["validated"] is True

    async def test_run_prices_into_the_usage_row(self):
        """A cost bucket rides on the deps so every model call in the run
        prices into it, and the total lands on the usage record — otherwise
        the priciest runs on the platform book NULL cost."""
        from decimal import Decimal

        from fleetmule_agents.core.cost_tracking import COST_BUCKET_KEY, RunCostBucket

        redis = FakeRedis()
        _seed_job(redis)
        mock_db = _make_mock_db()
        record_usage = AsyncMock()

        async def _spend(orchestrator, task, *, deps, **kwargs):
            """Stand in for the agent run: charge the bucket it was handed."""
            bucket = deps.metadata[COST_BUCKET_KEY]
            assert isinstance(bucket, RunCostBucket)
            bucket.total_usd += Decimal("0.42")
            return _outcome()

        with _patch_stack(mock_db, redis, run_side_effect=_spend):
            with patch(
                "fleetmule_core.services.usage.usage_service.record_usage",
                record_usage,
            ):
                await _execute_background_agent_async("job1")

        record_usage.assert_awaited_once()
        kwargs = record_usage.await_args.kwargs
        assert kwargs["cost_usd"] == Decimal("0.42")
        assert kwargs["source"] == "background_agent"
        assert kwargs["carrier_id"] == 10

    async def test_the_run_is_marked_unattended(self):
        """Nobody is present to confirm anything in a background run."""
        redis = FakeRedis()
        _seed_job(redis)
        seen = {}

        async def _capture(orchestrator, task, *, deps, **kwargs):
            seen["metadata"] = dict(deps.metadata)
            return _outcome()

        with _patch_stack(_make_mock_db(), redis, run_side_effect=_capture):
            await _execute_background_agent_async("job1")

        assert seen["metadata"]["unattended"] is True

    async def test_notification_is_scoped_to_the_carrier_that_did_the_work(self):
        """A job submitted from a global (carrier-less) conversation still
        belongs to the carrier it ran against; only the deep link follows the
        conversation."""
        from fleetmule_core.models.notification import UserNotification

        redis = FakeRedis()
        _seed_job(redis)
        global_conversation = MagicMock()
        global_conversation.client_id = None
        mock_db = _make_mock_db(conversation=global_conversation)

        with _patch_stack(mock_db, redis, outcome=_outcome()):
            await _execute_background_agent_async("job1")

        (notification,) = _added_models(mock_db, UserNotification)
        assert notification.client_id == 10
        assert notification.action_url.startswith("/chat?c=")

    async def test_unvalidated_result_carries_caveat(self):
        from fleetmule_core.models.chat import ChatMessage

        redis = FakeRedis()
        _seed_job(redis)
        mock_db = _make_mock_db()
        with _patch_stack(mock_db, redis, outcome=_outcome(validated=False)):
            await _execute_background_agent_async("job1")

        (message,) = _added_models(mock_db, ChatMessage)
        assert "couldn't fully verify" in message.content
        assert _job_state(redis)["validated"] is False


# ---------------------------------------------------------------------------
# Failure paths
# ---------------------------------------------------------------------------


class TestPausedMolly:
    """A paused Molly starts no background job: nothing it changed would stand."""

    @pytest.mark.parametrize(
        ("status", "consequence"),
        [
            (store.STATUS_QUEUED, "so it did not start."),
            (store.STATUS_RUNNING, "so it was not run again."),
        ],
        ids=["queued", "reclaimed"],
    )
    async def test_the_job_is_refused_in_the_conversation_before_any_model(
        self, status: str, consequence: str
    ):
        """Asked about the job's own carrier, which a global conversation lacks.

        A job reclaimed from a worker that died may have done part of its work,
        so it is not said never to have started; and nobody is told to ask
        again, which would only be refused again.
        """
        import fleetmule_agents.background as background
        from fleetmule_core.models.chat import ChatMessage
        from fleetmule_core.services.usage import usage_service

        from src.workers.tasks import background_agent

        redis = FakeRedis()
        started = (
            datetime.now(UTC).isoformat() if status == store.STATUS_RUNNING else None
        )
        _seed_job(redis, status=status, started_at=started)
        global_conversation = MagicMock()
        global_conversation.client_id = None
        mock_db = _make_mock_db(conversation=global_conversation)
        refusal = AsyncMock(
            return_value="Molly is paused for this carrier (Audit week)"
        )
        with (
            _patch_stack(mock_db, redis, outcome=_outcome()),
            patch("src.workers.headless_run.pause_refusal", refusal),
        ):
            await _execute_background_agent_async("job1")

            background_agent.ensure_worker_agents_configured.assert_not_called()
            background.run_background_task.assert_not_awaited()
            usage_service.record_usage.assert_not_awaited()

        refusal.assert_awaited_once_with(mock_db, 10)
        expected = f"Molly is paused for this carrier (Audit week), {consequence}"
        (message,) = _added_models(mock_db, ChatMessage)
        assert expected in message.content
        assert "run it again" not in message.content
        job = _job_state(redis)
        assert (job["status"], job["error"]) == (store.STATUS_FAILED, expected)

    async def test_a_check_that_failed_says_so_and_offers_a_retry(self):
        """Molly may not be paused at all, so asking again is worth it."""
        from fleetmule_core.models.chat import ChatMessage

        from src.workers.headless_run import PAUSE_CHECK_FAILED

        redis = FakeRedis()
        _seed_job(redis)
        mock_db = _make_mock_db()
        with _patch_stack(
            mock_db, redis, outcome=_outcome(), pause_refusal=PAUSE_CHECK_FAILED
        ):
            await _execute_background_agent_async("job1")

        (message,) = _added_models(mock_db, ChatMessage)
        assert f"{PAUSE_CHECK_FAILED}, so it did not start." in message.content
        assert "You can ask me to run it again." in message.content


class TestFailurePaths:
    async def test_conversation_gone_fails_without_delivery(self):
        redis = FakeRedis()
        _seed_job(redis)
        mock_db = _make_mock_db(conversation=None)
        with _patch_stack(mock_db, redis, outcome=_outcome()):
            await _execute_background_agent_async("job1")
        mock_db.add.assert_not_called()
        job = _job_state(redis)
        assert job["status"] == store.STATUS_FAILED
        assert job["error"] == "conversation deleted"

    async def test_inactive_user_posts_failure_message(self):
        from fleetmule_core.models.chat import ChatMessage

        redis = FakeRedis()
        _seed_job(redis)
        inactive = MagicMock()
        inactive.id = 5
        inactive.is_active = False
        mock_db = _make_mock_db(user=inactive)
        with _patch_stack(mock_db, redis, outcome=_outcome()):
            await _execute_background_agent_async("job1")

        (message,) = _added_models(mock_db, ChatMessage)
        assert "failed" in message.content
        assert "deactivated" in message.content
        # Asking again is refused the same way until the account changes.
        assert "run it again" not in message.content
        assert _job_state(redis)["status"] == store.STATUS_FAILED

    async def test_no_carrier_membership_posts_failure_message(self):
        from fleetmule_core.models.chat import ChatMessage

        redis = FakeRedis()
        _seed_job(redis)
        mock_db = _make_mock_db(membership_found=False)
        with _patch_stack(mock_db, redis, outcome=_outcome()):
            await _execute_background_agent_async("job1")

        (message,) = _added_models(mock_db, ChatMessage)
        assert "no longer have access" in message.content
        assert "run it again" not in message.content
        assert _job_state(redis)["status"] == store.STATUS_FAILED

    async def test_unopenable_session_marks_the_job_failed(self):
        """A failure outside the database block (no session at all) must
        still reach a terminal state — otherwise the job stays ``running``,
        holds one of the user's slots, and nothing ever retries it."""
        redis = FakeRedis()
        _seed_job(redis)
        db_factory = MagicMock(side_effect=RuntimeError("database unreachable"))

        with (
            patch("src.workers.tasks.background_agent.make_redis", return_value=redis),
            patch("src.workers.tasks.background_agent.get_async_db", db_factory),
            pytest.raises(RuntimeError, match="database unreachable"),
        ):
            await _execute_background_agent_async("job1")

        job = _job_state(redis)
        assert job["status"] == store.STATUS_FAILED
        assert job["finished_at"] is not None

    async def test_abort_path_does_not_mask_the_original_error(self):
        """The abort handler writes to Redis, which may itself be what broke.
        Its own failure must not replace the real cause in the traceback."""
        redis = FakeRedis()
        _seed_job(redis)
        writes = {"count": 0}

        async def _fails_after_the_first_write(*_a, **_kw):
            writes["count"] += 1
            if writes["count"] == 1:
                return None  # the queued → running transition lands
            raise RuntimeError("redis gone")

        db_factory = MagicMock(side_effect=RuntimeError("database unreachable"))
        with (
            patch("src.workers.tasks.background_agent.make_redis", return_value=redis),
            patch("src.workers.tasks.background_agent.get_async_db", db_factory),
            patch(
                "src.workers.tasks.background_agent.update_job",
                _fails_after_the_first_write,
            ),
            pytest.raises(RuntimeError, match="database unreachable"),
        ):
            await _execute_background_agent_async("job1")

        assert writes["count"] == 2, "the abort handler must attempt the status write"

    async def test_run_crash_posts_generic_failure_without_internals(self):
        from fleetmule_core.models.chat import ChatMessage

        redis = FakeRedis()
        _seed_job(redis)
        mock_db = _make_mock_db()
        with _patch_stack(
            mock_db, redis, run_side_effect=RuntimeError("secret stack detail")
        ):
            await _execute_background_agent_async("job1")

        (message,) = _added_models(mock_db, ChatMessage)
        assert "internal error" in message.content
        assert "secret stack detail" not in message.content
        assert _job_state(redis)["status"] == store.STATUS_FAILED


# ---------------------------------------------------------------------------
# Error branches — the paths that only run when something already went wrong
# ---------------------------------------------------------------------------


def _delivery_db(*, failing_commit: int | None = None):
    """Mock session whose Nth commit raises (1-based); others succeed."""
    db = AsyncMock()
    db.add = MagicMock()
    commits = {"n": 0}

    async def _commit():
        commits["n"] += 1
        if failing_commit is not None and commits["n"] == failing_commit:
            raise RuntimeError("write failed")

    db.commit = _commit
    db.refresh = AsyncMock()
    db.rollback = AsyncMock()
    return db


class TestDeliverOutcome:
    """Direct tests of the delivery helper — no orchestrator patch stack."""

    @staticmethod
    def _job() -> dict:
        return {
            "job_id": "job1",
            "title": "Fleet audit",
            "user_id": 5,
            "client_id": 10,
            "conversation_id": "aaaaaaaa-bbbb-cccc-dddd-eeeeeeeeffff",
        }

    async def test_losing_the_notification_does_not_lose_the_result(self):
        """The badge is a convenience; the message is the deliverable. A
        failed notification must not report the result as undelivered."""
        from src.workers.tasks.background_agent import _deliver_outcome

        db = _delivery_db(failing_commit=2)  # message lands, notification does not
        delivered = await _deliver_outcome(
            db,
            self._job(),
            conv_client_id=10,
            outcome=_outcome(),
            error_message=None,
            model_spec="google-gla:gemini-2.5-flash",
        )
        assert delivered is True
        db.rollback.assert_awaited()

    async def test_failed_message_write_reports_undelivered(self):
        from src.workers.tasks.background_agent import _deliver_outcome

        db = _delivery_db(failing_commit=1)
        delivered = await _deliver_outcome(
            db,
            self._job(),
            conv_client_id=10,
            outcome=_outcome(),
            error_message=None,
            model_spec=None,
        )
        assert delivered is False


class TestCreditIsJudgedAtSubmission:
    """ENG-913: a job queued by a turn that then booked the carrier past its
    monthly limit was refused when the worker picked it up — the job paid for
    the turn that promised it. Credit is judged once, at submission."""

    async def test_a_queued_job_runs_after_the_carrier_crosses_its_limit(self):
        from fleetmule_core.models.chat import ChatMessage

        redis = FakeRedis()
        _seed_job(redis)
        mock_db = _make_mock_db()
        over_limit = AsyncMock(return_value=(False, 500_604, 500_000))
        with (
            _patch_stack(mock_db, redis, outcome=_outcome()),
            patch(
                "fleetmule_core.services.usage.usage_service.check_credit_limit",
                over_limit,
            ),
        ):
            await _execute_background_agent_async("job1")

        over_limit.assert_not_awaited()
        (message,) = _added_models(mock_db, ChatMessage)
        assert "background task result" in message.content
        assert _job_state(redis)["status"] == store.STATUS_SUCCEEDED


class TestDeliveryFailureIsRecorded:
    async def test_undelivered_result_marks_the_job_failed(self):
        """A run that produced a result nobody received is not a success —
        the job must not read ``succeeded`` when the chat write was lost."""
        redis = FakeRedis()
        _seed_job(redis)
        mock_db = _make_mock_db()

        with _patch_stack(mock_db, redis, outcome=_outcome()):
            with patch(
                "src.workers.tasks.background_agent._deliver_outcome",
                AsyncMock(return_value=False),
            ):
                await _execute_background_agent_async("job1")

        job = _job_state(redis)
        assert job["status"] == store.STATUS_FAILED
        assert job["error"] == "result delivery failed"


class TestUsageAccountingIsNonFatal:
    async def test_a_failed_usage_write_does_not_sink_the_delivered_result(self):
        """Accounting runs after the result is already in the user's hands,
        so it must never raise into the caller and flip a delivered job to
        failed."""
        from src.workers.tasks.background_agent import _record_run_usage

        with patch(
            "fleetmule_core.services.usage.usage_service.record_usage",
            AsyncMock(side_effect=RuntimeError("usage table unavailable")),
        ):
            await _record_run_usage(
                AsyncMock(),
                {
                    "job_id": "job1",
                    "conversation_id": "aaaaaaaa-bbbb-cccc-dddd-eeeeeeeeffff",
                    "client_id": 10,
                    "user_id": 5,
                },
                outcome=_outcome(),
                cost_bucket=None,
                model_spec="google-gla:gemini-2.5-flash",
                turn_note={},
                turn_trace=None,
            )


class TestUsageLimitIsNotAnInternalError:
    """A task too broad to finish inside one run's budget is a budget
    outcome, not a crash, and re-running it unchanged reaches the same point.

    The run this covers spent 501,740 tokens against a 300,000 limit and told
    the user "an internal error occurred. You can ask me to run it again."
    Both halves were wrong: nothing was broken, and the retry it invited
    costs the same budget for the same failure.
    """

    def _limit_error(self):
        from pydantic_ai.exceptions import UsageLimitExceeded

        return UsageLimitExceeded(
            "The next request would exceed the total_tokens_limit of 300000 "
            "(total_tokens=501740)"
        )

    async def test_the_user_is_not_told_it_was_an_internal_error(self):
        from fleetmule_core.models.chat import ChatMessage

        redis = FakeRedis()
        _seed_job(redis)
        mock_db = _make_mock_db()

        with _patch_stack(mock_db, redis, run_side_effect=self._limit_error()):
            await _execute_background_agent_async("job1")

        (message,) = _added_models(mock_db, ChatMessage)
        assert "internal error" not in message.content
        assert "budget" in message.content

    async def test_the_failure_notice_does_not_invite_an_identical_retry(self):
        from fleetmule_core.models.chat import ChatMessage

        redis = FakeRedis()
        _seed_job(redis)
        mock_db = _make_mock_db()

        with _patch_stack(mock_db, redis, run_side_effect=self._limit_error()):
            await _execute_background_agent_async("job1")

        (message,) = _added_models(mock_db, ChatMessage)
        assert "run it again" not in message.content
        # Says what WOULD work instead, so the user is not simply stopped.
        assert "Narrowing it" in message.content

    async def test_the_job_is_still_recorded_as_failed(self):
        """A budget outcome is not a success — the job row must not read
        succeeded just because the failure was handled gracefully."""
        redis = FakeRedis()
        _seed_job(redis)
        mock_db = _make_mock_db()

        with _patch_stack(mock_db, redis, run_side_effect=self._limit_error()):
            await _execute_background_agent_async("job1")

        job = _job_state(redis)
        assert job["status"] == store.STATUS_FAILED
        assert "budget" in job["error"]

    async def test_an_ordinary_failure_still_offers_the_retry(self):
        """The retry advice is right for everything else and must survive."""
        from fleetmule_core.models.chat import ChatMessage

        redis = FakeRedis()
        _seed_job(redis)
        mock_db = _make_mock_db()

        with _patch_stack(mock_db, redis, run_side_effect=RuntimeError("boom")):
            await _execute_background_agent_async("job1")

        (message,) = _added_models(mock_db, ChatMessage)
        assert "an internal error occurred." in message.content
        assert "You can ask me to run it again." in message.content

    async def test_a_failure_before_the_agent_imports_is_still_handled(self):
        """The `except` clause is evaluated for every raise in the body,
        including the lines that run before the agent imports bind."""
        from fleetmule_core.models.chat import ChatMessage

        redis = FakeRedis()
        _seed_job(redis)
        mock_db = _make_mock_db()

        with _patch_stack(mock_db, redis, outcome=_outcome()):
            with patch(
                "src.workers.tasks.background_agent.ensure_worker_agents_configured",
                side_effect=RuntimeError("agents not configured"),
            ):
                await _execute_background_agent_async("job1")

        (message,) = _added_models(mock_db, ChatMessage)
        assert "an internal error occurred." in message.content
