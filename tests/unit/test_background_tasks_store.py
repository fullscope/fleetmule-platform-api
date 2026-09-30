"""Unit tests for the background agent job store (Redis-backed, no real Redis)."""

from __future__ import annotations

import json
from unittest.mock import AsyncMock, MagicMock, patch

import pytest

from src.services.chat import background_tasks as store
from tests.fakes import FakeRedis


def _seed_job(redis: FakeRedis, job_id: str, user_id: int, status: str) -> None:
    redis.kv[store.JOB_KEY.format(job_id=job_id)] = json.dumps(
        {"job_id": job_id, "status": status, "user_id": user_id}
    )
    redis.sets.setdefault(store.USER_JOBS_KEY.format(user_id=user_id), set()).add(
        job_id
    )


class TestJobStore:
    async def test_load_save_update_roundtrip(self):
        redis = FakeRedis()
        job = {"job_id": "j1", "status": store.STATUS_QUEUED, "title": "t"}
        await store.save_job(redis, job)

        loaded = await store.load_job(redis, "j1")
        assert loaded == job
        assert redis.ttls[store.JOB_KEY.format(job_id="j1")] == store.JOB_TTL_SECONDS

        updated = await store.update_job(redis, "j1", status=store.STATUS_RUNNING)
        assert updated["status"] == store.STATUS_RUNNING
        assert (await store.load_job(redis, "j1"))["status"] == store.STATUS_RUNNING

    async def test_update_missing_job_returns_none(self):
        assert await store.update_job(FakeRedis(), "nope", status="x") is None

    async def test_count_active_prunes_finished_and_missing(self):
        redis = FakeRedis()
        _seed_job(redis, "a", 1, store.STATUS_QUEUED)
        _seed_job(redis, "b", 1, store.STATUS_RUNNING)
        _seed_job(redis, "c", 1, store.STATUS_SUCCEEDED)
        # "d" is in the index but its job key expired.
        redis.sets[store.USER_JOBS_KEY.format(user_id=1)].add("d")

        assert await store.count_active_jobs(redis, 1) == 2
        assert redis.sets[store.USER_JOBS_KEY.format(user_id=1)] == {"a", "b"}

    async def test_count_active_on_empty_index(self):
        assert await store.count_active_jobs(FakeRedis(), 99) == 0

    async def test_make_redis_without_url_names_the_cause(self):
        """A missing URL otherwise surfaces as an opaque parser error."""
        settings = MagicMock()
        settings.REDIS_URL = None
        with patch.object(store, "get_settings", return_value=settings):
            with pytest.raises(RuntimeError, match="REDIS_URL"):
                store.make_redis()


class TestSubmitBackgroundTask:
    @pytest.fixture(autouse=True)
    def _credit(self):
        """The carrier has credit left unless a test says otherwise."""
        self.credit = AsyncMock(return_value=True)
        with patch.object(store, "_within_credit_limit", self.credit):
            yield

    async def test_missing_client_id_returns_sentinel(self):
        redis = FakeRedis()
        with patch.object(store, "make_redis", return_value=redis):
            ack = await store.submit_background_task(
                user_id=1,
                client_id=None,
                conversation_id="conv",
                title="Audit",
                task="Do it.",
            )
        assert ack.startswith("[ERROR:BACKGROUND_SUBMIT_FAILED]")
        assert not redis.kv
        self.credit.assert_not_awaited()

    async def test_exhausted_credit_queues_nothing(self):
        redis = FakeRedis()
        task_mock = MagicMock()
        self.credit.return_value = False
        with (
            patch.object(store, "make_redis", return_value=redis),
            patch(
                "src.workers.tasks.background_agent.execute_background_agent",
                task_mock,
            ),
        ):
            ack = await store.submit_background_task(
                user_id=1,
                client_id=10,
                conversation_id="conv",
                title="Audit",
                task="Do it.",
            )
        assert ack.startswith("[ERROR:CREDIT_LIMIT_REACHED]")
        # Retrying cannot succeed, and doing it inline spends the same credit.
        assert "resets on the 1st" in ack
        assert "Do not do the work in this conversation" in ack
        self.credit.assert_awaited_once_with(10)
        task_mock.delay.assert_not_called()
        assert not redis.kv

    async def test_failed_credit_lookup_raises_and_queues_nothing(self):
        """The calling tool turns a raise into "do the work inline"; a lookup
        that failed must not queue a job nobody judged."""
        redis = FakeRedis()
        task_mock = MagicMock()
        self.credit.side_effect = RuntimeError("database down")
        with (
            patch.object(store, "make_redis", return_value=redis),
            patch(
                "src.workers.tasks.background_agent.execute_background_agent",
                task_mock,
            ),
            pytest.raises(RuntimeError, match="database down"),
        ):
            await store.submit_background_task(
                user_id=1,
                client_id=10,
                conversation_id="conv",
                title="Audit",
                task="Do it.",
            )
        task_mock.delay.assert_not_called()
        assert not redis.kv

    async def test_happy_path_persists_then_enqueues_then_acks(self):
        redis = FakeRedis()
        task_mock = MagicMock()
        with (
            patch.object(store, "make_redis", return_value=redis),
            patch(
                "src.workers.tasks.background_agent.execute_background_agent",
                task_mock,
            ),
        ):
            ack = await store.submit_background_task(
                user_id=1,
                client_id=10,
                conversation_id="conv-1",
                title="Fleet audit",
                task="Audit every vehicle.",
            )

        assert "Fleet audit" in ack
        assert "posted to this conversation" in ack
        task_mock.delay.assert_called_once()
        (job_id,) = task_mock.delay.call_args[0]
        job = json.loads(redis.kv[store.JOB_KEY.format(job_id=job_id)])
        assert job["status"] == store.STATUS_QUEUED
        assert job["client_id"] == 10
        assert job["conversation_id"] == "conv-1"
        assert job_id in redis.sets[store.USER_JOBS_KEY.format(user_id=1)]
        assert job_id[:8] in ack

    async def test_cap_reached_returns_sentinel_without_enqueue(self):
        redis = FakeRedis()
        for i in range(store.MAX_ACTIVE_PER_USER):
            _seed_job(redis, f"j{i}", 1, store.STATUS_RUNNING)
        task_mock = MagicMock()
        with (
            patch.object(store, "make_redis", return_value=redis),
            patch(
                "src.workers.tasks.background_agent.execute_background_agent",
                task_mock,
            ),
        ):
            ack = await store.submit_background_task(
                user_id=1,
                client_id=10,
                conversation_id="conv",
                title="One more",
                task="Do it.",
            )
        assert ack.startswith("[ERROR:BACKGROUND_LIMIT_REACHED]")
        task_mock.delay.assert_not_called()

    async def test_enqueue_failure_withdraws_job_state_and_raises(self):
        redis = FakeRedis()
        task_mock = MagicMock()
        task_mock.delay.side_effect = RuntimeError("broker down")
        raised = False
        with (
            patch.object(store, "make_redis", return_value=redis),
            patch(
                "src.workers.tasks.background_agent.execute_background_agent",
                task_mock,
            ),
        ):
            try:
                await store.submit_background_task(
                    user_id=1,
                    client_id=10,
                    conversation_id="conv",
                    title="Audit",
                    task="Do it.",
                )
            except RuntimeError:
                raised = True
        assert raised
        # No job key survives — the ack's promise was never made, so nothing
        # may sit in "queued" forever.
        assert not [k for k in redis.kv if k.startswith("bg_agent:job:")]
        assert not redis.sets.get(store.USER_JOBS_KEY.format(user_id=1))


class TestWithinCreditLimit:
    @pytest.mark.parametrize("allowed", [False, True])
    async def test_asks_for_the_carriers_molly_budget_on_its_own_session(self, allowed):
        from fleetmule_core.services.usage.constants import CATEGORY_MOLLY_AGENT

        session = MagicMock()
        factory = MagicMock()
        factory.return_value.__aenter__ = AsyncMock(return_value=session)
        factory.return_value.__aexit__ = AsyncMock(return_value=False)
        check = AsyncMock(return_value=(allowed, 499_100, 500_000))
        with (
            patch("fleetmule_core.db.session.async_session_factory", factory),
            patch(
                "fleetmule_core.services.usage.usage_service.check_credit_limit",
                check,
            ),
        ):
            assert await store._within_credit_limit(63) is allowed
        check.assert_awaited_once_with(session, 63, CATEGORY_MOLLY_AGENT)


class TestCorruptState:
    """A job blob can be truncated or half-written by an evicted/crashed
    writer. Reads must degrade instead of raising into the caller."""

    async def test_unreadable_job_reads_as_missing(self):
        redis = FakeRedis()
        redis.kv[store.JOB_KEY.format(job_id="j1")] = "{not json"
        assert await store.load_job(redis, "j1") is None

    async def test_unreadable_job_is_pruned_from_the_user_index(self):
        redis = FakeRedis()
        redis.kv[store.JOB_KEY.format(job_id="bad")] = "{not json"
        redis.sets[store.USER_JOBS_KEY.format(user_id=1)] = {"bad"}
        assert await store.count_active_jobs(redis, 1) == 0
        assert redis.sets[store.USER_JOBS_KEY.format(user_id=1)] == set()
