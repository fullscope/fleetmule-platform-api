"""Unit tests for the background agent job store (Redis-backed, no real Redis)."""

from __future__ import annotations

import json
from unittest.mock import MagicMock, patch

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
