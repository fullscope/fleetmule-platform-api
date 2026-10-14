"""Tests for Celery task retry configuration and poll_due_tasks Redis lock."""

from __future__ import annotations

from unittest.mock import AsyncMock, MagicMock, patch

import pytest

# ---------------------------------------------------------------------------
# Helpers
# ---------------------------------------------------------------------------


def _get_autoretry_for(task_fn) -> tuple:
    """Return the autoretry_for tuple registered on a Celery task."""
    # Celery stores retry config on the task class instance
    return getattr(task_fn, "autoretry_for", ())


def _get_max_retries(task_fn) -> int | None:
    return getattr(task_fn, "max_retries", None)


def _get_retry_backoff(task_fn) -> bool:
    return getattr(task_fn, "retry_backoff", False)


# ---------------------------------------------------------------------------
# 1. Autoretry config assertions
# ---------------------------------------------------------------------------


class TestTaskRetryConfig:
    """Each task that can fail transiently must declare autoretry_for=(Exception,)."""

    def test_poll_due_tasks_has_autoretry(self):
        from src.workers.tasks.scheduler import poll_due_tasks

        assert Exception in _get_autoretry_for(poll_due_tasks)

    def test_poll_due_tasks_max_retries(self):
        from src.workers.tasks.scheduler import poll_due_tasks

        assert _get_max_retries(poll_due_tasks) == 3

    def test_poll_due_tasks_retry_backoff(self):
        from src.workers.tasks.scheduler import poll_due_tasks

        assert _get_retry_backoff(poll_due_tasks) is True

    def test_process_pev_retries_has_autoretry(self):
        from src.workers.tasks.pev_retry import process_pev_retries

        assert Exception in _get_autoretry_for(process_pev_retries)

    def test_process_pev_retries_max_retries(self):
        from src.workers.tasks.pev_retry import process_pev_retries

        assert _get_max_retries(process_pev_retries) == 3

    def test_execute_automation_no_autoretry_on_exception(self):
        """execute_automation must NOT autoretry on generic exceptions.

        A retry with the same run_id would hit the idempotency guard
        (status=running) and be silently skipped, leaving the run stuck forever.
        Errors are written to the run record instead; the scheduler creates a
        fresh run on the next poll.  Hard SIGKILL is handled by reap_zombie_runs.
        """
        from src.workers.tasks.automation_runner import execute_automation

        dont_retry = getattr(execute_automation, "dont_autoretry_for", ())
        assert Exception in dont_retry, (
            "execute_automation must set dont_autoretry_for=(Exception,) "
            "to prevent retries that collide with the idempotency guard"
        )

    def test_execute_automation_max_retries_is_0(self):
        """max_retries=0 ensures no retry attempts are made on any exception."""
        from src.workers.tasks.automation_runner import execute_automation

        assert _get_max_retries(execute_automation) == 0

    def test_execute_automation_acks_late(self):
        """acks_late=True so the message is not acked until the task completes."""
        from src.workers.tasks.automation_runner import execute_automation

        assert getattr(execute_automation, "acks_late", False) is True

    def test_execute_cron_agent_no_autoretry_on_exception(self):
        """execute_cron_agent must NOT autoretry on generic exceptions.

        Same reasoning as execute_automation: a retry with the same run_id
        would collide with the idempotency guard (status=running), leaving the
        run stuck at 'running' forever.
        """
        from src.workers.tasks.agent_runner import execute_cron_agent

        dont_retry = getattr(execute_cron_agent, "dont_autoretry_for", ())
        assert Exception in dont_retry, (
            "execute_cron_agent must set dont_autoretry_for=(Exception,)"
        )

    def test_execute_cron_agent_max_retries_is_0(self):
        """max_retries=0 ensures no retry attempts are made on any exception."""
        from src.workers.tasks.agent_runner import execute_cron_agent

        assert _get_max_retries(execute_cron_agent) == 0

    def test_execute_cron_agent_acks_late(self):
        """acks_late=True so the message is not acked until the task completes."""
        from src.workers.tasks.agent_runner import execute_cron_agent

        assert getattr(execute_cron_agent, "acks_late", False) is True

    def test_clearinghouse_browser_has_retry_config(self):
        """clearinghouse_browser already had manual retry — verify it still has max_retries."""
        from src.workers.tasks.clearinghouse_browser import run_clearinghouse_check

        assert _get_max_retries(run_clearinghouse_check) is not None


# ---------------------------------------------------------------------------
# 2. poll_due_tasks Redis lock — short-circuit when lock unavailable
# ---------------------------------------------------------------------------


class TestPollDueTasksLock:
    """poll_due_tasks must skip execution when it cannot acquire the Redis lock."""

    def _make_patches(self, redis_set_return, run_async_side_effect=None):
        """Build the patch set for poll_due_tasks tests.

        redis and get_settings are imported lazily inside the function body,
        so we patch their canonical module paths rather than scheduler-level names.
        """
        mock_redis_conn = MagicMock()
        mock_redis_conn.set.return_value = redis_set_return

        mock_redis_module = MagicMock()
        mock_redis_module.from_url.return_value = mock_redis_conn

        mock_settings = MagicMock()
        mock_settings.REDIS_URL = "redis://localhost:6379/0"

        patches = [
            patch("redis.from_url", mock_redis_module.from_url),
            patch(
                "src.settings.settings.get_settings",
                return_value=mock_settings,
            ),
            patch("src.workers.tasks.scheduler.run_async"),
        ]
        return patches, mock_redis_conn, mock_settings

    def test_poll_due_tasks_skips_when_lock_held(self):
        """If another worker holds the lock, poll_due_tasks returns immediately."""
        mock_redis_conn = MagicMock()
        # Simulate lock already held — redis.set returns None (falsy)
        mock_redis_conn.set.return_value = None

        mock_settings = MagicMock()
        mock_settings.REDIS_URL = "redis://localhost:6379/0"

        with (
            patch("redis.from_url", return_value=mock_redis_conn),
            patch(
                "src.settings.settings.get_settings",
                return_value=mock_settings,
            ),
            patch("src.workers.tasks.scheduler.run_async") as mock_run_async,
        ):
            from src.workers.tasks.scheduler import poll_due_tasks

            poll_due_tasks()

        # The async poll should NOT have been called
        mock_run_async.assert_not_called()

    def test_poll_due_tasks_runs_when_lock_acquired(self):
        """When the lock is acquired, poll_due_tasks calls run_async and releases lock."""
        mock_redis_conn = MagicMock()
        # Simulate lock NOT held — redis.set returns "OK" (truthy)
        mock_redis_conn.set.return_value = "OK"

        mock_settings = MagicMock()
        mock_settings.REDIS_URL = "redis://localhost:6379/0"

        # Use plain functions instead of AsyncMock to avoid orphan coroutines:
        #
        # - _poll_due_tasks_async is replaced with _noop_poll so its return value
        #   is a plain coroutine object (not an AsyncMockMixin._execute_mock_call).
        # - run_async is replaced with _run_async_noop which closes the coroutine
        #   argument before returning.  A bare MagicMock() would accept the
        #   coroutine but never close it, leaving it unawaited for the GC to flag.
        async def _noop_poll():
            pass

        run_async_calls = []

        def _run_async_noop(coro):
            coro.close()  # Drain the coroutine so it is never GC'd unawaited.
            run_async_calls.append(coro)

        with (
            patch("redis.from_url", return_value=mock_redis_conn),
            patch(
                "src.settings.settings.get_settings",
                return_value=mock_settings,
            ),
            patch(
                "src.workers.tasks.scheduler._poll_due_tasks_async",
                new=_noop_poll,
            ),
            patch(
                "src.workers.tasks.scheduler.run_async",
                side_effect=_run_async_noop,
            ),
        ):
            from src.workers.tasks.scheduler import poll_due_tasks

            poll_due_tasks()

        assert len(run_async_calls) == 1, "run_async must be called exactly once"
        # Lock should be released after the run
        # Released by compare-and-delete on the token it was set with, so a
        # lock a later pass took after this one's expired is left alone.
        token = mock_redis_conn.set.call_args.args[1]
        mock_redis_conn.delete.assert_not_called()
        assert mock_redis_conn.eval.call_args.args[1:] == (
            1,
            "poll_due_tasks:lock",
            token,
        )

    def test_poll_due_tasks_lock_ttl_is_50s(self):
        """The lock TTL must be 50 seconds (< 60s Beat interval)."""
        from src.workers.tasks.scheduler import LOCK_TTL_SECONDS

        assert LOCK_TTL_SECONDS == 50

    def test_poll_due_tasks_lock_key(self):
        """The lock key must match the specified value."""
        from src.workers.tasks.scheduler import LOCK_KEY

        assert LOCK_KEY == "poll_due_tasks:lock"

    def test_poll_due_tasks_skips_when_no_redis_url(self):
        """If REDIS_URL is not configured, the task logs a warning and returns early."""
        mock_settings = MagicMock()
        mock_settings.REDIS_URL = None

        with (
            patch(
                "src.settings.settings.get_settings",
                return_value=mock_settings,
            ),
            patch("src.workers.tasks.scheduler.run_async") as mock_run_async,
        ):
            from src.workers.tasks.scheduler import poll_due_tasks

            poll_due_tasks()

        mock_run_async.assert_not_called()

    def test_poll_due_tasks_releases_lock_even_on_error(self):
        """The lock is always released in the finally block, even if run_async raises."""
        mock_redis_conn = MagicMock()
        mock_redis_conn.set.return_value = "OK"

        mock_settings = MagicMock()
        mock_settings.REDIS_URL = "redis://localhost:6379/0"

        # Use a plain async def for _poll_due_tasks_async (see test_poll_due_tasks_runs_when_lock_acquired
        # for the full explanation).  For run_async, use a side_effect that closes
        # the coroutine argument before raising so the coroutine is never orphaned.
        async def _noop_poll():
            pass

        def _run_async_raises(coro):
            coro.close()  # Discard the coroutine cleanly before raising.
            raise RuntimeError("boom")

        with (
            patch("redis.from_url", return_value=mock_redis_conn),
            patch(
                "src.settings.settings.get_settings",
                return_value=mock_settings,
            ),
            patch(
                "src.workers.tasks.scheduler._poll_due_tasks_async",
                new=_noop_poll,
            ),
            patch(
                "src.workers.tasks.scheduler.run_async",
                side_effect=_run_async_raises,
            ),
        ):
            from src.workers.tasks.scheduler import poll_due_tasks

            with pytest.raises(RuntimeError, match="boom"):
                poll_due_tasks()

        # Lock must still be released
        # Released by compare-and-delete on the token it was set with, so a
        # lock a later pass took after this one's expired is left alone.
        token = mock_redis_conn.set.call_args.args[1]
        mock_redis_conn.delete.assert_not_called()
        assert mock_redis_conn.eval.call_args.args[1:] == (
            1,
            "poll_due_tasks:lock",
            token,
        )
