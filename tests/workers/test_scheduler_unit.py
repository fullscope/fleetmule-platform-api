"""Pure mock unit tests for src/workers/tasks/scheduler.py.

Covers:
1. _calculate_next_run with various interval_minutes values
2. poll_due_tasks skips when REDIS_URL is not configured
3. poll_due_tasks skips when the Redis lock is already held
4. poll_due_tasks acquires the lock and calls the async runner
5. _poll_due_tasks_async returns early when there are no due tasks
6. _poll_due_tasks_async dispatches execute_cron_agent.delay for cron_agent tasks
7. _poll_due_tasks_async dispatches execute_automation.delay for non-cron_agent tasks
8. _poll_due_tasks_async handles per-task errors without stopping the loop
9. _calculate_next_run across every schedule_type, and one-time task retirement
10. _poll_due_tasks_async holds Molly's runs while she is paused for their carrier

All tests use unittest.mock — no real DB or Redis is touched.
asyncio_mode = "auto" — bare ``async def test_*`` functions work without decorator.
"""

from __future__ import annotations

from contextlib import asynccontextmanager
from datetime import UTC, datetime, timedelta
from types import SimpleNamespace
from unittest.mock import AsyncMock, MagicMock, call, patch
from zoneinfo import ZoneInfo

import pytest

# ---------------------------------------------------------------------------
# Helpers
# ---------------------------------------------------------------------------


def _make_db_ctx(db):
    """Return an async context manager that yields *db* as the DB session.

    Mirrors the pattern used in test_notification_dispatch.py so that
    ``get_async_db`` can be replaced with a test-controlled session.
    ``expunge()`` is synchronous on the real session, so it is made a plain
    mock here rather than left to return an un-awaited coroutine.
    """
    db.expunge = MagicMock()

    @asynccontextmanager
    async def _ctx():
        yield db

    return _ctx()


def _make_savepoint(db) -> MagicMock:
    """Give *db* a ``begin_nested()`` that works as a savepoint, and return it.

    Left to AsyncMock, ``begin_nested()`` returns a coroutine, which is not an
    async context manager: the scheduler's pause check would raise before
    asking anything, and its ``except`` would hold every carrier. Its
    ``__aexit__`` records how each savepoint ended.
    """
    savepoint = MagicMock()
    savepoint.__aenter__ = AsyncMock(return_value=None)
    savepoint.__aexit__ = AsyncMock(return_value=False)
    db.begin_nested = MagicMock(return_value=savepoint)
    return savepoint


def _make_mock_task(
    task_id: int = 1,
    client_id: int = 10,
    interval_minutes: int = 60,
    task_type_value: str = "compliance_scan",
    next_run_at: datetime | None = None,
):
    """Build a MagicMock that mimics a ScheduledTask model instance."""
    task = MagicMock()
    task.id = task_id
    task.client_id = client_id
    task.interval_minutes = interval_minutes
    task.next_run_at = next_run_at or datetime.now(UTC) - timedelta(minutes=1)
    # task.task_type must compare equal to ScheduledTaskType values
    task.task_type = task_type_value
    return task


def _make_mock_run(run_id: int = 100, scheduled_task_id: int = 1):
    """Build a MagicMock that mimics a ScheduledTaskRun model instance."""
    run = MagicMock()
    run.id = run_id
    run.scheduled_task_id = scheduled_task_id
    return run


def _make_scheduled_task_cls_mock():
    """Build a mock ScheduledTask *class* whose column attributes support comparisons.

    ``_poll_due_tasks_async`` builds a SQLAlchemy WHERE clause with::

        ScheduledTask.status == ScheduledTaskStatus.active,
        ScheduledTask.next_run_at <= now,

    Both ``==`` and ``<=`` are called on *class-level* attributes (SQLAlchemy
    InstrumentedAttribute instances).  A plain ``MagicMock()`` attribute returns
    another ``MagicMock``, but ``MagicMock.__le__(datetime_obj)`` raises
    ``TypeError`` because Python's comparison protocol tries the reflected
    ``datetime.__ge__(MagicMock)`` when the left-hand side does not implement
    the operation via ``__le__``.

    Fix: explicitly wire ``__le__`` on the ``next_run_at`` attribute so it
    returns a ``MagicMock`` (a stand-in for a SQL BinaryExpression).
    """
    cls_mock = MagicMock()
    # status == ... works fine (MagicMock.__eq__ is always defined)
    # next_run_at <= datetime — must be explicitly configured
    cls_mock.next_run_at.__le__ = MagicMock(return_value=MagicMock())
    return cls_mock


def _make_core_module_mock(
    scheduled_task_cls=None,
    run_cls=None,
    cron_agent_value: str = "cron_agent",
):
    """Build a mock for ``fleetmule_core.models.scheduled_task``."""
    if scheduled_task_cls is None:
        scheduled_task_cls = _make_scheduled_task_cls_mock()

    mock_type = MagicMock()
    mock_type.cron_agent = cron_agent_value

    return MagicMock(
        ScheduledTask=scheduled_task_cls,
        ScheduledTaskRun=run_cls or MagicMock(),
        ScheduledTaskStatus=MagicMock(active="active", completed="completed"),
        ScheduledTaskType=mock_type,
        RunStatus=MagicMock(pending="pending"),
        TriggeredBy=MagicMock(scheduler="scheduler"),
    )


# ---------------------------------------------------------------------------
# 1. _calculate_next_run
# ---------------------------------------------------------------------------


class TestCalculateNextRun:
    """_calculate_next_run returns now() + interval_minutes."""

    def test_returns_future_datetime(self):
        """Result must be strictly later than now."""
        from src.workers.tasks.scheduler import _calculate_next_run

        task = _make_mock_task(interval_minutes=30)
        before = datetime.now(UTC)
        result = _calculate_next_run(task)
        after = datetime.now(UTC)

        assert before < result <= after + timedelta(minutes=30)

    def test_interval_one_minute(self):
        """interval_minutes=1 advances next_run by ~60 seconds."""
        from src.workers.tasks.scheduler import _calculate_next_run

        task = _make_mock_task(interval_minutes=1)
        before = datetime.now(UTC)
        result = _calculate_next_run(task)

        delta = result - before
        assert timedelta(seconds=59) <= delta <= timedelta(seconds=61)

    def test_interval_sixty_minutes(self):
        """interval_minutes=60 advances next_run by ~3600 seconds."""
        from src.workers.tasks.scheduler import _calculate_next_run

        task = _make_mock_task(interval_minutes=60)
        before = datetime.now(UTC)
        result = _calculate_next_run(task)

        delta = result - before
        assert timedelta(minutes=59) <= delta <= timedelta(minutes=61)

    def test_interval_ten_minutes(self):
        """interval_minutes=10 advances next_run by ~600 seconds."""
        from src.workers.tasks.scheduler import _calculate_next_run

        task = _make_mock_task(interval_minutes=10)
        before = datetime.now(UTC)
        result = _calculate_next_run(task)

        delta = result - before
        assert timedelta(minutes=9) <= delta <= timedelta(minutes=11)

    def test_result_is_timezone_aware(self):
        """Returned datetime must be UTC-aware (tzinfo is not None)."""
        from src.workers.tasks.scheduler import _calculate_next_run

        task = _make_mock_task(interval_minutes=5)
        result = _calculate_next_run(task)

        assert result.tzinfo is not None

    def test_uses_interval_from_task(self):
        """Two tasks with different interval_minutes produce different offsets."""
        from src.workers.tasks.scheduler import _calculate_next_run

        task_short = _make_mock_task(interval_minutes=5)
        task_long = _make_mock_task(interval_minutes=120)

        result_short = _calculate_next_run(task_short)
        result_long = _calculate_next_run(task_long)

        # The longer interval must produce a later result
        assert result_short < result_long
        # Difference must be ~115 minutes
        diff = result_long - result_short
        assert timedelta(minutes=114) <= diff <= timedelta(minutes=116)


# ---------------------------------------------------------------------------
# 2–4. poll_due_tasks — Redis lock behaviour
# ---------------------------------------------------------------------------


class TestPollDueTasksRedisLock:
    """poll_due_tasks must guard execution with a Redis distributed lock."""

    def test_skips_when_no_redis_url(self):
        """When REDIS_URL is falsy the task logs a warning and returns immediately."""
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

    def test_skips_when_lock_already_held(self):
        """When Redis SET NX returns falsy, run_async is never called."""
        mock_redis_conn = MagicMock()
        mock_redis_conn.set.return_value = None  # lock already held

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

        mock_run_async.assert_not_called()

    def test_acquires_lock_and_calls_async_runner(self):
        """When the lock is acquired, run_async is called and the lock is released."""
        mock_redis_conn = MagicMock()
        mock_redis_conn.set.return_value = "OK"  # lock acquired

        mock_settings = MagicMock()
        mock_settings.REDIS_URL = "redis://localhost:6379/0"

        with (
            patch("redis.from_url", return_value=mock_redis_conn),
            patch(
                "src.settings.settings.get_settings",
                return_value=mock_settings,
            ),
            patch(
                "src.workers.tasks.scheduler.run_async",
                side_effect=lambda coro: coro.close(),
            ) as mock_run_async,
        ):
            from src.workers.tasks.scheduler import poll_due_tasks

            poll_due_tasks()

        mock_run_async.assert_called_once()
        mock_redis_conn.delete.assert_called_once_with("poll_due_tasks:lock")

    def test_lock_set_called_with_nx_and_ttl(self):
        """redis.set must be called with nx=True and ex=LOCK_TTL_SECONDS."""
        from src.workers.tasks.scheduler import LOCK_KEY, LOCK_TTL_SECONDS

        mock_redis_conn = MagicMock()
        mock_redis_conn.set.return_value = "OK"

        mock_settings = MagicMock()
        mock_settings.REDIS_URL = "redis://localhost:6379/0"

        with (
            patch("redis.from_url", return_value=mock_redis_conn),
            patch(
                "src.settings.settings.get_settings",
                return_value=mock_settings,
            ),
            patch(
                "src.workers.tasks.scheduler.run_async",
                side_effect=lambda coro: coro.close(),
            ),
        ):
            from src.workers.tasks.scheduler import poll_due_tasks

            poll_due_tasks()

        mock_redis_conn.set.assert_called_once_with(
            LOCK_KEY, "1", nx=True, ex=LOCK_TTL_SECONDS
        )

    def test_lock_released_even_when_run_async_raises(self):
        """The finally block must release the lock even if run_async raises."""
        mock_redis_conn = MagicMock()
        mock_redis_conn.set.return_value = "OK"

        mock_settings = MagicMock()
        mock_settings.REDIS_URL = "redis://localhost:6379/0"

        def _raise_and_close(coro):
            coro.close()  # prevent unawaited-coroutine RuntimeWarning
            raise RuntimeError("worker exploded")

        with (
            patch("redis.from_url", return_value=mock_redis_conn),
            patch(
                "src.settings.settings.get_settings",
                return_value=mock_settings,
            ),
            patch(
                "src.workers.tasks.scheduler.run_async",
                side_effect=_raise_and_close,
            ),
        ):
            from src.workers.tasks.scheduler import poll_due_tasks

            with pytest.raises(RuntimeError, match="worker exploded"):
                poll_due_tasks()

        mock_redis_conn.delete.assert_called_once_with("poll_due_tasks:lock")


# ---------------------------------------------------------------------------
# 5–8. _poll_due_tasks_async
# ---------------------------------------------------------------------------


class TestPollDueTasksAsync:
    """Tests for the internal async worker _poll_due_tasks_async."""

    # ------------------------------------------------------------------
    # 5. No due tasks — early return
    # ------------------------------------------------------------------

    async def test_no_due_tasks_returns_early(self):
        """When the DB query returns an empty list the function returns immediately."""
        from src.workers.tasks.scheduler import _poll_due_tasks_async

        mock_result = MagicMock()
        mock_result.all.return_value = []

        mock_db = AsyncMock()
        mock_db.exec = AsyncMock(return_value=mock_result)

        core_module = _make_core_module_mock()

        with (
            patch(
                "src.workers.tasks.scheduler.get_async_db",
                return_value=_make_db_ctx(mock_db),
            ),
            patch.dict(
                "sys.modules",
                {
                    "fleetmule_core.models.scheduled_task": core_module,
                    "sqlmodel": MagicMock(select=MagicMock(return_value=MagicMock())),
                },
            ),
        ):
            await _poll_due_tasks_async()

        # The session add/commit should not have been called (no tasks to process)
        mock_db.add.assert_not_called()
        mock_db.commit.assert_not_called()

    # ------------------------------------------------------------------
    # 6. cron_agent tasks → execute_cron_agent.delay
    # ------------------------------------------------------------------

    async def test_cron_agent_task_dispatches_execute_cron_agent(self):
        """A cron_agent task must call execute_cron_agent.delay(task_id, run_id)."""
        from src.workers.tasks.scheduler import _poll_due_tasks_async

        task = _make_mock_task(task_id=7, client_id=11, task_type_value="cron_agent")
        run = _make_mock_run(run_id=77, scheduled_task_id=7)

        mock_result = MagicMock()
        mock_result.all.return_value = [task]

        mock_db = AsyncMock()
        mock_db.add = MagicMock()  # .add() is synchronous in SQLAlchemy
        mock_db.exec = AsyncMock(return_value=mock_result)
        mock_db.refresh = AsyncMock(side_effect=lambda obj: None)
        _make_savepoint(mock_db)

        mock_cron_agent_task = MagicMock()
        mock_automation_task = MagicMock()

        run_cls = MagicMock(return_value=run)
        core_module = _make_core_module_mock(run_cls=run_cls)

        with (
            patch(
                "src.workers.tasks.scheduler.get_async_db",
                return_value=_make_db_ctx(mock_db),
            ),
            patch.dict(
                "sys.modules",
                {
                    "fleetmule_core.models.scheduled_task": core_module,
                    "sqlmodel": MagicMock(select=MagicMock(return_value=MagicMock())),
                    "src.workers.tasks.agent_runner": MagicMock(
                        execute_cron_agent=mock_cron_agent_task
                    ),
                    "src.workers.tasks.automation_runner": MagicMock(
                        execute_automation=mock_automation_task
                    ),
                },
            ),
            patch(
                "src.workers.tasks.scheduler._calculate_next_run",
                return_value=datetime.now(UTC) + timedelta(hours=1),
            ),
        ):
            await _poll_due_tasks_async()

        mock_cron_agent_task.delay.assert_called_once_with(task.id, run.id)
        mock_automation_task.delay.assert_not_called()

    # ------------------------------------------------------------------
    # 7. Non-cron_agent tasks → execute_automation.delay
    # ------------------------------------------------------------------

    async def test_automation_task_dispatches_execute_automation(self):
        """A non-cron_agent task must call execute_automation.delay(task_id, run_id)."""
        from src.workers.tasks.scheduler import _poll_due_tasks_async

        task = _make_mock_task(
            task_id=8, client_id=12, task_type_value="compliance_scan"
        )
        run = _make_mock_run(run_id=88, scheduled_task_id=8)

        mock_result = MagicMock()
        mock_result.all.return_value = [task]

        mock_db = AsyncMock()
        mock_db.add = MagicMock()  # .add() is synchronous in SQLAlchemy
        mock_db.exec = AsyncMock(return_value=mock_result)
        mock_db.refresh = AsyncMock(side_effect=lambda obj: None)

        mock_cron_agent_task = MagicMock()
        mock_automation_task = MagicMock()

        run_cls = MagicMock(return_value=run)
        core_module = _make_core_module_mock(run_cls=run_cls)

        with (
            patch(
                "src.workers.tasks.scheduler.get_async_db",
                return_value=_make_db_ctx(mock_db),
            ),
            patch.dict(
                "sys.modules",
                {
                    "fleetmule_core.models.scheduled_task": core_module,
                    "sqlmodel": MagicMock(select=MagicMock(return_value=MagicMock())),
                    "src.workers.tasks.agent_runner": MagicMock(
                        execute_cron_agent=mock_cron_agent_task
                    ),
                    "src.workers.tasks.automation_runner": MagicMock(
                        execute_automation=mock_automation_task
                    ),
                },
            ),
            patch(
                "src.workers.tasks.scheduler._calculate_next_run",
                return_value=datetime.now(UTC) + timedelta(hours=1),
            ),
        ):
            await _poll_due_tasks_async()

        mock_automation_task.delay.assert_called_once_with(task.id, run.id)
        mock_cron_agent_task.delay.assert_not_called()

    # ------------------------------------------------------------------
    # 8. Per-task errors must not stop the loop
    # ------------------------------------------------------------------

    async def test_dispatch_error_on_one_task_does_not_stop_loop(self):
        """An exception dispatching task_1 must not prevent task_2 from being dispatched.

        Strategy: make the first task's next-run computation raise so its
        processing fails inside the try/except block, then verify that task_2
        is still dispatched. ``test_scheduler_real_session.py`` covers the same
        on a real session, where the rollback that follows expires instances.
        """
        from src.workers.tasks.scheduler import _poll_due_tasks_async

        task1 = _make_mock_task(task_id=1, client_id=10, task_type_value="cron_agent")
        task2 = _make_mock_task(task_id=2, client_id=10, task_type_value="cron_agent")

        run1 = _make_mock_run(run_id=101, scheduled_task_id=1)
        run2 = _make_mock_run(run_id=102, scheduled_task_id=2)

        mock_result = MagicMock()
        mock_result.all.return_value = [task1, task2]

        mock_db = AsyncMock()
        mock_db.add = MagicMock()  # .add() is synchronous in SQLAlchemy
        mock_db.exec = AsyncMock(return_value=mock_result)
        _make_savepoint(mock_db)

        def _next_run(task):
            if task is task1:
                raise RuntimeError("next run failed for task 1")
            return datetime.now(UTC) + timedelta(hours=1)

        # ScheduledTaskRun constructor: first call returns run1, second returns run2
        run_cls = MagicMock(side_effect=[run1, run2])
        mock_cron_agent_task = MagicMock()
        mock_automation_task = MagicMock()

        core_module = _make_core_module_mock(run_cls=run_cls)

        with (
            patch(
                "src.workers.tasks.scheduler.get_async_db",
                return_value=_make_db_ctx(mock_db),
            ),
            patch.dict(
                "sys.modules",
                {
                    "fleetmule_core.models.scheduled_task": core_module,
                    "sqlmodel": MagicMock(select=MagicMock(return_value=MagicMock())),
                    "src.workers.tasks.agent_runner": MagicMock(
                        execute_cron_agent=mock_cron_agent_task
                    ),
                    "src.workers.tasks.automation_runner": MagicMock(
                        execute_automation=mock_automation_task
                    ),
                },
            ),
            patch(
                "src.workers.tasks.scheduler._calculate_next_run",
                side_effect=_next_run,
            ),
        ):
            # Must NOT raise even though task1 processing fails
            await _poll_due_tasks_async()

        # task2 should still be dispatched despite task1's error
        assert mock_cron_agent_task.delay.call_count == 1
        actual_call = mock_cron_agent_task.delay.call_args_list[0]
        assert actual_call == call(task2.id, run2.id)

    async def test_a_failed_commit_is_rolled_back_before_the_next_task(self):
        """The failure mode the `refresh` test above cannot reach.

        `refresh` raising leaves the session usable, so that test passes with
        or without a rollback. A failed `commit()` does not: SQLAlchemy has
        rolled the transaction back internally and refuses further work until
        an explicit `rollback()`, so without one the next task's `add()` /
        `commit()` raises `PendingRollbackError`, lands in the same handler,
        and the whole remainder of `runnable` is skipped — logging one line per
        task, as though each had failed on its own account.
        """
        from src.workers.tasks.scheduler import _poll_due_tasks_async

        task1 = _make_mock_task(task_id=5, client_id=30, task_type_value="cron_agent")
        task2 = _make_mock_task(task_id=6, client_id=30, task_type_value="cron_agent")

        run1 = _make_mock_run(run_id=105, scheduled_task_id=5)
        run2 = _make_mock_run(run_id=106, scheduled_task_id=6)

        mock_result = MagicMock()
        mock_result.all.return_value = [task1, task2]

        mock_db = AsyncMock()
        mock_db.add = MagicMock()
        mock_db.exec = AsyncMock(return_value=mock_result)
        _make_savepoint(mock_db)

        commit_calls = 0
        rolled_back_after: list[int] = []

        async def _commit():
            nonlocal commit_calls
            commit_calls += 1
            if commit_calls == 1:
                raise RuntimeError("commit failed for task 5")

        async def _rollback():
            rolled_back_after.append(commit_calls)

        mock_db.commit = AsyncMock(side_effect=_commit)
        mock_db.rollback = AsyncMock(side_effect=_rollback)

        run_cls = MagicMock(side_effect=[run1, run2])
        mock_cron_agent_task = MagicMock()
        core_module = _make_core_module_mock(run_cls=run_cls)

        with (
            patch(
                "src.workers.tasks.scheduler.get_async_db",
                return_value=_make_db_ctx(mock_db),
            ),
            patch.dict(
                "sys.modules",
                {
                    "fleetmule_core.models.scheduled_task": core_module,
                    "sqlmodel": MagicMock(select=MagicMock(return_value=MagicMock())),
                    "src.workers.tasks.agent_runner": MagicMock(
                        execute_cron_agent=mock_cron_agent_task
                    ),
                    "src.workers.tasks.automation_runner": MagicMock(
                        execute_automation=MagicMock()
                    ),
                },
            ),
            patch(
                "src.workers.tasks.scheduler._calculate_next_run",
                return_value=datetime.now(UTC) + timedelta(hours=1),
            ),
        ):
            await _poll_due_tasks_async()

        # The rollback happened, and it happened before the second commit.
        assert rolled_back_after == [1]
        # And the task behind the failure was still dispatched.
        assert mock_cron_agent_task.delay.call_count == 1
        assert mock_cron_agent_task.delay.call_args_list[0] == call(task2.id, run2.id)

    async def test_dispatch_error_on_delay_does_not_stop_loop(self):
        """When .delay() itself raises, remaining tasks are still processed."""
        from src.workers.tasks.scheduler import _poll_due_tasks_async

        task1 = _make_mock_task(task_id=3, client_id=20, task_type_value="cron_agent")
        task2 = _make_mock_task(task_id=4, client_id=20, task_type_value="cron_agent")

        run1 = _make_mock_run(run_id=201, scheduled_task_id=3)
        run2 = _make_mock_run(run_id=202, scheduled_task_id=4)

        mock_result = MagicMock()
        mock_result.all.return_value = [task1, task2]

        mock_db = AsyncMock()
        mock_db.add = MagicMock()  # .add() is synchronous in SQLAlchemy
        mock_db.exec = AsyncMock(return_value=mock_result)
        mock_db.refresh = AsyncMock(side_effect=lambda obj: None)
        _make_savepoint(mock_db)

        delay_call_count = 0

        def _delay(*args):
            nonlocal delay_call_count
            delay_call_count += 1
            if delay_call_count == 1:
                raise RuntimeError("Celery broker unavailable for task 1")

        mock_cron_agent_task = MagicMock()
        mock_cron_agent_task.delay = MagicMock(side_effect=_delay)
        mock_automation_task = MagicMock()

        run_cls = MagicMock(side_effect=[run1, run2])
        core_module = _make_core_module_mock(run_cls=run_cls)

        with (
            patch(
                "src.workers.tasks.scheduler.get_async_db",
                return_value=_make_db_ctx(mock_db),
            ),
            patch.dict(
                "sys.modules",
                {
                    "fleetmule_core.models.scheduled_task": core_module,
                    "sqlmodel": MagicMock(select=MagicMock(return_value=MagicMock())),
                    "src.workers.tasks.agent_runner": MagicMock(
                        execute_cron_agent=mock_cron_agent_task
                    ),
                    "src.workers.tasks.automation_runner": MagicMock(
                        execute_automation=mock_automation_task
                    ),
                },
            ),
            patch(
                "src.workers.tasks.scheduler._calculate_next_run",
                return_value=datetime.now(UTC) + timedelta(hours=1),
            ),
        ):
            await _poll_due_tasks_async()

        # Both delay calls were attempted: first raised, second succeeded
        assert mock_cron_agent_task.delay.call_count == 2

    async def test_multiple_tasks_dispatched_in_order(self):
        """All due tasks are dispatched and execute_automation is called for each."""
        from src.workers.tasks.scheduler import _poll_due_tasks_async

        tasks = [
            _make_mock_task(task_id=i, client_id=30, task_type_value="compliance_scan")
            for i in range(1, 4)
        ]
        runs = [_make_mock_run(run_id=500 + i, scheduled_task_id=i) for i in range(3)]

        mock_result = MagicMock()
        mock_result.all.return_value = tasks

        mock_db = AsyncMock()
        mock_db.add = MagicMock()  # .add() is synchronous in SQLAlchemy
        mock_db.exec = AsyncMock(return_value=mock_result)
        mock_db.refresh = AsyncMock(side_effect=lambda obj: None)

        run_iter = iter(runs)
        run_cls = MagicMock(side_effect=lambda **kw: next(run_iter))
        mock_cron_agent_task = MagicMock()
        mock_automation_task = MagicMock()

        core_module = _make_core_module_mock(run_cls=run_cls)

        with (
            patch(
                "src.workers.tasks.scheduler.get_async_db",
                return_value=_make_db_ctx(mock_db),
            ),
            patch.dict(
                "sys.modules",
                {
                    "fleetmule_core.models.scheduled_task": core_module,
                    "sqlmodel": MagicMock(select=MagicMock(return_value=MagicMock())),
                    "src.workers.tasks.agent_runner": MagicMock(
                        execute_cron_agent=mock_cron_agent_task
                    ),
                    "src.workers.tasks.automation_runner": MagicMock(
                        execute_automation=mock_automation_task
                    ),
                },
            ),
            patch(
                "src.workers.tasks.scheduler._calculate_next_run",
                return_value=datetime.now(UTC) + timedelta(hours=1),
            ),
        ):
            await _poll_due_tasks_async()

        # All 3 tasks dispatched via execute_automation (not cron_agent)
        assert mock_automation_task.delay.call_count == 3
        mock_cron_agent_task.delay.assert_not_called()


# ---------------------------------------------------------------------------
# 9. Schedule types — delegation to the shared core arithmetic
# ---------------------------------------------------------------------------


class TestCalculateNextRunScheduleTypes:
    """_calculate_next_run must honour every schedule_type, not just interval.

    It is a thin wrapper over src.services.schedule_service so the
    poller and the REST endpoints can never disagree about when a task is next
    due; these assert the wrapper actually delegates.
    """

    @staticmethod
    def _task(**overrides):
        fields = {
            "schedule_type": "interval",
            "interval_minutes": None,
            "run_at_time": None,
            "days_of_week": None,
            "timezone": None,
            "run_once_at": None,
        }
        fields.update(overrides)
        return SimpleNamespace(**fields)

    def test_daily_lands_on_the_configured_wall_clock_time(self):
        from src.workers.tasks.scheduler import _calculate_next_run

        task = self._task(
            schedule_type="daily", run_at_time="06:30", timezone="America/Chicago"
        )
        result = _calculate_next_run(task)

        assert result > datetime.now(UTC)
        assert (
            result.astimezone(ZoneInfo("America/Chicago")).strftime("%H:%M") == "06:30"
        )

    def test_weekly_lands_on_a_selected_weekday(self):
        from src.workers.tasks.scheduler import _calculate_next_run

        task = self._task(
            schedule_type="weekly", run_at_time="09:00", days_of_week=[0, 4]
        )
        result = _calculate_next_run(task)

        assert result.weekday() in (0, 4)
        assert result.strftime("%H:%M") == "09:00"

    def test_once_returns_the_configured_instant(self):
        from src.workers.tasks.scheduler import _calculate_next_run

        when = datetime.now(UTC) + timedelta(days=2)
        task = self._task(schedule_type="once", run_once_at=when)

        assert _calculate_next_run(task) == when

    def test_spent_one_time_schedule_returns_none(self):
        from src.workers.tasks.scheduler import _calculate_next_run

        task = self._task(
            schedule_type="once", run_once_at=datetime.now(UTC) - timedelta(minutes=1)
        )

        assert _calculate_next_run(task) is None


class TestOneTimeTaskRetirement:
    """A schedule with no next occurrence is retired after it is dispatched."""

    async def test_task_is_marked_completed_when_next_run_is_none(self):
        from src.workers.tasks.scheduler import _poll_due_tasks_async

        task = _make_mock_task(
            task_id=9, client_id=13, task_type_value="compliance_scan"
        )
        run = _make_mock_run(run_id=99, scheduled_task_id=9)

        mock_result = MagicMock()
        mock_result.all.return_value = [task]

        mock_db = AsyncMock()
        mock_db.add = MagicMock()
        mock_db.exec = AsyncMock(return_value=mock_result)
        mock_db.refresh = AsyncMock(side_effect=lambda obj: None)

        mock_automation_task = MagicMock()
        run_cls = MagicMock(return_value=run)
        core_module = _make_core_module_mock(run_cls=run_cls)

        with (
            patch(
                "src.workers.tasks.scheduler.get_async_db",
                return_value=_make_db_ctx(mock_db),
            ),
            patch.dict(
                "sys.modules",
                {
                    "fleetmule_core.models.scheduled_task": core_module,
                    "sqlmodel": MagicMock(select=MagicMock(return_value=MagicMock())),
                    "src.workers.tasks.agent_runner": MagicMock(
                        execute_cron_agent=MagicMock()
                    ),
                    "src.workers.tasks.automation_runner": MagicMock(
                        execute_automation=mock_automation_task
                    ),
                },
            ),
            patch(
                "src.workers.tasks.scheduler._calculate_next_run",
                return_value=None,
            ),
        ):
            await _poll_due_tasks_async()

        # The run still happens — retirement is about what comes *after* it.
        mock_automation_task.delay.assert_called_once_with(task.id, run.id)
        assert task.next_run_at is None
        assert task.status == "completed"

    async def test_recurring_task_status_is_left_alone(self):
        """A schedule that still has a next occurrence stays active."""
        from src.workers.tasks.scheduler import _poll_due_tasks_async

        task = _make_mock_task(
            task_id=10, client_id=13, task_type_value="compliance_scan"
        )
        task.status = "active"
        run = _make_mock_run(run_id=100, scheduled_task_id=10)

        mock_result = MagicMock()
        mock_result.all.return_value = [task]

        mock_db = AsyncMock()
        mock_db.add = MagicMock()
        mock_db.exec = AsyncMock(return_value=mock_result)
        mock_db.refresh = AsyncMock(side_effect=lambda obj: None)

        next_run = datetime.now(UTC) + timedelta(hours=1)
        run_cls = MagicMock(return_value=run)
        core_module = _make_core_module_mock(run_cls=run_cls)

        with (
            patch(
                "src.workers.tasks.scheduler.get_async_db",
                return_value=_make_db_ctx(mock_db),
            ),
            patch.dict(
                "sys.modules",
                {
                    "fleetmule_core.models.scheduled_task": core_module,
                    "sqlmodel": MagicMock(select=MagicMock(return_value=MagicMock())),
                    "src.workers.tasks.agent_runner": MagicMock(
                        execute_cron_agent=MagicMock()
                    ),
                    "src.workers.tasks.automation_runner": MagicMock(
                        execute_automation=MagicMock()
                    ),
                },
            ),
            patch(
                "src.workers.tasks.scheduler._calculate_next_run",
                return_value=next_run,
            ),
        ):
            await _poll_due_tasks_async()

        assert task.next_run_at == next_run
        assert task.status == "active"


# ---------------------------------------------------------------------------
# 10. Molly's runs wait while she is paused
# ---------------------------------------------------------------------------


class TestPollDueTasksHoldsPausedMolly:
    """A paused Molly's due runs are held: not run, not spent, and not skipped."""

    @staticmethod
    def _db(tasks: list) -> AsyncMock:
        result = MagicMock()
        result.all.return_value = tasks
        db = AsyncMock()
        db.add = MagicMock()
        db.exec = AsyncMock(return_value=result)
        db.refresh = AsyncMock(side_effect=lambda obj: None)
        _make_savepoint(db)
        return db

    @staticmethod
    def _modules(cron_agent: MagicMock, automation: MagicMock, run=None) -> dict:
        return {
            "fleetmule_core.models.scheduled_task": _make_core_module_mock(
                run_cls=MagicMock(return_value=run or _make_mock_run())
            ),
            "sqlmodel": MagicMock(select=MagicMock(return_value=MagicMock())),
            "src.workers.tasks.agent_runner": MagicMock(execute_cron_agent=cron_agent),
            "src.workers.tasks.automation_runner": MagicMock(
                execute_automation=automation
            ),
        }

    async def test_a_paused_carrier_s_run_waits_with_its_schedule_untouched(self):
        """No run row and no next occurrence, so it runs once she is resumed."""
        from src.workers.tasks.scheduler import _poll_due_tasks_async

        due = datetime.now(UTC) - timedelta(minutes=1)
        task = _make_mock_task(
            task_id=7, client_id=11, task_type_value="cron_agent", next_run_at=due
        )
        db = self._db([task])
        cron_agent, automation = MagicMock(), MagicMock()

        with (
            patch(
                "src.workers.tasks.scheduler.get_async_db",
                return_value=_make_db_ctx(db),
            ),
            patch.dict("sys.modules", self._modules(cron_agent, automation)),
            patch(
                "src.workers.tasks.scheduler.paused_policy",
                new_callable=AsyncMock,
                return_value=MagicMock(),
            ),
        ):
            await _poll_due_tasks_async()

        cron_agent.delay.assert_not_called()
        db.add.assert_not_called()
        db.commit.assert_not_called()
        assert task.next_run_at == due

    async def test_the_carrier_s_other_automations_run_without_asking(self):
        """Only Molly's runs are held, so nothing else pays for the question."""
        from src.workers.tasks.scheduler import _poll_due_tasks_async

        scan = _make_mock_task(
            task_id=8, client_id=11, task_type_value="compliance_scan"
        )
        run = _make_mock_run(run_id=88, scheduled_task_id=8)
        db = self._db([scan])
        cron_agent, automation = MagicMock(), MagicMock()

        with (
            patch(
                "src.workers.tasks.scheduler.get_async_db",
                return_value=_make_db_ctx(db),
            ),
            patch.dict("sys.modules", self._modules(cron_agent, automation, run)),
            patch(
                "src.workers.tasks.scheduler.paused_policy",
                new_callable=AsyncMock,
                return_value=MagicMock(),
            ) as asked,
            patch(
                "src.workers.tasks.scheduler._calculate_next_run",
                return_value=datetime.now(UTC) + timedelta(hours=1),
            ),
        ):
            await _poll_due_tasks_async()

        automation.delay.assert_called_once_with(scan.id, run.id)
        asked.assert_not_awaited()

    async def test_a_paused_carrier_s_other_automations_still_run(self):
        """The hold is Molly's alone: the same carrier's scan goes out beside it."""
        from src.workers.tasks.scheduler import _poll_due_tasks_async

        due = datetime.now(UTC) - timedelta(minutes=1)
        agent = _make_mock_task(
            task_id=7, client_id=11, task_type_value="cron_agent", next_run_at=due
        )
        scan = _make_mock_task(
            task_id=8, client_id=11, task_type_value="compliance_scan"
        )
        run = _make_mock_run(run_id=88, scheduled_task_id=8)
        db = self._db([agent, scan])
        cron_agent, automation = MagicMock(), MagicMock()

        with (
            patch(
                "src.workers.tasks.scheduler.get_async_db",
                return_value=_make_db_ctx(db),
            ),
            patch.dict("sys.modules", self._modules(cron_agent, automation, run)),
            patch(
                "src.workers.tasks.scheduler.paused_policy",
                new_callable=AsyncMock,
                return_value=MagicMock(),
            ) as asked,
            patch(
                "src.workers.tasks.scheduler._calculate_next_run",
                return_value=datetime.now(UTC) + timedelta(hours=1),
            ),
        ):
            await _poll_due_tasks_async()

        asked.assert_awaited_once_with(db, 11)
        automation.delay.assert_called_once_with(scan.id, run.id)
        cron_agent.delay.assert_not_called()
        assert agent.next_run_at == due

    async def test_each_carrier_is_asked_once_however_many_runs_are_due(self):
        from src.workers.tasks.scheduler import _poll_due_tasks_async

        tasks = [
            _make_mock_task(task_id=task_id, client_id=11, task_type_value="cron_agent")
            for task_id in (1, 2)
        ]
        db = self._db(tasks)
        cron_agent, automation = MagicMock(), MagicMock()

        with (
            patch(
                "src.workers.tasks.scheduler.get_async_db",
                return_value=_make_db_ctx(db),
            ),
            patch.dict("sys.modules", self._modules(cron_agent, automation)),
            patch(
                "src.workers.tasks.scheduler.paused_policy",
                new_callable=AsyncMock,
                return_value=MagicMock(),
            ) as asked,
        ):
            await _poll_due_tasks_async()

        asked.assert_awaited_once_with(db, 11)
        cron_agent.delay.assert_not_called()

    async def test_a_carrier_that_is_not_paused_runs_as_before(self):
        from src.workers.tasks.scheduler import _poll_due_tasks_async

        task = _make_mock_task(task_id=9, client_id=12, task_type_value="cron_agent")
        run = _make_mock_run(run_id=99, scheduled_task_id=9)
        db = self._db([task])
        cron_agent, automation = MagicMock(), MagicMock()

        with (
            patch(
                "src.workers.tasks.scheduler.get_async_db",
                return_value=_make_db_ctx(db),
            ),
            patch.dict("sys.modules", self._modules(cron_agent, automation, run)),
            patch(
                "src.workers.tasks.scheduler.paused_policy",
                new_callable=AsyncMock,
                return_value=None,
            ),
            patch(
                "src.workers.tasks.scheduler._calculate_next_run",
                return_value=datetime.now(UTC) + timedelta(hours=1),
            ),
        ):
            await _poll_due_tasks_async()

        cron_agent.delay.assert_called_once_with(task.id, run.id)

    async def test_a_failed_check_holds_its_carrier_and_no_other(self):
        """Failing closed for one carrier must not stop the rest of the pass.

        On PostgreSQL a failed statement aborts the transaction, so what keeps
        the next check and every dispatch working is that each check has its
        own savepoint. A mock session stays usable after a failure, as SQLite
        does, so this pins the failure ending in its savepoint rather than the
        abort that savepoint prevents.
        """
        from src.workers.tasks.scheduler import _poll_due_tasks_async

        failing = _make_mock_task(task_id=1, client_id=11, task_type_value="cron_agent")
        healthy = _make_mock_task(task_id=2, client_id=12, task_type_value="cron_agent")
        run = _make_mock_run(run_id=22, scheduled_task_id=2)
        db = self._db([failing, healthy])
        cron_agent, automation = MagicMock(), MagicMock()

        def check(_db, carrier_id):
            if carrier_id == failing.client_id:
                raise RuntimeError("policy lookup failed")
            return None

        with (
            patch(
                "src.workers.tasks.scheduler.get_async_db",
                return_value=_make_db_ctx(db),
            ),
            patch.dict("sys.modules", self._modules(cron_agent, automation, run)),
            patch(
                "src.workers.tasks.scheduler.paused_policy",
                new_callable=AsyncMock,
                side_effect=check,
            ),
            patch(
                "src.workers.tasks.scheduler._calculate_next_run",
                return_value=datetime.now(UTC) + timedelta(hours=1),
            ),
        ):
            await _poll_due_tasks_async()

        cron_agent.delay.assert_called_once_with(healthy.id, run.id)
        endings = db.begin_nested.return_value.__aexit__.await_args_list
        assert [ending.args[0] for ending in endings] == [RuntimeError, None]
