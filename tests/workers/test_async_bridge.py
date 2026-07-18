"""Unit tests for src/workers/async_bridge.py's run_async().

Covers the zombie-coroutine fix: run_async() wraps the coroutine in a Task
so that an interruption originating *outside* the coroutine (e.g. Celery's
SoftTimeLimitExceeded, raised into the sync frame by the soft-timeout signal
handler) can cancel and drain the in-flight task instead of leaving it
scheduled on the shared worker event loop — where it would otherwise resume
execution piggy-backed on a later, unrelated run_async() call.

1. Normal coroutine result passes through unchanged.
2. An exception raised *by* the coroutine itself propagates unchanged (no
   cancellation — the task is already done by the time run_until_complete
   re-raises it).
3. An exception that interrupts the loop from *outside* the coroutine (while
   it is suspended mid-await) causes the coroutine to be cancelled and
   drained — it must not resume on a later run_async() call.

All tests use the real asyncio machinery (not mocks) so the cancellation
semantics are exercised faithfully; only the "external interruption" is
simulated since we can't fire a real OS signal in-process.

asyncio_mode = "auto" — bare ``async def test_*`` functions work without a
decorator, but these tests exercise a *sync* function (run_async) so they
are plain ``def test_*``.
"""

from __future__ import annotations

import asyncio

import pytest
from celery.exceptions import SoftTimeLimitExceeded

import src.workers.async_bridge as async_bridge
from src.workers.async_bridge import run_async


@pytest.fixture(autouse=True)
def _reset_worker_loop():
    """Ensure each test starts with no pre-existing shared loop.

    ``run_async`` lazily creates ``_worker_loop`` as a module-level
    singleton; without resetting it, state (and any lingering scheduled
    tasks) could leak between tests.
    """
    async_bridge._worker_loop = None
    yield
    loop = async_bridge._worker_loop
    if loop is not None and not loop.is_closed():
        loop.close()
    async_bridge._worker_loop = None


class TestRunAsyncNormalPassthrough:
    def test_returns_coroutine_result_unchanged(self):
        async def _coro():
            return 42

        assert run_async(_coro()) == 42

    def test_reuses_the_same_loop_across_calls(self):
        async def _coro():
            return asyncio.get_running_loop()

        loop_a = run_async(_coro())
        loop_b = run_async(_coro())

        assert loop_a is loop_b


class TestRunAsyncCoroutineRaisedException:
    def test_exception_raised_by_coroutine_propagates_unchanged(self):
        """The task is done (with an exception) by the time run_until_complete
        re-raises it — no cancellation path should be taken."""

        class _BoomError(Exception):
            pass

        async def _coro():
            raise _BoomError("boom")

        with pytest.raises(_BoomError, match="boom"):
            run_async(_coro())

    def test_loop_survives_and_is_reused_after_coroutine_exception(self):
        """A coroutine-raised exception must not leave the shared loop unusable
        for the next run_async() call."""

        async def _boom():
            raise ValueError("nope")

        async def _ok():
            return "fine"

        with pytest.raises(ValueError):
            run_async(_boom())

        assert run_async(_ok()) == "fine"


class TestRunAsyncExternalInterruption:
    def test_external_interruption_cancels_and_drains_in_flight_task(self):
        """Simulates a SoftTimeLimitExceeded interrupting run_until_complete
        while the coroutine is suspended at an await point (not raised by the
        coroutine itself). The task must be cancelled and drained, and must
        NOT resume executing on a later run_async() call.
        """
        resumed_after_interrupt = False

        async def _long_running():
            nonlocal resumed_after_interrupt
            # Suspend here — this is where the "external" interruption fires,
            # analogous to a SoftTimeLimitExceeded signal landing mid-await.
            await asyncio.sleep(1)
            # If the task is not properly cancelled, this piggy-backs onto a
            # later, unrelated run_async() call and flips the flag.
            resumed_after_interrupt = True

        # Force loop creation first so we can reach into the real loop and
        # patch its run_until_complete to simulate the mid-flight interrupt
        # on the *first* invocation (the one made directly by run_async),
        # while letting subsequent invocations (used for draining the
        # cancelled task) behave normally.
        loop = asyncio.new_event_loop()
        async_bridge._worker_loop = loop
        real_run_until_complete = loop.run_until_complete
        call_count = 0

        def _fake_run_until_complete(fut):
            nonlocal call_count
            call_count += 1
            if call_count == 1:
                # Let the loop actually run briefly so `_long_running` starts
                # and reaches its `await asyncio.sleep(1)` — i.e. it is
                # genuinely suspended, not merely unstarted.
                real_run_until_complete(asyncio.sleep(0.05))
                raise SoftTimeLimitExceeded()
            return real_run_until_complete(fut)

        loop.run_until_complete = _fake_run_until_complete

        with pytest.raises(SoftTimeLimitExceeded):
            run_async(_long_running())

        # The interrupted task must have been cancelled and drained — not
        # left scheduled on the shared loop.
        assert call_count == 2

        # A subsequent, unrelated run_async() call must not observe the
        # cancelled coroutine resuming.
        async def _unrelated():
            return "unrelated result"

        loop.run_until_complete = real_run_until_complete
        assert run_async(_unrelated()) == "unrelated result"
        assert resumed_after_interrupt is False
