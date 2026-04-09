"""Regression tests for the in-process MCP ContextVar-based identity injection.

REGRESSION: Cross-user authentication bypass via dependency_overrides mutation.

The previous ``InProcessMCPTransport`` mutated ``app.dependency_overrides`` on
the live FastAPI app while serving a tool call.  Any concurrent real HTTP
request that hit ``Depends(get_current_user)`` or ``Depends(get_db)`` during
that window would resolve to the web-chat user's identity — a critical
cross-user authentication bypass.

These tests prove that:

1. ``set_inproc_identity(user_a, db)`` is visible ONLY within the calling
   coroutine (and coroutines it awaits).

2. A concurrently-running coroutine that calls ``_inproc_identity.get()``
   sees ``None`` (the default), NOT the value set by the other coroutine.
   This is the core isolation guarantee.

3. ``set_inproc_identity`` restores the previous token on exit (supports
   nesting, though not required in production).
"""

from __future__ import annotations

import asyncio
from unittest.mock import AsyncMock, MagicMock

import pytest

from src.api.deps import _inproc_identity, set_inproc_identity


class _FakeUser:
    def __init__(self, email: str, user_id: int) -> None:
        self.email = email
        self.id = user_id
        self.is_active = True


class _FakeDb:
    pass


# ---------------------------------------------------------------------------
# Core ContextVar isolation tests
# ---------------------------------------------------------------------------


@pytest.mark.asyncio
class TestInprocIdentityContextVar:
    """Verify that set_inproc_identity is properly scoped to the calling coroutine."""

    async def test_set_inproc_identity_is_visible_within_context(self) -> None:
        """Inside set_inproc_identity(), _inproc_identity.get() returns (user, db)."""
        user = _FakeUser("alice@example.com", 1)
        db = _FakeDb()

        async with set_inproc_identity(user, db):
            inproc = _inproc_identity.get()
            assert inproc is not None
            assert inproc[0] is user
            assert inproc[1] is db

    async def test_set_inproc_identity_cleared_after_context_exit(self) -> None:
        """After set_inproc_identity() exits, _inproc_identity reverts to None."""
        user = _FakeUser("alice@example.com", 1)
        db = _FakeDb()

        async with set_inproc_identity(user, db):
            pass  # enter and exit

        assert _inproc_identity.get() is None

    async def test_set_inproc_identity_cleared_on_exception(self) -> None:
        """Even when an exception is raised inside the context, the ContextVar
        is reset to None on exit."""
        user = _FakeUser("alice@example.com", 1)
        db = _FakeDb()

        with pytest.raises(RuntimeError):
            async with set_inproc_identity(user, db):
                raise RuntimeError("simulated tool failure")

        assert _inproc_identity.get() is None

    async def test_nested_set_inproc_identity_restores_outer_value(self) -> None:
        """Nested set_inproc_identity() calls restore the previous token on exit."""
        user_a = _FakeUser("alice@example.com", 1)
        user_b = _FakeUser("bob@example.com", 2)
        db_a = _FakeDb()
        db_b = _FakeDb()

        async with set_inproc_identity(user_a, db_a):
            async with set_inproc_identity(user_b, db_b):
                assert _inproc_identity.get() == (user_b, db_b)
            # Inner context has exited — outer value should be restored.
            assert _inproc_identity.get() == (user_a, db_a)

        assert _inproc_identity.get() is None


# ---------------------------------------------------------------------------
# Concurrent coroutine isolation — REGRESSION TEST FOR AUTH BYPASS
# ---------------------------------------------------------------------------


@pytest.mark.asyncio
class TestConcurrentCoroutineIsolation:
    """REGRESSION: prove concurrent real-HTTP requests are unaffected by
    in-proc identity injection.

    The old ``app.dependency_overrides`` approach was module-scoped state, so
    a concurrent request could see user_a's identity.  With ContextVar, the
    concurrent coroutine always sees ``None`` (its own context).
    """

    async def test_concurrent_coroutine_sees_none_while_inproc_active(self) -> None:
        """REGRESSION: auth bypass via dependency_overrides.

        Coroutine A sets the inproc identity for user_a and then yields
        control (via asyncio.sleep(0)) to allow Coroutine B to run.
        Coroutine B must see _inproc_identity.get() == None, NOT user_a.
        """
        user_a = _FakeUser("alice@example.com", 1)
        db_a = _FakeDb()

        # Synchronisation: B runs once A has entered the context.
        a_entered = asyncio.Event()
        b_saw_identity: list = []

        async def coroutine_a() -> None:
            async with set_inproc_identity(user_a, db_a):
                # Signal B to check the ContextVar.
                a_entered.set()
                # Yield to the event loop so B can run.
                await asyncio.sleep(0)
                # A's own view is still correct.
                assert _inproc_identity.get() == (user_a, db_a)

        async def coroutine_b() -> None:
            # Wait until A has entered its context.
            await a_entered.wait()
            # B must NOT see A's identity — ContextVar is per-coroutine.
            b_saw_identity.append(_inproc_identity.get())

        await asyncio.gather(coroutine_a(), coroutine_b())

        # Core assertion: B saw None, not user_a's identity.
        assert b_saw_identity == [None], (
            "REGRESSION: concurrent coroutine saw in-proc identity that belongs "
            "to a different user — ContextVar isolation is broken."
        )

    async def test_two_concurrent_inproc_calls_do_not_interfere(self) -> None:
        """Two concurrent in-process calls each bind their own (user, db) and
        see only their own values — they do NOT bleed into each other."""
        user_a = _FakeUser("alice@example.com", 1)
        user_b = _FakeUser("bob@example.com", 2)
        db_a = _FakeDb()
        db_b = _FakeDb()

        results: dict[str, object] = {}
        both_entered = asyncio.Event()
        a_entered = asyncio.Event()
        b_entered = asyncio.Event()

        async def call_a() -> None:
            async with set_inproc_identity(user_a, db_a):
                a_entered.set()
                await b_entered.wait()  # wait until B has also entered
                results["a"] = _inproc_identity.get()

        async def call_b() -> None:
            async with set_inproc_identity(user_b, db_b):
                b_entered.set()
                await a_entered.wait()  # wait until A has also entered
                results["b"] = _inproc_identity.get()

        await asyncio.gather(call_a(), call_b())

        assert results["a"] == (user_a, db_a), "A saw wrong identity"
        assert results["b"] == (user_b, db_b), "B saw wrong identity"
