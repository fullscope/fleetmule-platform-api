"""Integration tests for the select_conversation_client surface tool (ticket 50).

Tests the tool directly (bypassing the agent loop) to verify:
  1. Happy path: a member user binds a client to a global conversation.
  2. Deny path: non-member user is blocked; conversation.client_id stays None.
  3. Idempotent call: on a conversation already bound to a client (client-scoped
     path), calling the tool again with the same client_id returns ok.
  4. Not-found: requesting an unknown client_id returns status="not_found".

The tool is imported and called directly with a minimal ``RunContext`` stub —
no live agent or LLM is needed.
"""

from __future__ import annotations

import uuid
from types import SimpleNamespace
from unittest.mock import AsyncMock, MagicMock, patch

import pytest
from fleetmule_core.models.carrier import Carrier as Client
from fleetmule_core.models.carrier import UserClientMembership
from fleetmule_core.models.chat import ChatConversation
from fleetmule_core.models.user import User, UserRole
from sqlalchemy.ext.asyncio import AsyncSession

from src.services.chat.surface_tools import select_conversation_client

# ---------------------------------------------------------------------------
# Helpers
# ---------------------------------------------------------------------------


def _make_run_context(
    user_id: int,
    conversation_id: uuid.UUID,
    client_id: int | None = None,
) -> SimpleNamespace:
    """Build a minimal RunContext stub carrying PlatformDeps-like deps."""
    deps = SimpleNamespace(
        external_user_id=str(user_id),
        client_id=client_id,
        metadata={
            "surface": "web",
            "conversation_id": str(conversation_id),
        },
    )
    return SimpleNamespace(deps=deps)


async def _make_client(db: AsyncSession, *, name: str, usdot: str) -> Client:
    carrier = Client(
        name=name,
        usdot_number=usdot,
        driver_count=0,
        vehicle_count=0,
    )
    await carrier.save(db)
    return carrier


async def _make_global_conversation(
    db: AsyncSession,
    user_id: int,
) -> ChatConversation:
    conv = ChatConversation(
        client_id=None,
        user_id=user_id,
        title="Global test conv",
    )
    await conv.save(db)
    return conv


# ---------------------------------------------------------------------------
# Tests
# ---------------------------------------------------------------------------


class TestSelectConversationClientHappyPath:
    """Happy path: a member user binds a client to a global conversation."""

    async def test_member_user_binds_client_successfully(
        self,
        db: AsyncSession,
        test_user: User,
    ):
        """A user with a UserClientMembership can bind the conversation to that client.

        After the call:
        - tool returns status="ok" with the correct client_id and client_name.
        - ChatConversation.client_id is updated in the DB.
        """
        assert test_user.id is not None

        carrier = await _make_client(db, name="ACME Trucking LLC", usdot="UC001001")
        assert carrier.id is not None

        membership = UserClientMembership(
            user_id=test_user.id,
            client_id=carrier.id,
            access_scope="full",
        )
        await membership.save(db)

        conv = await _make_global_conversation(db, test_user.id)
        assert conv.client_id is None

        ctx = _make_run_context(test_user.id, conv.id)

        # Patch AsyncSessionPool to use the test DB session so the tool
        # writes to the same in-memory SQLite that the test transaction owns.
        from contextlib import asynccontextmanager

        @asynccontextmanager
        async def fake_pool():
            yield db

        with patch(
            "src.services.chat.surface_tools.AsyncSessionPool",
            return_value=fake_pool(),
        ):
            result = await select_conversation_client(ctx, carrier.id)

        assert result["status"] == "ok"
        assert result["client_id"] == carrier.id
        assert result["client_name"] == "ACME Trucking LLC"

        # Verify persistence
        await db.refresh(conv)
        assert conv.client_id == carrier.id

    async def test_admin_user_can_bind_any_client(
        self,
        db: AsyncSession,
        admin_user: User,
    ):
        """Admin users bypass membership check and can bind any client."""
        assert admin_user.id is not None

        carrier = await _make_client(db, name="Admin Carrier", usdot="UC002002")
        assert carrier.id is not None

        # No UserClientMembership for admin_user — should still succeed.
        conv = await _make_global_conversation(db, admin_user.id)

        ctx = _make_run_context(admin_user.id, conv.id)

        from contextlib import asynccontextmanager

        @asynccontextmanager
        async def fake_pool():
            yield db

        with patch(
            "src.services.chat.surface_tools.AsyncSessionPool",
            return_value=fake_pool(),
        ):
            result = await select_conversation_client(ctx, carrier.id)

        assert result["status"] == "ok"
        assert result["client_id"] == carrier.id

        await db.refresh(conv)
        assert conv.client_id == carrier.id

    async def test_super_admin_user_can_bind_any_client(
        self,
        db: AsyncSession,
        super_admin_user: User,
    ):
        """Super admin bypasses membership check."""
        assert super_admin_user.id is not None

        carrier = await _make_client(db, name="SA Carrier", usdot="UC003003")
        assert carrier.id is not None

        conv = await _make_global_conversation(db, super_admin_user.id)

        ctx = _make_run_context(super_admin_user.id, conv.id)

        from contextlib import asynccontextmanager

        @asynccontextmanager
        async def fake_pool():
            yield db

        with patch(
            "src.services.chat.surface_tools.AsyncSessionPool",
            return_value=fake_pool(),
        ):
            result = await select_conversation_client(ctx, carrier.id)

        assert result["status"] == "ok"

        await db.refresh(conv)
        assert conv.client_id == carrier.id


class TestSelectConversationClientDenyPath:
    """Deny path: non-member user is blocked; conversation stays unbound."""

    async def test_non_member_user_gets_forbidden(
        self,
        db: AsyncSession,
        test_user: User,
    ):
        """A user without UserClientMembership for the target client is denied.

        The tool must return status="forbidden" and leave conversation.client_id
        unchanged (None).
        """
        assert test_user.id is not None

        carrier = await _make_client(db, name="Restricted Co", usdot="UC004004")
        assert carrier.id is not None

        # Deliberately NO membership for test_user → target client
        conv = await _make_global_conversation(db, test_user.id)
        assert conv.client_id is None

        ctx = _make_run_context(test_user.id, conv.id)

        from contextlib import asynccontextmanager

        @asynccontextmanager
        async def fake_pool():
            yield db

        with patch(
            "src.services.chat.surface_tools.AsyncSessionPool",
            return_value=fake_pool(),
        ):
            result = await select_conversation_client(ctx, carrier.id)

        assert result["status"] == "forbidden"
        assert result["client_id"] == carrier.id
        assert "access" in result["message"].lower()

        # Conversation must remain unbound
        await db.refresh(conv)
        assert conv.client_id is None

    async def test_non_member_with_different_client_membership_gets_forbidden(
        self,
        db: AsyncSession,
        test_user: User,
    ):
        """User with membership to client A cannot bind to client B."""
        assert test_user.id is not None

        carrier_a = await _make_client(db, name="Carrier A", usdot="UC005005")
        carrier_b = await _make_client(db, name="Carrier B", usdot="UC006006")
        assert carrier_a.id is not None
        assert carrier_b.id is not None

        # User has membership only for carrier_a
        membership = UserClientMembership(
            user_id=test_user.id,
            client_id=carrier_a.id,
            access_scope="full",
        )
        await membership.save(db)

        conv = await _make_global_conversation(db, test_user.id)
        assert conv.client_id is None

        ctx = _make_run_context(test_user.id, conv.id)

        from contextlib import asynccontextmanager

        @asynccontextmanager
        async def fake_pool():
            yield db

        with patch(
            "src.services.chat.surface_tools.AsyncSessionPool",
            return_value=fake_pool(),
        ):
            # Attempt to bind to carrier_b — should be denied
            result = await select_conversation_client(ctx, carrier_b.id)

        assert result["status"] == "forbidden"

        await db.refresh(conv)
        assert conv.client_id is None


class TestSelectConversationClientNotFound:
    """not_found path: unknown client_id."""

    async def test_unknown_client_id_returns_not_found(
        self,
        db: AsyncSession,
        admin_user: User,
    ):
        """Requesting a client_id that does not exist returns status="not_found"."""
        assert admin_user.id is not None

        conv = await _make_global_conversation(db, admin_user.id)

        ctx = _make_run_context(admin_user.id, conv.id)

        from contextlib import asynccontextmanager

        @asynccontextmanager
        async def fake_pool():
            yield db

        with patch(
            "src.services.chat.surface_tools.AsyncSessionPool",
            return_value=fake_pool(),
        ):
            result = await select_conversation_client(ctx, 99999)

        assert result["status"] == "not_found"
        assert result["client_id"] == 99999

        # Conversation must remain unbound
        await db.refresh(conv)
        assert conv.client_id is None


class TestSelectConversationClientIdempotent:
    """Idempotent call on an already-bound conversation."""

    async def test_idempotent_bind_on_already_bound_conversation(
        self,
        db: AsyncSession,
        test_user: User,
    ):
        """Calling select_conversation_client on an already-bound conversation
        with the same client_id succeeds and leaves the binding unchanged.

        This covers the client-scoped stream path where the conversation
        already has a client_id set, and the LLM calls the tool again.
        """
        assert test_user.id is not None

        carrier = await _make_client(db, name="Bound Carrier", usdot="UC007007")
        assert carrier.id is not None

        membership = UserClientMembership(
            user_id=test_user.id,
            client_id=carrier.id,
            access_scope="full",
        )
        await membership.save(db)

        # Conversation already bound to carrier
        conv = ChatConversation(
            client_id=carrier.id,
            user_id=test_user.id,
            title="Already bound",
        )
        await conv.save(db)
        assert conv.client_id == carrier.id

        ctx = _make_run_context(test_user.id, conv.id, client_id=carrier.id)

        from contextlib import asynccontextmanager

        @asynccontextmanager
        async def fake_pool():
            yield db

        with patch(
            "src.services.chat.surface_tools.AsyncSessionPool",
            return_value=fake_pool(),
        ):
            result = await select_conversation_client(ctx, carrier.id)

        # Should succeed idempotently
        assert result["status"] == "ok"
        assert result["client_id"] == carrier.id

        await db.refresh(conv)
        assert conv.client_id == carrier.id

    async def test_rebind_to_different_client_with_membership(
        self,
        db: AsyncSession,
        test_user: User,
    ):
        """A user can rebind a conversation to a different client if they
        have membership for the new client.
        """
        assert test_user.id is not None

        carrier_a = await _make_client(db, name="Old Carrier", usdot="UC008008")
        carrier_b = await _make_client(db, name="New Carrier", usdot="UC009009")
        assert carrier_a.id is not None
        assert carrier_b.id is not None

        for cid in (carrier_a.id, carrier_b.id):
            await UserClientMembership(
                user_id=test_user.id,
                client_id=cid,
                access_scope="full",
            ).save(db)

        conv = ChatConversation(
            client_id=carrier_a.id,
            user_id=test_user.id,
            title="Rebind test",
        )
        await conv.save(db)

        ctx = _make_run_context(test_user.id, conv.id, client_id=carrier_a.id)

        from contextlib import asynccontextmanager

        @asynccontextmanager
        async def fake_pool():
            yield db

        with patch(
            "src.services.chat.surface_tools.AsyncSessionPool",
            return_value=fake_pool(),
        ):
            result = await select_conversation_client(ctx, carrier_b.id)

        assert result["status"] == "ok"
        assert result["client_id"] == carrier_b.id

        await db.refresh(conv)
        assert conv.client_id == carrier_b.id
