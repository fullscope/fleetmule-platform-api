"""Unit tests for the auto-bind-single-client feature in ChatService._run().

When a non-admin user has exactly ONE accessible client and the conversation
has no binding yet, ``_run()`` should silently bind the conversation to that
client instead of prompting "which client?".

Four cases from the ticket spec:
  1. Non-admin, 1 membership  →  auto-bind:
       conversation.client_id updated, PlatformDeps.client_id = that id,
       preamble NOT in the message passed to orchestrator.iter.
  2. Non-admin, 2 memberships → no auto-bind:
       preamble IS present, PlatformDeps.client_id=None,
       conversation.client_id stays None.
  3. Non-admin, 0 memberships → no auto-bind, no preamble,
       PlatformDeps.client_id=None.
  4. Admin with 1 client in DB → no auto-bind:
       preamble IS present (admin-sees-all path),
       PlatformDeps.client_id=None.

Mocking style mirrors ``tests/unit/test_chat_service_client_resolution.py``:
``UserAgentBundle`` and the orchestrator are fully mocked so no real agent,
LLM, or MCP server is required.
"""

from __future__ import annotations

import uuid
from unittest.mock import MagicMock, patch

import pytest
from fleetmule_core.models.carrier import Carrier as Client
from fleetmule_core.models.carrier import UserClientMembership
from fleetmule_core.models.chat import ChatConversation
from fleetmule_core.models.user import User, UserRole
from fleetmule_core.services.chat.chat_service import ChatService

# ---------------------------------------------------------------------------
# Shared helpers
# ---------------------------------------------------------------------------


def _make_non_admin_user(user_id: int = 1) -> User:
    return User(
        id=user_id,
        email=f"user{user_id}@test.com",
        first_name="Non",
        last_name="Admin",
        role=UserRole.manager,
        is_active=True,
    )


def _make_admin_user(user_id: int = 99) -> User:
    return User(
        id=user_id,
        email=f"admin{user_id}@test.com",
        first_name="Admin",
        last_name="User",
        role=UserRole.admin,
        is_active=True,
    )


def _make_conversation(
    conv_id: uuid.UUID, client_id: int | None, user_id: int
) -> ChatConversation:
    return ChatConversation(
        id=conv_id,
        client_id=client_id,
        user_id=user_id,
        title="Auto-bind test conv",
    )


# Minimal FakeRun / FakeOrchestrator / FakeBundle used by every test.
class FakeRun:
    def __init__(self):
        self.result = MagicMock()
        self.result.usage = MagicMock(
            return_value=MagicMock(input_tokens=10, output_tokens=5)
        )

    async def __aenter__(self):
        return self

    async def __aexit__(self, *args):
        pass

    def __aiter__(self):
        return self

    async def __anext__(self):
        raise StopAsyncIteration

    def all_messages(self):
        return []


class FakeOrchestrator:
    def __init__(self, captured_iter_message: list):
        self._captured = captured_iter_message

    def iter(self, iter_msg, **kwargs):
        self._captured.append(iter_msg)
        return FakeRun()


class FakeBundle:
    def __init__(self, captured_iter_message: list):
        self.orchestrator = FakeOrchestrator(captured_iter_message)

    async def __aenter__(self):
        return self

    async def __aexit__(self, *args):
        pass


# ---------------------------------------------------------------------------
# Test class
# ---------------------------------------------------------------------------


class TestAutoBindSingleClient:
    """ChatService._run() auto-bind behaviour for single-accessible-client users."""

    # ------------------------------------------------------------------ #
    # Case 1: non-admin + exactly 1 membership → auto-bind               #
    # ------------------------------------------------------------------ #

    async def test_non_admin_single_membership_auto_binds(self, db):
        """Non-admin with exactly one membership: silent auto-bind.

        After _run() completes:
        - conversation.client_id equals the one accessible client's id.
        - PlatformDeps.client_id equals that same id.
        - The message passed to orchestrator.iter() does NOT contain a preamble.
        """
        conv_id = uuid.uuid4()
        user = _make_non_admin_user(user_id=10)

        # Persist a client and a membership.
        carrier = Client(
            name="Solo Carrier LLC",
            usdot_number="UC100001",
            driver_count=0,
            vehicle_count=0,
        )
        await carrier.save(db)
        assert carrier.id is not None

        membership = UserClientMembership(
            user_id=user.id,
            client_id=carrier.id,
            access_scope="full",
        )
        await membership.save(db)

        conv = _make_conversation(conv_id, client_id=None, user_id=user.id)
        await conv.save(db)

        captured_deps: dict = {}
        captured_iter_message: list[str] = []

        from fleetmule_agents.core.deps import PlatformDeps as _PD

        class CapturingPlatformDeps(_PD):
            def __init__(self, **kwargs):
                captured_deps.update(kwargs)
                super().__init__(**kwargs)

        with (
            patch(
                "fleetmule_core.services.chat.chat_service.PlatformDeps",
                new=CapturingPlatformDeps,
            ),
            patch(
                "fleetmule_core.services.chat.chat_service.UserAgentBundle",
                return_value=FakeBundle(captured_iter_message),
            ),
            patch(
                "fleetmule_core.services.chat.model_chain.get_chat_model_chain",
                return_value=MagicMock(),
            ),
        ):
            service = ChatService()
            events = []
            async for ev in service._run(
                db=db,
                client_id=None,
                user=user,
                conversation_id=conv_id,
                message="list drivers",
            ):
                events.append(ev)

        # PlatformDeps must carry the auto-bound client_id.
        assert captured_deps.get("client_id") == carrier.id

        # The message passed to orchestrator.iter() must NOT start with a preamble.
        assert len(captured_iter_message) == 1
        assert captured_iter_message[0] == "list drivers"

        # The conversation row must be updated in the DB.
        await db.refresh(conv)
        assert conv.client_id == carrier.id

    # ------------------------------------------------------------------ #
    # Case 2: non-admin + 2 memberships → preamble present, no bind      #
    # ------------------------------------------------------------------ #

    async def test_non_admin_two_memberships_no_auto_bind(self, db):
        """Non-admin with two memberships: preamble shown, conversation stays unbound.

        PlatformDeps.client_id must remain None and conversation.client_id must
        stay None (the LLM is expected to use the preamble to ask the user).
        """
        conv_id = uuid.uuid4()
        user = _make_non_admin_user(user_id=11)

        carrier_a = Client(
            name="Carrier Alpha",
            usdot_number="UC200001",
            driver_count=0,
            vehicle_count=0,
        )
        carrier_b = Client(
            name="Carrier Beta",
            usdot_number="UC200002",
            driver_count=0,
            vehicle_count=0,
        )
        await carrier_a.save(db)
        await carrier_b.save(db)

        for cid in (carrier_a.id, carrier_b.id):
            await UserClientMembership(
                user_id=user.id,
                client_id=cid,
                access_scope="full",
            ).save(db)

        conv = _make_conversation(conv_id, client_id=None, user_id=user.id)
        await conv.save(db)

        captured_deps: dict = {}
        captured_iter_message: list[str] = []
        preamble_calls: list = []

        async def fake_preamble(db_arg, user_arg):
            preamble_calls.append(True)
            return "[PREAMBLE]"

        from fleetmule_agents.core.deps import PlatformDeps as _PD

        class CapturingPlatformDeps(_PD):
            def __init__(self, **kwargs):
                captured_deps.update(kwargs)
                super().__init__(**kwargs)

        with (
            patch(
                "fleetmule_core.services.chat.chat_service._build_user_clients_preamble",
                new=fake_preamble,
            ),
            patch(
                "fleetmule_core.services.chat.chat_service.PlatformDeps",
                new=CapturingPlatformDeps,
            ),
            patch(
                "fleetmule_core.services.chat.chat_service.UserAgentBundle",
                return_value=FakeBundle(captured_iter_message),
            ),
            patch(
                "fleetmule_core.services.chat.model_chain.get_chat_model_chain",
                return_value=MagicMock(),
            ),
        ):
            service = ChatService()
            events = []
            async for ev in service._run(
                db=db,
                client_id=None,
                user=user,
                conversation_id=conv_id,
                message="list drivers",
            ):
                events.append(ev)

        # PlatformDeps must carry None — no auto-bind happened.
        assert captured_deps.get("client_id") is None

        # The preamble must have been called and prepended.
        assert preamble_calls == [True]
        assert len(captured_iter_message) == 1
        assert captured_iter_message[0].startswith("[PREAMBLE]")

        # conversation.client_id must remain None.
        await db.refresh(conv)
        assert conv.client_id is None

    # ------------------------------------------------------------------ #
    # Case 3: non-admin + 0 memberships → no preamble, no bind           #
    # ------------------------------------------------------------------ #

    async def test_non_admin_zero_memberships_no_auto_bind_no_preamble(self, db):
        """Non-admin with no memberships: no preamble, no bind.

        When _list_accessible_clients returns an empty list, neither
        auto-bind NOR the preamble should be triggered.
        PlatformDeps.client_id stays None and conversation.client_id stays None.
        """
        conv_id = uuid.uuid4()
        user = _make_non_admin_user(user_id=12)

        # No clients, no memberships.
        conv = _make_conversation(conv_id, client_id=None, user_id=user.id)
        await conv.save(db)

        captured_deps: dict = {}
        captured_iter_message: list[str] = []
        preamble_calls: list = []

        async def fake_preamble(db_arg, user_arg):
            preamble_calls.append(True)
            return ""  # Empty → no prepend

        from fleetmule_agents.core.deps import PlatformDeps as _PD

        class CapturingPlatformDeps(_PD):
            def __init__(self, **kwargs):
                captured_deps.update(kwargs)
                super().__init__(**kwargs)

        with (
            patch(
                "fleetmule_core.services.chat.chat_service._build_user_clients_preamble",
                new=fake_preamble,
            ),
            patch(
                "fleetmule_core.services.chat.chat_service.PlatformDeps",
                new=CapturingPlatformDeps,
            ),
            patch(
                "fleetmule_core.services.chat.chat_service.UserAgentBundle",
                return_value=FakeBundle(captured_iter_message),
            ),
            patch(
                "fleetmule_core.services.chat.model_chain.get_chat_model_chain",
                return_value=MagicMock(),
            ),
        ):
            service = ChatService()
            events = []
            async for ev in service._run(
                db=db,
                client_id=None,
                user=user,
                conversation_id=conv_id,
                message="list drivers",
            ):
                events.append(ev)

        # PlatformDeps.client_id stays None.
        assert captured_deps.get("client_id") is None

        # iter_message is the raw user message — no preamble prefix.
        assert len(captured_iter_message) == 1
        assert captured_iter_message[0] == "list drivers"

        # conversation.client_id stays None.
        await db.refresh(conv)
        assert conv.client_id is None

    # ------------------------------------------------------------------ #
    # Case 4: admin + 1 client in DB → preamble shown, no auto-bind      #
    # ------------------------------------------------------------------ #

    async def test_admin_single_client_in_db_no_auto_bind(self, db):
        """Admin user with exactly one client in the DB: preamble shown, no auto-bind.

        Admins see all clients as their "accessible" list.  A DB with a single
        seeded client should NOT trigger auto-bind for an admin — the list
        represents the full tenant directory, not a meaningful "only option"
        for that admin's personal workflow.
        """
        conv_id = uuid.uuid4()
        user = _make_admin_user(user_id=99)

        # One client in the DB (no membership needed — admin sees all).
        carrier = Client(
            name="Admin's Only Client",
            usdot_number="UC300001",
            driver_count=0,
            vehicle_count=0,
        )
        await carrier.save(db)
        assert carrier.id is not None

        conv = _make_conversation(conv_id, client_id=None, user_id=user.id)
        await conv.save(db)

        captured_deps: dict = {}
        captured_iter_message: list[str] = []
        preamble_calls: list = []

        async def fake_preamble(db_arg, user_arg):
            preamble_calls.append(True)
            return "[ADMIN_PREAMBLE]"

        from fleetmule_agents.core.deps import PlatformDeps as _PD

        class CapturingPlatformDeps(_PD):
            def __init__(self, **kwargs):
                captured_deps.update(kwargs)
                super().__init__(**kwargs)

        with (
            patch(
                "fleetmule_core.services.chat.chat_service._build_user_clients_preamble",
                new=fake_preamble,
            ),
            patch(
                "fleetmule_core.services.chat.chat_service.PlatformDeps",
                new=CapturingPlatformDeps,
            ),
            patch(
                "fleetmule_core.services.chat.chat_service.UserAgentBundle",
                return_value=FakeBundle(captured_iter_message),
            ),
            patch(
                "fleetmule_core.services.chat.model_chain.get_chat_model_chain",
                return_value=MagicMock(),
            ),
        ):
            service = ChatService()
            events = []
            async for ev in service._run(
                db=db,
                client_id=None,
                user=user,
                conversation_id=conv_id,
                message="list drivers",
            ):
                events.append(ev)

        # Admin is NOT auto-bound — preamble path is taken.
        assert captured_deps.get("client_id") is None

        # Preamble must have been called and prepended.
        assert preamble_calls == [True]
        assert len(captured_iter_message) == 1
        assert captured_iter_message[0].startswith("[ADMIN_PREAMBLE]")

        # conversation.client_id must remain None.
        await db.refresh(conv)
        assert conv.client_id is None
