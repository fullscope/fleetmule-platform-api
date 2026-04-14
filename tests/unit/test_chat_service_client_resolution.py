"""Unit tests for effective client_id resolution in ChatService._run().

Covers the three core cases from ticket 50:
  1. client_id=None (route) + conversation.client_id=None  →  preamble injected,
     PlatformDeps.client_id=None.
  2. client_id=None (route) + conversation.client_id=6     →  preamble omitted,
     PlatformDeps.client_id=6.
  3. client_id=3   (route) + conversation.client_id=6     →  URL wins,
     PlatformDeps.client_id=3.

``UserAgentBundle`` and the orchestrator are mocked out so these tests do NOT
require a live agent, a real LLM, or a real MCP server.
"""

from __future__ import annotations

import uuid
from collections.abc import AsyncIterator
from unittest.mock import AsyncMock, MagicMock, patch

import pytest

from src.db.models.chat import ChatConversation, ChatMessage
from src.db.models.user import User, UserRole
from src.services.chat.chat_service import ChatService
from src.services.chat.events import ChatEvent


# ---------------------------------------------------------------------------
# Helpers / fixtures
# ---------------------------------------------------------------------------


def _make_user(user_id: int = 1) -> User:
    """Create an in-memory User without hitting the DB."""
    user = User(
        id=user_id,
        email=f"user{user_id}@test.com",
        first_name="Test",
        last_name="User",
        role=UserRole.manager,
        is_active=True,
    )
    return user


def _make_conversation(
    conv_id: uuid.UUID | None = None,
    client_id: int | None = None,
    user_id: int = 1,
) -> ChatConversation:
    """Create an in-memory ChatConversation without hitting the DB."""
    if conv_id is None:
        conv_id = uuid.uuid4()
    conv = ChatConversation(
        id=conv_id,
        client_id=client_id,
        user_id=user_id,
        title="Test conversation",
    )
    return conv


def _captured_platform_deps() -> dict:
    """Shared state dict populated by the fake bundle context."""
    return {}


async def _make_fake_stream(captured: dict):
    """Build a fake ChatService.stream replacement that records PlatformDeps
    and iter_message without running a real agent."""

    # We patch ChatService._run directly so we can inspect what effective
    # client_id was resolved and what iter_message was built.
    # _run is an async generator — we need to yield at least one event.
    async def fake_run(
        self_arg,
        db,
        client_id,
        user,
        conversation_id,
        message,
    ) -> AsyncIterator[ChatEvent]:
        # Record the arguments for assertion
        captured["client_id_arg"] = client_id
        captured["user"] = user
        captured["conversation_id"] = conversation_id
        captured["message"] = message
        yield ChatEvent(
            type="done",
            data={"message_id": str(uuid.uuid4()), "usage": {}},
        )

    return fake_run


# ---------------------------------------------------------------------------
# Test class
# ---------------------------------------------------------------------------


class TestEffectiveClientIdResolution:
    """ChatService._run() resolves effective_client_id correctly."""

    # ------------------------------------------------------------------ #
    # Case 1: route client_id=None + conversation.client_id=None          #
    #   → preamble is prepended, PlatformDeps.client_id=None              #
    # ------------------------------------------------------------------ #

    async def test_none_route_and_none_conv_uses_none_and_adds_preamble(
        self, db
    ):
        """When both route and conversation have no client, effective is None.

        The accessible-clients preamble must be added to iter_message and
        PlatformDeps.client_id must remain None.
        """
        conv_id = uuid.uuid4()
        conv = _make_conversation(conv_id=conv_id, client_id=None)
        user = _make_user()
        await conv.save(db)

        captured_deps: dict = {}
        captured_iter_message: list[str] = []

        # Patch ChatConversation.find so it returns our in-memory conv.
        # Patch _build_user_clients_preamble to return a known string.
        # Patch PlatformDeps construction to capture client_id.
        # Patch UserAgentBundle.__aenter__/__aexit__ and orchestrator.iter
        # to avoid real agent work.

        from src.services.chat.chat_service import _build_user_clients_preamble

        async def fake_preamble(db_arg, user_arg):
            return "[PREAMBLE]"

        fake_event = ChatEvent(
            type="done", data={"message_id": str(uuid.uuid4()), "usage": {}}
        )

        class FakeRun:
            def __init__(self):
                self.result = MagicMock()
                self.result.usage = MagicMock(return_value=MagicMock(
                    input_tokens=10, output_tokens=5
                ))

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
            def iter(self, iter_msg, **kwargs):
                captured_iter_message.append(iter_msg)
                return FakeRun()

        class FakeBundle:
            orchestrator = FakeOrchestrator()

            async def __aenter__(self):
                return self

            async def __aexit__(self, *args):
                pass

        original_PlatformDeps = None

        from fleetmule_agents.core.deps import PlatformDeps as _PD

        class CapturingPlatformDeps(_PD):
            def __init__(self, **kwargs):
                captured_deps.update(kwargs)
                super().__init__(**kwargs)

        with (
            patch(
                "src.services.chat.chat_service._build_user_clients_preamble",
                new=fake_preamble,
            ),
            patch(
                "src.services.chat.chat_service.PlatformDeps",
                new=CapturingPlatformDeps,
            ),
            patch(
                "src.services.chat.chat_service.UserAgentBundle",
                return_value=FakeBundle(),
            ),
            patch(
                "src.services.chat.model_chain.get_chat_model_chain",
                return_value=MagicMock(),
            ),
        ):
            # Persist a user message so the tombstone path works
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

        assert captured_deps.get("client_id") is None
        # The preamble must have been prepended
        assert len(captured_iter_message) == 1
        assert captured_iter_message[0].startswith("[PREAMBLE]")

    # ------------------------------------------------------------------ #
    # Case 2: route client_id=None + conversation.client_id=6             #
    #   → preamble omitted, PlatformDeps.client_id=6                      #
    # ------------------------------------------------------------------ #

    async def test_none_route_and_conv_has_client_uses_conv_client(self, db):
        """When route has no client but conversation.client_id=6, use 6.

        The accessible-clients preamble must NOT be prepended and
        PlatformDeps.client_id must equal 6.
        """
        conv_id = uuid.uuid4()
        conv = _make_conversation(conv_id=conv_id, client_id=6)
        user = _make_user()
        await conv.save(db)

        captured_deps: dict = {}
        captured_iter_message: list[str] = []
        preamble_called = []

        async def fake_preamble(db_arg, user_arg):
            preamble_called.append(True)
            return "[PREAMBLE]"

        class FakeRun:
            def __init__(self):
                self.result = MagicMock()
                self.result.usage = MagicMock(return_value=MagicMock(
                    input_tokens=10, output_tokens=5
                ))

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
            def iter(self, iter_msg, **kwargs):
                captured_iter_message.append(iter_msg)
                return FakeRun()

        class FakeBundle:
            orchestrator = FakeOrchestrator()

            async def __aenter__(self):
                return self

            async def __aexit__(self, *args):
                pass

        from fleetmule_agents.core.deps import PlatformDeps as _PD

        class CapturingPlatformDeps(_PD):
            def __init__(self, **kwargs):
                captured_deps.update(kwargs)
                super().__init__(**kwargs)

        with (
            patch(
                "src.services.chat.chat_service._build_user_clients_preamble",
                new=fake_preamble,
            ),
            patch(
                "src.services.chat.chat_service.PlatformDeps",
                new=CapturingPlatformDeps,
            ),
            patch(
                "src.services.chat.chat_service.UserAgentBundle",
                return_value=FakeBundle(),
            ),
            patch(
                "src.services.chat.model_chain.get_chat_model_chain",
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

        assert captured_deps.get("client_id") == 6
        # Preamble must NOT have been called
        assert preamble_called == []
        # iter_message must be the raw user message (no preamble prefix)
        assert len(captured_iter_message) == 1
        assert captured_iter_message[0] == "list drivers"

    # ------------------------------------------------------------------ #
    # Case 3: route client_id=3 + conversation.client_id=6                #
    #   → URL wins; PlatformDeps.client_id=3                              #
    # ------------------------------------------------------------------ #

    async def test_route_client_id_wins_over_conv_client_id(self, db):
        """When route provides client_id=3, it takes precedence over conv.client_id=6.

        PlatformDeps.client_id must equal 3 (the URL value) and the
        accessible-clients preamble must NOT be added.
        """
        conv_id = uuid.uuid4()
        conv = _make_conversation(conv_id=conv_id, client_id=6)
        user = _make_user()
        await conv.save(db)

        captured_deps: dict = {}
        captured_iter_message: list[str] = []
        preamble_called = []

        async def fake_preamble(db_arg, user_arg):
            preamble_called.append(True)
            return "[PREAMBLE]"

        class FakeRun:
            def __init__(self):
                self.result = MagicMock()
                self.result.usage = MagicMock(return_value=MagicMock(
                    input_tokens=10, output_tokens=5
                ))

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
            def iter(self, iter_msg, **kwargs):
                captured_iter_message.append(iter_msg)
                return FakeRun()

        class FakeBundle:
            orchestrator = FakeOrchestrator()

            async def __aenter__(self):
                return self

            async def __aexit__(self, *args):
                pass

        from fleetmule_agents.core.deps import PlatformDeps as _PD

        class CapturingPlatformDeps(_PD):
            def __init__(self, **kwargs):
                captured_deps.update(kwargs)
                super().__init__(**kwargs)

        with (
            patch(
                "src.services.chat.chat_service._build_user_clients_preamble",
                new=fake_preamble,
            ),
            patch(
                "src.services.chat.chat_service.PlatformDeps",
                new=CapturingPlatformDeps,
            ),
            patch(
                "src.services.chat.chat_service.UserAgentBundle",
                return_value=FakeBundle(),
            ),
            patch(
                "src.services.chat.model_chain.get_chat_model_chain",
                return_value=MagicMock(),
            ),
        ):
            service = ChatService()
            events = []
            async for ev in service._run(
                db=db,
                client_id=3,  # URL takes precedence
                user=user,
                conversation_id=conv_id,
                message="list drivers",
            ):
                events.append(ev)

        assert captured_deps.get("client_id") == 3
        # Preamble must NOT have been called (client_id is set)
        assert preamble_called == []
        # iter_message must be the raw user message
        assert len(captured_iter_message) == 1
        assert captured_iter_message[0] == "list drivers"
