"""Unit tests for client_id resolution and preamble injection in ChatService.prepare_run().

Covers three core cases:
  1. client_id=None → _build_user_clients_preamble called, preamble prepended to
     iter_message, platform_deps.client_id=None.
  2. client_id=None with no clients → preamble returns empty string, iter_message
     equals raw message, platform_deps.client_id=None.
  3. client_id=3 → _build_user_clients_preamble NOT called, iter_message equals
     raw message, platform_deps.client_id=3.

All heavy dependencies (PlatformDeps, orchestrator, model chain, preamble helper)
are mocked so no real agent, LLM, or MCP server is required.
"""

from __future__ import annotations

import uuid
from unittest.mock import AsyncMock, MagicMock, patch

import pytest
from fleetmule_core.models.user import SystemRoleEnum, User
from fleetmule_core.services.chat.chat_service import ChatService

# ---------------------------------------------------------------------------
# Helpers
# ---------------------------------------------------------------------------


def _make_user(user_id: int = 1) -> User:
    return User(
        id=user_id,
        email=f"user{user_id}@test.com",
        first_name="Test",
        last_name="User",
        role=SystemRoleEnum.manager,
        is_active=True,
    )


def _settings_mock() -> MagicMock:
    s = MagicMock()
    s.CHAT_MAX_HISTORY_MESSAGES = 50
    s.API_PORT = 8000
    return s


def _platform_deps_capturing_factory(captured: dict):
    """Return a MagicMock class whose constructor records kwargs into *captured*."""

    class _CapturingDeps:
        def __init__(self, **kwargs):
            captured.update(kwargs)
            self.client_id = kwargs.get("client_id")

    return _CapturingDeps


# ---------------------------------------------------------------------------
# Test class
# ---------------------------------------------------------------------------


class TestPrepareRunClientResolution:
    """ChatService.prepare_run() resolves client_id and preamble correctly."""

    # ------------------------------------------------------------------ #
    # Case 1: client_id=None → preamble prepended, platform_deps.client_id=None
    # ------------------------------------------------------------------ #

    async def test_none_client_id_preamble_prepended(self, db):
        """When client_id=None and preamble is non-empty, it is prepended to iter_message.

        platform_deps.client_id must remain None.
        """
        conversation_id = uuid.uuid4()
        user = _make_user()
        captured_deps: dict = {}

        with (
            patch(
                "fleetmule_core.services.chat.chat_service.get_settings",
                return_value=_settings_mock(),
            ),
            patch.object(
                ChatService,
                "_load_history",
                new=AsyncMock(return_value=[]),
            ),
            patch(
                "fleetmule_core.services.chat.chat_service._build_user_clients_preamble",
                new=AsyncMock(return_value="[PREAMBLE]\n\n"),
            ),
            patch(
                "fleetmule_core.services.chat.chat_service._get_web_orchestrator",
                new=AsyncMock(return_value=MagicMock()),
            ),
            patch(
                "fleetmule_agents.core.deps.PlatformDeps",
                new=_platform_deps_capturing_factory(captured_deps),
            ),
            patch(
                "fleetmule_core.services.chat.model_chain.get_chat_model_chain",
                return_value=MagicMock(),
            ),
        ):
            service = ChatService()
            result = await service.prepare_run(
                db=db,
                client_id=None,
                user=user,
                conversation_id=conversation_id,
                message="list drivers",
            )

        assert result.iter_message.startswith("[PREAMBLE]")
        assert "list drivers" in result.iter_message
        assert result.platform_deps.client_id is None

    # ------------------------------------------------------------------ #
    # Case 2: client_id=None, preamble empty → iter_message = raw message
    # ------------------------------------------------------------------ #

    async def test_none_client_id_empty_preamble_no_prepend(self, db):
        """When client_id=None but preamble is empty, iter_message equals raw message.

        _build_user_clients_preamble is still called; platform_deps.client_id=None.
        """
        conversation_id = uuid.uuid4()
        user = _make_user()
        captured_deps: dict = {}
        preamble_calls: list = []

        async def fake_preamble(db_arg, user_arg):
            preamble_calls.append(True)
            return ""

        with (
            patch(
                "fleetmule_core.services.chat.chat_service.get_settings",
                return_value=_settings_mock(),
            ),
            patch.object(
                ChatService,
                "_load_history",
                new=AsyncMock(return_value=[]),
            ),
            patch(
                "fleetmule_core.services.chat.chat_service._build_user_clients_preamble",
                new=fake_preamble,
            ),
            patch(
                "fleetmule_core.services.chat.chat_service._get_web_orchestrator",
                new=AsyncMock(return_value=MagicMock()),
            ),
            patch(
                "fleetmule_agents.core.deps.PlatformDeps",
                new=_platform_deps_capturing_factory(captured_deps),
            ),
            patch(
                "fleetmule_core.services.chat.model_chain.get_chat_model_chain",
                return_value=MagicMock(),
            ),
        ):
            service = ChatService()
            result = await service.prepare_run(
                db=db,
                client_id=None,
                user=user,
                conversation_id=conversation_id,
                message="list drivers",
            )

        assert result.iter_message == "list drivers"
        assert result.platform_deps.client_id is None
        assert preamble_calls == [True]

    # ------------------------------------------------------------------ #
    # Case 3: client_id=3 → no preamble, client_id passed through
    # ------------------------------------------------------------------ #

    async def test_explicit_client_id_no_preamble_passed_through(self, db):
        """When client_id=3 is passed, preamble is not called and client_id=3.

        _build_user_clients_preamble must NOT be called. iter_message equals the
        raw message. platform_deps.client_id must equal 3.
        """
        conversation_id = uuid.uuid4()
        user = _make_user()
        captured_deps: dict = {}
        preamble_calls: list = []

        async def fake_preamble(db_arg, user_arg):
            preamble_calls.append(True)
            return "[PREAMBLE]\n\n"

        with (
            patch(
                "fleetmule_core.services.chat.chat_service.get_settings",
                return_value=_settings_mock(),
            ),
            patch.object(
                ChatService,
                "_load_history",
                new=AsyncMock(return_value=[]),
            ),
            patch(
                "fleetmule_core.services.chat.chat_service._build_user_clients_preamble",
                new=fake_preamble,
            ),
            patch(
                "fleetmule_core.services.chat.chat_service._get_web_orchestrator",
                new=AsyncMock(return_value=MagicMock()),
            ),
            patch(
                "fleetmule_agents.core.deps.PlatformDeps",
                new=_platform_deps_capturing_factory(captured_deps),
            ),
            patch(
                "fleetmule_core.services.chat.model_chain.get_chat_model_chain",
                return_value=MagicMock(),
            ),
        ):
            service = ChatService()
            result = await service.prepare_run(
                db=db,
                client_id=3,
                user=user,
                conversation_id=conversation_id,
                message="list drivers",
            )

        assert result.iter_message == "list drivers"
        assert result.platform_deps.client_id == 3
        assert preamble_calls == [], (
            "_build_user_clients_preamble must not be called when client_id is set"
        )
