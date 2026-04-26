"""Unit tests for chat surface_tools (select_conversation_client)."""

from __future__ import annotations

from unittest.mock import AsyncMock, MagicMock, patch

import pytest

from src.services.chat.surface_tools import select_conversation_client

_MODULE = "src.services.chat.surface_tools"


# ---------------------------------------------------------------------------
# Helpers
# ---------------------------------------------------------------------------


def _make_ctx(
    external_user_id: str = "42",
    conversation_id: str | None = None,
) -> MagicMock:
    """Build a fake RunContext[PlatformDeps]."""
    deps = MagicMock()
    deps.external_user_id = external_user_id
    deps.metadata = {"conversation_id": conversation_id} if conversation_id else {}

    ctx = MagicMock()
    ctx.deps = deps
    return ctx


def _mock_user(*, user_id: int = 42, role: str = "user"):
    user = MagicMock()
    user.id = user_id
    user.role = role
    return user


def _mock_client(*, client_id: int = 1, name: str = "Acme Trucking"):
    client = MagicMock()
    client.id = client_id
    client.name = name
    return client


# ---------------------------------------------------------------------------
# Tests
# ---------------------------------------------------------------------------


class TestSelectConversationClient:
    """Tests for select_conversation_client."""

    @pytest.mark.asyncio
    async def test_invalid_user_id_returns_not_found(self):
        """Non-integer external_user_id → not_found."""
        ctx = _make_ctx(external_user_id="not-a-number")

        with patch(f"{_MODULE}.AsyncSessionPool") as mock_pool:
            mock_pool.return_value.__aenter__ = AsyncMock(return_value=AsyncMock())
            mock_pool.return_value.__aexit__ = AsyncMock(return_value=False)
            result = await select_conversation_client(ctx, client_id=1)

        assert result["status"] == "not_found"
        assert "user" in result["message"].lower()

    @pytest.mark.asyncio
    async def test_user_not_found_returns_not_found(self):
        """User.find returns None → not_found."""
        ctx = _make_ctx(external_user_id="99")
        db = AsyncMock()

        with patch(f"{_MODULE}.AsyncSessionPool") as mock_pool:
            mock_pool.return_value.__aenter__ = AsyncMock(return_value=db)
            mock_pool.return_value.__aexit__ = AsyncMock(return_value=False)
            with patch(f"{_MODULE}.User") as mock_user_cls:
                mock_user_cls.find = AsyncMock(return_value=None)
                result = await select_conversation_client(ctx, client_id=1)

        assert result["status"] == "not_found"
        assert "User not found" in result["message"]

    @pytest.mark.asyncio
    async def test_client_not_found_returns_not_found(self):
        """Client.find returns None → not_found."""
        ctx = _make_ctx(external_user_id="42")
        db = AsyncMock()
        user = _mock_user()

        with patch(f"{_MODULE}.AsyncSessionPool") as mock_pool:
            mock_pool.return_value.__aenter__ = AsyncMock(return_value=db)
            mock_pool.return_value.__aexit__ = AsyncMock(return_value=False)
            with (
                patch(f"{_MODULE}.User") as mock_user_cls,
                patch(f"{_MODULE}.Client") as mock_client_cls,
            ):
                mock_user_cls.find = AsyncMock(return_value=user)
                mock_client_cls.find = AsyncMock(return_value=None)
                result = await select_conversation_client(ctx, client_id=999)

        assert result["status"] == "not_found"
        assert result["client_id"] == 999

    @pytest.mark.asyncio
    async def test_admin_bypasses_membership_check(self):
        """Admin user → no membership check, returns ok."""
        ctx = _make_ctx(external_user_id="42")
        db = AsyncMock()
        user = _mock_user(role="admin")
        client = _mock_client(client_id=1, name="Acme")

        with patch(f"{_MODULE}.AsyncSessionPool") as mock_pool:
            mock_pool.return_value.__aenter__ = AsyncMock(return_value=db)
            mock_pool.return_value.__aexit__ = AsyncMock(return_value=False)
            with (
                patch(f"{_MODULE}.User") as mock_user_cls,
                patch(f"{_MODULE}.Client") as mock_client_cls,
                patch(f"{_MODULE}.client_service") as mock_cs,
            ):
                mock_user_cls.find = AsyncMock(return_value=user)
                mock_client_cls.find = AsyncMock(return_value=client)
                result = await select_conversation_client(ctx, client_id=1)

        assert result["status"] == "ok"
        assert result["client_name"] == "Acme"
        mock_cs.is_member.assert_not_called()

    @pytest.mark.asyncio
    async def test_super_admin_bypasses_membership_check(self):
        """super_admin user → no membership check, returns ok."""
        ctx = _make_ctx(external_user_id="42")
        db = AsyncMock()
        user = _mock_user(role="super_admin")
        client = _mock_client(client_id=1, name="Fleet Co")

        with patch(f"{_MODULE}.AsyncSessionPool") as mock_pool:
            mock_pool.return_value.__aenter__ = AsyncMock(return_value=db)
            mock_pool.return_value.__aexit__ = AsyncMock(return_value=False)
            with (
                patch(f"{_MODULE}.User") as mock_user_cls,
                patch(f"{_MODULE}.Client") as mock_client_cls,
            ):
                mock_user_cls.find = AsyncMock(return_value=user)
                mock_client_cls.find = AsyncMock(return_value=client)
                result = await select_conversation_client(ctx, client_id=1)

        assert result["status"] == "ok"
        assert result["client_name"] == "Fleet Co"

    @pytest.mark.asyncio
    async def test_regular_user_with_carrier_role_returns_ok(self):
        """Regular user with carrier role → ok."""
        ctx = _make_ctx(external_user_id="42")
        db = AsyncMock()
        user = _mock_user(role="user")
        client = _mock_client(client_id=5, name="Haulers Inc")

        with patch(f"{_MODULE}.AsyncSessionPool") as mock_pool:
            mock_pool.return_value.__aenter__ = AsyncMock(return_value=db)
            mock_pool.return_value.__aexit__ = AsyncMock(return_value=False)
            with (
                patch(f"{_MODULE}.User") as mock_user_cls,
                patch(f"{_MODULE}.Client") as mock_client_cls,
                patch(f"{_MODULE}.client_service") as mock_cs,
            ):
                mock_user_cls.find = AsyncMock(return_value=user)
                mock_client_cls.find = AsyncMock(return_value=client)
                mock_cs.is_member = AsyncMock(return_value=True)
                result = await select_conversation_client(ctx, client_id=5)

        assert result["status"] == "ok"
        assert result["client_id"] == 5

    @pytest.mark.asyncio
    async def test_regular_user_no_membership_returns_forbidden(self):
        """Regular user without carrier role or legacy membership → forbidden."""
        ctx = _make_ctx(external_user_id="42")
        db = AsyncMock()
        user = _mock_user(role="user")
        client = _mock_client(client_id=5)

        # Mock the legacy membership query returning empty
        mock_exec_result = MagicMock()
        mock_exec_result.first.return_value = None
        db.execute = AsyncMock(return_value=mock_exec_result)

        with patch(f"{_MODULE}.AsyncSessionPool") as mock_pool:
            mock_pool.return_value.__aenter__ = AsyncMock(return_value=db)
            mock_pool.return_value.__aexit__ = AsyncMock(return_value=False)
            with (
                patch(f"{_MODULE}.User") as mock_user_cls,
                patch(f"{_MODULE}.Client") as mock_client_cls,
                patch(f"{_MODULE}.client_service") as mock_cs,
            ):
                mock_user_cls.find = AsyncMock(return_value=user)
                mock_client_cls.find = AsyncMock(return_value=client)
                mock_cs.is_member = AsyncMock(return_value=False)
                result = await select_conversation_client(ctx, client_id=5)

        assert result["status"] == "forbidden"
        assert "access" in result["message"].lower()

    @pytest.mark.asyncio
    async def test_regular_user_with_legacy_membership_returns_ok(self):
        """Regular user with legacy UserClientMembership → ok."""
        ctx = _make_ctx(external_user_id="42")
        db = AsyncMock()
        user = _mock_user(role="user")
        client = _mock_client(client_id=5, name="Legacy Co")

        # Mock the legacy membership query returning a row
        mock_exec_result = MagicMock()
        mock_exec_result.first.return_value = MagicMock()  # non-None = has membership
        db.execute = AsyncMock(return_value=mock_exec_result)

        with patch(f"{_MODULE}.AsyncSessionPool") as mock_pool:
            mock_pool.return_value.__aenter__ = AsyncMock(return_value=db)
            mock_pool.return_value.__aexit__ = AsyncMock(return_value=False)
            with (
                patch(f"{_MODULE}.User") as mock_user_cls,
                patch(f"{_MODULE}.Client") as mock_client_cls,
                patch(f"{_MODULE}.client_service") as mock_cs,
            ):
                mock_user_cls.find = AsyncMock(return_value=user)
                mock_client_cls.find = AsyncMock(return_value=client)
                mock_cs.is_member = AsyncMock(return_value=False)
                result = await select_conversation_client(ctx, client_id=5)

        assert result["status"] == "ok"
        assert result["client_name"] == "Legacy Co"

    @pytest.mark.asyncio
    async def test_persists_client_id_on_conversation(self):
        """With conversation_id, binds client_id to the ChatConversation."""
        conv_uuid = "a1b2c3d4-e5f6-7890-abcd-ef1234567890"
        ctx = _make_ctx(external_user_id="42", conversation_id=conv_uuid)
        db = AsyncMock()
        user = _mock_user(role="admin")
        client = _mock_client(client_id=7, name="Bound Carrier")
        conv = MagicMock()
        conv.client_id = None
        conv.save = AsyncMock()

        with patch(f"{_MODULE}.AsyncSessionPool") as mock_pool:
            mock_pool.return_value.__aenter__ = AsyncMock(return_value=db)
            mock_pool.return_value.__aexit__ = AsyncMock(return_value=False)
            with (
                patch(f"{_MODULE}.User") as mock_user_cls,
                patch(f"{_MODULE}.Client") as mock_client_cls,
                patch(f"{_MODULE}.ChatConversation") as mock_chat_conv,
            ):
                mock_user_cls.find = AsyncMock(return_value=user)
                mock_client_cls.find = AsyncMock(return_value=client)
                mock_chat_conv.find = AsyncMock(return_value=conv)
                result = await select_conversation_client(ctx, client_id=7)

        assert result["status"] == "ok"
        assert conv.client_id == 7
        conv.save.assert_awaited_once()

    @pytest.mark.asyncio
    async def test_no_conversation_id_still_returns_ok(self):
        """Without conversation_id in metadata, still returns ok."""
        ctx = _make_ctx(external_user_id="42", conversation_id=None)
        db = AsyncMock()
        user = _mock_user(role="admin")
        client = _mock_client(client_id=1, name="NoConv Co")

        with patch(f"{_MODULE}.AsyncSessionPool") as mock_pool:
            mock_pool.return_value.__aenter__ = AsyncMock(return_value=db)
            mock_pool.return_value.__aexit__ = AsyncMock(return_value=False)
            with (
                patch(f"{_MODULE}.User") as mock_user_cls,
                patch(f"{_MODULE}.Client") as mock_client_cls,
                patch(f"{_MODULE}.ChatConversation") as mock_chat_conv,
            ):
                mock_user_cls.find = AsyncMock(return_value=user)
                mock_client_cls.find = AsyncMock(return_value=client)
                result = await select_conversation_client(ctx, client_id=1)

        assert result["status"] == "ok"
        mock_chat_conv.find.assert_not_called()

    @pytest.mark.asyncio
    async def test_conversation_not_found_still_returns_ok(self):
        """conversation_id present but ChatConversation.find returns None → still ok."""
        conv_uuid = "a1b2c3d4-e5f6-7890-abcd-ef1234567890"
        ctx = _make_ctx(external_user_id="42", conversation_id=conv_uuid)
        db = AsyncMock()
        user = _mock_user(role="admin")
        client = _mock_client(client_id=1, name="Test Co")

        with patch(f"{_MODULE}.AsyncSessionPool") as mock_pool:
            mock_pool.return_value.__aenter__ = AsyncMock(return_value=db)
            mock_pool.return_value.__aexit__ = AsyncMock(return_value=False)
            with (
                patch(f"{_MODULE}.User") as mock_user_cls,
                patch(f"{_MODULE}.Client") as mock_client_cls,
                patch(f"{_MODULE}.ChatConversation") as mock_chat_conv,
            ):
                mock_user_cls.find = AsyncMock(return_value=user)
                mock_client_cls.find = AsyncMock(return_value=client)
                mock_chat_conv.find = AsyncMock(return_value=None)
                result = await select_conversation_client(ctx, client_id=1)

        assert result["status"] == "ok"

    @pytest.mark.asyncio
    async def test_invalid_conversation_uuid_still_returns_ok(self):
        """Invalid UUID string for conversation_id → graceful, still returns ok."""
        ctx = _make_ctx(external_user_id="42", conversation_id="not-a-uuid")
        db = AsyncMock()
        user = _mock_user(role="admin")
        client = _mock_client(client_id=1, name="Test Co")

        with patch(f"{_MODULE}.AsyncSessionPool") as mock_pool:
            mock_pool.return_value.__aenter__ = AsyncMock(return_value=db)
            mock_pool.return_value.__aexit__ = AsyncMock(return_value=False)
            with (
                patch(f"{_MODULE}.User") as mock_user_cls,
                patch(f"{_MODULE}.Client") as mock_client_cls,
            ):
                mock_user_cls.find = AsyncMock(return_value=user)
                mock_client_cls.find = AsyncMock(return_value=client)
                result = await select_conversation_client(ctx, client_id=1)

        assert result["status"] == "ok"
