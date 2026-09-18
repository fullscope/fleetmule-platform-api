"""Integration tests for the global chat endpoints (Task #41).

Routes under test:
  POST   /api/v1/chat/conversations
  GET    /api/v1/chat/conversations
  GET    /api/v1/chat/conversations/{conversation_id}
  GET    /api/v1/chat/conversations/{conversation_id}/messages
  DELETE /api/v1/chat/conversations/{conversation_id}
  POST   /api/v1/chat/conversations/{conversation_id}/stream

Global conversations have client_id IS NULL and are accessible to any
authenticated user. Each user only sees their own global conversations.
Admins additionally may create conversations on behalf of another user
by passing ``user_id`` in the create request body; non-admins attempting
this receive 403.
"""

from __future__ import annotations

import uuid
from unittest.mock import AsyncMock, MagicMock, patch

import pytest
from fastapi.responses import StreamingResponse
from fleetmule_core.models.chat import ChatConversation, ChatMessage
from fleetmule_core.models.user import User
from fleetmule_core.services.chat.chat_service import PreparedRun
from httpx import AsyncClient
from sqlalchemy.ext.asyncio import AsyncSession

# ---------------------------------------------------------------------------
# Helpers
# ---------------------------------------------------------------------------


def _chat_enabled_settings(base_settings):
    """Mutate base_settings to enable the chat feature for tests."""
    base_settings.CHAT_ENABLED = True
    base_settings.CHAT_ALLOWED_MODELS = [
        "anthropic:claude-sonnet-4-5",
        "google-gla:gemini-2.5-flash",
    ]
    base_settings.CHAT_DEFAULT_MODEL = "anthropic:claude-sonnet-4-5"

    import src.agents_setup  # noqa: PLC0415

    src.agents_setup._agents_configured = True
    return base_settings


async def _make_global_conversation(
    db: AsyncSession,
    user_id: int,
    title: str | None = "Global test conversation",
    *,
    with_message: bool = False,
) -> ChatConversation:
    """Create a global conversation (client_id=None) directly in the DB.

    A listing test must pass ``with_message``: the list leaves out
    conversations nobody wrote in.
    """
    conv = ChatConversation(
        client_id=None,
        user_id=user_id,
        title=title,
    )
    await conv.save(db)
    if with_message:
        await ChatMessage(conversation_id=conv.id, role="user", content="hi").save(db)
    return conv


# ---------------------------------------------------------------------------
# Create global conversation
# ---------------------------------------------------------------------------


class TestCreateGlobalConversation:
    """POST /api/v1/chat/conversations"""

    async def test_super_admin_creates_global_conversation(
        self,
        client: AsyncClient,
        db: AsyncSession,
        super_admin_user: User,
        super_admin_token: str,
        test_settings,
    ):
        """Super admin can create a global conversation; client_id is NULL."""
        _chat_enabled_settings(test_settings)

        response = await client.post(
            "/api/v1/chat/conversations",
            json={"title": "Super Admin Chat"},
            headers={"Authorization": f"Bearer {super_admin_token}"},
        )

        assert response.status_code == 201
        data = response.json()
        assert "id" in data
        assert data["title"] == "Super Admin Chat"
        assert data["user_id"] == super_admin_user.id
        uuid.UUID(data["id"])

        # Verify row in DB has client_id=None
        conv = await ChatConversation.find(db, uuid.UUID(data["id"]))
        assert conv is not None
        assert conv.client_id is None

    async def test_admin_creates_global_conversation(
        self,
        client: AsyncClient,
        db: AsyncSession,
        admin_user: User,
        admin_token: str,
        test_settings,
    ):
        """Admin can create a global conversation."""
        _chat_enabled_settings(test_settings)

        response = await client.post(
            "/api/v1/chat/conversations",
            json={"title": "Admin Chat"},
            headers={"Authorization": f"Bearer {admin_token}"},
        )

        assert response.status_code == 201
        data = response.json()
        assert data["user_id"] == admin_user.id

    async def test_admin_can_create_on_behalf_of_user(
        self,
        client: AsyncClient,
        db: AsyncSession,
        admin_user: User,
        admin_token: str,
        test_user: User,
        test_settings,
    ):
        """Admin can create a global conversation on behalf of another user."""
        _chat_enabled_settings(test_settings)

        response = await client.post(
            "/api/v1/chat/conversations",
            json={"title": "On behalf of", "user_id": test_user.id},
            headers={"Authorization": f"Bearer {admin_token}"},
        )

        assert response.status_code == 201
        data = response.json()
        assert data["user_id"] == test_user.id

    async def test_non_admin_creates_global_conversation(
        self,
        client: AsyncClient,
        db: AsyncSession,
        test_user: User,
        test_token: str,
        test_settings,
    ):
        """Non-admin users may create their own global conversations."""
        _chat_enabled_settings(test_settings)

        response = await client.post(
            "/api/v1/chat/conversations",
            json={"title": "Non-admin conv"},
            headers={"Authorization": f"Bearer {test_token}"},
        )

        assert response.status_code == 201
        data = response.json()
        assert data["user_id"] == test_user.id
        assert data["title"] == "Non-admin conv"

    async def test_non_admin_cannot_create_on_behalf_of_other_user(
        self,
        client: AsyncClient,
        db: AsyncSession,
        test_user: User,
        test_token: str,
        admin_user: User,
        test_settings,
    ):
        """Non-admin cannot create a global conversation on behalf of another user."""
        _chat_enabled_settings(test_settings)

        assert admin_user.id is not None

        response = await client.post(
            "/api/v1/chat/conversations",
            json={"title": "Impersonation attempt", "user_id": admin_user.id},
            headers={"Authorization": f"Bearer {test_token}"},
        )

        assert response.status_code == 403

    async def test_unauthenticated_gets_401(
        self,
        client: AsyncClient,
        test_settings,
    ):
        """Unauthenticated request returns 401."""
        _chat_enabled_settings(test_settings)

        response = await client.post(
            "/api/v1/chat/conversations",
            json={"title": "No auth"},
        )

        assert response.status_code == 401


# ---------------------------------------------------------------------------
# List global conversations
# ---------------------------------------------------------------------------


class TestListGlobalConversations:
    """GET /api/v1/chat/conversations"""

    async def test_super_admin_lists_global_conversations(
        self,
        client: AsyncClient,
        db: AsyncSession,
        super_admin_user: User,
        super_admin_token: str,
        test_settings,
    ):
        """Super admin can list all global conversations."""
        _chat_enabled_settings(test_settings)

        assert super_admin_user.id is not None
        await _make_global_conversation(
            db, super_admin_user.id, "Conv A", with_message=True
        )
        await _make_global_conversation(
            db, super_admin_user.id, "Conv B", with_message=True
        )

        response = await client.get(
            "/api/v1/chat/conversations",
            headers={"Authorization": f"Bearer {super_admin_token}"},
        )

        assert response.status_code == 200
        items = response.json()
        titles = [i["title"] for i in items]
        assert "Conv A" in titles
        assert "Conv B" in titles

    async def test_list_only_returns_current_user(
        self,
        client: AsyncClient,
        db: AsyncSession,
        super_admin_user: User,
        super_admin_token: str,
        admin_user: User,
        admin_token: str,
        test_settings,
    ):
        """Each admin sees only their own global conversations."""
        _chat_enabled_settings(test_settings)

        assert super_admin_user.id is not None
        assert admin_user.id is not None
        await _make_global_conversation(
            db, super_admin_user.id, "SA conv", with_message=True
        )
        await _make_global_conversation(
            db, admin_user.id, "Admin conv", with_message=True
        )

        # super_admin sees only their own conversation
        sa_response = await client.get(
            "/api/v1/chat/conversations",
            headers={"Authorization": f"Bearer {super_admin_token}"},
        )
        assert sa_response.status_code == 200
        sa_items = sa_response.json()
        assert "SA conv" in [item["title"] for item in sa_items]
        for item in sa_items:
            assert item["user_id"] == super_admin_user.id

        # admin sees only their own conversation
        admin_response = await client.get(
            "/api/v1/chat/conversations",
            headers={"Authorization": f"Bearer {admin_token}"},
        )
        assert admin_response.status_code == 200
        admin_items = admin_response.json()
        assert "Admin conv" in [item["title"] for item in admin_items]
        for item in admin_items:
            assert item["user_id"] == admin_user.id

    async def test_non_admin_lists_own_global_conversations(
        self,
        client: AsyncClient,
        db: AsyncSession,
        test_user: User,
        test_token: str,
        super_admin_user: User,
        test_settings,
    ):
        """Non-admin may list their own global conversations, and only those."""
        _chat_enabled_settings(test_settings)

        assert test_user.id is not None
        assert super_admin_user.id is not None
        await _make_global_conversation(db, test_user.id, "My conv", with_message=True)
        await _make_global_conversation(
            db, super_admin_user.id, "Someone else's conv", with_message=True
        )

        response = await client.get(
            "/api/v1/chat/conversations",
            headers={"Authorization": f"Bearer {test_token}"},
        )

        assert response.status_code == 200
        items = response.json()
        titles = [i["title"] for i in items]
        assert "My conv" in titles
        assert "Someone else's conv" not in titles
        for item in items:
            assert item["user_id"] == test_user.id

    async def test_a_thread_nobody_wrote_in_is_left_out(
        self,
        client: AsyncClient,
        db: AsyncSession,
        test_user: User,
        test_token: str,
        test_settings,
    ):
        _chat_enabled_settings(test_settings)
        assert test_user.id is not None
        await _make_global_conversation(db, test_user.id, "Used", with_message=True)
        await _make_global_conversation(db, test_user.id, "Empty")

        response = await client.get(
            "/api/v1/chat/conversations",
            headers={"Authorization": f"Bearer {test_token}"},
        )

        assert [i["title"] for i in response.json()] == ["Used"]


# ---------------------------------------------------------------------------
# Get global conversation
# ---------------------------------------------------------------------------


class TestGetGlobalConversation:
    """GET /api/v1/chat/conversations/{conversation_id}"""

    async def test_super_admin_gets_global_conversation(
        self,
        client: AsyncClient,
        db: AsyncSession,
        super_admin_user: User,
        super_admin_token: str,
        test_settings,
    ):
        """Super admin can fetch a global conversation by ID."""
        _chat_enabled_settings(test_settings)

        assert super_admin_user.id is not None
        conv = await _make_global_conversation(db, super_admin_user.id, "Get me")

        response = await client.get(
            f"/api/v1/chat/conversations/{conv.id}",
            headers={"Authorization": f"Bearer {super_admin_token}"},
        )

        assert response.status_code == 200
        data = response.json()
        assert data["id"] == str(conv.id)
        assert data["title"] == "Get me"

    async def test_client_scoped_conv_returns_404(
        self,
        client: AsyncClient,
        db: AsyncSession,
        super_admin_user: User,
        super_admin_token: str,
        test_settings,
    ):
        """A client-scoped conversation is not visible via the global endpoint."""
        from fleetmule_core.models.carrier import Carrier as Client  # noqa: PLC0415

        _chat_enabled_settings(test_settings)

        carrier = Client(
            name="Test Carrier",
            usdot_number="GL0000001",
            driver_count=0,
            vehicle_count=0,
        )
        await carrier.save(db)
        assert carrier.id is not None
        assert super_admin_user.id is not None

        client_scoped_conv = ChatConversation(
            client_id=carrier.id,
            user_id=super_admin_user.id,
            title="Client scoped",
        )
        await client_scoped_conv.save(db)

        response = await client.get(
            f"/api/v1/chat/conversations/{client_scoped_conv.id}",
            headers={"Authorization": f"Bearer {super_admin_token}"},
        )

        # Global endpoint must not surface client-scoped conversations
        assert response.status_code == 404

    async def test_non_admin_gets_own_global_conversation(
        self,
        client: AsyncClient,
        db: AsyncSession,
        test_user: User,
        test_token: str,
        test_settings,
    ):
        """Non-admin can fetch their own global conversation by ID."""
        _chat_enabled_settings(test_settings)

        assert test_user.id is not None
        conv = await _make_global_conversation(db, test_user.id, "My conv")

        response = await client.get(
            f"/api/v1/chat/conversations/{conv.id}",
            headers={"Authorization": f"Bearer {test_token}"},
        )

        assert response.status_code == 200
        data = response.json()
        assert data["id"] == str(conv.id)
        assert data["user_id"] == test_user.id

    async def test_non_admin_cannot_get_other_users_conversation(
        self,
        client: AsyncClient,
        db: AsyncSession,
        super_admin_user: User,
        test_token: str,
        test_settings,
    ):
        """Non-admin gets 404 for a conversation owned by another user."""
        _chat_enabled_settings(test_settings)

        assert super_admin_user.id is not None
        conv = await _make_global_conversation(db, super_admin_user.id)

        response = await client.get(
            f"/api/v1/chat/conversations/{conv.id}",
            headers={"Authorization": f"Bearer {test_token}"},
        )

        # Ownership isolation: conv exists but does not belong to this user
        assert response.status_code == 404


# ---------------------------------------------------------------------------
# List messages in global conversation
# ---------------------------------------------------------------------------


class TestListGlobalMessages:
    """GET /api/v1/chat/conversations/{conversation_id}/messages"""

    async def test_admin_lists_messages(
        self,
        client: AsyncClient,
        db: AsyncSession,
        admin_user: User,
        admin_token: str,
        test_settings,
    ):
        """Admin can list messages in a global conversation."""
        _chat_enabled_settings(test_settings)

        assert admin_user.id is not None
        conv = await _make_global_conversation(db, admin_user.id, "With messages")

        msg = ChatMessage(
            conversation_id=conv.id,
            role="user",
            content="Hello from global",
        )
        await msg.save(db)

        response = await client.get(
            f"/api/v1/chat/conversations/{conv.id}/messages",
            headers={"Authorization": f"Bearer {admin_token}"},
        )

        assert response.status_code == 200
        items = response.json()
        assert len(items) == 1
        assert items[0]["content"] == "Hello from global"
        assert items[0]["role"] == "user"

    async def test_non_admin_lists_own_messages(
        self,
        client: AsyncClient,
        db: AsyncSession,
        test_user: User,
        test_token: str,
        test_settings,
    ):
        """Non-admin can list messages in their own global conversation."""
        _chat_enabled_settings(test_settings)

        assert test_user.id is not None
        conv = await _make_global_conversation(db, test_user.id, "My conv")

        msg = ChatMessage(
            conversation_id=conv.id,
            role="user",
            content="Hello from non-admin",
        )
        await msg.save(db)

        response = await client.get(
            f"/api/v1/chat/conversations/{conv.id}/messages",
            headers={"Authorization": f"Bearer {test_token}"},
        )

        assert response.status_code == 200
        items = response.json()
        assert len(items) == 1
        assert items[0]["content"] == "Hello from non-admin"

    async def test_non_admin_cannot_list_messages_in_other_users_conv(
        self,
        client: AsyncClient,
        db: AsyncSession,
        admin_user: User,
        test_token: str,
        test_settings,
    ):
        """Non-admin gets 404 when listing messages in another user's conv."""
        _chat_enabled_settings(test_settings)

        assert admin_user.id is not None
        conv = await _make_global_conversation(db, admin_user.id)

        response = await client.get(
            f"/api/v1/chat/conversations/{conv.id}/messages",
            headers={"Authorization": f"Bearer {test_token}"},
        )

        assert response.status_code == 404


# ---------------------------------------------------------------------------
# Archive global conversation
# ---------------------------------------------------------------------------


class TestArchiveGlobalConversation:
    """DELETE /api/v1/chat/conversations/{conversation_id}"""

    async def test_super_admin_archives_global_conversation(
        self,
        client: AsyncClient,
        db: AsyncSession,
        super_admin_user: User,
        super_admin_token: str,
        test_settings,
    ):
        """Super admin can archive a global conversation."""
        _chat_enabled_settings(test_settings)

        assert super_admin_user.id is not None
        conv = await _make_global_conversation(db, super_admin_user.id, "Archive me")

        resp = await client.delete(
            f"/api/v1/chat/conversations/{conv.id}",
            headers={"Authorization": f"Bearer {super_admin_token}"},
        )
        assert resp.status_code == 204

        await db.refresh(conv)
        assert conv.archived_at is not None

        # Archived conversation no longer appears in default list
        list_resp = await client.get(
            "/api/v1/chat/conversations",
            headers={"Authorization": f"Bearer {super_admin_token}"},
        )
        assert list_resp.status_code == 200
        ids = [item["id"] for item in list_resp.json()]
        assert str(conv.id) not in ids

    async def test_non_admin_archives_own_global_conversation(
        self,
        client: AsyncClient,
        db: AsyncSession,
        test_user: User,
        test_token: str,
        test_settings,
    ):
        """Non-admin can archive their own global conversation."""
        _chat_enabled_settings(test_settings)

        assert test_user.id is not None
        conv = await _make_global_conversation(db, test_user.id, "My conv")

        resp = await client.delete(
            f"/api/v1/chat/conversations/{conv.id}",
            headers={"Authorization": f"Bearer {test_token}"},
        )
        assert resp.status_code == 204

        await db.refresh(conv)
        assert conv.archived_at is not None

    async def test_non_admin_cannot_archive_other_users_conversation(
        self,
        client: AsyncClient,
        db: AsyncSession,
        super_admin_user: User,
        test_token: str,
        test_settings,
    ):
        """Non-admin gets 404 when trying to archive another user's conv."""
        _chat_enabled_settings(test_settings)

        assert super_admin_user.id is not None
        conv = await _make_global_conversation(db, super_admin_user.id)

        resp = await client.delete(
            f"/api/v1/chat/conversations/{conv.id}",
            headers={"Authorization": f"Bearer {test_token}"},
        )
        assert resp.status_code == 404


def _make_fake_prepared_run(conversation_id: uuid.UUID) -> PreparedRun:
    """Return a fake ``PreparedRun`` that bypasses agent/model construction."""
    return PreparedRun(
        iter_message="Hello",
        user_message="Hello",
        pydantic_history=[],
        platform_deps=MagicMock(),
        orchestrator=MagicMock(),
        run_model=MagicMock(),
        conversation_id=conversation_id,
        user_message_id=uuid.uuid4(),
    )


# ---------------------------------------------------------------------------
# Stream global conversation
# ---------------------------------------------------------------------------


class TestStreamGlobalConversation:
    """POST /api/v1/chat/conversations/{conversation_id}/stream"""

    @staticmethod
    def _fake_streaming_response(*args, **kwargs) -> StreamingResponse:
        """Return a Vercel AI-format StreamingResponse with fixed content."""

        async def _frames():
            yield '0:"Global "\n'
            yield '0:"response!"\n'
            yield 'e:{"finishReason":"stop","usage":{"promptTokens":5,"completionTokens":3}}\n'
            yield 'd:{"finishReason":"stop"}\n'

        return StreamingResponse(
            _frames(),
            media_type="text/event-stream",
            headers={"Cache-Control": "no-cache", "X-Accel-Buffering": "no"},
        )

    async def test_admin_can_stream_global_conversation(
        self,
        client: AsyncClient,
        db: AsyncSession,
        admin_user: User,
        admin_token: str,
        test_settings,
    ):
        """Admin can stream a global conversation."""
        _chat_enabled_settings(test_settings)

        assert admin_user.id is not None
        conv = await _make_global_conversation(db, admin_user.id, "Stream test")
        fake_run = _make_fake_prepared_run(conv.id)

        with (
            patch(
                "src.routes.chat.ChatService.prepare_run",
                new=AsyncMock(return_value=fake_run),
            ),
            patch(
                "src.routes.chat._build_streaming_response",
                new=self._fake_streaming_response,
            ),
        ):
            response = await client.post(
                f"/api/v1/chat/conversations/{conv.id}/stream",
                json={"message": "Hello global"},
                headers={"Authorization": f"Bearer {admin_token}"},
            )

        assert response.status_code == 200
        assert "text/event-stream" in response.headers["content-type"]
        body = response.text
        assert "Global" in body

    async def test_non_admin_can_stream_own_global_conversation(
        self,
        client: AsyncClient,
        db: AsyncSession,
        test_user: User,
        test_token: str,
        test_settings,
    ):
        """Non-admin can stream their own global conversation."""
        _chat_enabled_settings(test_settings)

        assert test_user.id is not None
        conv = await _make_global_conversation(db, test_user.id, "My stream conv")
        fake_run = _make_fake_prepared_run(conv.id)

        with (
            patch(
                "src.routes.chat.ChatService.prepare_run",
                new=AsyncMock(return_value=fake_run),
            ),
            patch(
                "src.routes.chat._build_streaming_response",
                new=self._fake_streaming_response,
            ),
        ):
            response = await client.post(
                f"/api/v1/chat/conversations/{conv.id}/stream",
                json={"message": "Hello"},
                headers={"Authorization": f"Bearer {test_token}"},
            )

        assert response.status_code == 200
        assert "text/event-stream" in response.headers["content-type"]
        body = response.text
        assert "Global" in body

    async def test_non_admin_cannot_stream_other_users_conversation(
        self,
        client: AsyncClient,
        db: AsyncSession,
        admin_user: User,
        test_token: str,
        test_settings,
    ):
        """Non-admin gets 404 when trying to stream another user's conv."""
        _chat_enabled_settings(test_settings)

        assert admin_user.id is not None
        conv = await _make_global_conversation(db, admin_user.id)

        response = await client.post(
            f"/api/v1/chat/conversations/{conv.id}/stream",
            json={"message": "Hello"},
            headers={"Authorization": f"Bearer {test_token}"},
        )

        assert response.status_code == 404


# ---------------------------------------------------------------------------
# Ownership isolation regression tests
# ---------------------------------------------------------------------------


class TestGlobalConversationOwnershipIsolation:
    """Cross-user data leak regression tests.

    Verifies that an admin cannot access another admin's global conversations.
    Uses admin_user / admin_token for one party and super_admin_user /
    super_admin_token for the other — both pass the AdminUser gate, which
    exercises the exact bug that existed before this fix.
    """

    async def test_list_global_conversations_only_returns_current_user(
        self,
        client: AsyncClient,
        db: AsyncSession,
        admin_user: User,
        admin_token: str,
        super_admin_user: User,
        super_admin_token: str,
        test_settings,
    ):
        """Each admin sees only their own global conversations in the list."""
        _chat_enabled_settings(test_settings)

        assert admin_user.id is not None
        assert super_admin_user.id is not None
        await _make_global_conversation(
            db, admin_user.id, "Admin private conv", with_message=True
        )
        await _make_global_conversation(
            db, super_admin_user.id, "SuperAdmin private conv", with_message=True
        )

        # admin lists — must only see admin's conv
        admin_resp = await client.get(
            "/api/v1/chat/conversations",
            headers={"Authorization": f"Bearer {admin_token}"},
        )
        assert admin_resp.status_code == 200
        admin_items = admin_resp.json()
        assert [item["title"] for item in admin_items] == ["Admin private conv"]
        for item in admin_items:
            assert item["user_id"] == admin_user.id

        # super_admin lists — must only see super_admin's conv
        sa_resp = await client.get(
            "/api/v1/chat/conversations",
            headers={"Authorization": f"Bearer {super_admin_token}"},
        )
        assert sa_resp.status_code == 200
        sa_items = sa_resp.json()
        assert "SuperAdmin private conv" in [item["title"] for item in sa_items]
        for item in sa_items:
            assert item["user_id"] == super_admin_user.id

    async def test_get_global_conversation_of_other_user_returns_404(
        self,
        client: AsyncClient,
        db: AsyncSession,
        admin_user: User,
        super_admin_token: str,
        test_settings,
    ):
        """Super admin cannot fetch a global conversation owned by another admin."""
        _chat_enabled_settings(test_settings)

        assert admin_user.id is not None
        conv = await _make_global_conversation(db, admin_user.id, "Admin only conv")

        # super_admin tries to GET admin's conv — must get 404
        response = await client.get(
            f"/api/v1/chat/conversations/{conv.id}",
            headers={"Authorization": f"Bearer {super_admin_token}"},
        )
        assert response.status_code == 404

    async def test_list_global_messages_of_other_user_returns_404(
        self,
        client: AsyncClient,
        db: AsyncSession,
        admin_user: User,
        super_admin_token: str,
        test_settings,
    ):
        """Super admin cannot list messages in a global conversation owned by another admin."""
        _chat_enabled_settings(test_settings)

        assert admin_user.id is not None
        conv = await _make_global_conversation(db, admin_user.id, "Admin messages conv")

        msg = ChatMessage(
            conversation_id=conv.id,
            role="user",
            content="Secret message",
        )
        await msg.save(db)

        response = await client.get(
            f"/api/v1/chat/conversations/{conv.id}/messages",
            headers={"Authorization": f"Bearer {super_admin_token}"},
        )
        assert response.status_code == 404

    async def test_stream_global_conversation_of_other_user_returns_404(
        self,
        client: AsyncClient,
        db: AsyncSession,
        admin_user: User,
        super_admin_token: str,
        test_settings,
    ):
        """Super admin cannot stream a global conversation owned by another admin."""
        _chat_enabled_settings(test_settings)

        assert admin_user.id is not None
        conv = await _make_global_conversation(db, admin_user.id, "Admin stream conv")

        response = await client.post(
            f"/api/v1/chat/conversations/{conv.id}/stream",
            json={"message": "Hello"},
            headers={"Authorization": f"Bearer {super_admin_token}"},
        )
        assert response.status_code == 404

    async def test_archive_global_conversation_of_other_user_returns_404(
        self,
        client: AsyncClient,
        db: AsyncSession,
        admin_user: User,
        super_admin_token: str,
        test_settings,
    ):
        """Super admin cannot archive a global conversation owned by another admin."""
        _chat_enabled_settings(test_settings)

        assert admin_user.id is not None
        conv = await _make_global_conversation(db, admin_user.id, "Admin archive conv")

        response = await client.delete(
            f"/api/v1/chat/conversations/{conv.id}",
            headers={"Authorization": f"Bearer {super_admin_token}"},
        )
        assert response.status_code == 404


class TestGlobalChatAttachmentUrls:
    """The global surface re-signs persisted attachments on read too."""

    async def test_listing_global_messages_signs_persisted_attachments(
        self,
        client: AsyncClient,
        db: AsyncSession,
        admin_user: User,
        admin_token: str,
        test_settings,
    ):
        _chat_enabled_settings(test_settings)

        assert admin_user.id is not None
        conv = await _make_global_conversation(db, admin_user.id, "With an image")

        msg = ChatMessage(
            conversation_id=conv.id,
            role="user",
            content="Global image",
            attachments=[
                {
                    "filename": "shot.png",
                    "stored_filename": "shot.png",
                    "mediaType": "image/png",
                    "stored_mime": "image/png",
                    "s3_key": f"chat-uploads/{conv.id}/r1/shot.png",
                }
            ],
        )
        await msg.save(db)

        s3 = MagicMock()
        s3.get_presigned_download_url.return_value = "https://s3.example/global?sig=1"
        with patch("src.routes.chat.get_s3_service", return_value=s3):
            response = await client.get(
                f"/api/v1/chat/conversations/{conv.id}/messages",
                headers={"Authorization": f"Bearer {admin_token}"},
            )

        assert response.status_code == 200, response.text
        items = response.json()
        assert items[0]["attachments"][0]["url"] == "https://s3.example/global?sig=1"
