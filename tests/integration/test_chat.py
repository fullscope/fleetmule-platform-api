"""Integration tests for the web AI chat endpoints (TKT-015).

All tests mock the UserAgentBundle / orchestrator so that no real LLM calls
are made.  The chat feature is activated by patching APP_CHAT_ENABLED=True on
the settings singleton used during each test.
"""

from __future__ import annotations

import uuid
from collections.abc import AsyncIterator
from unittest.mock import AsyncMock, MagicMock, patch

import pytest
from fleetmule_core.models.carrier import Carrier as Client
from fleetmule_core.models.carrier import UserClientMembership
from fleetmule_core.models.chat import ChatConversation, ChatMessage
from fleetmule_core.models.user import User, UserRole
from fleetmule_core.services.chat.events import ChatEvent
from httpx import AsyncClient
from sqlalchemy.ext.asyncio import AsyncSession

# ---------------------------------------------------------------------------
# Helpers
# ---------------------------------------------------------------------------


async def _make_carrier(
    db: AsyncSession,
    usdot: str = "CH0000001",
    name: str = "Chat Test Carrier LLC",
) -> Client:
    carrier = Client(
        name=name,
        usdot_number=usdot,
        driver_count=0,
        vehicle_count=0,
    )
    await carrier.save(db)
    return carrier


async def _add_membership(db: AsyncSession, user: User, carrier: Client) -> None:
    membership = UserClientMembership(
        user_id=user.id,
        client_id=carrier.id,
        access_scope="full",
    )
    await membership.save(db)


async def _make_conversation(
    db: AsyncSession,
    client_id: int,
    user_id: int,
    title: str = "Test conversation",
) -> ChatConversation:
    conv = ChatConversation(
        client_id=client_id,
        user_id=user_id,
        title=title,
    )
    await conv.save(db)
    return conv


def _chat_enabled_settings(base_settings):
    """Return a copy of settings with CHAT_ENABLED=True and a test allowed list.

    Also flips the ``src.main._agents_configured`` module flag to True so that
    the stream endpoint's ``_require_agents_configured()`` guard does not
    return 503 in tests that mock ``ChatService.stream``.  The flag is
    process-global; tests that want to assert the 503-on-misconfig behaviour
    should reset it explicitly.
    """
    # We mutate the singleton — fixture teardown restores it.
    base_settings.CHAT_ENABLED = True
    base_settings.CHAT_ALLOWED_MODELS = [
        "anthropic:claude-sonnet-4-5",
        "google-gla:gemini-2.5-flash",
    ]
    base_settings.CHAT_DEFAULT_MODEL = "anthropic:claude-sonnet-4-5"

    import src.main  # noqa: PLC0415

    src.main._agents_configured = True

    return base_settings


# ---------------------------------------------------------------------------
# Create conversation
# ---------------------------------------------------------------------------


class TestCreateConversation:
    """POST /api/v1/clients/{client_id}/chat/conversations"""

    async def test_create_conversation_returns_id(
        self,
        client: AsyncClient,
        db: AsyncSession,
        test_user: User,
        test_token: str,
        test_settings,
    ):
        """Creating a conversation returns a UUID id and the given title."""
        _chat_enabled_settings(test_settings)

        carrier = await _make_carrier(db, "CH0000002")
        await _add_membership(db, test_user, carrier)

        response = await client.post(
            f"/api/v1/clients/{carrier.id}/chat/conversations",
            json={"title": "Hello World"},
            headers={"Authorization": f"Bearer {test_token}"},
        )

        assert response.status_code == 201
        data = response.json()
        assert "id" in data
        assert data["title"] == "Hello World"
        # Round-trip the UUID to verify it's valid
        uuid.UUID(data["id"])

    async def test_create_conversation_requires_auth(
        self,
        client: AsyncClient,
        db: AsyncSession,
        test_settings,
    ):
        """Unauthenticated requests get 401."""
        _chat_enabled_settings(test_settings)
        carrier = await _make_carrier(db, "CH0000003")
        response = await client.post(
            f"/api/v1/clients/{carrier.id}/chat/conversations",
            json={},
        )
        assert response.status_code == 401


# ---------------------------------------------------------------------------
# List conversations
# ---------------------------------------------------------------------------


class TestListConversations:
    """GET /api/v1/clients/{client_id}/chat/conversations"""

    async def test_list_conversations_filters_by_user_and_client(
        self,
        client: AsyncClient,
        db: AsyncSession,
        test_user: User,
        admin_user: User,
        test_token: str,
        admin_token: str,
        test_settings,
    ):
        """List returns only conversations for the authenticated user in this client."""
        _chat_enabled_settings(test_settings)

        carrier = await _make_carrier(db, "CH0000004")
        await _add_membership(db, test_user, carrier)
        await _add_membership(db, admin_user, carrier)

        # test_user's conversation
        await _make_conversation(db, carrier.id, test_user.id, "User conv")
        # admin_user's conversation (should NOT appear in test_user's list)
        await _make_conversation(db, carrier.id, admin_user.id, "Admin conv")

        response = await client.get(
            f"/api/v1/clients/{carrier.id}/chat/conversations",
            headers={"Authorization": f"Bearer {test_token}"},
        )

        assert response.status_code == 200
        items = response.json()
        assert len(items) == 1
        assert items[0]["title"] == "User conv"


# ---------------------------------------------------------------------------
# Archive conversation
# ---------------------------------------------------------------------------


class TestArchiveConversation:
    """DELETE /api/v1/clients/{client_id}/chat/conversations/{id}"""

    async def test_archive_sets_archived_at_and_excludes_from_list(
        self,
        client: AsyncClient,
        db: AsyncSession,
        test_user: User,
        test_token: str,
        test_settings,
    ):
        """After archiving, archived_at is set and the conversation is excluded from list."""
        _chat_enabled_settings(test_settings)

        carrier = await _make_carrier(db, "CH0000005")
        await _add_membership(db, test_user, carrier)

        conv = await _make_conversation(db, carrier.id, test_user.id, "To archive")

        # Archive it
        resp = await client.delete(
            f"/api/v1/clients/{carrier.id}/chat/conversations/{conv.id}",
            headers={"Authorization": f"Bearer {test_token}"},
        )
        assert resp.status_code == 204

        # Verify archived_at is set in DB
        await db.refresh(conv)
        assert conv.archived_at is not None

        # Verify it no longer appears in list
        list_resp = await client.get(
            f"/api/v1/clients/{carrier.id}/chat/conversations",
            headers={"Authorization": f"Bearer {test_token}"},
        )
        assert list_resp.status_code == 200
        ids = [item["id"] for item in list_resp.json()]
        assert str(conv.id) not in ids


# ---------------------------------------------------------------------------
# SSE stream endpoint
# ---------------------------------------------------------------------------


class TestStreamEndpoint:
    """POST /api/v1/clients/{client_id}/chat/conversations/{id}/stream"""

    async def _fake_stream(self, *args, **kwargs) -> AsyncIterator[ChatEvent]:
        """Fake ChatService.stream that yields one delta + one done event."""
        yield ChatEvent(type="delta", data={"text": "Hello "})
        yield ChatEvent(type="delta", data={"text": "world!"})
        yield ChatEvent(
            type="done",
            data={"message_id": str(uuid.uuid4()), "usage": {}},
        )

    async def test_stream_endpoint_yields_delta_and_done(
        self,
        client: AsyncClient,
        db: AsyncSession,
        test_user: User,
        test_token: str,
        test_settings,
    ):
        """Stream endpoint returns SSE frames containing delta and done events."""
        _chat_enabled_settings(test_settings)

        carrier = await _make_carrier(db, "CH0000006")
        await _add_membership(db, test_user, carrier)
        conv = await _make_conversation(db, carrier.id, test_user.id)

        with patch(
            "src.routes.chat.ChatService.stream",
            new=self._fake_stream,
        ):
            response = await client.post(
                f"/api/v1/clients/{carrier.id}/chat/conversations/{conv.id}/stream",
                json={"message": "Hello"},
                headers={"Authorization": f"Bearer {test_token}"},
            )

        assert response.status_code == 200
        assert "text/event-stream" in response.headers["content-type"]
        body = response.text
        assert '"type":"delta"' in body
        assert '"type":"done"' in body

    async def test_stream_endpoint_handles_orchestrator_error_as_event(
        self,
        client: AsyncClient,
        db: AsyncSession,
        test_user: User,
        test_token: str,
        test_settings,
    ):
        """When ChatService.stream yields an error event, it appears in the SSE body."""
        _chat_enabled_settings(test_settings)

        carrier = await _make_carrier(db, "CH0000007")
        await _add_membership(db, test_user, carrier)
        conv = await _make_conversation(db, carrier.id, test_user.id)

        async def _error_stream(self_svc, *args, **kwargs):
            yield ChatEvent(type="error", data={"message": "Something went wrong"})

        with patch(
            "src.routes.chat.ChatService.stream",
            new=_error_stream,
        ):
            response = await client.post(
                f"/api/v1/clients/{carrier.id}/chat/conversations/{conv.id}/stream",
                json={"message": "Hi"},
                headers={"Authorization": f"Bearer {test_token}"},
            )

        assert response.status_code == 200
        assert '"type":"error"' in response.text

    async def test_stream_endpoint_requires_auth_and_tenant_membership(
        self,
        client: AsyncClient,
        db: AsyncSession,
        test_user: User,
        test_token: str,
        test_settings,
    ):
        """Users without tenant membership cannot stream."""
        _chat_enabled_settings(test_settings)

        # Create carrier but do NOT add test_user as a member
        carrier = await _make_carrier(db, "CH0000008")

        some_id = uuid.uuid4()
        response = await client.post(
            f"/api/v1/clients/{carrier.id}/chat/conversations/{some_id}/stream",
            json={"message": "Hello"},
            headers={"Authorization": f"Bearer {test_token}"},
        )
        # Should be 403 (no client membership) not a server error
        assert response.status_code == 403

    async def test_stream_endpoint_rejects_empty_and_oversized_messages(
        self,
        client: AsyncClient,
        db: AsyncSession,
        test_user: User,
        test_token: str,
        test_settings,
    ):
        """``StreamRequest.message`` enforces 1..32_000 char bounds."""
        _chat_enabled_settings(test_settings)

        carrier = await _make_carrier(db, "CH0000009")
        await _add_membership(db, test_user, carrier)
        conv = await _make_conversation(db, carrier.id, test_user.id)

        # Empty message → 422
        empty_resp = await client.post(
            f"/api/v1/clients/{carrier.id}/chat/conversations/{conv.id}/stream",
            json={"message": ""},
            headers={"Authorization": f"Bearer {test_token}"},
        )
        assert empty_resp.status_code == 422

        # Oversized message (>32_000 chars) → 422
        huge_resp = await client.post(
            f"/api/v1/clients/{carrier.id}/chat/conversations/{conv.id}/stream",
            json={"message": "x" * 32_001},
            headers={"Authorization": f"Bearer {test_token}"},
        )
        assert huge_resp.status_code == 422


# ---------------------------------------------------------------------------
# Cross-tenant isolation
# ---------------------------------------------------------------------------


class TestCrossTenantIsolation:
    """Verifies multi-tenant isolation: a user cannot reach another tenant's
    conversation by passing a foreign client_id, even if they're a member of
    both clients."""

    async def test_cannot_archive_other_tenants_conversation(
        self,
        client: AsyncClient,
        db: AsyncSession,
        test_user: User,
        test_token: str,
        test_settings,
    ):
        """Conversation lookup must enforce both client_id AND user_id."""
        _chat_enabled_settings(test_settings)

        carrier_a = await _make_carrier(db, "CH0000010", "Carrier A")
        carrier_b = await _make_carrier(db, "CH0000011", "Carrier B")
        await _add_membership(db, test_user, carrier_a)
        await _add_membership(db, test_user, carrier_b)

        # Conversation belongs to carrier_a
        conv = await _make_conversation(db, carrier_a.id, test_user.id)

        # Attempt to archive via carrier_b's URL → must 404
        resp = await client.delete(
            f"/api/v1/clients/{carrier_b.id}/chat/conversations/{conv.id}",
            headers={"Authorization": f"Bearer {test_token}"},
        )
        assert resp.status_code == 404

    async def test_cannot_get_other_users_conversation(
        self,
        client: AsyncClient,
        db: AsyncSession,
        test_user: User,
        admin_user: User,
        test_token: str,
        test_settings,
    ):
        """User-scoping must reject access to another user's conversation
        even within the same client tenant."""
        _chat_enabled_settings(test_settings)

        carrier = await _make_carrier(db, "CH0000012")
        await _add_membership(db, test_user, carrier)
        await _add_membership(db, admin_user, carrier)

        # Conversation owned by admin_user
        conv = await _make_conversation(db, carrier.id, admin_user.id)

        # test_user tries to fetch admin's conversation → must 404
        resp = await client.get(
            f"/api/v1/clients/{carrier.id}/chat/conversations/{conv.id}",
            headers={"Authorization": f"Bearer {test_token}"},
        )
        assert resp.status_code == 404
