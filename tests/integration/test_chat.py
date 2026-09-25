"""Integration tests for the web AI chat endpoints (TKT-015).

All tests mock at the ``ChatService.prepare_run`` / ``_build_streaming_response``
boundary so that no real LLM or MCP calls are made.  The chat feature is
activated by patching APP_CHAT_ENABLED=True on the settings singleton used
during each test.

The SSE wire format is now Vercel AI SDK-compatible (produced by
``VercelAIAdapter``).  Streaming tests inject a fake
``_build_streaming_response`` that returns a ``StreamingResponse`` with fixed
Vercel AI frames to decouple route logic from pydantic-ai internals.
"""

from __future__ import annotations

import uuid
from datetime import UTC, datetime
from unittest.mock import AsyncMock, MagicMock, patch

import pytest
from fastapi.responses import StreamingResponse
from fleetmule_core.models.carrier import Carrier as Client
from fleetmule_core.models.carrier import UserClientMembership
from fleetmule_core.models.chat import ChatConversation, ChatMessage
from fleetmule_core.models.user import User, UserRole
from fleetmule_core.rbac.carrier_role_service import auto_assign_carrier_owner
from fleetmule_core.services.chat.chat_service import PreparedRun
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
    await auto_assign_carrier_owner(db, user=user, carrier=carrier)


async def _make_conversation(
    db: AsyncSession,
    client_id: int,
    user_id: int,
    title: str | None = "Test conversation",
    *,
    messages: tuple[tuple[str, str], ...] = (),
) -> ChatConversation:
    """A conversation holding ``messages`` as ``(role, content)`` pairs.

    A listing test must give it one: the history list leaves out
    conversations nobody wrote in.
    """
    conv = ChatConversation(
        client_id=client_id,
        user_id=user_id,
        title=title,
    )
    await conv.save(db)
    for role, content in messages:
        await ChatMessage(conversation_id=conv.id, role=role, content=content).save(db)
    return conv


def _chat_enabled_settings(base_settings):
    """Return a copy of settings with CHAT_ENABLED=True and a test allowed list.

    Also flips the ``src.agents_setup._agents_configured`` module flag to True
    so that the stream endpoint's ``_require_agents_configured()`` guard does
    not return 503 in tests that mock the streaming path.  The flag is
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

    import src.agents_setup  # noqa: PLC0415

    src.agents_setup._agents_configured = True

    return base_settings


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


def _fake_streaming_response(*args, **kwargs) -> StreamingResponse:
    """Return a Vercel AI-format StreamingResponse with fixed content.

    Mimics the output of ``_build_streaming_response`` without touching
    pydantic-ai or any agent infrastructure.  The frames use the Vercel AI
    text-delta chunk type (``0:"..."``).
    """

    async def _frames():
        # Vercel AI text-start chunk
        yield '0:"Hello "\n'
        yield '0:"world!"\n'
        # Vercel AI finish chunk
        yield 'e:{"finishReason":"stop","usage":{"promptTokens":10,"completionTokens":5}}\n'
        yield 'd:{"finishReason":"stop"}\n'

    return StreamingResponse(
        _frames(),
        media_type="text/event-stream",
        headers={
            "Cache-Control": "no-cache",
            "X-Accel-Buffering": "no",
            "Connection": "keep-alive",
        },
    )


def _fake_error_streaming_response(*args, **kwargs) -> StreamingResponse:
    """Return a Vercel AI-format StreamingResponse carrying an error frame."""

    async def _frames():
        yield '3:"Something went wrong"\n'

    return StreamingResponse(
        _frames(),
        media_type="text/event-stream",
        headers={
            "Cache-Control": "no-cache",
            "X-Accel-Buffering": "no",
        },
    )


# ---------------------------------------------------------------------------
# Create conversation
# ---------------------------------------------------------------------------


class TestCreateConversation:
    """POST /api/v1/carriers/{client_id}/chat/conversations"""

    async def test_create_conversation_returns_id(
        self,
        client: AsyncClient,
        db: AsyncSession,
        admin_user: User,
        admin_token: str,
        test_settings,
    ):
        """Creating a conversation returns a UUID id and the given title."""
        _chat_enabled_settings(test_settings)

        carrier = await _make_carrier(db, "CH0000002")
        await _add_membership(db, admin_user, carrier)

        response = await client.post(
            f"/api/v1/carriers/{carrier.id}/chat/conversations",
            json={"title": "Hello World"},
            headers={"Authorization": f"Bearer {admin_token}"},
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
            f"/api/v1/carriers/{carrier.id}/chat/conversations",
            json={},
        )
        assert response.status_code == 401


# ---------------------------------------------------------------------------
# List conversations
# ---------------------------------------------------------------------------


class TestListConversations:
    """GET /api/v1/carriers/{client_id}/chat/conversations"""

    async def test_list_conversations_filters_by_user_and_client(
        self,
        client: AsyncClient,
        db: AsyncSession,
        admin_user: User,
        super_admin_user: User,
        admin_token: str,
        test_settings,
    ):
        """List returns only conversations for the authenticated user in this client."""
        _chat_enabled_settings(test_settings)

        carrier = await _make_carrier(db, "CH0000004")
        await _add_membership(db, admin_user, carrier)
        await _add_membership(db, super_admin_user, carrier)

        # admin_user's conversation
        await _make_conversation(
            db, carrier.id, admin_user.id, "Admin conv", messages=(("user", "hi"),)
        )
        # super_admin_user's conversation (should NOT appear in admin_user's list)
        await _make_conversation(
            db,
            carrier.id,
            super_admin_user.id,
            "Super conv",
            messages=(("user", "hi"),),
        )

        response = await client.get(
            f"/api/v1/carriers/{carrier.id}/chat/conversations",
            headers={"Authorization": f"Bearer {admin_token}"},
        )

        assert response.status_code == 200
        items = response.json()
        assert len(items) == 1
        assert items[0]["title"] == "Admin conv"


class TestConversationHistory:
    """The history list is the only way back to an earlier thread (ENG-677).

    Every chat entry that does not name a conversation starts a new one, so a
    list that showed those empty threads, sorted by creation and all titled
    "Untitled", read to the customer as Molly keeping no history at all.
    """

    async def _conversation(
        self, db, carrier, user, title, *stamped: tuple[str, str, datetime]
    ) -> ChatConversation:
        conv = await _make_conversation(db, carrier.id, user.id, title)
        for role, content, at in stamped:
            await ChatMessage(
                conversation_id=conv.id, role=role, content=content, created_at=at
            ).save(db)
        return conv

    async def _list(self, client, carrier, token) -> list[dict]:
        resp = await client.get(
            f"/api/v1/carriers/{carrier.id}/chat/conversations",
            headers={"Authorization": f"Bearer {token}"},
        )
        assert resp.status_code == 200
        return resp.json()

    async def test_the_list_is_the_threads_written_in_newest_activity_first(
        self, client, db, admin_user, admin_token, test_settings
    ):
        _chat_enabled_settings(test_settings)
        carrier = await _make_carrier(db, "CH0067701")
        await _add_membership(db, admin_user, carrier)
        await self._conversation(db, carrier, admin_user, "Opened, never used")
        await self._conversation(
            db,
            carrier,
            admin_user,
            "Old thread, recent reply",
            ("user", "hi", datetime(2026, 9, 1, tzinfo=UTC)),
            ("assistant", "hello", datetime(2026, 9, 17, tzinfo=UTC)),
        )
        await self._conversation(
            db,
            carrier,
            admin_user,
            "Newer thread, quiet since",
            ("user", "hi", datetime(2026, 9, 10, tzinfo=UTC)),
        )

        items = await self._list(client, carrier, admin_token)

        assert [i["title"] for i in items] == [
            "Old thread, recent reply",
            "Newer thread, quiet since",
        ]
        assert items[0]["last_message_at"].startswith("2026-09-17")

    async def test_an_untitled_thread_is_named_by_its_first_question(
        self, client, db, admin_user, admin_token, test_settings
    ):
        _chat_enabled_settings(test_settings)
        carrier = await _make_carrier(db, "CH0067702")
        await _add_membership(db, admin_user, carrier)
        # Followed by a pasted document: the title reads only its opening.
        question = "What is   the DOB of\nEzekiel Nkezabera? " + "x" * 20_000
        await self._conversation(
            db,
            carrier,
            admin_user,
            None,
            ("user", question, datetime(2026, 9, 1, tzinfo=UTC)),
            ("user", "and his hire date?", datetime(2026, 9, 2, tzinfo=UTC)),
        )

        [item] = await self._list(client, carrier, admin_token)

        assert item["title"].startswith("What is the DOB of Ezekiel Nkezabera? x")
        assert item["title"].endswith("…")
        assert len(item["title"]) == 80

    async def test_a_given_title_wins_and_get_agrees_with_the_list(
        self, client, db, admin_user, admin_token, test_settings
    ):
        _chat_enabled_settings(test_settings)
        carrier = await _make_carrier(db, "CH0067703")
        await _add_membership(db, admin_user, carrier)
        conv = await self._conversation(
            db,
            carrier,
            admin_user,
            "COI check",
            ("user", "compare this certificate", datetime(2026, 9, 3, tzinfo=UTC)),
        )

        [listed] = await self._list(client, carrier, admin_token)
        fetched = (
            await client.get(
                f"/api/v1/carriers/{carrier.id}/chat/conversations/{conv.id}",
                headers={"Authorization": f"Bearer {admin_token}"},
            )
        ).json()

        assert listed["title"] == fetched["title"] == "COI check"
        assert listed["last_message_at"] == fetched["last_message_at"]

    async def test_a_long_thread_opens_on_its_newest_messages(
        self, client, db, admin_user, admin_token, test_settings
    ):
        _chat_enabled_settings(test_settings)
        carrier = await _make_carrier(db, "CH0067704")
        await _add_membership(db, admin_user, carrier)
        conv = await self._conversation(
            db,
            carrier,
            admin_user,
            "Long",
            *[
                ("user", f"message {n}", datetime(2026, 9, 1, 0, n, tzinfo=UTC))
                for n in range(6)
            ],
        )
        url = f"/api/v1/carriers/{carrier.id}/chat/conversations/{conv.id}/messages"
        headers = {"Authorization": f"Bearer {admin_token}"}

        head = (await client.get(url, params={"limit": 3}, headers=headers)).json()
        tail = (
            await client.get(url, params={"limit": 3, "tail": True}, headers=headers)
        ).json()

        assert [m["content"] for m in head] == ["message 0", "message 1", "message 2"]
        assert [m["content"] for m in tail] == ["message 3", "message 4", "message 5"]

        # With ``tail``, ``offset`` counts back from the newest end.
        earlier = (
            await client.get(
                url, params={"limit": 3, "offset": 3, "tail": True}, headers=headers
            )
        ).json()
        assert [m["content"] for m in earlier] == [
            "message 0",
            "message 1",
            "message 2",
        ]

    async def test_a_thread_deleted_mid_read_still_answers(
        self, client, db, admin_user, admin_token, test_settings
    ):
        """The derived title and stamp come from a second read, which another
        tab's delete can empty between the two."""
        _chat_enabled_settings(test_settings)
        carrier = await _make_carrier(db, "CH0067705")
        await _add_membership(db, admin_user, carrier)
        conv = await self._conversation(db, carrier, admin_user, "Named thread")

        with patch(
            "src.routes.chat._conversation_rows", AsyncMock(return_value=[])
        ) as gone:
            fetched = await client.get(
                f"/api/v1/carriers/{carrier.id}/chat/conversations/{conv.id}",
                headers={"Authorization": f"Bearer {admin_token}"},
            )
            gone.assert_awaited_once()

        assert fetched.status_code == 200
        assert fetched.json()["title"] == "Named thread"
        assert fetched.json()["last_message_at"] is None


# ---------------------------------------------------------------------------
# Archive conversation
# ---------------------------------------------------------------------------


class TestArchiveConversation:
    """DELETE /api/v1/carriers/{client_id}/chat/conversations/{id}"""

    async def test_archive_sets_archived_at_and_excludes_from_list(
        self,
        client: AsyncClient,
        db: AsyncSession,
        admin_user: User,
        admin_token: str,
        test_settings,
    ):
        """After archiving, archived_at is set and the conversation is excluded from list."""
        _chat_enabled_settings(test_settings)

        carrier = await _make_carrier(db, "CH0000005")
        await _add_membership(db, admin_user, carrier)

        conv = await _make_conversation(
            db, carrier.id, admin_user.id, "To archive", messages=(("user", "hi"),)
        )
        # A second, live thread, so the list below is not empty whatever
        # happens to the archived one.
        await _make_conversation(
            db, carrier.id, admin_user.id, "Still here", messages=(("user", "hi"),)
        )

        # Archive it
        resp = await client.delete(
            f"/api/v1/carriers/{carrier.id}/chat/conversations/{conv.id}",
            headers={"Authorization": f"Bearer {admin_token}"},
        )
        assert resp.status_code == 204

        # Verify archived_at is set in DB
        await db.refresh(conv)
        assert conv.archived_at is not None

        # Verify it no longer appears in list
        list_resp = await client.get(
            f"/api/v1/carriers/{carrier.id}/chat/conversations",
            headers={"Authorization": f"Bearer {admin_token}"},
        )
        assert list_resp.status_code == 200
        titles = [item["title"] for item in list_resp.json()]
        assert titles == ["Still here"]


# ---------------------------------------------------------------------------
# SSE stream endpoint
# ---------------------------------------------------------------------------


class TestStreamEndpoint:
    """POST /api/v1/carriers/{client_id}/chat/conversations/{id}/stream"""

    async def test_stream_endpoint_yields_vercel_ai_frames(
        self,
        client: AsyncClient,
        db: AsyncSession,
        admin_user: User,
        admin_token: str,
        test_settings,
    ):
        """Stream endpoint returns text/event-stream with Vercel AI-format frames."""
        _chat_enabled_settings(test_settings)

        carrier = await _make_carrier(db, "CH0000006")
        await _add_membership(db, admin_user, carrier)
        conv = await _make_conversation(db, carrier.id, admin_user.id)

        fake_run = _make_fake_prepared_run(conv.id)
        with (
            patch(
                "src.routes.chat.ChatService.prepare_run",
                new=AsyncMock(return_value=fake_run),
            ),
            patch(
                "src.routes.chat._build_streaming_response",
                new=_fake_streaming_response,
            ),
        ):
            response = await client.post(
                f"/api/v1/carriers/{carrier.id}/chat/conversations/{conv.id}/stream",
                json={"message": "Hello"},
                headers={"Authorization": f"Bearer {admin_token}"},
            )

        assert response.status_code == 200
        assert "text/event-stream" in response.headers["content-type"]
        body = response.text
        # Vercel AI text-delta chunk format: 0:"..."
        assert '0:"Hello "' in body or "Hello" in body

    async def test_stream_endpoint_handles_error_frame(
        self,
        client: AsyncClient,
        db: AsyncSession,
        admin_user: User,
        admin_token: str,
        test_settings,
    ):
        """When the stream emits an error frame, it appears in the SSE body."""
        _chat_enabled_settings(test_settings)

        carrier = await _make_carrier(db, "CH0000007")
        await _add_membership(db, admin_user, carrier)
        conv = await _make_conversation(db, carrier.id, admin_user.id)

        fake_run = _make_fake_prepared_run(conv.id)
        with (
            patch(
                "src.routes.chat.ChatService.prepare_run",
                new=AsyncMock(return_value=fake_run),
            ),
            patch(
                "src.routes.chat._build_streaming_response",
                new=_fake_error_streaming_response,
            ),
        ):
            response = await client.post(
                f"/api/v1/carriers/{carrier.id}/chat/conversations/{conv.id}/stream",
                json={"message": "Hi"},
                headers={"Authorization": f"Bearer {admin_token}"},
            )

        assert response.status_code == 200
        # Vercel AI error frame format: 3:"..."
        assert '3:"Something went wrong"' in response.text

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
            f"/api/v1/carriers/{carrier.id}/chat/conversations/{some_id}/stream",
            json={"message": "Hello"},
            headers={"Authorization": f"Bearer {test_token}"},
        )
        # Should be 403 (no client membership) not a server error
        assert response.status_code == 403

    async def test_stream_endpoint_rejects_empty_and_oversized_messages(
        self,
        client: AsyncClient,
        db: AsyncSession,
        admin_user: User,
        admin_token: str,
        test_settings,
    ):
        """``StreamRequest.message`` enforces 1..32_000 char bounds."""
        _chat_enabled_settings(test_settings)

        carrier = await _make_carrier(db, "CH0000009")
        await _add_membership(db, admin_user, carrier)
        conv = await _make_conversation(db, carrier.id, admin_user.id)

        # Empty message → 422
        empty_resp = await client.post(
            f"/api/v1/carriers/{carrier.id}/chat/conversations/{conv.id}/stream",
            json={"message": ""},
            headers={"Authorization": f"Bearer {admin_token}"},
        )
        assert empty_resp.status_code == 422

        # Oversized message (>32_000 chars) → 422
        huge_resp = await client.post(
            f"/api/v1/carriers/{carrier.id}/chat/conversations/{conv.id}/stream",
            json={"message": "x" * 32_001},
            headers={"Authorization": f"Bearer {admin_token}"},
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
        admin_user: User,
        admin_token: str,
        test_settings,
    ):
        """Conversation lookup must enforce both client_id AND user_id."""
        _chat_enabled_settings(test_settings)

        carrier_a = await _make_carrier(db, "CH0000010", "Carrier A")
        carrier_b = await _make_carrier(db, "CH0000011", "Carrier B")
        await _add_membership(db, admin_user, carrier_a)
        await _add_membership(db, admin_user, carrier_b)

        # Conversation belongs to carrier_a
        conv = await _make_conversation(db, carrier_a.id, admin_user.id)

        # Attempt to archive via carrier_b's URL → must 404
        resp = await client.delete(
            f"/api/v1/carriers/{carrier_b.id}/chat/conversations/{conv.id}",
            headers={"Authorization": f"Bearer {admin_token}"},
        )
        assert resp.status_code == 404

    async def test_cannot_get_other_users_conversation(
        self,
        client: AsyncClient,
        db: AsyncSession,
        admin_user: User,
        super_admin_user: User,
        admin_token: str,
        test_settings,
    ):
        """User-scoping must reject access to another user's conversation
        even within the same client tenant."""
        _chat_enabled_settings(test_settings)

        carrier = await _make_carrier(db, "CH0000012")
        await _add_membership(db, admin_user, carrier)
        await _add_membership(db, super_admin_user, carrier)

        # Conversation owned by super_admin_user
        conv = await _make_conversation(db, carrier.id, super_admin_user.id)

        # admin_user tries to fetch super_admin's conversation → must 404
        resp = await client.get(
            f"/api/v1/carriers/{carrier.id}/chat/conversations/{conv.id}",
            headers={"Authorization": f"Bearer {admin_token}"},
        )
        assert resp.status_code == 404


class TestChatAttachmentUrls:
    """Persisted attachments are re-signed on read (GET .../messages).

    The optimistic message the client renders on send still holds the AI SDK's
    base64 data URL; what is persisted is an S3 key. Without the call site
    below, the transcript comes back with no ``url`` and every image degrades
    to a filename tile on the next refresh — the bug this guards.
    """

    async def test_listing_messages_signs_persisted_attachments(
        self,
        client: AsyncClient,
        db: AsyncSession,
        admin_user: User,
        admin_token: str,
        test_settings,
    ):
        """The carrier surface returns a signed ``url`` for a stored key."""
        _chat_enabled_settings(test_settings)

        carrier = await _make_carrier(db, "7710001")
        await _add_membership(db, admin_user, carrier)
        assert admin_user.id is not None
        conv = await _make_conversation(db, carrier.id, admin_user.id)

        msg = ChatMessage(
            conversation_id=conv.id,
            role="user",
            content="Here is the cab card",
            attachments=[
                {
                    "filename": "cab-card.png",
                    "stored_filename": "cab-card.png",
                    "mediaType": "image/png",
                    "stored_mime": "image/png",
                    "s3_key": f"clients/{carrier.id}/chat-uploads/{conv.id}/r1/cab-card.png",
                }
            ],
        )
        await msg.save(db)

        s3 = MagicMock()
        s3.get_presigned_download_url.return_value = "https://s3.example/signed?sig=1"
        with patch("src.routes.chat.get_s3_service", return_value=s3):
            response = await client.get(
                f"/api/v1/carriers/{carrier.id}/chat/conversations/{conv.id}/messages",
                headers={"Authorization": f"Bearer {admin_token}"},
            )

        assert response.status_code == 200, response.text
        items = response.json()
        assert len(items) == 1
        assert items[0]["attachments"][0]["url"] == "https://s3.example/signed?sig=1"

    async def test_another_user_cannot_read_the_conversation(
        self,
        client: AsyncClient,
        db: AsyncSession,
        admin_user: User,
        test_user: User,
        test_token: str,
        test_settings,
    ):
        """Chat conversations are user-private: no key is signed for a peer."""
        _chat_enabled_settings(test_settings)

        carrier = await _make_carrier(db, "7710002")
        await _add_membership(db, admin_user, carrier)
        await _add_membership(db, test_user, carrier)
        assert admin_user.id is not None
        conv = await _make_conversation(db, carrier.id, admin_user.id)

        msg = ChatMessage(
            conversation_id=conv.id,
            role="user",
            content="Private",
            attachments=[
                {
                    "filename": "private.png",
                    "mediaType": "image/png",
                    "s3_key": f"clients/{carrier.id}/chat-uploads/{conv.id}/r1/private.png",
                }
            ],
        )
        await msg.save(db)

        s3 = MagicMock()
        with patch("src.routes.chat.get_s3_service", return_value=s3):
            response = await client.get(
                f"/api/v1/carriers/{carrier.id}/chat/conversations/{conv.id}/messages",
                headers={"Authorization": f"Bearer {test_token}"},
            )

        assert response.status_code == 404
        s3.get_presigned_download_url.assert_not_called()

    async def test_presign_failure_degrades_instead_of_500(
        self,
        client: AsyncClient,
        db: AsyncSession,
        admin_user: User,
        admin_token: str,
        test_settings,
    ):
        """S3 being unreachable costs the preview, not the whole transcript."""
        _chat_enabled_settings(test_settings)

        carrier = await _make_carrier(db, "7710003")
        await _add_membership(db, admin_user, carrier)
        assert admin_user.id is not None
        conv = await _make_conversation(db, carrier.id, admin_user.id)

        msg = ChatMessage(
            conversation_id=conv.id,
            role="user",
            content="Still readable",
            attachments=[
                {
                    "filename": "doc.pdf",
                    "mediaType": "application/pdf",
                    "s3_key": f"clients/{carrier.id}/chat-uploads/{conv.id}/r1/doc.pdf",
                }
            ],
        )
        await msg.save(db)

        # Construction is what fails on a credentials/reachability problem.
        with patch(
            "src.routes.chat.get_s3_service", side_effect=RuntimeError("no creds")
        ):
            response = await client.get(
                f"/api/v1/carriers/{carrier.id}/chat/conversations/{conv.id}/messages",
                headers={"Authorization": f"Bearer {admin_token}"},
            )

        assert response.status_code == 200, response.text
        items = response.json()
        assert items[0]["content"] == "Still readable"
        assert items[0]["attachments"][0].get("url") is None
