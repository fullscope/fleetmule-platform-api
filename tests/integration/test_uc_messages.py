"""
Integration tests for the UC messages endpoints.

Endpoints tested:
  GET    /api/v1/unifiedchat/conversations/{conversation_id}/messages/
  POST   /api/v1/unifiedchat/conversations/{conversation_id}/messages/ (refusals)
"""

from datetime import timedelta
from unittest.mock import AsyncMock, patch

import pytest_asyncio
from fleetmule_core.models.carrier import Carrier as Client
from fleetmule_core.models.uc_conversation import UcConversation
from fleetmule_core.models.uc_inbox import UcInbox, UcInboxType
from fleetmule_core.models.uc_message import (
    ChannelType,
    ContentType,
    MessageType,
    UcMessage,
)
from fleetmule_core.models.user import SystemRoleEnum, User
from httpx import ASGITransport, AsyncClient
from sqlmodel import select
from sqlmodel.ext.asyncio.session import AsyncSession

from src.api.deps import UcScope, get_carrier_ids, get_uc_carrier_scope, get_uc_db
from src.core.security import create_access_token, get_password_hash
from src.db import get_db
from src.db.models import UcContact
from src.main import app

# ---------------------------------------------------------------------------
# Helpers
# ---------------------------------------------------------------------------


async def _make_carrier(db: AsyncSession, *, usdot: str = "7770001") -> Client:
    carrier = Client(
        name="Test Carrier",
        usdot_number=usdot,
        driver_count=0,
        vehicle_count=0,
    )
    await carrier.save(db)
    return carrier


async def _make_user(
    db: AsyncSession,
    *,
    email: str,
    system_role: SystemRoleEnum = SystemRoleEnum.user,
    is_active: bool = True,
) -> User:
    user = User(
        email=email,
        first_name="Test",
        last_name="User",
        hashed_password=get_password_hash("password123"),
        role=system_role,
        is_active=is_active,
    )
    await user.save(db)
    return user


def _token_for(user: User) -> str:
    return create_access_token(
        token_version=0, subject=user.id, expires_delta=timedelta(hours=24)
    )


async def _make_inbox(
    db: AsyncSession,
    *,
    name: str = "Test Inbox",
    carrier_id: int | None = None,
    inbox_type: UcInboxType = UcInboxType.custom,
) -> UcInbox:
    inbox = UcInbox(
        name=name,
        type=inbox_type,
        carrier_id=carrier_id,
    )
    await inbox.save(db)
    return inbox


async def _make_contact(
    db: AsyncSession,
    *,
    name: str = "Test Contact",
    carrier_id: int | None = None,
) -> UcContact:
    contact = UcContact(
        name=name,
        carrier_id=carrier_id,
        is_guest=True,
        is_blocked=False,
    )
    await contact.save(db)
    return contact


async def _make_conversation(
    db: AsyncSession,
    inbox_id: int,
    contact_id: int,
    carrier_id: int | None = None,
    status: str = "open",
) -> UcConversation:
    result = await db.exec(select(UcConversation))
    existing = result.all()
    display_id = max((c.display_id for c in existing), default=0) + 1

    conv = UcConversation(
        inbox_id=inbox_id,
        contact_id=contact_id,
        carrier_id=carrier_id,
        status=status,
        display_id=display_id,
    )
    await conv.save(db)
    return conv


async def _make_message(
    db: AsyncSession,
    *,
    conversation_id: int,
    inbox_id: int,
    carrier_id: int | None = None,
    content: str = "Hello",
    sender_id: int | None = None,
    message_type: str = MessageType.incoming,
    content_type: str = ContentType.text,
    channel_type: str = ChannelType.email,
    status: str = "sent",
) -> UcMessage:
    msg = UcMessage(
        conversation_id=conversation_id,
        inbox_id=inbox_id,
        carrier_id=carrier_id,
        content=content,
        sender_id=sender_id,
        message_type=message_type,
        content_type=content_type,
        channel_type=channel_type,
        status=status,
        content_attributes={},
    )
    await msg.save(db)
    return msg


# ---------------------------------------------------------------------------
# Fixture: uc_client (admin)
# ---------------------------------------------------------------------------


@pytest_asyncio.fixture
async def uc_client(db: AsyncSession, admin_user: User, admin_token: str):
    """AsyncClient with UC dependency overrides — logged in as admin.

    Gives the admin a permissive UC scope (all carriers in the db plus NULL
    access).  See the analogous fixture in ``test_uc_contacts.py`` for the
    rationale — CRUD tests below don't exercise the membership-only policy.
    """
    from sqlmodel import select

    async def override_get_db():
        yield db

    async def override_get_uc_db(request=None):
        yield db

    async def override_carrier_scope():
        result = await db.exec(select(Client.id))
        return UcScope(carrier_ids=list(result.all()), include_null=True)

    app.dependency_overrides[get_db] = override_get_db
    app.dependency_overrides[get_uc_db] = override_get_uc_db
    app.dependency_overrides[get_uc_carrier_scope] = override_carrier_scope

    # Permissive scope override stands in for real ``user_carrier_roles`` rows
    # (see docstring). The per-role channel access check reads ``inboxes.manage``
    # from those rows, so treat this admin as an unrestricted inbox manager.
    # Real per-role enforcement is covered in ``test_uc_channel_permissions.py``.
    with patch(
        "src.services.unifiedchat_service.channel_permissions.has_carrier_permission",
        new=AsyncMock(return_value=True),
    ):
        async with AsyncClient(
            transport=ASGITransport(app=app), base_url="http://test"
        ) as ac:
            yield ac, admin_token

    app.dependency_overrides.clear()


# ---------------------------------------------------------------------------
# TestListMessages
# ---------------------------------------------------------------------------


class TestListMessages:
    async def test_list_messages_returns_empty_for_empty_conversation(
        self, uc_client: tuple, db: AsyncSession
    ):
        """GET / returns 200 with [] when the conversation has no messages."""
        ac, token = uc_client
        carrier = await _make_carrier(db, usdot="7770002")
        inbox = await _make_inbox(db, carrier_id=carrier.id)
        contact = await _make_contact(db, carrier_id=carrier.id)
        conversation = await _make_conversation(
            db, inbox.id, contact.id, carrier_id=carrier.id
        )

        response = await ac.get(
            f"/api/v1/unifiedchat/conversations/{conversation.id}/messages/",
            headers={"Authorization": f"Bearer {token}"},
        )
        assert response.status_code == 200
        assert response.json() == []

    async def test_list_messages_returns_messages_newest_first(
        self, uc_client: tuple, db: AsyncSession
    ):
        """GET / returns messages ordered newest-first (created_at desc, id desc)."""
        ac, token = uc_client
        carrier = await _make_carrier(db, usdot="7770003")
        inbox = await _make_inbox(db, carrier_id=carrier.id)
        contact = await _make_contact(db, carrier_id=carrier.id)
        conversation = await _make_conversation(
            db, inbox.id, contact.id, carrier_id=carrier.id
        )

        msg1 = await _make_message(
            db,
            conversation_id=conversation.id,
            inbox_id=inbox.id,
            carrier_id=carrier.id,
            content="First message",
        )
        await _make_message(
            db,
            conversation_id=conversation.id,
            inbox_id=inbox.id,
            carrier_id=carrier.id,
            content="Second message",
        )
        msg3 = await _make_message(
            db,
            conversation_id=conversation.id,
            inbox_id=inbox.id,
            carrier_id=carrier.id,
            content="Third message",
        )

        response = await ac.get(
            f"/api/v1/unifiedchat/conversations/{conversation.id}/messages/",
            headers={"Authorization": f"Bearer {token}"},
        )
        assert response.status_code == 200
        data = response.json()
        assert len(data) == 3

        # Ordering is by created_at desc, id desc — the last inserted message
        # (highest id) should appear first.
        returned_ids = [item["id"] for item in data]
        assert returned_ids == sorted(returned_ids, reverse=True)
        assert returned_ids[0] == msg3.id
        assert returned_ids[-1] == msg1.id

    async def test_list_messages_pagination_limit(
        self, uc_client: tuple, db: AsyncSession
    ):
        """GET /?limit=2 returns only 2 messages when 5 exist."""
        ac, token = uc_client
        carrier = await _make_carrier(db, usdot="7770004")
        inbox = await _make_inbox(db, carrier_id=carrier.id)
        contact = await _make_contact(db, carrier_id=carrier.id)
        conversation = await _make_conversation(
            db, inbox.id, contact.id, carrier_id=carrier.id
        )

        for i in range(5):
            await _make_message(
                db,
                conversation_id=conversation.id,
                inbox_id=inbox.id,
                carrier_id=carrier.id,
                content=f"Message {i + 1}",
            )

        response = await ac.get(
            f"/api/v1/unifiedchat/conversations/{conversation.id}/messages/?limit=2",
            headers={"Authorization": f"Bearer {token}"},
        )
        assert response.status_code == 200
        data = response.json()
        assert len(data) == 2

    async def test_list_messages_pagination_offset(
        self, uc_client: tuple, db: AsyncSession
    ):
        """GET /?offset=2 skips the first 2 messages in newest-first order."""
        ac, token = uc_client
        carrier = await _make_carrier(db, usdot="7770005")
        inbox = await _make_inbox(db, carrier_id=carrier.id)
        contact = await _make_contact(db, carrier_id=carrier.id)
        conversation = await _make_conversation(
            db, inbox.id, contact.id, carrier_id=carrier.id
        )

        messages = []
        for i in range(5):
            msg = await _make_message(
                db,
                conversation_id=conversation.id,
                inbox_id=inbox.id,
                carrier_id=carrier.id,
                content=f"Message {i + 1}",
            )
            messages.append(msg)

        # With offset=2, skip the 2 newest messages and return the remaining 3.
        response = await ac.get(
            f"/api/v1/unifiedchat/conversations/{conversation.id}/messages/?offset=2",
            headers={"Authorization": f"Bearer {token}"},
        )
        assert response.status_code == 200
        data = response.json()
        assert len(data) == 3

        # The offset=2 page must not contain the two most recently inserted messages.
        returned_ids = {item["id"] for item in data}
        all_ids_newest_first = sorted([m.id for m in messages], reverse=True)
        skipped_ids = set(all_ids_newest_first[:2])
        assert returned_ids.isdisjoint(skipped_ids)

    async def test_list_messages_conversation_not_found_404(self, uc_client: tuple):
        """GET / with a nonexistent conversation_id returns 404."""
        ac, token = uc_client
        response = await ac.get(
            "/api/v1/unifiedchat/conversations/99999/messages/",
            headers={"Authorization": f"Bearer {token}"},
        )
        assert response.status_code == 404
        assert "not found" in response.json()["detail"].lower()

    async def test_list_messages_cross_tenant_403(self, db: AsyncSession):
        """Non-admin user scoped to carrier A cannot read messages for a conversation
        owned by carrier B — expects 403."""
        carrier_a = await _make_carrier(db, usdot="7770006")
        carrier_b = await _make_carrier(db, usdot="7770007")

        inbox_b = await _make_inbox(db, carrier_id=carrier_b.id)
        contact_b = await _make_contact(db, carrier_id=carrier_b.id)
        conversation_b = await _make_conversation(
            db, inbox_b.id, contact_b.id, carrier_id=carrier_b.id
        )
        await _make_message(
            db,
            conversation_id=conversation_b.id,
            inbox_id=inbox_b.id,
            carrier_id=carrier_b.id,
            content="Secret message",
        )

        # Create a regular user belonging only to carrier A.
        other_user = await _make_user(
            db, email="carrier_a_user@example.com", system_role=SystemRoleEnum.user
        )
        token = _token_for(other_user)

        async def override_get_db():
            yield db

        async def override_get_uc_db(request=None):
            yield db

        async def override_carrier_ids():
            return [carrier_a.id]

        app.dependency_overrides[get_db] = override_get_db
        app.dependency_overrides[get_uc_db] = override_get_uc_db
        app.dependency_overrides[get_carrier_ids] = override_carrier_ids

        try:
            async with AsyncClient(
                transport=ASGITransport(app=app), base_url="http://test"
            ) as ac:
                response = await ac.get(
                    f"/api/v1/unifiedchat/conversations/{conversation_b.id}/messages/",
                    headers={"Authorization": f"Bearer {token}"},
                )
                assert response.status_code == 403
                assert "access denied" in response.json()["detail"].lower()
        finally:
            app.dependency_overrides.clear()


# ---------------------------------------------------------------------------
# TestSendRefusesPlatformAttributes
# ---------------------------------------------------------------------------


class TestSendRefusesPlatformAttributes:
    """``POST .../messages/`` stores what it is given, so it refuses what the
    platform writes itself — before anything is sent or stored."""

    async def _send(self, uc_client: tuple, db: AsyncSession, body: dict):
        ac, token = uc_client
        carrier = await _make_carrier(db, usdot="7770091")
        inbox = await _make_inbox(db, carrier_id=carrier.id)
        contact = await _make_contact(db, carrier_id=carrier.id)
        conversation = await _make_conversation(
            db, inbox.id, contact.id, carrier_id=carrier.id
        )
        with patch(
            "src.api.v1.endpoints.uc_messages._create_email_message",
            new=AsyncMock(),
        ) as send:
            response = await ac.post(
                f"/api/v1/unifiedchat/conversations/{conversation.id}/messages/",
                json=body,
                headers={"Authorization": f"Bearer {token}"},
            )
        stored = (
            await db.exec(
                select(UcMessage).where(UcMessage.conversation_id == conversation.id)
            )
        ).all()
        return response, send, stored

    async def test_a_cached_download_url_is_refused(
        self, uc_client: tuple, db: AsyncSession
    ):
        # The email attachment proxy would fetch it and return the body.
        response, send, stored = await self._send(
            uc_client,
            db,
            {
                "content": "see attached",
                "channel_type": "email",
                "content_attributes": {
                    "attachments": [
                        {
                            "attachment_id": "a1",
                            "cached_download_url": "http://169.254.169.254/",
                            "cached_expires_at": "2099-01-01T00:00:00+00:00",
                        }
                    ]
                },
            },
        )
        assert response.status_code == 422
        assert "content_attributes accepts only" in response.text
        send.assert_not_awaited()
        assert stored == []

    async def test_an_inbound_message_cannot_be_filed_as_sent(
        self, uc_client: tuple, db: AsyncSession
    ):
        response, send, stored = await self._send(
            uc_client,
            db,
            {
                "content": "I crashed",
                "channel_type": "email",
                "message_type": "incoming",
            },
        )
        assert response.status_code == 422
        send.assert_not_awaited()
        assert stored == []
