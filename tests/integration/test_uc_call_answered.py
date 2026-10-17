"""Integration tests for the inbound-call "answered" endpoint.

Endpoint covered:
  POST /api/v1/unifiedchat/voice/calls/{call_sid}/answered

The browser POSTs this when an operator accepts an inbound call
(``call.accept()``). It assigns the answering operator as a member of the
call's conversation. The route is best-effort by design — an unknown
``call_sid``, an outbound leg, or a caller who can't see the call are all
silent 204 no-ops so the accept UX is never blocked. These tests cover the
auth/tenant/direction branches and the member-assignment side effect.
"""

from __future__ import annotations

from datetime import timedelta
from unittest.mock import AsyncMock, MagicMock

import pytest_asyncio
from fleetmule_core.models.carrier import Carrier as Client
from fleetmule_core.models.uc_conversation import UcConversation
from fleetmule_core.models.uc_inbox import UcInbox, UcInboxType
from fleetmule_core.models.uc_message import (
    ChannelType,
    ContentType,
    MessageStatus,
    MessageType,
    UcMessage,
)
from fleetmule_core.models.user import SystemRoleEnum, User
from httpx import ASGITransport, AsyncClient
from sqlmodel import select
from sqlmodel.ext.asyncio.session import AsyncSession

from src.api.deps import get_uc_db, get_uc_dispatcher, get_uc_redis
from src.core.security import create_access_token, get_password_hash
from src.db import get_db
from src.db.models import UcContact, UcConversationMember
from src.main import app

ANSWERED_URL = "/api/v1/unifiedchat/voice/calls/{sid}/answered"


# ---------------------------------------------------------------------------
# Helpers
# ---------------------------------------------------------------------------


async def _make_carrier(db: AsyncSession, *, usdot: str) -> Client:
    carrier = Client(
        name="Answered Carrier",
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
) -> User:
    user = User(
        email=email,
        first_name="Answered",
        last_name="Test",
        hashed_password=get_password_hash("password123"),
        role=system_role,
        is_active=True,
    )
    await user.save(db)
    return user


def _token_for(user: User) -> str:
    # As after the 2FA step: an admin's token without the claim holds no admin
    # power (ENG-1067).
    return create_access_token(
        subject=user.id, expires_delta=timedelta(hours=24), mfa=True
    )


async def _make_inbox(
    db: AsyncSession,
    *,
    carrier_id: int | None = None,
    inbox_type: UcInboxType = UcInboxType.custom,
) -> UcInbox:
    inbox = UcInbox(name="Answered Inbox", type=inbox_type, carrier_id=carrier_id)
    await inbox.save(db)
    return inbox


async def _make_contact(
    db: AsyncSession, *, carrier_id: int | None = None
) -> UcContact:
    contact = UcContact(
        name="Answered Caller",
        phone_number="+15551234567",
        carrier_id=carrier_id,
        is_guest=True,
        is_blocked=False,
    )
    await contact.save(db)
    return contact


async def _make_conversation(
    db: AsyncSession,
    *,
    inbox_id: int,
    contact_id: int,
    carrier_id: int | None = None,
) -> UcConversation:
    result = await db.exec(select(UcConversation))
    existing = result.all()
    display_id = max((c.display_id for c in existing), default=0) + 1
    conv = UcConversation(
        inbox_id=inbox_id,
        contact_id=contact_id,
        carrier_id=carrier_id,
        status="open",
        display_id=display_id,
    )
    await conv.save(db)
    return conv


async def _make_call_message(
    db: AsyncSession,
    *,
    call_sid: str,
    carrier_id: int | None,
    inbox_id: int,
    conversation_id: int,
    contact_id: int,
    call_direction: str = "inbound",
) -> UcMessage:
    """Persist a voice-call message the way the call pipeline would, so the
    endpoint can resolve it by ``source_id``."""
    msg = UcMessage(
        conversation_id=conversation_id,
        inbox_id=inbox_id,
        carrier_id=carrier_id,
        content="Incoming call from +15551234567",
        contact_id=contact_id,
        source_id=call_sid,
        sender_name="Answered Caller",
        message_type=MessageType.incoming,
        content_type=ContentType.voice_call,
        channel_type=ChannelType.phone_call,
        status=MessageStatus.pending,
        content_attributes={
            "data": {
                "call_sid": call_sid,
                "call_direction": call_direction,
                "from": "+15551234567",
                "to": "+15559876543",
            }
        },
    )
    await msg.save(db)
    return msg


async def _members(db: AsyncSession, conversation_id: int) -> list[int]:
    """Return the user_ids assigned as members of a conversation."""
    result = await db.exec(
        select(UcConversationMember.user_id).where(
            UcConversationMember.conversation_id == conversation_id
        )
    )
    return list(result.all())


# ---------------------------------------------------------------------------
# Fixtures
# ---------------------------------------------------------------------------


@pytest_asyncio.fixture
async def answered_setup(db: AsyncSession):
    """A carrier with one operator (carrier member), an inbox, a conversation,
    and an in-progress inbound call message pointing at it."""
    from fleetmule_core.rbac.carrier_role_service import auto_assign_carrier_owner

    carrier = await _make_carrier(db, usdot="8888881")
    operator = await _make_user(db, email="op@example.com")
    await auto_assign_carrier_owner(db, user=operator, carrier=carrier)

    inbox = await _make_inbox(db, carrier_id=carrier.id)
    contact = await _make_contact(db, carrier_id=carrier.id)
    conversation = await _make_conversation(
        db, inbox_id=inbox.id, contact_id=contact.id, carrier_id=carrier.id
    )
    call_sid = "CA-answered-test-001"
    message = await _make_call_message(
        db,
        call_sid=call_sid,
        carrier_id=carrier.id,
        inbox_id=inbox.id,
        conversation_id=conversation.id,
        contact_id=contact.id,
    )

    return {
        "carrier": carrier,
        "operator": operator,
        "inbox": inbox,
        "contact": contact,
        "conversation": conversation,
        "call_sid": call_sid,
        "message": message,
    }


@pytest_asyncio.fixture
async def answered_client(db: AsyncSession):
    """AsyncClient with the UC + main DB sessions both bound to the test
    session, and stub Redis / dispatcher overrides."""
    fake_redis = MagicMock()
    fake_dispatcher = MagicMock()
    fake_dispatcher.dispatch = AsyncMock()

    async def override_get_db():
        yield db

    async def override_get_uc_db(request=None):
        yield db

    async def override_get_uc_redis():
        return fake_redis

    async def override_get_uc_dispatcher():
        return fake_dispatcher

    app.dependency_overrides[get_db] = override_get_db
    app.dependency_overrides[get_uc_db] = override_get_uc_db
    app.dependency_overrides[get_uc_redis] = override_get_uc_redis
    app.dependency_overrides[get_uc_dispatcher] = override_get_uc_dispatcher

    async with AsyncClient(
        transport=ASGITransport(app=app), base_url="http://test"
    ) as ac:
        yield ac

    app.dependency_overrides.clear()


# ---------------------------------------------------------------------------
# POST /calls/{call_sid}/answered
# ---------------------------------------------------------------------------


class TestMarkCallAnswered:
    async def test_inbound_call_assigns_answerer_as_member(
        self, answered_client, answered_setup, db: AsyncSession
    ):
        """The operator who accepts an inbound call becomes a member of its
        conversation."""
        ac = answered_client
        ctx = answered_setup

        resp = await ac.post(
            ANSWERED_URL.format(sid=ctx["call_sid"]),
            headers={"Authorization": f"Bearer {_token_for(ctx['operator'])}"},
        )
        assert resp.status_code == 204
        assert await _members(db, ctx["conversation"].id) == [ctx["operator"].id]

    async def test_unknown_call_sid_is_noop(
        self, answered_client, answered_setup, db: AsyncSession
    ):
        """An unknown CallSid is a silent 204 — nothing is assigned."""
        ac = answered_client
        ctx = answered_setup

        resp = await ac.post(
            ANSWERED_URL.format(sid="CA-does-not-exist"),
            headers={"Authorization": f"Bearer {_token_for(ctx['operator'])}"},
        )
        assert resp.status_code == 204
        assert await _members(db, ctx["conversation"].id) == []

    async def test_non_member_user_is_noop(
        self, answered_client, answered_setup, db: AsyncSession
    ):
        """A user with no role in the call's carrier is a silent 204 no-op —
        tenant isolation mirrors the switch route (no member added)."""
        ac = answered_client
        ctx = answered_setup
        outsider = await _make_user(db, email="outsider@example.com")

        resp = await ac.post(
            ANSWERED_URL.format(sid=ctx["call_sid"]),
            headers={"Authorization": f"Bearer {_token_for(outsider)}"},
        )
        assert resp.status_code == 204
        assert await _members(db, ctx["conversation"].id) == []

    async def test_outbound_call_is_noop(
        self, answered_client, answered_setup, db: AsyncSession
    ):
        """Outbound legs are already credited to their sender — answering one
        assigns nobody."""
        ac = answered_client
        ctx = answered_setup
        outbound_conv = await _make_conversation(
            db,
            inbox_id=ctx["inbox"].id,
            contact_id=ctx["contact"].id,
            carrier_id=ctx["carrier"].id,
        )
        await _make_call_message(
            db,
            call_sid="CA-outbound-001",
            carrier_id=ctx["carrier"].id,
            inbox_id=ctx["inbox"].id,
            conversation_id=outbound_conv.id,
            contact_id=ctx["contact"].id,
            call_direction="outbound",
        )

        resp = await ac.post(
            ANSWERED_URL.format(sid="CA-outbound-001"),
            headers={"Authorization": f"Bearer {_token_for(ctx['operator'])}"},
        )
        assert resp.status_code == 204
        assert await _members(db, outbound_conv.id) == []

    async def test_requires_auth(self, answered_client, answered_setup):
        """No bearer token → 401 before any work."""
        ac = answered_client
        ctx = answered_setup
        resp = await ac.post(ANSWERED_URL.format(sid=ctx["call_sid"]))
        assert resp.status_code == 401

    async def test_idempotent_double_accept(
        self, answered_client, answered_setup, db: AsyncSession
    ):
        """A double accept (network retry / re-mount) leaves exactly one
        membership row."""
        ac = answered_client
        ctx = answered_setup

        for _ in range(2):
            resp = await ac.post(
                ANSWERED_URL.format(sid=ctx["call_sid"]),
                headers={"Authorization": f"Bearer {_token_for(ctx['operator'])}"},
            )
            assert resp.status_code == 204

        assert await _members(db, ctx["conversation"].id) == [ctx["operator"].id]

    async def test_platform_inbox_admin_assigned(
        self, answered_client, db: AsyncSession
    ):
        """Platform-inbox calls (carrier_id IS NULL) credit a system admin who
        accepts them — there's no carrier membership to check."""
        ac = answered_client
        admin = await _make_user(
            db, email="admin@example.com", system_role=SystemRoleEnum.admin
        )
        inbox = await _make_inbox(db, carrier_id=None, inbox_type=UcInboxType.primary)
        contact = await _make_contact(db, carrier_id=None)
        conv = await _make_conversation(
            db, inbox_id=inbox.id, contact_id=contact.id, carrier_id=None
        )
        await _make_call_message(
            db,
            call_sid="CA-platform-001",
            carrier_id=None,
            inbox_id=inbox.id,
            conversation_id=conv.id,
            contact_id=contact.id,
        )

        resp = await ac.post(
            ANSWERED_URL.format(sid="CA-platform-001"),
            headers={"Authorization": f"Bearer {_token_for(admin)}"},
        )
        assert resp.status_code == 204
        assert await _members(db, conv.id) == [admin.id]

    async def test_platform_inbox_non_admin_is_noop(
        self, answered_client, db: AsyncSession
    ):
        """A non-admin can't be credited on a platform-inbox call — 204 no-op."""
        ac = answered_client
        regular = await _make_user(db, email="regular@example.com")
        inbox = await _make_inbox(db, carrier_id=None, inbox_type=UcInboxType.primary)
        contact = await _make_contact(db, carrier_id=None)
        conv = await _make_conversation(
            db, inbox_id=inbox.id, contact_id=contact.id, carrier_id=None
        )
        await _make_call_message(
            db,
            call_sid="CA-platform-002",
            carrier_id=None,
            inbox_id=inbox.id,
            conversation_id=conv.id,
            contact_id=contact.id,
        )

        resp = await ac.post(
            ANSWERED_URL.format(sid="CA-platform-002"),
            headers={"Authorization": f"Bearer {_token_for(regular)}"},
        )
        assert resp.status_code == 204
        assert await _members(db, conv.id) == []
