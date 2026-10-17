"""Integration tests for the call-summary "action executed" endpoint.

Endpoint covered:
  POST /api/v1/unifiedchat/voice/calls/{call_sid}/summary/actions/{action_id}/executed

The frontend's call-summary modal POSTs the real domain action (create task,
update candidate, etc.) to its own endpoint, then calls this route to stamp the
matching suggested-action as executed on the persisted summary so the UI badges
it done and other operators see the change live via MESSAGE_UPDATED. These tests
cover the auth/tenant branches, the action-lookup + already-executed guards, the
content_attributes mutation that's persisted, and the live-update dispatch.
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
from src.db.models import UcContact
from src.main import app

EXECUTED_URL = (
    "/api/v1/unifiedchat/voice/calls/{sid}/summary/actions/{action_id}/executed"
)


# ---------------------------------------------------------------------------
# Helpers
# ---------------------------------------------------------------------------


async def _make_carrier(db: AsyncSession, *, usdot: str) -> Client:
    carrier = Client(
        name="Summary Action Carrier",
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
        first_name="Summary",
        last_name="Action",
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
    inbox = UcInbox(name="Summary Inbox", type=inbox_type, carrier_id=carrier_id)
    await inbox.save(db)
    return inbox


async def _make_contact(
    db: AsyncSession, *, carrier_id: int | None = None
) -> UcContact:
    contact = UcContact(
        name="Summary Caller",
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


async def _make_summary_call_message(
    db: AsyncSession,
    *,
    call_sid: str,
    carrier_id: int | None,
    inbox_id: int,
    conversation_id: int,
    contact_id: int,
    suggested_actions: list[dict],
) -> UcMessage:
    """Persist a voice-call message carrying a generated summary with
    suggested actions, the shape the summary pipeline writes."""
    msg = UcMessage(
        conversation_id=conversation_id,
        inbox_id=inbox_id,
        carrier_id=carrier_id,
        content="Incoming call from +15551234567",
        contact_id=contact_id,
        source_id=call_sid,
        sender_name="Summary Caller",
        message_type=MessageType.incoming,
        content_type=ContentType.voice_call,
        channel_type=ChannelType.phone_call,
        status=MessageStatus.pending,
        content_attributes={
            "data": {
                "call_sid": call_sid,
                "call_direction": "inbound",
                "summary": {
                    "status": "ready",
                    "suggested_actions": suggested_actions,
                },
            }
        },
    )
    await msg.save(db)
    return msg


async def _reload_actions(db: AsyncSession, call_sid: str) -> list[dict]:
    """Read the persisted suggested_actions back from the DB. Expire first so
    we read what the endpoint committed, not the shared in-session instance."""
    db.expire_all()
    result = await db.exec(select(UcMessage).where(UcMessage.source_id == call_sid))
    msg = result.first()
    return (
        ((msg.content_attributes or {}).get("data") or {}).get("summary") or {}
    ).get("suggested_actions") or []


# ---------------------------------------------------------------------------
# Fixtures
# ---------------------------------------------------------------------------


@pytest_asyncio.fixture
async def summary_setup(db: AsyncSession):
    """A carrier with one operator member, an inbox, a conversation, and an
    inbound call message whose summary has one un-executed suggested action."""
    from fleetmule_core.rbac.carrier_role_service import auto_assign_carrier_owner

    carrier = await _make_carrier(db, usdot="7777771")
    operator = await _make_user(db, email="sumop@example.com")
    await auto_assign_carrier_owner(db, user=operator, carrier=carrier)

    inbox = await _make_inbox(db, carrier_id=carrier.id)
    contact = await _make_contact(db, carrier_id=carrier.id)
    conversation = await _make_conversation(
        db, inbox_id=inbox.id, contact_id=contact.id, carrier_id=carrier.id
    )
    call_sid = "CA-summary-action-001"
    message = await _make_summary_call_message(
        db,
        call_sid=call_sid,
        carrier_id=carrier.id,
        inbox_id=inbox.id,
        conversation_id=conversation.id,
        contact_id=contact.id,
        suggested_actions=[
            {"id": "act-1", "code": "create_task", "label": "Create a follow-up"},
            {"id": "act-2", "code": "update_candidate", "label": "Update candidate"},
        ],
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
async def summary_client(db: AsyncSession):
    """AsyncClient with UC + main DB sessions bound to the test session and a
    stub Redis / dispatcher. The dispatcher captures MESSAGE_UPDATED calls."""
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
        ac._fake_dispatcher = fake_dispatcher  # type: ignore[attr-defined]
        yield ac

    app.dependency_overrides.clear()


# ---------------------------------------------------------------------------
# POST /calls/{call_sid}/summary/actions/{action_id}/executed
# ---------------------------------------------------------------------------


class TestMarkCallSummaryActionExecuted:
    async def test_marks_action_executed_and_persists(
        self, summary_client, summary_setup, db: AsyncSession
    ):
        """Stamping an action records executed_at + executed_by_user_id +
        executed_resource_ref, persists it, and broadcasts MESSAGE_UPDATED."""
        ac = summary_client
        ctx = summary_setup
        ref = {"type": "task", "id": 4242}

        resp = await ac.post(
            EXECUTED_URL.format(sid=ctx["call_sid"], action_id="act-1"),
            headers={"Authorization": f"Bearer {_token_for(ctx['operator'])}"},
            json={"resource_ref": ref},
        )
        assert resp.status_code == 200
        action = resp.json()["action"]
        assert action["id"] == "act-1"
        assert action["executed_at"] is not None
        assert action["executed_by_user_id"] == ctx["operator"].id
        assert action["executed_resource_ref"] == ref

        # Persisted to the DB, and only the targeted action is stamped.
        actions = await _reload_actions(db, ctx["call_sid"])
        by_id = {a["id"]: a for a in actions}
        assert by_id["act-1"]["executed_at"] is not None
        assert by_id["act-2"].get("executed_at") is None

        # Live update broadcast so other operators' modals refresh.
        ac._fake_dispatcher.dispatch.assert_awaited_once()

    async def test_resource_ref_optional(
        self, summary_client, summary_setup, db: AsyncSession
    ):
        """The body is optional — omitting resource_ref still stamps the action
        (executed_resource_ref is null)."""
        ac = summary_client
        ctx = summary_setup

        resp = await ac.post(
            EXECUTED_URL.format(sid=ctx["call_sid"], action_id="act-1"),
            headers={"Authorization": f"Bearer {_token_for(ctx['operator'])}"},
            json={},
        )
        assert resp.status_code == 200
        assert resp.json()["action"]["executed_resource_ref"] is None

    async def test_unknown_call_sid_returns_404(self, summary_client, summary_setup):
        ac = summary_client
        ctx = summary_setup
        resp = await ac.post(
            EXECUTED_URL.format(sid="CA-nope", action_id="act-1"),
            headers={"Authorization": f"Bearer {_token_for(ctx['operator'])}"},
            json={},
        )
        assert resp.status_code == 404

    async def test_unknown_action_id_returns_404(self, summary_client, summary_setup):
        """A valid call but an action_id not in suggested_actions → 404."""
        ac = summary_client
        ctx = summary_setup
        resp = await ac.post(
            EXECUTED_URL.format(sid=ctx["call_sid"], action_id="act-missing"),
            headers={"Authorization": f"Bearer {_token_for(ctx['operator'])}"},
            json={},
        )
        assert resp.status_code == 404

    async def test_non_member_returns_404(
        self, summary_client, summary_setup, db: AsyncSession
    ):
        """A user with no role in the call's carrier can't see it — 404 (not
        403) to avoid leaking call_sid existence."""
        ac = summary_client
        ctx = summary_setup
        outsider = await _make_user(db, email="sumoutsider@example.com")
        resp = await ac.post(
            EXECUTED_URL.format(sid=ctx["call_sid"], action_id="act-1"),
            headers={"Authorization": f"Bearer {_token_for(outsider)}"},
            json={},
        )
        assert resp.status_code == 404

    async def test_already_executed_returns_409(
        self, summary_client, summary_setup, db: AsyncSession
    ):
        """A second execute on the same action → 409, and the first stamp is
        left untouched."""
        ac = summary_client
        ctx = summary_setup
        headers = {"Authorization": f"Bearer {_token_for(ctx['operator'])}"}

        first = await ac.post(
            EXECUTED_URL.format(sid=ctx["call_sid"], action_id="act-1"),
            headers=headers,
            json={"resource_ref": {"type": "task", "id": 1}},
        )
        assert first.status_code == 200
        first_stamp = first.json()["action"]["executed_at"]

        second = await ac.post(
            EXECUTED_URL.format(sid=ctx["call_sid"], action_id="act-1"),
            headers=headers,
            json={"resource_ref": {"type": "task", "id": 2}},
        )
        assert second.status_code == 409

        actions = await _reload_actions(db, ctx["call_sid"])
        act1 = next(a for a in actions if a["id"] == "act-1")
        assert act1["executed_at"] == first_stamp
        assert act1["executed_resource_ref"] == {"type": "task", "id": 1}

    async def test_requires_auth(self, summary_client, summary_setup):
        ac = summary_client
        ctx = summary_setup
        resp = await ac.post(
            EXECUTED_URL.format(sid=ctx["call_sid"], action_id="act-1"),
            json={},
        )
        assert resp.status_code == 401

    async def test_platform_inbox_admin_can_execute(
        self, summary_client, db: AsyncSession
    ):
        """Platform-inbox calls (carrier_id IS NULL) let a system admin stamp
        actions — there's no carrier membership to check."""
        from fleetmule_core.models.user import SystemRoleEnum

        ac = summary_client
        admin = await _make_user(
            db, email="sumadmin@example.com", system_role=SystemRoleEnum.admin
        )
        inbox = await _make_inbox(db, carrier_id=None, inbox_type=UcInboxType.primary)
        contact = await _make_contact(db, carrier_id=None)
        conv = await _make_conversation(
            db, inbox_id=inbox.id, contact_id=contact.id, carrier_id=None
        )
        await _make_summary_call_message(
            db,
            call_sid="CA-summary-platform-001",
            carrier_id=None,
            inbox_id=inbox.id,
            conversation_id=conv.id,
            contact_id=contact.id,
            suggested_actions=[{"id": "act-1", "code": "create_task"}],
        )

        resp = await ac.post(
            EXECUTED_URL.format(sid="CA-summary-platform-001", action_id="act-1"),
            headers={"Authorization": f"Bearer {_token_for(admin)}"},
            json={},
        )
        assert resp.status_code == 200
        assert resp.json()["action"]["executed_by_user_id"] == admin.id

    async def test_platform_inbox_non_admin_returns_404(
        self, summary_client, db: AsyncSession
    ):
        """A non-admin can't reach a platform-inbox call's actions → 404."""
        ac = summary_client
        regular = await _make_user(db, email="sumregular@example.com")
        inbox = await _make_inbox(db, carrier_id=None, inbox_type=UcInboxType.primary)
        contact = await _make_contact(db, carrier_id=None)
        conv = await _make_conversation(
            db, inbox_id=inbox.id, contact_id=contact.id, carrier_id=None
        )
        await _make_summary_call_message(
            db,
            call_sid="CA-summary-platform-002",
            carrier_id=None,
            inbox_id=inbox.id,
            conversation_id=conv.id,
            contact_id=contact.id,
            suggested_actions=[{"id": "act-1", "code": "create_task"}],
        )

        resp = await ac.post(
            EXECUTED_URL.format(sid="CA-summary-platform-002", action_id="act-1"),
            headers={"Authorization": f"Bearer {_token_for(regular)}"},
            json={},
        )
        assert resp.status_code == 404
