"""Integration tests for the in-call switch endpoints.

Endpoints covered:
  GET  /api/v1/unifiedchat/voice/calls/{call_sid}/switch-candidates
  POST /api/v1/unifiedchat/voice/calls/{call_sid}/switch

The Twilio REST client is stubbed — these tests verify the load + auth +
state machine + dispatch logic, not Twilio's TwiML round trip.
"""

from __future__ import annotations

from datetime import timedelta
from unittest.mock import AsyncMock, MagicMock

import pytest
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

CANDIDATES_URL = "/api/v1/unifiedchat/voice/calls/{sid}/switch-candidates"
SWITCH_URL = "/api/v1/unifiedchat/voice/calls/{sid}/switch"


# ---------------------------------------------------------------------------
# Helpers
# ---------------------------------------------------------------------------


async def _make_carrier(db: AsyncSession, *, usdot: str) -> Client:
    carrier = Client(
        name="Switch Carrier",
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
        first_name="Switch",
        last_name="Test",
        hashed_password=get_password_hash("password123"),
        role=system_role,
        is_active=True,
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
    carrier_id: int | None = None,
    inbox_type: UcInboxType = UcInboxType.custom,
) -> UcInbox:
    inbox = UcInbox(
        name="Switch Inbox",
        type=inbox_type,
        carrier_id=carrier_id,
    )
    await inbox.save(db)
    return inbox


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


async def _make_contact(
    db: AsyncSession, *, carrier_id: int | None = None
) -> UcContact:
    contact = UcContact(
        name="Switch Caller",
        phone_number="+15551234567",
        carrier_id=carrier_id,
        is_guest=True,
        is_blocked=False,
    )
    await contact.save(db)
    return contact


async def _make_inbound_call_message(
    db: AsyncSession,
    *,
    call_sid: str,
    carrier_id: int | None,
    inbox_id: int,
    conversation_id: int,
    contact_id: int,
    status: str = "in-progress",
) -> UcMessage:
    """Mimic what CallIncomingService + CallStatusService would have
    persisted for an inbound call that's currently in progress."""
    msg = UcMessage(
        conversation_id=conversation_id,
        inbox_id=inbox_id,
        carrier_id=carrier_id,
        content="Incoming call from +15551234567",
        contact_id=contact_id,
        source_id=call_sid,
        sender_name="Switch Caller",
        message_type=MessageType.incoming,
        content_type=ContentType.voice_call,
        channel_type=ChannelType.phone_call,
        status=MessageStatus.pending,
        content_attributes={
            "data": {
                "call_sid": call_sid,
                "status": status,
                "call_direction": "inbound",
                "from": "+15551234567",
                "to": "+15559876543",
            }
        },
    )
    await msg.save(db)
    return msg


# ---------------------------------------------------------------------------
# Fixtures
# ---------------------------------------------------------------------------


@pytest_asyncio.fixture
async def switch_setup(db: AsyncSession):
    """Build a carrier with two members in an inbox, plus an in-progress
    inbound call from the first member. Returns a dict the tests can
    pull pieces from.
    """
    from fleetmule_core.rbac.carrier_role_service import auto_assign_carrier_owner

    carrier = await _make_carrier(db, usdot="7777771")
    operator_a = await _make_user(db, email="a@example.com")
    operator_b = await _make_user(db, email="b@example.com")
    await auto_assign_carrier_owner(db, user=operator_a, carrier=carrier)
    await auto_assign_carrier_owner(db, user=operator_b, carrier=carrier)

    inbox = await _make_inbox(db, carrier_id=carrier.id)
    contact = await _make_contact(db, carrier_id=carrier.id)
    conversation = await _make_conversation(
        db, inbox_id=inbox.id, contact_id=contact.id, carrier_id=carrier.id
    )
    call_sid = "CA-switch-test-001"
    message = await _make_inbound_call_message(
        db,
        call_sid=call_sid,
        carrier_id=carrier.id,
        inbox_id=inbox.id,
        conversation_id=conversation.id,
        contact_id=contact.id,
    )

    return {
        "carrier": carrier,
        "operator_a": operator_a,
        "operator_b": operator_b,
        "inbox": inbox,
        "conversation": conversation,
        "call_sid": call_sid,
        "message": message,
    }


@pytest_asyncio.fixture
async def switch_client(db: AsyncSession):
    """AsyncClient with the UC DB session overridden to the test session,
    plus stub overrides for Redis and the event dispatcher so the tests
    don't need a running Redis or a real listener registry.
    """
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
        yield ac, fake_dispatcher

    app.dependency_overrides.clear()


# ---------------------------------------------------------------------------
# GET /switch-candidates
# ---------------------------------------------------------------------------


class TestSwitchCandidates:
    async def test_returns_count_excluding_caller(
        self,
        switch_client,
        switch_setup,
        monkeypatch,
    ):
        ac, _ = switch_client
        ctx = switch_setup
        inbox_id = ctx["inbox"].id
        user_b_id = ctx["operator_b"].id

        async def fake_online(_redis):
            return [
                f"operator-{ctx['operator_a'].id}-{inbox_id}-aa",
                f"operator-{user_b_id}-{inbox_id}-bb",
            ]

        async def fake_busy(_redis):
            return set()

        monkeypatch.setattr(
            "src.api.v1.endpoints.uc_twilio_voice.get_online_operators",
            fake_online,
        )
        monkeypatch.setattr(
            "src.api.v1.endpoints.uc_twilio_voice.get_busy_user_ids",
            fake_busy,
        )

        resp = await ac.get(
            CANDIDATES_URL.format(sid=ctx["call_sid"]),
            headers={"Authorization": f"Bearer {_token_for(ctx['operator_a'])}"},
        )
        assert resp.status_code == 200
        body = resp.json()
        assert body["call_sid"] == ctx["call_sid"]
        assert body["count"] == 1

    async def test_unknown_call_sid_returns_404(self, switch_client, switch_setup):
        ac, _ = switch_client
        ctx = switch_setup
        resp = await ac.get(
            CANDIDATES_URL.format(sid="CA-does-not-exist"),
            headers={"Authorization": f"Bearer {_token_for(ctx['operator_a'])}"},
        )
        assert resp.status_code == 404

    async def test_requires_auth(self, switch_client, switch_setup):
        ac, _ = switch_client
        ctx = switch_setup
        resp = await ac.get(CANDIDATES_URL.format(sid=ctx["call_sid"]))
        assert resp.status_code == 401

    async def test_returns_count_when_status_still_ringing(
        self,
        switch_client,
        switch_setup,
        db: AsyncSession,
        monkeypatch,
    ):
        """The GET endpoint must NOT require ``status == in-progress``.

        Twilio's status callback fires asynchronously through Celery, so
        the stored ``data.status`` lags the SDK-side "accept" event by
        1-2 s. If the GET were strict about state, the modal would
        receive a 0 count on the first fetch (fired right after the
        user clicks Answer) and the Switch button would never show.
        """
        ac, _ = switch_client
        ctx = switch_setup
        inbox_id = ctx["inbox"].id

        attrs = dict(ctx["message"].content_attributes or {})
        data = dict(attrs.get("data") or {})
        data["status"] = "ringing"
        attrs["data"] = data
        ctx["message"].content_attributes = attrs
        from sqlalchemy.orm.attributes import flag_modified

        flag_modified(ctx["message"], "content_attributes")
        await ctx["message"].save(db)

        async def fake_online(_redis):
            return [
                f"operator-{ctx['operator_a'].id}-{inbox_id}-aa",
                f"operator-{ctx['operator_b'].id}-{inbox_id}-bb",
            ]

        async def fake_busy(_redis):
            return set()

        monkeypatch.setattr(
            "src.api.v1.endpoints.uc_twilio_voice.get_online_operators",
            fake_online,
        )
        monkeypatch.setattr(
            "src.api.v1.endpoints.uc_twilio_voice.get_busy_user_ids",
            fake_busy,
        )

        resp = await ac.get(
            CANDIDATES_URL.format(sid=ctx["call_sid"]),
            headers={"Authorization": f"Bearer {_token_for(ctx['operator_a'])}"},
        )
        assert resp.status_code == 200
        assert resp.json()["count"] == 1

    async def test_returns_409_when_call_already_ended(
        self,
        switch_client,
        switch_setup,
        db: AsyncSession,
    ):
        """Terminal states (completed / failed / busy / canceled /
        no-answer) still return 409 — there's no call to switch."""
        ac, _ = switch_client
        ctx = switch_setup

        attrs = dict(ctx["message"].content_attributes or {})
        data = dict(attrs.get("data") or {})
        data["status"] = "completed"
        attrs["data"] = data
        ctx["message"].content_attributes = attrs
        from sqlalchemy.orm.attributes import flag_modified

        flag_modified(ctx["message"], "content_attributes")
        await ctx["message"].save(db)

        resp = await ac.get(
            CANDIDATES_URL.format(sid=ctx["call_sid"]),
            headers={"Authorization": f"Bearer {_token_for(ctx['operator_a'])}"},
        )
        assert resp.status_code == 409


# ---------------------------------------------------------------------------
# POST /switch
# ---------------------------------------------------------------------------


class TestSwitchCall:
    async def test_switch_redirects_to_other_operators(
        self,
        switch_client,
        switch_setup,
        db: AsyncSession,
        monkeypatch,
    ):
        """Happy path — operator A switches; backend builds the redirect
        TwiML, calls Twilio's calls(sid).update(), stamps the message,
        and dispatches CALL_STATUS_UPDATED carrying switched_by_user_id."""
        ac, dispatcher = switch_client
        ctx = switch_setup
        inbox_id = ctx["inbox"].id
        user_a_id = ctx["operator_a"].id
        user_b_id = ctx["operator_b"].id

        async def fake_online(_redis):
            return [
                f"operator-{user_a_id}-{inbox_id}-aa",
                f"operator-{user_b_id}-{inbox_id}-bb",
            ]

        async def fake_busy(_redis):
            # Operator A is busy because they're bridged into the leg
            # we're about to redirect. Operator B is free.
            return {user_a_id}

        monkeypatch.setattr(
            "src.api.v1.endpoints.uc_twilio_voice.get_online_operators",
            fake_online,
        )
        monkeypatch.setattr(
            "src.api.v1.endpoints.uc_twilio_voice.get_busy_user_ids",
            fake_busy,
        )

        # Stub the Twilio REST client so we don't hit the network.
        twilio_calls_mock = MagicMock()
        twilio_calls_mock.update = MagicMock(return_value=MagicMock())
        twilio_client_mock = MagicMock()
        twilio_client_mock.calls = MagicMock(return_value=twilio_calls_mock)

        def fake_build_client(_inbox):
            return twilio_client_mock

        monkeypatch.setattr(
            "src.api.v1.endpoints.uc_twilio_voice.build_twilio_client_for_inbox",
            fake_build_client,
        )

        resp = await ac.post(
            SWITCH_URL.format(sid=ctx["call_sid"]),
            headers={"Authorization": f"Bearer {_token_for(ctx['operator_a'])}"},
        )
        assert resp.status_code == 200, resp.text
        body = resp.json()
        assert body["ok"] is True
        assert body["call_sid"] == ctx["call_sid"]
        assert body["fanout_size"] == 1

        # Twilio call.update was invoked with TwiML that dials operator B.
        twilio_client_mock.calls.assert_called_once_with(ctx["call_sid"])
        update_kwargs = twilio_calls_mock.update.call_args.kwargs
        assert "twiml" in update_kwargs
        twiml_str = update_kwargs["twiml"]
        assert f"operator-{user_b_id}-{inbox_id}-bb" in twiml_str
        assert f"operator-{user_a_id}" not in twiml_str

        # Message audit trail was stamped.
        await db.refresh(ctx["message"])
        data = (ctx["message"].content_attributes or {}).get("data") or {}
        assert data["switched_by_user_id"] == user_a_id
        assert "switched_at" in data
        assert data["status"] == "ringing"
        history = data.get("switch_history") or []
        assert len(history) == 1
        assert history[0]["from_user_id"] == user_a_id
        assert history[0]["fanout_size"] == 1

        # CALL_STATUS_UPDATED was dispatched with switched_by_user_id so the
        # initiating operator's modal can distinguish this re-ring from a
        # fresh inbound call.
        assert dispatcher.dispatch.await_count >= 1
        dispatched_events = [c.args[1] for c in dispatcher.dispatch.await_args_list]
        ringing_events = [
            e
            for e in dispatched_events
            if e.get("call_status") == "ringing"
            and e.get("call_sid") == ctx["call_sid"]
        ]
        assert ringing_events, "expected a ringing CALL_STATUS_UPDATED dispatch"
        assert ringing_events[0]["switched_by_user_id"] == user_a_id

    async def test_switch_returns_409_when_no_other_operators(
        self,
        switch_client,
        switch_setup,
        monkeypatch,
    ):
        """If the requester is the only online operator, there's nothing
        to switch to — 409 keeps them in the bridge rather than dropping
        a call on the floor."""
        ac, _ = switch_client
        ctx = switch_setup
        inbox_id = ctx["inbox"].id
        user_a_id = ctx["operator_a"].id

        async def fake_online(_redis):
            return [f"operator-{user_a_id}-{inbox_id}-aa"]

        async def fake_busy(_redis):
            return set()

        monkeypatch.setattr(
            "src.api.v1.endpoints.uc_twilio_voice.get_online_operators",
            fake_online,
        )
        monkeypatch.setattr(
            "src.api.v1.endpoints.uc_twilio_voice.get_busy_user_ids",
            fake_busy,
        )

        resp = await ac.post(
            SWITCH_URL.format(sid=ctx["call_sid"]),
            headers={"Authorization": f"Bearer {_token_for(ctx['operator_a'])}"},
        )
        assert resp.status_code == 409
        assert "available" in resp.json()["detail"].lower()

    async def test_switch_works_when_status_still_ringing(
        self,
        switch_client,
        switch_setup,
        db: AsyncSession,
        monkeypatch,
    ):
        """Twilio's CallStatus webhook → Celery → DB pipeline lags the
        SDK-side accept by 1-2 s. We must not reject the switch just
        because the stored ``data.status`` hasn't caught up — the call
        is bridged on Twilio's side and ``Calls.update()`` will succeed
        regardless.
        """
        ac, _ = switch_client
        ctx = switch_setup
        inbox_id = ctx["inbox"].id
        attrs = dict(ctx["message"].content_attributes or {})
        data = dict(attrs.get("data") or {})
        data["status"] = "ringing"
        attrs["data"] = data
        ctx["message"].content_attributes = attrs
        from sqlalchemy.orm.attributes import flag_modified

        flag_modified(ctx["message"], "content_attributes")
        await ctx["message"].save(db)

        async def fake_online(_redis):
            return [
                f"operator-{ctx['operator_a'].id}-{inbox_id}-aa",
                f"operator-{ctx['operator_b'].id}-{inbox_id}-bb",
            ]

        async def fake_busy(_redis):
            return {ctx["operator_a"].id}

        monkeypatch.setattr(
            "src.api.v1.endpoints.uc_twilio_voice.get_online_operators",
            fake_online,
        )
        monkeypatch.setattr(
            "src.api.v1.endpoints.uc_twilio_voice.get_busy_user_ids",
            fake_busy,
        )

        twilio_calls_mock = MagicMock()
        twilio_calls_mock.update = MagicMock(return_value=MagicMock())
        twilio_client_mock = MagicMock()
        twilio_client_mock.calls = MagicMock(return_value=twilio_calls_mock)
        monkeypatch.setattr(
            "src.api.v1.endpoints.uc_twilio_voice.build_twilio_client_for_inbox",
            lambda _i: twilio_client_mock,
        )

        resp = await ac.post(
            SWITCH_URL.format(sid=ctx["call_sid"]),
            headers={"Authorization": f"Bearer {_token_for(ctx['operator_a'])}"},
        )
        assert resp.status_code == 200, resp.text
        assert resp.json()["ok"] is True

    async def test_switch_returns_409_when_call_already_ended(
        self,
        switch_client,
        switch_setup,
        db: AsyncSession,
    ):
        """Terminal states still 409 — there's no live call to redirect."""
        ac, _ = switch_client
        ctx = switch_setup
        attrs = dict(ctx["message"].content_attributes or {})
        data = dict(attrs.get("data") or {})
        data["status"] = "completed"
        attrs["data"] = data
        ctx["message"].content_attributes = attrs
        from sqlalchemy.orm.attributes import flag_modified

        flag_modified(ctx["message"], "content_attributes")
        await ctx["message"].save(db)

        resp = await ac.post(
            SWITCH_URL.format(sid=ctx["call_sid"]),
            headers={"Authorization": f"Bearer {_token_for(ctx['operator_a'])}"},
        )
        assert resp.status_code == 409
        assert "ended" in resp.json()["detail"].lower()

    async def test_switch_returns_409_for_outbound_call(
        self,
        switch_client,
        switch_setup,
        db: AsyncSession,
    ):
        """Outbound calls don't have a multi-user audience — switch is
        a no-op concept."""
        ac, _ = switch_client
        ctx = switch_setup
        attrs = dict(ctx["message"].content_attributes or {})
        data = dict(attrs.get("data") or {})
        data["call_direction"] = "outbound"
        attrs["data"] = data
        ctx["message"].content_attributes = attrs
        from sqlalchemy.orm.attributes import flag_modified

        flag_modified(ctx["message"], "content_attributes")
        await ctx["message"].save(db)

        resp = await ac.post(
            SWITCH_URL.format(sid=ctx["call_sid"]),
            headers={"Authorization": f"Bearer {_token_for(ctx['operator_a'])}"},
        )
        assert resp.status_code == 409
        assert "inbound" in resp.json()["detail"].lower()

    async def test_switch_returns_404_for_unauthorized_carrier_user(
        self,
        switch_client,
        switch_setup,
        db: AsyncSession,
    ):
        """A user who doesn't hold a role in the call's carrier can't see
        the call at all — same 404 we return for an unknown CallSid (no
        information leak between tenants)."""
        ac, _ = switch_client
        ctx = switch_setup
        outsider = await _make_user(db, email="outsider@example.com")

        resp = await ac.post(
            SWITCH_URL.format(sid=ctx["call_sid"]),
            headers={"Authorization": f"Bearer {_token_for(outsider)}"},
        )
        assert resp.status_code == 404

    @pytest.mark.asyncio
    async def test_switch_returns_502_when_twilio_fails(
        self,
        switch_client,
        switch_setup,
        monkeypatch,
    ):
        """A Twilio failure surfaces as 502 — local DB state is *not*
        mutated so the operator can safely retry."""
        ac, _ = switch_client
        ctx = switch_setup
        inbox_id = ctx["inbox"].id

        async def fake_online(_redis):
            return [
                f"operator-{ctx['operator_a'].id}-{inbox_id}-aa",
                f"operator-{ctx['operator_b'].id}-{inbox_id}-bb",
            ]

        async def fake_busy(_redis):
            return set()

        monkeypatch.setattr(
            "src.api.v1.endpoints.uc_twilio_voice.get_online_operators",
            fake_online,
        )
        monkeypatch.setattr(
            "src.api.v1.endpoints.uc_twilio_voice.get_busy_user_ids",
            fake_busy,
        )

        twilio_calls_mock = MagicMock()
        twilio_calls_mock.update = MagicMock(side_effect=RuntimeError("twilio is down"))
        twilio_client_mock = MagicMock()
        twilio_client_mock.calls = MagicMock(return_value=twilio_calls_mock)

        monkeypatch.setattr(
            "src.api.v1.endpoints.uc_twilio_voice.build_twilio_client_for_inbox",
            lambda _i: twilio_client_mock,
        )

        resp = await ac.post(
            SWITCH_URL.format(sid=ctx["call_sid"]),
            headers={"Authorization": f"Bearer {_token_for(ctx['operator_a'])}"},
        )
        assert resp.status_code == 502
