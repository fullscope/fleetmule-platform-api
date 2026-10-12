"""Web chat routes against a fake ``Molly`` (CS-22 host side).

The stream, its hooks and Stop belong to ``fleetmule_agents``; these tests pin
what the route adds: the 409 run claim, the 429 credit refusal, the rows the
recorder is asked to write, Stop, rename ownership and the tenant check that a
user removed from a carrier no longer reaches its conversations.
"""

from __future__ import annotations

import asyncio
import uuid
from types import SimpleNamespace
from unittest.mock import AsyncMock, MagicMock, patch

import pytest
from fleetmule_core.models.carrier import Carrier as Client
from fleetmule_core.models.carrier import UserClientMembership
from fleetmule_core.models.chat import ChatConversation, ChatMessage
from fleetmule_core.models.user import User
from fleetmule_core.models.user_carrier_role import UserCarrierRole
from fleetmule_core.rbac.carrier_role_service import auto_assign_carrier_owner
from httpx import AsyncClient
from sqlalchemy import delete
from sqlalchemy.ext.asyncio import AsyncSession

from src.routes import chat as chat_route

BASE = "/api/v1/chat/conversations"


class FakeStream:
    """Stands in for ``WebStream``: scripted frames, then the hooks."""

    def __init__(self, frames, *, before_turn, on_done, on_failed):
        self.headers = {"Cache-Control": "no-cache"}
        self.cancelled = False
        self._frames = frames
        self._before_turn = before_turn
        self._on_done = on_done
        self._on_failed = on_failed
        self._callbacks: list = []
        self._ended = False

    def add_done_callback(self, fn):
        self._callbacks.append(fn)

    def cancel(self) -> bool:
        if self._ended:
            return False
        self.cancelled = True
        return True

    async def __aiter__(self):
        try:
            await self._before_turn()
            for frame in self._frames:
                yield frame
            await self._on_done(SimpleNamespace(text="done"))
            yield 'data: {"type":"finish"}\n\n'
            yield "data: [DONE]\n\n"
        finally:
            self._ended = True
            for fn in self._callbacks:
                fn(None)


class FakeMolly:
    def __init__(self, *, frames=None, error=None):
        self.frames = frames or ['data: {"type":"text-delta","delta":"Hi"}\n\n']
        self.error = error
        self.streams: list[FakeStream] = []

    async def open_web_stream(self, request, *, on_done, on_failed, before_turn, **_):
        if self.error is not None:
            raise self.error
        stream = FakeStream(
            self.frames,
            before_turn=before_turn,
            on_done=on_done,
            on_failed=on_failed,
        )
        self.streams.append(stream)
        return stream


_TURN_SESSION: dict = {}


class FakeTurnDb:
    """The turn's own session, replaced by the test's (never closed)."""

    def __init__(self, conversation_id):
        self.session = _TURN_SESSION["db"]

    async def release_connection(self):
        return None

    async def settle(self):
        return None

    async def aclose(self):
        return None

    def close_soon(self):
        return None


@pytest.fixture
def fake_recorder():
    recorder = MagicMock()
    recorder.store_user_message = AsyncMock()
    recorder.on_done = AsyncMock()
    recorder.on_failed = AsyncMock()
    return recorder


@pytest.fixture
def web_chat(test_settings, db, fake_recorder):
    """Chat enabled, agents 'configured', turn plumbing faked."""
    import src.agents_setup

    test_settings.CHAT_ENABLED = True
    src.agents_setup._agents_configured = True
    _TURN_SESSION["db"] = db
    molly = FakeMolly()
    with (
        patch("src.services.chat.molly.get_molly", return_value=molly),
        patch("src.services.chat.turn_session.TurnDb", FakeTurnDb),
        patch(
            "src.services.chat.turn_recorder.TurnRecorder",
            return_value=fake_recorder,
        ),
        patch("src.routes.chat.persist_chat_file_offers", new=AsyncMock()),
        patch(
            "src.routes.chat._build_deps",
            new=AsyncMock(return_value=SimpleNamespace()),
        ),
    ):
        yield molly


async def _carrier(db: AsyncSession, user: User, usdot: str) -> Client:
    carrier = Client(
        name="Web Stream Carrier",
        usdot_number=usdot,
        driver_count=0,
        vehicle_count=0,
    )
    await carrier.save(db)
    await UserClientMembership(
        user_id=user.id, client_id=carrier.id, access_scope="full"
    ).save(db)
    await auto_assign_carrier_owner(db, user=user, carrier=carrier)
    return carrier


async def _conversation(
    db: AsyncSession, user: User, carrier_id: int | None = None
) -> ChatConversation:
    conv = ChatConversation(client_id=carrier_id, user_id=user.id, title="T")
    await conv.save(db)
    await ChatMessage(conversation_id=conv.id, role="user", content="hi").save(db)
    return conv


def _auth(token: str) -> dict[str, str]:
    return {"Authorization": f"Bearer {token}"}


def _idle_stream() -> FakeStream:
    return FakeStream(
        [], before_turn=AsyncMock(), on_done=AsyncMock(), on_failed=AsyncMock()
    )


class TestWebStream:
    async def test_stream_sends_frames_and_finish_and_records_rows(
        self, client: AsyncClient, db, admin_user, admin_token, web_chat, fake_recorder
    ):
        carrier = await _carrier(db, admin_user, "WS000001")
        conv = await _conversation(db, admin_user, carrier.id)

        resp = await client.post(
            f"{BASE}/{conv.id}/stream",
            json={"message": "Hello"},
            headers=_auth(admin_token),
        )

        assert resp.status_code == 200, resp.text
        assert resp.headers["content-type"].startswith("text/event-stream")
        assert '"text-delta"' in resp.text
        assert '"finish"' in resp.text
        assert resp.text.rstrip().endswith("[DONE]")
        fake_recorder.store_user_message.assert_awaited_once()
        assert fake_recorder.store_user_message.await_args.args[0] == "Hello"
        fake_recorder.on_done.assert_awaited_once()
        # The claim and the live-stream entry are gone once the turn ended.
        assert conv.id not in chat_route._live_streams
        again = await client.post(
            f"{BASE}/{conv.id}/stream",
            json={"message": "Again"},
            headers=_auth(admin_token),
        )
        assert again.status_code == 200

    async def test_busy_conversation_returns_409(
        self, client: AsyncClient, db, admin_user, admin_token, web_chat
    ):
        carrier = await _carrier(db, admin_user, "WS000002")
        conv = await _conversation(db, admin_user, carrier.id)
        claim = await chat_route._claim_conversation_run(conv.id)
        try:
            resp = await client.post(
                f"{BASE}/{conv.id}/stream",
                json={"message": "Hello"},
                headers=_auth(admin_token),
            )
        finally:
            claim.release()
            await asyncio.sleep(0)

        assert resp.status_code == 409
        assert "already streaming" in resp.json()["detail"]

    async def test_credit_limit_returns_429_and_writes_no_row(
        self, client: AsyncClient, db, admin_user, admin_token, web_chat, fake_recorder
    ):
        from fleetmule_agents import TurnFailedError

        carrier = await _carrier(db, admin_user, "WS000003")
        conv = await _conversation(db, admin_user, carrier.id)
        web_chat.error = TurnFailedError(SimpleNamespace(tag="credit_limit", detail=""))

        resp = await client.post(
            f"{BASE}/{conv.id}/stream",
            json={"message": "Hello"},
            headers=_auth(admin_token),
        )

        assert resp.status_code == 429
        fake_recorder.store_user_message.assert_not_awaited()
        fake_recorder.on_done.assert_not_awaited()


class TestStop:
    async def test_stop_cancels_the_live_turn(
        self, client: AsyncClient, db, admin_user, admin_token, web_chat
    ):
        carrier = await _carrier(db, admin_user, "WS000004")
        conv = await _conversation(db, admin_user, carrier.id)
        stream = _idle_stream()
        chat_route._live_streams[conv.id] = stream
        try:
            resp = await client.post(
                f"{BASE}/{conv.id}/stop", headers=_auth(admin_token)
            )
        finally:
            chat_route._live_streams.pop(conv.id, None)

        assert resp.status_code == 204
        assert stream.cancelled is True

    async def test_stop_with_no_running_turn_is_204(
        self, client: AsyncClient, db, admin_user, admin_token, web_chat
    ):
        carrier = await _carrier(db, admin_user, "WS000005")
        conv = await _conversation(db, admin_user, carrier.id)

        resp = await client.post(f"{BASE}/{conv.id}/stop", headers=_auth(admin_token))

        assert resp.status_code == 204

    async def test_stop_of_another_users_conversation_is_404(
        self,
        client: AsyncClient,
        db,
        admin_user,
        super_admin_user,
        admin_token,
        web_chat,
    ):
        conv = await _conversation(db, super_admin_user)
        stream = _idle_stream()
        chat_route._live_streams[conv.id] = stream
        try:
            resp = await client.post(
                f"{BASE}/{conv.id}/stop", headers=_auth(admin_token)
            )
        finally:
            chat_route._live_streams.pop(conv.id, None)

        assert resp.status_code == 404
        assert stream.cancelled is False


class TestRename:
    async def test_owner_renames_and_other_user_gets_404(
        self,
        client: AsyncClient,
        db,
        admin_user,
        super_admin_user,
        admin_token,
        super_admin_token,
        web_chat,
    ):
        conv = await _conversation(db, admin_user)

        other = await client.patch(
            f"{BASE}/{conv.id}",
            json={"title": "Hijacked"},
            headers=_auth(super_admin_token),
        )
        assert other.status_code == 404

        mine = await client.patch(
            f"{BASE}/{conv.id}", json={"title": "Mine"}, headers=_auth(admin_token)
        )
        assert mine.status_code == 200, mine.text
        assert mine.json()["title"] == "Mine"


class TestRevokedMember:
    async def test_removed_member_cannot_reach_the_carriers_conversation(
        self, client: AsyncClient, db, admin_user, admin_token, web_chat
    ):
        carrier = await _carrier(db, admin_user, "WS000006")
        conv = await _conversation(db, admin_user, carrier.id)
        headers = _auth(admin_token)

        assert (
            await client.get(f"{BASE}/{conv.id}", headers=headers)
        ).status_code == 200

        await db.exec(  # type: ignore[call-overload]
            delete(UserCarrierRole).where(
                UserCarrierRole.user_id == admin_user.id,
                UserCarrierRole.carrier_id == carrier.id,
            )
        )
        await db.flush()

        r = await client.get(f"{BASE}/{conv.id}", headers=headers)
        assert r.status_code == 404
        r = await client.get(f"{BASE}/{conv.id}/messages", headers=headers)
        assert r.status_code == 404
        r = await client.post(
            f"{BASE}/{conv.id}/stream", json={"message": "x"}, headers=headers
        )
        assert r.status_code == 404
        r = await client.post(f"{BASE}/{conv.id}/stop", headers=headers)
        assert r.status_code == 404


class TestTurnConnectionRelease:
    async def test_release_connection_commits_and_keeps_the_session_usable(self):
        from src.services.chat.turn_session import TurnDb

        turn_db = TurnDb("conv")
        session = MagicMock()
        session.commit = AsyncMock()
        session.close = AsyncMock()
        turn_db.session = session

        await turn_db.release_connection()

        session.commit.assert_awaited_once()
        session.close.assert_not_awaited()
        await turn_db.settle()
        session.close.assert_awaited_once()

    async def test_request_session_is_closed_before_the_stream_opens(
        self, client: AsyncClient, db, admin_user, admin_token, web_chat
    ):
        carrier = await _carrier(db, admin_user, "WS000007")
        conv = await _conversation(db, admin_user, carrier.id)
        closed_before_open = []
        original = web_chat.open_web_stream

        async def spy(*args, **kwargs):
            closed_before_open.append(close.await_count)
            return await original(*args, **kwargs)

        web_chat.open_web_stream = spy
        with patch.object(db, "close", new=(close := AsyncMock())):
            resp = await client.post(
                f"{BASE}/{conv.id}/stream",
                json={"message": "Hello"},
                headers=_auth(admin_token),
            )

        assert resp.status_code == 200
        assert closed_before_open == [1]


class FakeRedis:
    def __init__(self, *, down: bool = False):
        self.store: dict[str, str] = {}
        self.ttls: dict[str, int | None] = {}
        self.down = down

    async def set(self, key, value, ex=None, nx=False):
        if self.down:
            raise ConnectionError("redis down")
        self.store[key] = value
        self.ttls[key] = ex
        return True

    async def delete(self, key):
        if self.down:
            raise ConnectionError("redis down")
        return 1 if self.store.pop(key, None) is not None else 0


@pytest.fixture
def fake_redis(monkeypatch, test_settings):
    redis = FakeRedis()
    monkeypatch.setattr(test_settings, "REDIS_URL", "redis://fake", raising=False)
    monkeypatch.setattr(chat_route, "_claim_redis", lambda _url: redis)
    monkeypatch.setattr(chat_route, "_STOP_POLL_SECONDS", 0.01)
    return redis


class TestCrossProcessStop:
    async def test_stop_without_a_local_turn_leaves_a_short_lived_flag(
        self, client: AsyncClient, db, admin_user, admin_token, web_chat, fake_redis
    ):
        carrier = await _carrier(db, admin_user, "WS000008")
        conv = await _conversation(db, admin_user, carrier.id)

        resp = await client.post(f"{BASE}/{conv.id}/stop", headers=_auth(admin_token))

        assert resp.status_code == 204
        key = f"chat:stop:{conv.id}"
        assert fake_redis.store[key] == "1"
        assert fake_redis.ttls[key] == chat_route._STOP_KEY_TTL_SECONDS

    async def test_a_local_turn_is_cancelled_without_touching_redis(
        self, client: AsyncClient, db, admin_user, admin_token, web_chat, fake_redis
    ):
        carrier = await _carrier(db, admin_user, "WS000009")
        conv = await _conversation(db, admin_user, carrier.id)
        stream = _idle_stream()
        chat_route._live_streams[conv.id] = stream
        try:
            resp = await client.post(
                f"{BASE}/{conv.id}/stop", headers=_auth(admin_token)
            )
        finally:
            chat_route._live_streams.pop(conv.id, None)

        assert resp.status_code == 204
        assert stream.cancelled is True
        assert fake_redis.store == {}

    async def test_owner_task_cancels_its_stream_when_the_flag_appears(
        self, fake_redis
    ):
        conv_id = uuid.uuid4()
        stream = _idle_stream()
        watcher = chat_route._start_stop_watcher(conv_id, stream)
        await asyncio.sleep(0.05)
        assert stream.cancelled is False

        fake_redis.store[f"chat:stop:{conv_id}"] = "1"
        await asyncio.wait_for(watcher, timeout=2)

        assert stream.cancelled is True
        assert fake_redis.store == {}

    async def test_a_stale_flag_does_not_stop_a_new_turn(self, fake_redis):
        conv_id = uuid.uuid4()
        fake_redis.store[f"chat:stop:{conv_id}"] = "1"
        stream = _idle_stream()
        watcher = chat_route._start_stop_watcher(conv_id, stream)
        await asyncio.sleep(0.05)
        watcher.cancel()

        assert stream.cancelled is False

    async def test_redis_down_keeps_the_local_behaviour(
        self, client: AsyncClient, db, admin_user, admin_token, web_chat, fake_redis
    ):
        fake_redis.down = True
        carrier = await _carrier(db, admin_user, "WS000010")
        conv = await _conversation(db, admin_user, carrier.id)

        resp = await client.post(f"{BASE}/{conv.id}/stop", headers=_auth(admin_token))

        assert resp.status_code == 204
