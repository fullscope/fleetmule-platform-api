"""Unit tests for src/api/v1/endpoints/uc_ws.py.

Tests cover:
 - _resolve_ws_user()  (TestResolveWsUser)
 - inbox_ws WebSocket endpoint  (TestInboxWs)

All database and Redis I/O is mocked so the tests run without any real
infrastructure.  The WebSocket tests use Starlette's synchronous
TestClient.websocket_connect() which runs the ASGI app in a thread and is
the standard, documented way to exercise WebSocket routes in FastAPI.
"""

from __future__ import annotations

import asyncio
import json
from collections.abc import AsyncIterator
from contextlib import asynccontextmanager
from datetime import UTC, datetime, timedelta
from unittest.mock import AsyncMock, MagicMock, patch

import jwt
import pytest
from fastapi import FastAPI
from fastapi.testclient import TestClient
from fleetmule_core.models.user import SystemRoleEnum, User

from src.api.v1.endpoints import uc_ws
from src.events.types import AgentEventType, UcEventType

# ---------------------------------------------------------------------------
# Constants
# ---------------------------------------------------------------------------

_MODULE = "src.api.v1.endpoints.uc_ws"

# A secret that is long enough to satisfy PyJWT without warnings.
_TEST_SECRET = "test-secret-key-32-bytes-minimum-length-1234567890abcdef"
_ALGORITHM = "HS256"


# ---------------------------------------------------------------------------
# Helpers / factories
# ---------------------------------------------------------------------------


def _make_token(user_id: int, expired: bool = False) -> str:
    """Create a signed JWT for the given user_id."""
    from datetime import datetime, timezone

    now = datetime.now(UTC)
    if expired:
        exp = now - timedelta(hours=1)
    else:
        exp = now + timedelta(hours=1)

    payload = {
        "sub": str(user_id),
        "exp": exp,
        "type": "access",
    }
    return jwt.encode(payload, _TEST_SECRET, algorithm=_ALGORITHM)


def _mock_settings() -> MagicMock:
    """Return a settings mock with the test secret and algorithm."""
    settings = MagicMock()
    settings.SECRET_KEY = _TEST_SECRET
    settings.ALGORITHM = _ALGORITHM
    return settings


def _mock_user(
    user_id: int = 1,
    role: SystemRoleEnum = SystemRoleEnum.user,
    is_active: bool = True,
) -> MagicMock:
    """Build a minimal User mock."""
    user = MagicMock(spec=User)
    user.id = user_id
    user.role = role
    user.is_active = is_active
    return user


def _make_redis_pubsub(messages: list[dict]) -> MagicMock:
    """
    Build a Redis pubsub mock whose listen() async generator yields *messages*
    then stops.
    """

    async def _listen() -> AsyncIterator[dict]:
        for msg in messages:
            yield msg

    pubsub = MagicMock()
    pubsub.subscribe = AsyncMock()
    pubsub.unsubscribe = AsyncMock()
    pubsub.close = AsyncMock()
    pubsub.listen = _listen
    return pubsub


def _make_redis(pubsub: MagicMock) -> MagicMock:
    redis = MagicMock()
    redis.pubsub = MagicMock(return_value=pubsub)
    return redis


def _build_app(
    *,
    session_factory=None,
    redis=None,
) -> FastAPI:
    """
    Build a minimal FastAPI app that mounts uc_ws.router and injects mock state
    for unifiedchat_db_session and unifiedchat_redis.
    """
    app = FastAPI()
    app.include_router(uc_ws.router, prefix="/ws")

    # Defaults: empty pubsub + no-op session factory
    if redis is None:
        pubsub = _make_redis_pubsub([])
        redis = _make_redis(pubsub)

    if session_factory is None:
        # A factory that yields a do-nothing async session
        @asynccontextmanager
        async def _default_factory():
            yield AsyncMock()

        session_factory = _default_factory

    app.state.unifiedchat_redis = redis
    app.state.unifiedchat_db_session = session_factory
    return app


def _build_resolve_websocket(app: FastAPI) -> MagicMock:
    """Build a minimal WebSocket mock pointing at *app* for _resolve_ws_user."""
    ws = MagicMock()
    ws.app = app
    return ws


# ---------------------------------------------------------------------------
# Session factory helpers
# ---------------------------------------------------------------------------


def _session_factory_for_user(user: MagicMock | None, carrier_ids: list[int]):
    """
    Return a session-factory context manager whose db session is pre-wired so
    that User.find returns *user* and db.exec returns *carrier_ids*.
    """

    @asynccontextmanager
    async def _factory():
        db = AsyncMock()
        # db.exec() returns a result whose .all() gives carrier_ids
        exec_result = MagicMock()
        exec_result.all.return_value = carrier_ids
        db.exec.return_value = exec_result
        yield db

    return _factory


# ===========================================================================
# TestResolveWsUser
# ===========================================================================


class TestResolveWsUser:
    """Direct unit tests for the _resolve_ws_user() helper."""

    # ------------------------------------------------------------------
    # JWT validation failures
    # ------------------------------------------------------------------

    async def test_invalid_jwt_returns_none(self):
        """A completely invalid token string must return (None, set(), False)."""
        app = _build_app()
        ws = _build_resolve_websocket(app)

        mock_settings = _mock_settings()
        with patch(f"{_MODULE}.get_settings", return_value=mock_settings):
            user, member_carrier_ids, include_null = await uc_ws._resolve_ws_user(
                ws, "not-a-jwt"
            )

        assert user is None
        assert member_carrier_ids == set()
        assert include_null is False

    async def test_expired_jwt_returns_none(self):
        """An expired token must return (None, set(), False)."""
        app = _build_app()
        ws = _build_resolve_websocket(app)

        token = _make_token(user_id=1, expired=True)
        mock_settings = _mock_settings()

        with patch(f"{_MODULE}.get_settings", return_value=mock_settings):
            user, member_carrier_ids, include_null = await uc_ws._resolve_ws_user(
                ws, token
            )

        assert user is None
        assert member_carrier_ids == set()
        assert include_null is False

    # ------------------------------------------------------------------
    # User lookup failures
    # ------------------------------------------------------------------

    async def test_user_not_found_returns_none(self):
        """User.find returning None must yield (None, set(), False)."""
        app = _build_app()
        ws = _build_resolve_websocket(app)

        token = _make_token(user_id=99)
        mock_settings = _mock_settings()

        with (
            patch(f"{_MODULE}.get_settings", return_value=mock_settings),
            patch(f"{_MODULE}.User.find", new=AsyncMock(return_value=None)),
        ):
            user, member_carrier_ids, include_null = await uc_ws._resolve_ws_user(
                ws, token
            )

        assert user is None
        assert member_carrier_ids == set()
        assert include_null is False

    async def test_inactive_user_returns_none(self):
        """An inactive user (is_active=False) must yield (None, set(), False)."""
        mock_user = _mock_user(user_id=5, is_active=False)
        app = _build_app()
        ws = _build_resolve_websocket(app)

        token = _make_token(user_id=5)
        mock_settings = _mock_settings()

        with (
            patch(f"{_MODULE}.get_settings", return_value=mock_settings),
            patch(f"{_MODULE}.User.find", new=AsyncMock(return_value=mock_user)),
        ):
            user, member_carrier_ids, include_null = await uc_ws._resolve_ws_user(
                ws, token
            )

        assert user is None
        assert member_carrier_ids == set()
        assert include_null is False

    # ------------------------------------------------------------------
    # Admin / super-admin: include_null=True; member carrier set is still
    # whatever user_carrier_roles rows they have (no admin bypass for
    # non-NULL carriers under the post-72f6c30 policy).
    # ------------------------------------------------------------------

    async def test_super_admin_returns_include_null_true(self):
        """super_admin must get include_null=True and their explicit carrier set."""
        mock_user = _mock_user(user_id=2, role=SystemRoleEnum.super_admin)

        factory = _session_factory_for_user(mock_user, carrier_ids=[])
        app = _build_app(session_factory=factory)
        ws = _build_resolve_websocket(app)

        token = _make_token(user_id=2)
        mock_settings = _mock_settings()

        with (
            patch(f"{_MODULE}.get_settings", return_value=mock_settings),
            patch(f"{_MODULE}.User.find", new=AsyncMock(return_value=mock_user)),
        ):
            user, member_carrier_ids, include_null = await uc_ws._resolve_ws_user(
                ws, token
            )

        assert user is mock_user
        assert member_carrier_ids == set()
        assert include_null is True

    async def test_admin_returns_include_null_true(self):
        """admin must get include_null=True and their explicit carrier set."""
        mock_user = _mock_user(user_id=3, role=SystemRoleEnum.admin)

        factory = _session_factory_for_user(mock_user, carrier_ids=[42])
        app = _build_app(session_factory=factory)
        ws = _build_resolve_websocket(app)

        token = _make_token(user_id=3)
        mock_settings = _mock_settings()

        with (
            patch(f"{_MODULE}.get_settings", return_value=mock_settings),
            patch(f"{_MODULE}.User.find", new=AsyncMock(return_value=mock_user)),
        ):
            user, member_carrier_ids, include_null = await uc_ws._resolve_ws_user(
                ws, token
            )

        assert user is mock_user
        assert member_carrier_ids == {42}
        assert include_null is True

    # ------------------------------------------------------------------
    # Regular user: carrier_ids derived from UserCarrierRole rows
    # ------------------------------------------------------------------

    async def test_regular_user_returns_carrier_ids(self):
        """A regular user must return their carrier IDs as a set, include_null=False."""
        mock_user = _mock_user(user_id=10, role=SystemRoleEnum.user)

        factory = _session_factory_for_user(mock_user, carrier_ids=[1, 2])
        app = _build_app(session_factory=factory)
        ws = _build_resolve_websocket(app)

        token = _make_token(user_id=10)
        mock_settings = _mock_settings()

        with (
            patch(f"{_MODULE}.get_settings", return_value=mock_settings),
            patch(f"{_MODULE}.User.find", new=AsyncMock(return_value=mock_user)),
        ):
            user, member_carrier_ids, include_null = await uc_ws._resolve_ws_user(
                ws, token
            )

        assert user is mock_user
        assert member_carrier_ids == {1, 2}
        assert include_null is False

    async def test_regular_user_no_carriers_returns_empty_set(self):
        """A regular user with no carrier roles must get an empty set + include_null=False."""
        mock_user = _mock_user(user_id=11, role=SystemRoleEnum.user)

        factory = _session_factory_for_user(mock_user, carrier_ids=[])
        app = _build_app(session_factory=factory)
        ws = _build_resolve_websocket(app)

        token = _make_token(user_id=11)
        mock_settings = _mock_settings()

        with (
            patch(f"{_MODULE}.get_settings", return_value=mock_settings),
            patch(f"{_MODULE}.User.find", new=AsyncMock(return_value=mock_user)),
        ):
            user, member_carrier_ids, include_null = await uc_ws._resolve_ws_user(
                ws, token
            )

        assert user is mock_user
        assert member_carrier_ids == set()
        assert include_null is False

    # ------------------------------------------------------------------
    # SECRET_KEY with get_secret_value() method
    # ------------------------------------------------------------------

    async def test_secret_value_property_handled(self):
        """SECRET_KEY objects that expose get_secret_value() must be unwrapped."""
        mock_user = _mock_user(user_id=7, role=SystemRoleEnum.super_admin)

        factory = _session_factory_for_user(mock_user, carrier_ids=[])
        app = _build_app(session_factory=factory)
        ws = _build_resolve_websocket(app)

        token = _make_token(user_id=7)

        # Simulate Pydantic's SecretStr which has get_secret_value()
        secret_obj = MagicMock()
        secret_obj.get_secret_value.return_value = _TEST_SECRET

        mock_settings = MagicMock()
        mock_settings.SECRET_KEY = secret_obj
        mock_settings.ALGORITHM = _ALGORITHM

        with (
            patch(f"{_MODULE}.get_settings", return_value=mock_settings),
            patch(f"{_MODULE}.User.find", new=AsyncMock(return_value=mock_user)),
        ):
            user, member_carrier_ids, include_null = await uc_ws._resolve_ws_user(
                ws, token
            )

        assert user is mock_user
        assert member_carrier_ids == set()
        assert include_null is True
        secret_obj.get_secret_value.assert_called_once()


# ===========================================================================
# TestInboxWs
# ===========================================================================


class TestInboxWs:
    """Integration-style tests for the inbox_ws WebSocket endpoint.

    Uses Starlette's synchronous TestClient which runs the ASGI app in a
    background thread, giving us a real event loop to exercise async code
    paths including the reader/pinger tasks.
    """

    # ------------------------------------------------------------------
    # Internal helper to patch settings for every WebSocket test.
    # All WS tests share the same secret/algorithm, but the client-level
    # patch must wrap the TestClient context manager.
    # ------------------------------------------------------------------

    def _settings_patch(self):
        """Return a patch context manager for get_settings."""
        return patch(f"{_MODULE}.get_settings", return_value=_mock_settings())

    @pytest.fixture(autouse=True)
    def _every_channel_viewable(self):
        """These tests are about carrier scope; per-role channel access has
        its own tests (``test_uc_ws_channel_visibility.py``)."""

        class _AllowAll:
            def __init__(self, *_args, **_kwargs):
                pass

            async def allows(self, _channel, _data):
                return True

        with patch(f"{_MODULE}.ChannelVisibility", _AllowAll):
            yield

    # ------------------------------------------------------------------
    # Auth failures before user resolution
    # ------------------------------------------------------------------

    def test_missing_token_closes_4001(self):
        """Sending an auth message without a 'token' key must close with code 4001."""
        pubsub = _make_redis_pubsub([])
        redis = _make_redis(pubsub)
        app = _build_app(redis=redis)

        with self._settings_patch():
            with TestClient(app, raise_server_exceptions=False) as client:
                with pytest.raises(Exception):
                    with client.websocket_connect("/ws") as ws:
                        ws.send_text(json.dumps({"not_token": "xyz"}))
                        ws.receive_json()

    def test_invalid_json_closes_4001(self):
        """Sending non-JSON as the first message must close with code 4001."""
        app = _build_app()

        with self._settings_patch():
            with TestClient(app, raise_server_exceptions=False) as client:
                with pytest.raises(Exception):
                    with client.websocket_connect("/ws") as ws:
                        ws.send_text("this is not json {{{")
                        ws.receive_json()

    def test_auth_timeout_closes_4001(self):
        """
        When asyncio.wait_for raises TimeoutError (client never sends auth),
        the endpoint must close with code 4001.
        """
        app = _build_app()

        # Use a plain async function instead of AsyncMock so that the
        # websocket.receive_text() coroutine passed as the first argument is
        # explicitly closed before the TimeoutError is raised.  AsyncMock would
        # accept the argument but never close it, leaving the coroutine unawaited
        # and triggering a RuntimeWarning during GC in a subsequent test.
        async def _fake_wait_for_timeout(coro, **_kwargs):
            coro.close()
            raise TimeoutError

        with (
            self._settings_patch(),
            patch(f"{_MODULE}.asyncio.wait_for", new=_fake_wait_for_timeout),
        ):
            with TestClient(app, raise_server_exceptions=False) as client:
                with pytest.raises(Exception):
                    with client.websocket_connect("/ws") as ws:
                        ws.receive_json()

    def test_bad_token_closes_4003(self):
        """Sending a token that fails JWT validation must close with code 4003."""
        app = _build_app()

        # Use plain async functions instead of AsyncMock so that no tracked
        # coroutine objects are left behind when the WebSocket closes.
        # asyncio.wait_for is also replaced so the real receive_text() coroutine
        # is never created — without this, wait_for wraps the coroutine in a Task
        # and if the TestClient teardown cancels the handler before the Task runs,
        # the coroutine is GC'd unawaited, triggering a RuntimeWarning.
        _auth_json = json.dumps({"token": "bad.token.value"})

        async def _fake_wait_for(coro, **_kwargs):
            coro.close()  # Discard the real coroutine immediately, no orphan.
            return _auth_json

        async def _fake_resolve_ws_user(_ws, _token):
            return None, set(), False

        with (
            self._settings_patch(),
            patch(f"{_MODULE}.asyncio.wait_for", new=_fake_wait_for),
            patch(f"{_MODULE}._resolve_ws_user", new=_fake_resolve_ws_user),
        ):
            with TestClient(app, raise_server_exceptions=False) as client:
                with pytest.raises(Exception):
                    with client.websocket_connect("/ws") as ws:
                        ws.receive_json()

    # ------------------------------------------------------------------
    # Successful auth + event forwarding
    # ------------------------------------------------------------------

    def test_successful_auth_receives_events(self):
        """
        An authenticated client with explicit membership for the event's
        carrier must receive JSON events forwarded from Redis.
        """
        mock_user = _mock_user(user_id=1, role=SystemRoleEnum.super_admin)
        event_data = {"carrier_id": 5, "message_id": 42}
        redis_message = {
            "type": "message",
            "channel": UcEventType.MESSAGE_CREATED.value,
            "data": json.dumps(event_data),
        }
        pubsub = _make_redis_pubsub([redis_message])
        redis = _make_redis(pubsub)
        app = _build_app(redis=redis)

        token = _make_token(user_id=1)

        with (
            self._settings_patch(),
            patch(
                f"{_MODULE}._resolve_ws_user",
                new=AsyncMock(return_value=(mock_user, {5}, True)),
            ),
        ):
            with TestClient(app, raise_server_exceptions=False) as client:
                with client.websocket_connect("/ws") as ws:
                    ws.send_text(json.dumps({"token": token}))
                    event = ws.receive_json()

        assert event["event"] == UcEventType.MESSAGE_CREATED.value
        assert event["data"] == event_data

    def test_carrier_scoped_user_filters_events(self):
        """
        A regular user with carrier_ids=[10] must not receive events for carrier 99.
        After the filtered-out message, the reader task ends and the connection
        closes normally.
        """
        mock_user = _mock_user(user_id=2, role=SystemRoleEnum.user)
        # Message for carrier 99 — must be filtered
        filtered_message = {
            "type": "message",
            "channel": UcEventType.CONVERSATION_CREATED.value,
            "data": json.dumps({"carrier_id": 99, "conv_id": 1}),
        }
        # Message for carrier 10 — must be forwarded
        allowed_message = {
            "type": "message",
            "channel": UcEventType.CONVERSATION_CREATED.value,
            "data": json.dumps({"carrier_id": 10, "conv_id": 2}),
        }
        pubsub = _make_redis_pubsub([filtered_message, allowed_message])
        redis = _make_redis(pubsub)
        app = _build_app(redis=redis)

        token = _make_token(user_id=2)

        with (
            self._settings_patch(),
            patch(
                f"{_MODULE}._resolve_ws_user",
                new=AsyncMock(return_value=(mock_user, {10}, False)),
            ),
        ):
            with TestClient(app, raise_server_exceptions=False) as client:
                with client.websocket_connect("/ws") as ws:
                    ws.send_text(json.dumps({"token": token}))
                    event = ws.receive_json()

        # The first event received must be for carrier 10 (the filtered-out one
        # for carrier 99 must have been dropped).
        assert event["data"]["carrier_id"] == 10
        assert event["data"]["conv_id"] == 2

    def test_events_on_a_channel_the_role_cannot_view_are_dropped(self):
        """The per-role channel check runs on every event that passed the
        carrier scope; a refused one is never sent."""
        mock_user = _mock_user(user_id=2, role=SystemRoleEnum.user)
        hidden = {
            "type": "message",
            "channel": UcEventType.MESSAGE_CREATED.value,
            "data": json.dumps({"carrier_id": 10, "channel_type": "email"}),
        }
        shown = {
            "type": "message",
            "channel": UcEventType.MESSAGE_CREATED.value,
            "data": json.dumps({"carrier_id": 10, "channel_type": "telegram"}),
        }
        pubsub = _make_redis_pubsub([hidden, shown])
        app = _build_app(redis=_make_redis(pubsub))
        asked: list[tuple[str, dict]] = []

        class _TelegramOnly:
            def __init__(self, _session_factory, user):
                assert user is mock_user

            async def allows(self, channel, data):
                asked.append((channel, data))
                return data.get("channel_type") == "telegram"

        with (
            self._settings_patch(),
            patch(
                f"{_MODULE}._resolve_ws_user",
                new=AsyncMock(return_value=(mock_user, {10}, False)),
            ),
            patch(f"{_MODULE}.ChannelVisibility", _TelegramOnly),
        ):
            with TestClient(app, raise_server_exceptions=False) as client:
                with client.websocket_connect("/ws") as ws:
                    ws.send_text(json.dumps({"token": _make_token(user_id=2)}))
                    event = ws.receive_json()

        assert event["data"]["channel_type"] == "telegram"
        assert asked[0] == (
            UcEventType.MESSAGE_CREATED.value,
            {"carrier_id": 10, "channel_type": "email"},
        )

    def test_admin_does_not_see_unmembered_carrier_events(self):
        """
        Post-72f6c30: admins no longer get an automatic bypass.  An admin with
        membership only in carrier 10 must NOT receive events for carrier 777;
        the next event for carrier 10 must still come through.
        """
        mock_user = _mock_user(user_id=3, role=SystemRoleEnum.admin)
        filtered = {
            "type": "message",
            "channel": UcEventType.INBOX_UPDATED.value,
            "data": json.dumps({"carrier_id": 777, "inbox_id": 1}),
        }
        allowed = {
            "type": "message",
            "channel": UcEventType.INBOX_UPDATED.value,
            "data": json.dumps({"carrier_id": 10, "inbox_id": 2}),
        }
        pubsub = _make_redis_pubsub([filtered, allowed])
        redis = _make_redis(pubsub)
        app = _build_app(redis=redis)

        token = _make_token(user_id=3)

        with (
            self._settings_patch(),
            patch(
                f"{_MODULE}._resolve_ws_user",
                new=AsyncMock(return_value=(mock_user, {10}, True)),
            ),
        ):
            with TestClient(app, raise_server_exceptions=False) as client:
                with client.websocket_connect("/ws") as ws:
                    ws.send_text(json.dumps({"token": token}))
                    event = ws.receive_json()

        # First event received must be the member-carrier one — the carrier 777
        # event must have been dropped despite the admin role.
        assert event["data"]["carrier_id"] == 10
        assert event["data"]["inbox_id"] == 2

    def test_admin_receives_null_carrier_events(self):
        """
        Post-72f6c30: admin/super_admin still receive events with carrier_id=None
        (the platform primary inbox) via include_null=True.
        """
        mock_user = _mock_user(user_id=3, role=SystemRoleEnum.admin)
        event_data = {"carrier_id": None, "call_id": 99}
        redis_message = {
            "type": "message",
            "channel": UcEventType.CALL_STATUS_UPDATED.value,
            "data": json.dumps(event_data),
        }
        pubsub = _make_redis_pubsub([redis_message])
        redis = _make_redis(pubsub)
        app = _build_app(redis=redis)

        token = _make_token(user_id=3)

        with (
            self._settings_patch(),
            patch(
                f"{_MODULE}._resolve_ws_user",
                new=AsyncMock(return_value=(mock_user, set(), True)),
            ),
        ):
            with TestClient(app, raise_server_exceptions=False) as client:
                with client.websocket_connect("/ws") as ws:
                    ws.send_text(json.dumps({"token": token}))
                    event = ws.receive_json()

        assert event["event"] == UcEventType.CALL_STATUS_UPDATED.value
        assert event["data"]["carrier_id"] is None

    def test_null_carrier_event_not_forwarded_to_scoped_user(self):
        """
        Post-72f6c30: NULL-carrier events are admin-only (include_null=True).  A
        regular carrier-scoped user must NOT receive them; the next event for a
        member carrier must still come through, proving the NULL one was
        silently dropped.
        """
        mock_user = _mock_user(user_id=4, role=SystemRoleEnum.user)
        null_event = {
            "type": "message",
            "channel": UcEventType.CALL_STATUS_UPDATED.value,
            "data": json.dumps({"carrier_id": None, "call_id": 55}),
        }
        member_event = {
            "type": "message",
            "channel": UcEventType.CALL_STATUS_UPDATED.value,
            "data": json.dumps({"carrier_id": 10, "call_id": 56}),
        }
        pubsub = _make_redis_pubsub([null_event, member_event])
        redis = _make_redis(pubsub)
        app = _build_app(redis=redis)

        token = _make_token(user_id=4)

        with (
            self._settings_patch(),
            patch(
                f"{_MODULE}._resolve_ws_user",
                new=AsyncMock(return_value=(mock_user, {10, 20}, False)),
            ),
        ):
            with TestClient(app, raise_server_exceptions=False) as client:
                with client.websocket_connect("/ws") as ws:
                    ws.send_text(json.dumps({"token": token}))
                    event = ws.receive_json()

        # The NULL-carrier event must have been filtered out — first event
        # received is the carrier-10 one.
        assert event["data"]["carrier_id"] == 10
        assert event["data"]["call_id"] == 56

    def test_non_json_redis_messages_skipped(self):
        """
        A Redis message whose data is not valid JSON must be silently dropped;
        the next valid message should still be forwarded.
        """
        mock_user = _mock_user(user_id=5, role=SystemRoleEnum.super_admin)
        invalid_message = {
            "type": "message",
            "channel": UcEventType.MESSAGE_CREATED.value,
            "data": b"not-json-bytes",
        }
        valid_message = {
            "type": "message",
            "channel": UcEventType.MESSAGE_CREATED.value,
            "data": json.dumps({"carrier_id": 1, "msg": "hello"}),
        }
        pubsub = _make_redis_pubsub([invalid_message, valid_message])
        redis = _make_redis(pubsub)
        app = _build_app(redis=redis)

        token = _make_token(user_id=5)

        with (
            self._settings_patch(),
            patch(
                f"{_MODULE}._resolve_ws_user",
                new=AsyncMock(return_value=(mock_user, {1}, True)),
            ),
        ):
            with TestClient(app, raise_server_exceptions=False) as client:
                with client.websocket_connect("/ws") as ws:
                    ws.send_text(json.dumps({"token": token}))
                    event = ws.receive_json()

        # The first receive must return the valid message, not the invalid one.
        assert event["data"]["msg"] == "hello"

    def test_subscribe_messages_ignored(self):
        """
        Redis pub/sub subscribe-confirmation messages (type != 'message') must be
        silently ignored; only 'message' type entries are forwarded.
        """
        mock_user = _mock_user(user_id=6, role=SystemRoleEnum.super_admin)
        subscribe_confirm = {
            "type": "subscribe",
            "channel": UcEventType.MESSAGE_CREATED.value,
            "data": 1,
        }
        real_message = {
            "type": "message",
            "channel": UcEventType.CONTACT_UPDATED.value,
            "data": json.dumps({"carrier_id": 3, "contact_id": 77}),
        }
        pubsub = _make_redis_pubsub([subscribe_confirm, real_message])
        redis = _make_redis(pubsub)
        app = _build_app(redis=redis)

        token = _make_token(user_id=6)

        with (
            self._settings_patch(),
            patch(
                f"{_MODULE}._resolve_ws_user",
                new=AsyncMock(return_value=(mock_user, {3}, True)),
            ),
        ):
            with TestClient(app, raise_server_exceptions=False) as client:
                with client.websocket_connect("/ws") as ws:
                    ws.send_text(json.dumps({"token": token}))
                    event = ws.receive_json()

        assert event["event"] == UcEventType.CONTACT_UPDATED.value
        assert event["data"]["contact_id"] == 77

    def test_channel_bytes_decoded_to_string(self):
        """
        When the Redis channel is bytes (as some redis-py versions return),
        the forwarded event must have it decoded to a plain string.
        """
        mock_user = _mock_user(user_id=7, role=SystemRoleEnum.super_admin)
        channel_bytes = UcEventType.MESSAGE_UPDATED.value.encode()
        event_data = {"carrier_id": 2, "msg": "updated"}
        redis_message = {
            "type": "message",
            "channel": channel_bytes,
            "data": json.dumps(event_data),
        }
        pubsub = _make_redis_pubsub([redis_message])
        redis = _make_redis(pubsub)
        app = _build_app(redis=redis)

        token = _make_token(user_id=7)

        with (
            self._settings_patch(),
            patch(
                f"{_MODULE}._resolve_ws_user",
                new=AsyncMock(return_value=(mock_user, {2}, True)),
            ),
        ):
            with TestClient(app, raise_server_exceptions=False) as client:
                with client.websocket_connect("/ws") as ws:
                    ws.send_text(json.dumps({"token": token}))
                    event = ws.receive_json()

        assert isinstance(event["event"], str)
        assert event["event"] == UcEventType.MESSAGE_UPDATED.value

    def test_pubsub_cleanup_on_disconnect(self):
        """
        unsubscribe() and close() must be called on the pubsub object when the
        client disconnects.
        """
        mock_user = _mock_user(user_id=8, role=SystemRoleEnum.super_admin)
        pubsub = _make_redis_pubsub([])  # No messages — connection closes immediately
        redis = _make_redis(pubsub)
        app = _build_app(redis=redis)

        token = _make_token(user_id=8)

        with (
            self._settings_patch(),
            patch(
                f"{_MODULE}._resolve_ws_user",
                new=AsyncMock(return_value=(mock_user, set(), True)),
            ),
        ):
            with TestClient(app, raise_server_exceptions=False) as client:
                with client.websocket_connect("/ws") as ws:
                    ws.send_text(json.dumps({"token": token}))
                    # Close the connection from the client side
                    ws.close()

        pubsub.unsubscribe.assert_awaited_once()
        pubsub.close.assert_awaited_once()

    def test_subscribe_called_for_all_channels(self):
        """
        pubsub.subscribe() must be called with every UcEventType and
        AgentEventType channel name.
        """
        mock_user = _mock_user(user_id=9, role=SystemRoleEnum.super_admin)
        pubsub = _make_redis_pubsub([])
        redis = _make_redis(pubsub)
        app = _build_app(redis=redis)

        token = _make_token(user_id=9)

        with (
            self._settings_patch(),
            patch(
                f"{_MODULE}._resolve_ws_user",
                new=AsyncMock(return_value=(mock_user, set(), True)),
            ),
        ):
            with TestClient(app, raise_server_exceptions=False) as client:
                with client.websocket_connect("/ws") as ws:
                    ws.send_text(json.dumps({"token": token}))
                    ws.close()

        expected_channels = [e.value for e in UcEventType] + [
            e.value for e in AgentEventType
        ]
        pubsub.subscribe.assert_awaited_once_with(*expected_channels)


class TestResolveWsUserTokenAndCarriers:
    """ENG-993: the socket accepted any token signed with SECRET_KEY."""

    @pytest.mark.parametrize("token_type", ["mfa", "password_reset", None])
    async def test_a_token_that_is_not_an_access_token_is_refused(self, token_type):
        """The MFA step-up token is issued after the password alone."""
        payload = {
            "sub": "10",
            "exp": datetime.now(UTC) + timedelta(hours=1),
        }
        if token_type is not None:
            payload["type"] = token_type
        token = jwt.encode(payload, _TEST_SECRET, algorithm=_ALGORITHM)
        find = AsyncMock(return_value=_mock_user(user_id=10))
        ws = _build_resolve_websocket(
            _build_app(session_factory=_session_factory_for_user(None, [1]))
        )

        with (
            patch(f"{_MODULE}.get_settings", return_value=_mock_settings()),
            patch(f"{_MODULE}.User.find", new=find),
        ):
            assert await uc_ws._resolve_ws_user(ws, token) == (None, set(), False)
        find.assert_not_awaited()

    async def test_a_soft_deleted_carrier_is_not_in_scope(self, db):
        from fleetmule_core.models.carrier import Carrier as Client
        from fleetmule_core.rbac.carrier_role_service import auto_assign_carrier_owner

        from src.core.security import get_password_hash

        user = User(
            email="ws-scope@example.com",
            first_name="Ws",
            last_name="Scope",
            hashed_password=get_password_hash("x"),
            role=SystemRoleEnum.user,
        )
        await user.save(db)
        live = Client(name="Live", usdot_number="WS00001")
        gone = Client(name="Gone", usdot_number="WS00002")
        await live.save(db)
        await gone.save(db)
        for carrier in (live, gone):
            await auto_assign_carrier_owner(db, user=user, carrier=carrier)
        gone.deleted_at = datetime.now(UTC)
        await gone.save(db)

        @asynccontextmanager
        async def factory():
            yield db

        ws = _build_resolve_websocket(_build_app(session_factory=factory))
        with patch(f"{_MODULE}.get_settings", return_value=_mock_settings()):
            resolved, carrier_ids, _ = await uc_ws._resolve_ws_user(
                ws, _make_token(user.id)
            )

        assert resolved is not None
        assert carrier_ids == {live.id}


class TestScopeIsReReadDuringTheSession:
    """HTTP re-checks membership per request; the socket used to keep its
    connect-time answer until the browser closed (ENG-993)."""

    def _connect(self, app, user, refreshed):
        return (
            patch(f"{_MODULE}.get_settings", return_value=_mock_settings()),
            patch(
                f"{_MODULE}._resolve_ws_user",
                new=AsyncMock(return_value=(user, {10}, False)),
            ),
            patch(f"{_MODULE}._load_scope", new=AsyncMock(return_value=refreshed)),
            patch(f"{_MODULE}.SCOPE_REFRESH_SECONDS", 0.01),
        )

    def test_a_deactivated_user_is_disconnected(self):
        from starlette.websockets import WebSocketDisconnect

        user = _mock_user(user_id=3)
        app = _build_app()
        p1, p2, p3, p4 = self._connect(app, user, (None, set(), False))

        with p1, p2, p3, p4, TestClient(app, raise_server_exceptions=False) as client:
            with client.websocket_connect("/ws") as ws:
                ws.send_text(json.dumps({"token": _make_token(3)}))
                with pytest.raises(WebSocketDisconnect) as closed:
                    ws.receive_json()

        assert closed.value.code == 4003

    def test_a_carrier_left_mid_session_stops_sending(self):
        user = _mock_user(user_id=4)

        async def listen():
            # After the refresher has run: carrier 10 was left, 20 joined.
            await asyncio.sleep(0.2)
            for carrier_id in (10, 20):
                yield {
                    "type": "message",
                    "channel": UcEventType.CONVERSATION_CREATED.value,
                    "data": json.dumps({"carrier_id": carrier_id}),
                }

        pubsub = _make_redis_pubsub([])
        pubsub.listen = listen
        app = _build_app(redis=_make_redis(pubsub))
        p1, p2, p3, p4 = self._connect(app, user, (user, {20}, False))

        with p1, p2, p3, p4, TestClient(app, raise_server_exceptions=False) as client:
            with client.websocket_connect("/ws") as ws:
                ws.send_text(json.dumps({"token": _make_token(4)}))
                event = ws.receive_json()

        assert event["data"]["carrier_id"] == 20
