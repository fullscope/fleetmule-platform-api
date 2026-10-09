"""Unit tests for the uc_twilio_voice access-token endpoint."""

from __future__ import annotations

from unittest.mock import AsyncMock, MagicMock, patch

import pytest
from fastapi import FastAPI, Response
from fastapi.testclient import TestClient
from pydantic import SecretStr

from src.api.v1.endpoints import uc_twilio_voice

_MODULE = "src.api.v1.endpoints.uc_twilio_voice"


@pytest.fixture(autouse=True)
def _every_message_viewable():
    """The call routes also check per-role channel access, which needs real
    role rows; it has its own tests (``test_uc_channel_view_paths.py``)."""
    with patch(f"{_MODULE}.message_viewable_by", AsyncMock(return_value=True)):
        yield


# ---------------------------------------------------------------------------
# Helpers
# ---------------------------------------------------------------------------


def _build_app() -> FastAPI:
    app = FastAPI()
    app.include_router(uc_twilio_voice.router, prefix="/voice")

    from src.api.deps import get_uc_redis

    redis = AsyncMock()
    # First mint of the minute, so the per-user mint budget never refuses.
    redis.incr = AsyncMock(return_value=1)

    async def _fake_redis():
        return redis

    app.dependency_overrides[get_uc_redis] = _fake_redis
    return app


def _mock_user(user_id: int = 1) -> MagicMock:
    user = MagicMock()
    user.id = user_id
    user.is_active = True
    return user


def _mock_settings(
    account_sid: str = "ACtest",
    api_key_sid: str = "SKtest",
    api_key_secret: str = "secret123",
) -> MagicMock:
    s = MagicMock()
    s.unifiedchat.twilio.account_sid = account_sid
    s.unifiedchat.twilio.api_key_sid = api_key_sid
    s.unifiedchat.twilio.api_key_secret = SecretStr(api_key_secret)
    return s


def _mock_inbox(twiml_app_sid: str | None = "AP_test_sid", inbox_id: int = 7):
    """Build an inbox stub.

    Defaults to ``UcInboxType.primary`` so the credential resolution path in
    ``mint_voice_token`` reads from settings (the platform creds) — most
    existing tests check against ``settings.unifiedchat.twilio.*``.
    """
    from fleetmule_core.models.uc_inbox import UcInboxType

    inbox = MagicMock()
    inbox.id = inbox_id
    inbox.twiml_app_sid = twiml_app_sid
    inbox.type = UcInboxType.primary
    return inbox


def _override_auth(app: FastAPI, user: MagicMock):
    """Override both auth dependencies to resolve to our mock user.

    ``get_current_user_id`` is the JWT-only path the mint's rate limit
    keys on; ``get_current_active_user`` is the DB-backed one.
    """
    from src.api.deps import get_current_active_user, get_current_user_id

    async def _fake_user():
        return user

    async def _fake_user_id():
        return user.id

    app.dependency_overrides[get_current_active_user] = _fake_user
    app.dependency_overrides[get_current_user_id] = _fake_user_id


def _override_db(app: FastAPI, db: AsyncMock | None = None):
    """Override get_db to yield a mock db."""
    from src.api.deps import get_db

    _db = db or AsyncMock()

    async def _fake_db():
        yield _db

    app.dependency_overrides[get_db] = _fake_db


# ---------------------------------------------------------------------------
# Tests
# ---------------------------------------------------------------------------


def _mock_custom_inbox(
    *, inbox_id: int, carrier_id: int, twiml_app_sid: str | None = "AP_carrier"
):
    """Inbox stub for a carrier-owned (custom) inbox."""
    from fleetmule_core.models.uc_inbox import UcInboxType

    inbox = MagicMock()
    inbox.id = inbox_id
    inbox.carrier_id = carrier_id
    inbox.type = UcInboxType.custom
    inbox.twiml_app_sid = twiml_app_sid
    # Default to {} so resolve_transport_inbox short-circuits on
    # ``use_system_default`` being absent — without this the auto-MagicMock
    # chain (additional_attributes → .get(...) → .get(...)) returns truthy
    # values and the resolver falls through to ``await load_primary_inbox``
    # against the AsyncMock DB, yielding an unawaited coroutine.
    inbox.additional_attributes = {}
    return inbox


class TestMintVoiceTokens:
    """``POST /voice/tokens`` returns one access token per inbox the user
    can act on. Each token is signed with that inbox's owning Twilio
    account so the browser can register a Device per account — see
    ``list_voice_inboxes_for_user`` for the access rules.
    """

    def test_returns_token_per_provisioned_inbox(self):
        """One eligible inbox → one entry. Multi-token shape."""
        app = _build_app()
        user = _mock_user(user_id=5)
        _override_auth(app, user)
        _override_db(app)

        settings = _mock_settings()
        primary = _mock_inbox(twiml_app_sid="AP_primary", inbox_id=1)

        mock_token = MagicMock()
        mock_token.to_jwt.return_value = "jwt-primary"

        with (
            patch(f"{_MODULE}.settings", settings),
            patch(
                f"{_MODULE}.list_voice_inboxes_for_user",
                new_callable=AsyncMock,
                return_value=[primary],
            ),
            patch(f"{_MODULE}.AccessToken", return_value=mock_token),
            patch(f"{_MODULE}.VoiceGrant") as mock_grant_cls,
        ):
            client = TestClient(app)
            resp = client.post("/voice/tokens", json={"identities": []})

        assert resp.status_code == 200
        data = resp.json()
        assert len(data["tokens"]) == 1
        entry = data["tokens"][0]
        assert entry["token"] == "jwt-primary"
        assert entry["inbox_id"] == 1
        assert entry["ttl"] == 3600
        # identity format: operator-{user}-{inbox}-{hex}
        parts = entry["identity"].split("-")
        assert parts[0] == "operator"
        assert parts[1] == "5"
        assert parts[2] == "1"
        # VoiceGrant uses this inbox's TwiML App SID, not the platform default.
        mock_grant_cls.assert_called_with(
            incoming_allow=True,
            outgoing_application_sid="AP_primary",
        )

    def test_emits_one_entry_per_inbox(self):
        """Two inboxes → two entries, each with its own identity and account."""
        app = _build_app()
        user = _mock_user(user_id=5)
        _override_auth(app, user)
        _override_db(app)

        settings = _mock_settings()
        primary = _mock_inbox(twiml_app_sid="AP_primary", inbox_id=1)
        custom = _mock_custom_inbox(
            inbox_id=2, carrier_id=99, twiml_app_sid="AP_carrier"
        )

        mock_token = MagicMock()
        mock_token.to_jwt.return_value = "jwt"

        with (
            patch(f"{_MODULE}.settings", settings),
            patch(
                f"{_MODULE}.list_voice_inboxes_for_user",
                new_callable=AsyncMock,
                return_value=[primary, custom],
            ),
            patch(
                f"{_MODULE}.get_phone_credentials",
                return_value={
                    "twilio_account_sid": "AC_carrier",
                    "twilio_phone_number": "+15551234567",
                    "twilio_api_key_sid": "SK_carrier",
                    "twilio_api_key_secret": "s_carrier",
                    "twilio_auth_token": "",
                },
            ),
            patch(f"{_MODULE}.AccessToken", return_value=mock_token),
            patch(f"{_MODULE}.VoiceGrant"),
        ):
            client = TestClient(app)
            resp = client.post("/voice/tokens", json={"identities": []})

        assert resp.status_code == 200
        tokens = resp.json()["tokens"]
        assert {t["inbox_id"] for t in tokens} == {1, 2}
        # The carrier inbox surfaces its carrier_id back to the browser.
        carrier_entry = next(t for t in tokens if t["inbox_id"] == 2)
        assert carrier_entry["carrier_id"] == 99

    def test_skips_inbox_without_twiml_app_sid(self):
        """A half-provisioned inbox is silently skipped, not a 503."""
        app = _build_app()
        user = _mock_user()
        _override_auth(app, user)
        _override_db(app)

        settings = _mock_settings()
        primary = _mock_inbox(twiml_app_sid=None, inbox_id=1)
        custom = _mock_custom_inbox(inbox_id=2, carrier_id=99, twiml_app_sid="AP_ok")

        mock_token = MagicMock()
        mock_token.to_jwt.return_value = "jwt"

        with (
            patch(f"{_MODULE}.settings", settings),
            patch(
                f"{_MODULE}.list_voice_inboxes_for_user",
                new_callable=AsyncMock,
                return_value=[primary, custom],
            ),
            patch(
                f"{_MODULE}.get_phone_credentials",
                return_value={
                    "twilio_account_sid": "AC",
                    "twilio_phone_number": "",
                    "twilio_api_key_sid": "SK",
                    "twilio_api_key_secret": "secret",
                    "twilio_auth_token": "",
                },
            ),
            patch(f"{_MODULE}.AccessToken", return_value=mock_token),
            patch(f"{_MODULE}.VoiceGrant"),
        ):
            client = TestClient(app)
            resp = client.post("/voice/tokens", json={"identities": []})

        assert resp.status_code == 200
        tokens = resp.json()["tokens"]
        assert [t["inbox_id"] for t in tokens] == [2]

    def test_skips_inbox_without_creds(self):
        """A custom inbox with no Twilio creds set is skipped, not a 503 —
        the user still gets Devices for their other inboxes."""
        app = _build_app()
        user = _mock_user()
        _override_auth(app, user)
        _override_db(app)

        settings = _mock_settings()
        primary = _mock_inbox(twiml_app_sid="AP_primary", inbox_id=1)
        custom = _mock_custom_inbox(inbox_id=2, carrier_id=99, twiml_app_sid="AP_ok")

        mock_token = MagicMock()
        mock_token.to_jwt.return_value = "jwt"

        with (
            patch(f"{_MODULE}.settings", settings),
            patch(
                f"{_MODULE}.list_voice_inboxes_for_user",
                new_callable=AsyncMock,
                return_value=[primary, custom],
            ),
            patch(
                f"{_MODULE}.get_phone_credentials",
                return_value={
                    "twilio_account_sid": "",
                    "twilio_phone_number": "",
                    "twilio_api_key_sid": "",
                    "twilio_api_key_secret": "",
                    "twilio_auth_token": "",
                },
            ),
            patch(f"{_MODULE}.AccessToken", return_value=mock_token),
            patch(f"{_MODULE}.VoiceGrant"),
        ):
            client = TestClient(app)
            resp = client.post("/voice/tokens", json={"identities": []})

        assert resp.status_code == 200
        tokens = resp.json()["tokens"]
        assert [t["inbox_id"] for t in tokens] == [1]

    def test_returns_empty_list_when_no_accessible_inboxes(self):
        """User with no inbox memberships and no admin role gets an empty
        list — not a 503. Browser hides voice features in that case."""
        app = _build_app()
        user = _mock_user()
        _override_auth(app, user)
        _override_db(app)

        with (
            patch(f"{_MODULE}.settings", _mock_settings()),
            patch(
                f"{_MODULE}.list_voice_inboxes_for_user",
                new_callable=AsyncMock,
                return_value=[],
            ),
        ):
            client = TestClient(app)
            resp = client.post("/voice/tokens", json={"identities": []})

        assert resp.status_code == 200
        assert resp.json() == {"tokens": [], "skipped": []}

    def test_reuses_identity_when_caller_passes_matching_one(self):
        """Identity reuse keeps presence/heartbeat entries stable across
        the hourly tokenWillExpire refresh."""
        app = _build_app()
        user = _mock_user(user_id=7)
        _override_auth(app, user)
        _override_db(app)

        primary = _mock_inbox(twiml_app_sid="AP_primary", inbox_id=3)
        existing_identity = "operator-7-3-deadbeef"

        mock_token = MagicMock()
        mock_token.to_jwt.return_value = "jwt"

        with (
            patch(f"{_MODULE}.settings", _mock_settings()),
            patch(
                f"{_MODULE}.list_voice_inboxes_for_user",
                new_callable=AsyncMock,
                return_value=[primary],
            ),
            patch(f"{_MODULE}.AccessToken", return_value=mock_token) as mock_at,
            patch(f"{_MODULE}.VoiceGrant"),
        ):
            client = TestClient(app)
            resp = client.post(
                "/voice/tokens", json={"identities": [existing_identity]}
            )

        assert resp.status_code == 200
        assert resp.json()["tokens"][0]["identity"] == existing_identity
        # AccessToken called with the reused identity.
        _, kwargs = mock_at.call_args
        assert kwargs["identity"] == existing_identity

    def test_ignores_other_users_identity(self):
        """An identity belonging to another user can't be reused — the
        backend mints a fresh one for the calling user."""
        app = _build_app()
        user = _mock_user(user_id=7)
        _override_auth(app, user)
        _override_db(app)

        primary = _mock_inbox(twiml_app_sid="AP_primary", inbox_id=3)
        # Belongs to user 99, not 7.
        foreign_identity = "operator-99-3-cafef00d"

        mock_token = MagicMock()
        mock_token.to_jwt.return_value = "jwt"

        with (
            patch(f"{_MODULE}.settings", _mock_settings()),
            patch(
                f"{_MODULE}.list_voice_inboxes_for_user",
                new_callable=AsyncMock,
                return_value=[primary],
            ),
            patch(f"{_MODULE}.AccessToken", return_value=mock_token),
            patch(f"{_MODULE}.VoiceGrant"),
        ):
            client = TestClient(app)
            resp = client.post("/voice/tokens", json={"identities": [foreign_identity]})

        assert resp.status_code == 200
        identity = resp.json()["tokens"][0]["identity"]
        assert identity != foreign_identity
        assert identity.startswith("operator-7-3-")

    def test_custom_inbox_uses_carrier_creds_for_token(self):
        """Custom inbox tokens are signed with the carrier's account SID +
        API key, never the platform settings creds."""
        app = _build_app()
        user = _mock_user(user_id=5)
        _override_auth(app, user)
        _override_db(app)

        custom = _mock_custom_inbox(
            inbox_id=2, carrier_id=99, twiml_app_sid="AP_carrier"
        )

        mock_token = MagicMock()
        mock_token.to_jwt.return_value = "jwt"

        with (
            patch(f"{_MODULE}.settings", _mock_settings(account_sid="AC_PLATFORM")),
            patch(
                f"{_MODULE}.list_voice_inboxes_for_user",
                new_callable=AsyncMock,
                return_value=[custom],
            ),
            patch(
                f"{_MODULE}.get_phone_credentials",
                return_value={
                    "twilio_account_sid": "AC_CARRIER",
                    "twilio_phone_number": "+1555",
                    "twilio_api_key_sid": "SK_CARRIER",
                    "twilio_api_key_secret": "carrier_secret",
                    "twilio_auth_token": "",
                },
            ),
            patch(f"{_MODULE}.AccessToken", return_value=mock_token) as mock_at,
            patch(f"{_MODULE}.VoiceGrant"),
        ):
            client = TestClient(app)
            resp = client.post("/voice/tokens", json={"identities": []})

        assert resp.status_code == 200
        args, kwargs = mock_at.call_args
        # Account SID + API key SID + secret all from the carrier, not platform.
        assert args == ("AC_CARRIER", "SK_CARRIER", "carrier_secret")
        assert kwargs["ttl"] == 3600


# ---------------------------------------------------------------------------
# Busy-presence helpers — multi-inbox concurrency lock
# ---------------------------------------------------------------------------


class _BusyRedisStub:
    """Tiny in-memory stand-in for the two sorted sets the helpers consult.

    Keeps things synchronous-looking while still satisfying the AsyncMock
    surface the helpers expect (``zrangebyscore`` / ``zremrangebyscore`` /
    ``zadd`` / ``zrem``).
    """

    def __init__(self) -> None:
        # member -> expiry_ts. Expired entries are pruned on read.
        self.online: dict[str, int] = {}
        self.busy: dict[str, int] = {}
        # Plain sets (the per-user record of minted identities).
        self.sets: dict[str, set[str]] = {}
        self.expiries: dict[str, int] = {}

    async def smembers(self, key):
        return set(self.sets.get(key, set()))

    async def sadd(self, key, *members):
        bucket = self.sets.setdefault(key, set())
        before = len(bucket)
        bucket.update(members)
        return len(bucket) - before

    async def expire(self, key, seconds):
        self.expiries[key] = seconds
        return True

    def _bucket(self, key):
        decoded = key.decode() if isinstance(key, bytes) else key
        return self.busy if decoded == "uc:voice:busy" else self.online

    async def zrangebyscore(self, key, lo, _hi):
        bucket = self._bucket(key)
        floor = -(10**12) if lo in ("-inf", "+inf") else int(lo)
        return [m for m, score in bucket.items() if score >= floor]

    async def zrevrangebyscore(self, key, _hi, lo):
        # Same membership filter as zrangebyscore — just sort descending
        # so the newest-heartbeat identity comes first. Production code's
        # dedupe relies on this ordering to pick live identities over
        # stale ones in the TTL window.
        bucket = self._bucket(key)
        floor = -(10**12) if lo in ("-inf", "+inf") else int(lo)
        members = [(m, score) for m, score in bucket.items() if score >= floor]
        members.sort(key=lambda x: x[1], reverse=True)
        return [m for m, _ in members]

    async def zremrangebyscore(self, key, _lo, hi):
        bucket = self._bucket(key)
        ceil_ = int(hi) if hi not in ("-inf", "+inf") else 10**12
        stale = [m for m, score in bucket.items() if score <= ceil_]
        for m in stale:
            del bucket[m]
        return len(stale)

    async def zadd(self, key, mapping):
        self._bucket(key).update(mapping)
        return len(mapping)

    async def zrem(self, key, *members):
        bucket = self._bucket(key)
        return sum(1 for m in members if bucket.pop(m, None) is not None)


class TestBusyPresenceHelpers:
    """``get_busy_user_ids`` / ``is_user_busy`` derive user-level state from
    the per-identity busy sorted set, with TTL pruning baked in."""

    async def test_busy_user_ids_extracts_user_id_from_identity(self):
        from src.api.v1.endpoints.uc_twilio_voice import get_busy_user_ids

        redis = _BusyRedisStub()
        await redis.zadd("uc:voice:busy", {"operator-7-aabb": 9_999_999_999})
        await redis.zadd("uc:voice:busy", {"operator-12-ccdd": 9_999_999_999})

        ids = await get_busy_user_ids(redis)
        assert ids == {7, 12}

    async def test_busy_user_ids_ignores_malformed_entries(self):
        from src.api.v1.endpoints.uc_twilio_voice import get_busy_user_ids

        redis = _BusyRedisStub()
        await redis.zadd(
            "uc:voice:busy",
            {"operator-3-aabb": 9_999_999_999, "garbage-entry": 9_999_999_999},
        )

        ids = await get_busy_user_ids(redis)
        assert ids == {3}

    async def test_busy_user_ids_prunes_stale_entries(self):
        """Entries past TTL are removed from the sorted set in place — a
        crashed browser must not leave the user locked out forever."""
        import time

        from src.api.v1.endpoints.uc_twilio_voice import get_busy_user_ids

        redis = _BusyRedisStub()
        now = int(time.time())
        await redis.zadd("uc:voice:busy", {"operator-3-stale": now - 10})
        await redis.zadd("uc:voice:busy", {"operator-4-fresh": now + 60})

        ids = await get_busy_user_ids(redis)
        assert ids == {4}
        # Pruned in place — the next call sees only the live entry.
        assert "operator-3-stale" not in redis.busy

    async def test_is_user_busy_true_when_any_identity_engaged(self):
        """One tab on a call locks the user across all their other tabs."""
        from src.api.v1.endpoints.uc_twilio_voice import is_user_busy

        redis = _BusyRedisStub()
        await redis.zadd("uc:voice:busy", {"operator-9-tabA": 9_999_999_999})

        assert await is_user_busy(redis, 9) is True
        assert await is_user_busy(redis, 10) is False


class TestHeartbeatBusyState:
    """``/heartbeat`` toggles the busy entry based on the browser-reported
    ``is_busy`` flag, with the same TTL semantics as presence."""

    def _make_app(
        self,
        user_id: int = 5,
        minted: tuple[str, ...] = (
            "operator-5-1-aa",
            "operator-5-2-bb",
            "operator-5-3-cc",
        ),
    ):
        # /heartbeat and /offline are deliberately DB-free: they resolve the
        # caller through get_current_user_id (JWT-only), not the session-
        # opening get_current_active_user — so that's the dependency to
        # override here.
        from src.api.deps import get_current_user_id, get_uc_redis

        app = FastAPI()
        app.include_router(uc_twilio_voice.router, prefix="/voice")

        async def _user_id():
            return user_id

        redis = _BusyRedisStub()
        # The identities this user's tokens were minted with.
        redis.sets[f"uc:voice:identities:{user_id}"] = set(minted)

        async def _redis():
            return redis

        async def _no_db():
            # Only an identity missing from the minted record reaches the
            # database; the tests that need that patch the check itself.
            yield None

        from fleetmule_core.db.session import get_db

        app.dependency_overrides[get_current_user_id] = _user_id
        app.dependency_overrides[get_uc_redis] = _redis
        app.dependency_overrides[get_db] = _no_db
        return app, redis

    def test_heartbeat_with_is_busy_true_registers_busy(self):
        app, redis = self._make_app(user_id=5)
        client = TestClient(app)

        resp = client.post(
            "/voice/heartbeat",
            json={"identity": "operator-5-aabb", "is_busy": True},
        )

        assert resp.status_code == 200
        assert "operator-5-aabb" in redis.busy
        assert "operator-5-aabb" in redis.online

    def test_heartbeat_with_is_busy_false_clears_busy_immediately(self):
        """When the call ends and the heartbeat flips back to false, the
        busy entry is removed right away — no waiting for TTL — so the
        next inbound call can ring this user without delay."""
        app, redis = self._make_app(user_id=5)
        # Pre-seed busy as if a prior heartbeat reported is_busy=True.
        redis.busy["operator-5-aabb"] = 9_999_999_999

        client = TestClient(app)
        resp = client.post(
            "/voice/heartbeat",
            json={"identity": "operator-5-aabb", "is_busy": False},
        )

        assert resp.status_code == 200
        assert "operator-5-aabb" not in redis.busy

    def test_heartbeat_default_is_busy_false_clears_lingering_entry(self):
        """Old clients that don't send the field default to available so
        we don't accidentally lock them in busy from an earlier state."""
        app, redis = self._make_app(user_id=5)
        redis.busy["operator-5-aabb"] = 9_999_999_999

        client = TestClient(app)
        resp = client.post(
            "/voice/heartbeat",
            json={"identity": "operator-5-aabb"},
        )

        assert resp.status_code == 200
        assert "operator-5-aabb" not in redis.busy

    def test_heartbeat_rejects_other_users_identity_for_busy_toggle(self):
        """Identity ownership check fires before busy state mutation so
        user A can't flip user B's busy lock."""
        app, redis = self._make_app(user_id=5)
        redis.busy["operator-9-other"] = 9_999_999_999

        client = TestClient(app)
        resp = client.post(
            "/voice/heartbeat",
            json={"identity": "operator-9-other", "is_busy": False},
        )

        assert resp.status_code == 403
        # Lock unchanged.
        assert "operator-9-other" in redis.busy


class TestBatchedPresence:
    """One request per tick carrying every identity the browser holds,
    refreshed via multi-member ZADD/ZREM."""

    _make_app = TestHeartbeatBusyState._make_app

    def test_heartbeat_batch_registers_every_identity(self):
        app, redis = self._make_app(user_id=5)
        client = TestClient(app)

        idents = ["operator-5-1-aa", "operator-5-2-bb", "operator-5-3-cc"]
        resp = client.post(
            "/voice/heartbeat",
            json={"identities": idents, "is_busy": True},
        )

        assert resp.status_code == 200
        assert resp.json() == {"ok": True, "count": 3}
        for ident in idents:
            assert ident in redis.online
            assert ident in redis.busy

    def test_heartbeat_batch_clears_busy_for_every_identity(self):
        app, redis = self._make_app(user_id=5)
        idents = ["operator-5-1-aa", "operator-5-2-bb"]
        for ident in idents:
            redis.busy[ident] = 9_999_999_999

        client = TestClient(app)
        resp = client.post(
            "/voice/heartbeat",
            json={"identities": idents, "is_busy": False},
        )

        assert resp.status_code == 200
        assert not redis.busy
        for ident in idents:
            assert ident in redis.online

    def test_heartbeat_batch_with_one_forged_identity_writes_nothing(self):
        """All-or-nothing: a forged entry rejects the whole batch before any
        write, matching the single-identity 403 semantics — never silently
        dropping the bad entry while refreshing the rest."""
        app, redis = self._make_app(user_id=5)
        client = TestClient(app)

        resp = client.post(
            "/voice/heartbeat",
            json={"identities": ["operator-5-1-aa", "operator-9-1-zz"]},
        )

        assert resp.status_code == 403
        assert not redis.online
        assert not redis.busy

    def test_heartbeat_merges_legacy_field_with_batch(self):
        """A body carrying both the legacy singular field and the batch
        refreshes the union (rollout window: cached SPA + new SPA shapes)."""
        app, redis = self._make_app(user_id=5)
        client = TestClient(app)

        resp = client.post(
            "/voice/heartbeat",
            json={
                "identity": "operator-5-1-aa",
                "identities": ["operator-5-1-aa", "operator-5-2-bb"],
            },
        )

        assert resp.status_code == 200
        assert resp.json()["count"] == 2
        assert set(redis.online) == {"operator-5-1-aa", "operator-5-2-bb"}

    def test_heartbeat_empty_body_is_a_noop(self):
        app, redis = self._make_app(user_id=5)
        client = TestClient(app)

        resp = client.post("/voice/heartbeat", json={})

        assert resp.status_code == 200
        assert resp.json() == {"ok": True, "count": 0}
        assert not redis.online

    def test_offline_batch_removes_presence_and_busy_for_all(self):
        app, redis = self._make_app(user_id=5)
        idents = ["operator-5-1-aa", "operator-5-2-bb"]
        for ident in idents:
            redis.online[ident] = 9_999_999_999
            redis.busy[ident] = 9_999_999_999

        client = TestClient(app)
        resp = client.post("/voice/offline", json={"identities": idents})

        assert resp.status_code == 200
        assert not redis.online
        assert not redis.busy

    def test_offline_batch_with_forged_identity_removes_nothing(self):
        app, redis = self._make_app(user_id=5)
        redis.online["operator-9-1-zz"] = 9_999_999_999

        client = TestClient(app)
        resp = client.post(
            "/voice/offline",
            json={"identities": ["operator-5-1-aa", "operator-9-1-zz"]},
        )

        assert resp.status_code == 403
        assert "operator-9-1-zz" in redis.online


# ---------------------------------------------------------------------------
# POST /calls/{call_sid}/summarize
# ---------------------------------------------------------------------------


def _mock_uc_message(
    *,
    carrier_id: int | None = None,
    transcript_status: str | None = "ready",
    dialogue: str | None = "hello world",
    summary_status: str | None = None,
) -> MagicMock:
    """Build a UcMessage stub for the summarize endpoint.

    ``content_attributes`` mirrors the shape the endpoint reads:
    ``{"data": {"transcript": {...}, "summary": {...}}}``.
    """
    msg = MagicMock()
    msg.carrier_id = carrier_id
    transcript: dict = {}
    if transcript_status is not None:
        transcript["status"] = transcript_status
    if dialogue is not None:
        transcript["dialogue"] = dialogue
    summary: dict = {}
    if summary_status is not None:
        summary["status"] = summary_status
    msg.content_attributes = {"data": {"transcript": transcript, "summary": summary}}
    return msg


def _override_uc_db(app: FastAPI, message: MagicMock | None):
    """Override get_uc_db so the endpoint's ``select(UcMessage)`` returns
    *message* (or None) from ``result.first()``."""
    from src.api.deps import get_uc_db

    result = MagicMock()
    result.first.return_value = message
    db = AsyncMock()
    db.exec.return_value = result

    async def _fake_uc_db():
        yield db

    app.dependency_overrides[get_uc_db] = _fake_uc_db
    return db


def _override_main_db_for_membership(app: FastAPI, *, is_member: bool):
    """Override get_db so ``select(UserCarrierRole)`` returns a row
    (membership exists) or None (no membership)."""
    from fleetmule_core.db.session import get_db

    result = MagicMock()
    result.first.return_value = 99 if is_member else None
    db = AsyncMock()
    db.exec.return_value = result

    async def _fake_db():
        yield db

    app.dependency_overrides[get_db] = _fake_db


def _build_summarize_app(
    user: MagicMock,
    *,
    message: MagicMock | None,
    is_carrier_member: bool = True,
) -> FastAPI:
    app = FastAPI()
    app.include_router(uc_twilio_voice.router, prefix="/voice")
    _override_auth(app, user)
    _override_uc_db(app, message)
    _override_main_db_for_membership(app, is_member=is_carrier_member)
    return app


def _mock_regular_user(user_id: int = 5) -> MagicMock:
    """Non-admin user — the carrier-membership check applies."""
    from fleetmule_core.models.user import SystemRoleEnum

    user = _mock_user(user_id=user_id)
    user.role = SystemRoleEnum.user
    return user


def _mock_admin_user(user_id: int = 1) -> MagicMock:
    """Admin user — bypasses the carrier-membership check."""
    from fleetmule_core.models.user import SystemRoleEnum

    user = _mock_user(user_id=user_id)
    user.role = SystemRoleEnum.admin
    return user


class TestTriggerCallSummary:
    """``POST /calls/{call_sid}/summarize`` dispatches the AI-summary task
    when the transcript is ready, with idempotent short-circuits for
    cached/in-flight summaries and a 409 when the transcript isn't ready
    yet. Non-admin users only see calls belonging to a carrier they're a
    member of."""

    def test_unknown_call_sid_returns_404(self):
        app = _build_summarize_app(_mock_admin_user(), message=None)

        with patch(f"{_MODULE}.celery_app") as mock_celery:
            client = TestClient(app)
            resp = client.post("/voice/calls/CA_missing/summarize")

        assert resp.status_code == 404
        mock_celery.send_task.assert_not_called()

    def test_non_admin_without_carrier_membership_returns_404(self):
        """A non-admin user must not learn that a call exists in a carrier
        they don't belong to — the endpoint returns 404, not 403, to avoid
        leaking call_sid existence."""
        message = _mock_uc_message(carrier_id=42)
        app = _build_summarize_app(
            _mock_regular_user(), message=message, is_carrier_member=False
        )

        with patch(f"{_MODULE}.celery_app") as mock_celery:
            client = TestClient(app)
            resp = client.post("/voice/calls/CA_xyz/summarize")

        assert resp.status_code == 404
        mock_celery.send_task.assert_not_called()

    def test_non_admin_with_carrier_membership_queues_summary(self):
        message = _mock_uc_message(
            carrier_id=42, transcript_status="ready", dialogue="agent: hello"
        )
        app = _build_summarize_app(
            _mock_regular_user(), message=message, is_carrier_member=True
        )

        with patch(f"{_MODULE}.celery_app") as mock_celery:
            client = TestClient(app)
            resp = client.post("/voice/calls/CA_xyz/summarize")

        assert resp.status_code == 202
        data = resp.json()
        assert data == {"ok": True, "call_sid": "CA_xyz", "summary_status": "queued"}
        mock_celery.send_task.assert_called_once_with(
            "src.workers.tasks.uc_calls.process_call_summary",
            args=[{"CallSid": "CA_xyz"}],
        )

    def test_admin_without_carrier_membership_returns_404(self):
        """Per RBAC v2 admins do NOT bypass the carrier-membership guard
        for carrier-scoped messages — they must hold an explicit
        user_carrier_roles row, same as everyone else."""
        message = _mock_uc_message(carrier_id=42)
        app = _build_summarize_app(
            _mock_admin_user(), message=message, is_carrier_member=False
        )

        with patch(f"{_MODULE}.celery_app") as mock_celery:
            client = TestClient(app)
            resp = client.post("/voice/calls/CA_xyz/summarize")

        assert resp.status_code == 404
        mock_celery.send_task.assert_not_called()

    def test_transcript_not_ready_returns_409(self):
        message = _mock_uc_message(transcript_status="processing", dialogue=None)
        app = _build_summarize_app(_mock_admin_user(), message=message)

        with patch(f"{_MODULE}.celery_app") as mock_celery:
            client = TestClient(app)
            resp = client.post("/voice/calls/CA_xyz/summarize")

        assert resp.status_code == 409
        assert "transcript" in resp.json()["detail"].lower()
        mock_celery.send_task.assert_not_called()

    def test_empty_dialogue_returns_409(self):
        """Status=ready but dialogue is whitespace-only — nothing to feed
        the model, so refuse instead of paying for an empty Gemini call."""
        message = _mock_uc_message(transcript_status="ready", dialogue="   ")
        app = _build_summarize_app(_mock_admin_user(), message=message)

        with patch(f"{_MODULE}.celery_app") as mock_celery:
            client = TestClient(app)
            resp = client.post("/voice/calls/CA_xyz/summarize")

        assert resp.status_code == 409
        mock_celery.send_task.assert_not_called()

    def test_cached_ready_summary_short_circuits(self):
        """Idempotent: a finished summary returns ``ready`` and does not
        re-dispatch the task — the modal opens repeatedly during a call,
        and each open must not retrigger a paid Gemini run."""
        message = _mock_uc_message(
            transcript_status="ready",
            dialogue="dialogue",
            summary_status="ready",
        )
        app = _build_summarize_app(_mock_admin_user(), message=message)

        with patch(f"{_MODULE}.celery_app") as mock_celery:
            client = TestClient(app)
            resp = client.post("/voice/calls/CA_xyz/summarize")

        assert resp.status_code == 202
        assert resp.json()["summary_status"] == "ready"
        mock_celery.send_task.assert_not_called()

    def test_in_flight_summary_short_circuits(self):
        """A summary already being generated by a previous request must
        not be re-queued — the second request observes ``processing``."""
        message = _mock_uc_message(
            transcript_status="ready",
            dialogue="dialogue",
            summary_status="processing",
        )
        app = _build_summarize_app(_mock_admin_user(), message=message)

        with patch(f"{_MODULE}.celery_app") as mock_celery:
            client = TestClient(app)
            resp = client.post("/voice/calls/CA_xyz/summarize")

        assert resp.status_code == 202
        assert resp.json()["summary_status"] == "processing"
        mock_celery.send_task.assert_not_called()

    def test_regenerate_bypasses_cached_summary(self):
        """``?regenerate=true`` is the retry button after a failed
        summary — it must re-dispatch even when a cached entry exists."""
        message = _mock_uc_message(
            transcript_status="ready",
            dialogue="dialogue",
            summary_status="ready",
        )
        app = _build_summarize_app(_mock_admin_user(), message=message)

        with patch(f"{_MODULE}.celery_app") as mock_celery:
            client = TestClient(app)
            resp = client.post("/voice/calls/CA_xyz/summarize?regenerate=true")

        assert resp.status_code == 202
        assert resp.json()["summary_status"] == "queued"
        mock_celery.send_task.assert_called_once()


# ---------------------------------------------------------------------------
# POST /calls/{call_sid}/transcribe
# ---------------------------------------------------------------------------


def _mock_transcribe_message(
    *,
    carrier_id: int | None = None,
    call_recording_url: str | None = "https://api.twilio.com/rec.mp3",
    recording_url: str | None = None,
    provider: str | None = None,
    transcript_status: str | None = None,
    dialogue: str | None = None,
) -> MagicMock:
    """Build a UcMessage stub for the transcribe and recording endpoints.

    Shaped the way each ingest writes the call: Twilio's leaves ``provider``
    unset and records the call in ``call_recording_url`` and a voicemail in
    ``recording_url``; RingCentral's stamps ``provider="ringcentral"`` and
    records the call in ``recording_url``.
    """
    msg = MagicMock()
    msg.carrier_id = carrier_id
    data: dict = {}
    if provider is not None:
        data["provider"] = provider
    if call_recording_url is not None:
        data["call_recording_url"] = call_recording_url
    if recording_url is not None:
        data["recording_url"] = recording_url
    transcript: dict = {}
    if transcript_status is not None:
        transcript["status"] = transcript_status
    if dialogue is not None:
        transcript["dialogue"] = dialogue
    if transcript:
        data["transcript"] = transcript
    msg.content_attributes = {"data": data}
    return msg


class TestTriggerCallTranscription:
    """``POST /calls/{call_sid}/transcribe`` enqueues transcription for a
    recorded call. It 404s for unknown/invisible calls, 409s when no
    recording is attached, short-circuits cached/in-flight transcripts, and
    picks the Twilio vs RingCentral task based on which recording field is
    present. Tenant isolation mirrors the summarize route."""

    def test_unknown_call_sid_returns_404(self):
        app = _build_summarize_app(_mock_admin_user(), message=None)

        with patch(f"{_MODULE}.celery_app") as mock_celery:
            client = TestClient(app)
            resp = client.post("/voice/calls/CA_missing/transcribe")

        assert resp.status_code == 404
        mock_celery.send_task.assert_not_called()

    def test_non_admin_without_carrier_membership_returns_404(self):
        """A non-admin must not learn a call exists in a carrier they don't
        belong to — 404, not 403, to avoid leaking call_sid existence."""
        message = _mock_transcribe_message(carrier_id=42)
        app = _build_summarize_app(
            _mock_regular_user(), message=message, is_carrier_member=False
        )

        with patch(f"{_MODULE}.celery_app") as mock_celery:
            client = TestClient(app)
            resp = client.post("/voice/calls/CA_xyz/transcribe")

        assert resp.status_code == 404
        mock_celery.send_task.assert_not_called()

    def test_admin_without_carrier_membership_returns_404(self):
        """Per RBAC v2 admins do NOT bypass the carrier-membership guard for
        carrier-scoped messages."""
        message = _mock_transcribe_message(carrier_id=42)
        app = _build_summarize_app(
            _mock_admin_user(), message=message, is_carrier_member=False
        )

        with patch(f"{_MODULE}.celery_app") as mock_celery:
            client = TestClient(app)
            resp = client.post("/voice/calls/CA_xyz/transcribe")

        assert resp.status_code == 404
        mock_celery.send_task.assert_not_called()

    def test_no_recording_attached_returns_409(self):
        """Neither provider's recording field is set — nothing to transcribe."""
        message = _mock_transcribe_message(call_recording_url=None, recording_url=None)
        app = _build_summarize_app(_mock_admin_user(), message=message)

        with patch(f"{_MODULE}.celery_app") as mock_celery:
            client = TestClient(app)
            resp = client.post("/voice/calls/CA_xyz/transcribe")

        assert resp.status_code == 409
        assert "recording" in resp.json()["detail"].lower()
        mock_celery.send_task.assert_not_called()

    def test_twilio_recording_queues_twilio_task(self):
        message = _mock_transcribe_message(
            call_recording_url="https://api.twilio.com/rec.mp3"
        )
        app = _build_summarize_app(_mock_admin_user(), message=message)

        with patch(f"{_MODULE}.celery_app") as mock_celery:
            client = TestClient(app)
            resp = client.post("/voice/calls/CA_xyz/transcribe")

        assert resp.status_code == 202
        assert resp.json() == {
            "ok": True,
            "call_sid": "CA_xyz",
            "transcript_status": "queued",
        }
        mock_celery.send_task.assert_called_once_with(
            "src.workers.tasks.uc_calls.process_call_transcription",
            args=[{"CallSid": "CA_xyz"}],
        )

    def test_ringcentral_recording_queues_ringcentral_task(self):
        """A RingCentral call's recording goes to the Gemini-audio RingCentral
        task instead."""
        message = _mock_transcribe_message(
            call_recording_url=None,
            recording_url="https://media.ringcentral.com/rec",
            provider="ringcentral",
        )
        app = _build_summarize_app(_mock_admin_user(), message=message)

        with patch(f"{_MODULE}.celery_app") as mock_celery:
            client = TestClient(app)
            resp = client.post("/voice/calls/CA_xyz/transcribe")

        assert resp.status_code == 202
        assert resp.json()["transcript_status"] == "queued"
        mock_celery.send_task.assert_called_once_with(
            "src.workers.tasks.uc_calls.process_ringcentral_call_transcription",
            args=[{"CallSid": "CA_xyz"}],
        )

    def test_twilio_voicemail_is_not_sent_to_ringcentral(self):
        """A Twilio voicemail sits in ``recording_url``, the field RingCentral
        uses for its recordings. It is not a call recording either — Voice
        Intelligence has nothing to reference it by — so it is refused rather
        than dispatched to either task."""
        message = _mock_transcribe_message(
            call_recording_url=None,
            recording_url="https://api.twilio.com/2010-04-01/Recordings/RE1",
        )
        app = _build_summarize_app(_mock_admin_user(), message=message)

        with patch(f"{_MODULE}.celery_app") as mock_celery:
            client = TestClient(app)
            resp = client.post("/voice/calls/CA_xyz/transcribe")

        assert resp.status_code == 409
        assert "voicemail" in resp.json()["detail"].lower()
        mock_celery.send_task.assert_not_called()

    def test_cached_ready_transcript_short_circuits(self):
        """An already-ready transcript returns ``ready`` and does not
        re-dispatch — the modal re-opens during a call and must not re-run."""
        message = _mock_transcribe_message(
            transcript_status="ready", dialogue="agent: hello"
        )
        app = _build_summarize_app(_mock_admin_user(), message=message)

        with patch(f"{_MODULE}.celery_app") as mock_celery:
            client = TestClient(app)
            resp = client.post("/voice/calls/CA_xyz/transcribe")

        assert resp.status_code == 202
        assert resp.json()["transcript_status"] == "ready"
        mock_celery.send_task.assert_not_called()

    def test_in_flight_transcript_short_circuits(self):
        """A transcript already processing must not be re-queued."""
        message = _mock_transcribe_message(transcript_status="processing")
        app = _build_summarize_app(_mock_admin_user(), message=message)

        with patch(f"{_MODULE}.celery_app") as mock_celery:
            client = TestClient(app)
            resp = client.post("/voice/calls/CA_xyz/transcribe")

        assert resp.status_code == 202
        assert resp.json()["transcript_status"] == "processing"
        mock_celery.send_task.assert_not_called()

    def test_regenerate_bypasses_cached_transcript(self):
        """``?regenerate=true`` is the retry path — it re-dispatches even when
        a ready transcript is cached (used when only the summary half failed)."""
        message = _mock_transcribe_message(
            transcript_status="ready", dialogue="agent: hello"
        )
        app = _build_summarize_app(_mock_admin_user(), message=message)

        with patch(f"{_MODULE}.celery_app") as mock_celery:
            client = TestClient(app)
            resp = client.post("/voice/calls/CA_xyz/transcribe?regenerate=true")

        assert resp.status_code == 202
        assert resp.json()["transcript_status"] == "queued"
        mock_celery.send_task.assert_called_once()


# ---------------------------------------------------------------------------
# GET /recording/{call_sid}
# ---------------------------------------------------------------------------


class TestCallRecordingProxy:
    """``GET /recording/{call_sid}`` serves a call's audio from the provider
    that recorded it. The provider is the one RingCentral stamps on its call
    messages, not which recording field is set: a Twilio voicemail uses the
    same ``recording_url`` field as a RingCentral recording."""

    def _get(self, message: MagicMock, *, twilio_status: int = 200):
        app = _build_summarize_app(_mock_admin_user(), message=message)
        twilio_resp = MagicMock(status_code=twilio_status, content=b"RIFFwav")
        http = AsyncMock()
        http.get = AsyncMock(return_value=twilio_resp)
        http_cm = MagicMock()
        http_cm.__aenter__ = AsyncMock(return_value=http)
        http_cm.__aexit__ = AsyncMock(return_value=False)
        ringcentral = AsyncMock(return_value=Response(content=b"rc"))
        with (
            patch(
                f"{_MODULE}.authenticate_request",
                new=AsyncMock(return_value=_mock_admin_user()),
            ),
            patch(
                f"{_MODULE}.resolve_recording_auth",
                new=AsyncMock(return_value=("SKsid", "secret")),
            ),
            patch(f"{_MODULE}.httpx.AsyncClient", return_value=http_cm),
            patch(f"{_MODULE}._proxy_ringcentral_recording", new=ringcentral),
        ):
            resp = TestClient(app).get("/voice/recording/CA_xyz")
        return resp, http, ringcentral

    def test_a_twilio_voicemail_is_fetched_from_twilio(self):
        message = _mock_transcribe_message(
            call_recording_url=None,
            recording_url="https://api.twilio.com/2010-04-01/Recordings/RE1",
        )
        resp, http, ringcentral = self._get(message)

        assert resp.status_code == 200
        assert resp.content == b"RIFFwav"
        ringcentral.assert_not_awaited()
        http.get.assert_awaited_once()
        assert http.get.await_args.args[0] == (
            "https://api.twilio.com/2010-04-01/Recordings/RE1.wav"
        )
        assert http.get.await_args.kwargs["auth"] == ("SKsid", "secret")

    def test_a_twilio_call_recording_is_fetched_from_twilio(self):
        message = _mock_transcribe_message(
            call_recording_url="https://api.twilio.com/2010-04-01/Recordings/RE2"
        )
        resp, http, ringcentral = self._get(message)

        assert resp.status_code == 200
        ringcentral.assert_not_awaited()
        assert http.get.await_args.args[0].endswith("/RE2.wav")

    def test_a_ringcentral_recording_goes_through_ringcentral(self):
        message = _mock_transcribe_message(
            call_recording_url=None,
            recording_url="https://media.ringcentral.com/rec",
            provider="ringcentral",
        )
        resp, http, ringcentral = self._get(message)

        assert resp.content == b"rc"
        ringcentral.assert_awaited_once()
        http.get.assert_not_awaited()

    def test_a_call_with_no_recording_is_not_found(self):
        message = _mock_transcribe_message(call_recording_url=None)
        resp, http, ringcentral = self._get(message)

        assert resp.status_code == 404
        http.get.assert_not_awaited()
        ringcentral.assert_not_awaited()


class TestHeartbeatIdentityRecord:
    """The heartbeat accepts only identities minted for the caller: the
    ``operator-{user}-`` prefix alone let a user put any inbox id after it
    and ring — or show as busy — in another carrier's inbox."""

    _make_app = TestHeartbeatBusyState._make_app

    def test_identity_naming_an_inbox_never_minted_is_refused(self):
        app, redis = self._make_app(user_id=5)
        client = TestClient(app)

        with patch(
            f"{_MODULE}.identities_allowed_by_db", AsyncMock(return_value=False)
        ) as allowed:
            resp = client.post(
                "/voice/heartbeat",
                json={"identities": ["operator-5-1-aa", "operator-5-99-zz"]},
            )

        assert resp.status_code == 403
        assert not redis.online
        # Only the unrecorded identity was taken to the database.
        assert allowed.await_args.args[1:] == (5, ["operator-5-99-zz"])

    def test_minted_identity_needs_no_database(self):
        app, redis = self._make_app(user_id=5)
        client = TestClient(app)

        with patch(f"{_MODULE}.identities_allowed_by_db", AsyncMock()) as allowed:
            resp = client.post(
                "/voice/heartbeat", json={"identities": ["operator-5-2-bb"]}
            )

        assert resp.status_code == 200
        assert "operator-5-2-bb" in redis.online
        allowed.assert_not_awaited()

    def test_identity_minted_before_the_record_is_checked_once_then_recorded(self):
        app, redis = self._make_app(user_id=5, minted=())
        client = TestClient(app)

        with patch(
            f"{_MODULE}.identities_allowed_by_db", AsyncMock(return_value=True)
        ) as allowed:
            first = client.post(
                "/voice/heartbeat", json={"identities": ["operator-5-4-dd"]}
            )
            second = client.post(
                "/voice/heartbeat", json={"identities": ["operator-5-4-dd"]}
            )

        assert first.status_code == 200
        assert second.status_code == 200
        assert allowed.await_count == 1
        assert "operator-5-4-dd" in redis.sets["uc:voice:identities:5"]

    def test_offline_applies_the_same_check(self):
        app, redis = self._make_app(user_id=5)
        redis.online["operator-5-99-zz"] = 9_999_999_999
        client = TestClient(app)

        with patch(
            f"{_MODULE}.identities_allowed_by_db", AsyncMock(return_value=False)
        ):
            resp = client.post(
                "/voice/offline", json={"identities": ["operator-5-99-zz"]}
            )

        assert resp.status_code == 403
        assert "operator-5-99-zz" in redis.online

    def test_without_redis_the_prefix_check_still_applies(self):
        from fleetmule_core.db.session import get_db

        from src.api.deps import get_current_user_id

        app = FastAPI()
        app.include_router(uc_twilio_voice.router, prefix="/voice")

        async def _user_id():
            return 5

        async def _no_db():
            yield None

        app.dependency_overrides[get_current_user_id] = _user_id
        app.dependency_overrides[get_db] = _no_db
        client = TestClient(app)

        resp = client.post("/voice/offline", json={"identities": ["operator-9-1-zz"]})

        assert resp.status_code == 403


class TestMintRecordsIdentities:
    def test_every_minted_identity_is_recorded_for_the_user(self):
        from src.api.deps import get_uc_redis

        app = _build_app()
        user = _mock_user(user_id=3)
        _override_auth(app, user)
        _override_db(app)
        redis = _BusyRedisStub()
        redis.incr = AsyncMock(return_value=1)

        async def _redis():
            return redis

        app.dependency_overrides[get_uc_redis] = _redis
        inboxes = [
            _mock_inbox(twiml_app_sid="AP_a", inbox_id=7),
            _mock_inbox(twiml_app_sid="AP_b", inbox_id=8),
        ]
        mock_token = MagicMock()
        mock_token.to_jwt.return_value = "jwt"
        with (
            patch(f"{_MODULE}.settings", _mock_settings()),
            patch(
                f"{_MODULE}.list_voice_inboxes_for_user",
                new_callable=AsyncMock,
                return_value=inboxes,
            ),
            patch(f"{_MODULE}.AccessToken", return_value=mock_token),
            patch(f"{_MODULE}.VoiceGrant"),
        ):
            resp = TestClient(app).post("/voice/tokens", json={"identities": []})

        assert resp.status_code == 200, resp.text
        minted = {t["identity"] for t in resp.json()["tokens"]}
        assert len(minted) == 2
        assert redis.sets["uc:voice:identities:3"] == minted
        assert redis.expiries["uc:voice:identities:3"] > 3600
