"""Integration tests for the Twilio Voice SDK token + presence endpoints.

Covers:
  1. Admin user with valid Twilio creds + inbox with TwiML App SID → 200 with
     a token entry per accessible inbox.
  2. No accessible inboxes → empty list.
  3. Inbox without provisioned TwiML App SID is silently skipped.
  4. Unauthenticated request → 401.
  5. Identity reuse when caller passes their own identity.
  6. Foreign identity is ignored (fresh one issued).
  7. Heartbeat / offline identity-ownership enforcement.
  8. Per-user mint budget: refused past the limit before any DB work.
"""

from __future__ import annotations

from unittest.mock import AsyncMock, MagicMock, patch

import pytest
from fleetmule_core.models.user import User
from httpx import AsyncClient
from pydantic import SecretStr
from sqlmodel.ext.asyncio.session import AsyncSession

from src.api.deps import get_uc_redis
from src.main import app

URL = "/api/v1/unifiedchat/voice/tokens"
HEARTBEAT_URL = "/api/v1/unifiedchat/voice/heartbeat"
OFFLINE_URL = "/api/v1/unifiedchat/voice/offline"

_PATCH_SETTINGS = "src.api.v1.endpoints.uc_twilio_voice.settings"
_PATCH_RESOLVER = "src.api.v1.endpoints.uc_twilio_voice.list_voice_inboxes_for_user"


@pytest.fixture
def fake_redis():
    """Stub async Redis that records calls and survives zadd/zrem/zrangebyscore."""
    redis = AsyncMock()
    redis.zadd = AsyncMock(return_value=1)
    redis.zrem = AsyncMock(return_value=1)
    redis.zrangebyscore = AsyncMock(return_value=[])
    redis.zrevrangebyscore = AsyncMock(return_value=[])
    redis.zremrangebyscore = AsyncMock(return_value=0)
    # The mint budget's per-minute counter; 1 = first mint of the minute.
    redis.incr = AsyncMock(return_value=1)
    redis.expire = AsyncMock(return_value=True)
    # The per-user record of minted identities the heartbeat checks against.
    redis.smembers = AsyncMock(return_value=set())
    redis.sadd = AsyncMock(return_value=1)

    async def _override():
        return redis

    app.dependency_overrides[get_uc_redis] = _override
    try:
        yield redis
    finally:
        app.dependency_overrides.pop(get_uc_redis, None)


def _mock_settings(
    account_sid: str = "ACtest",
    api_key_sid: str = "SKtest",
    api_key_secret: str = "secret",
) -> MagicMock:
    """Return a settings mock with unifiedchat.twilio fields pre-populated."""
    mock = MagicMock()
    mock.unifiedchat.twilio.account_sid = account_sid
    mock.unifiedchat.twilio.api_key_sid = api_key_sid
    mock.unifiedchat.twilio.api_key_secret = SecretStr(api_key_secret)
    return mock


def _mock_inbox(twiml_app_sid: str | None = "AP123", inbox_id: int = 1) -> MagicMock:
    """Return a minimal primary-inbox mock — primary inboxes pull creds
    from the patched ``settings`` mock, so most tests can stick with this."""
    from fleetmule_core.models.uc_inbox import UcInboxType

    inbox = MagicMock()
    inbox.id = inbox_id
    inbox.carrier_id = None
    inbox.type = UcInboxType.primary
    inbox.twiml_app_sid = twiml_app_sid
    return inbox


class TestMintVoiceTokens:
    """POST /api/v1/unifiedchat/voice/tokens"""

    async def test_mint_voice_tokens_success_for_admin(
        self,
        client: AsyncClient,
        db: AsyncSession,
        admin_user: User,
        admin_token: str,
        fake_redis,
    ):
        """Admin user with valid Twilio creds and a provisioned primary inbox
        → 200 with one token entry, identity scoped to user+inbox, presence
        registered in Redis."""
        with (
            patch(_PATCH_SETTINGS, _mock_settings()),
            patch(_PATCH_RESOLVER, new=AsyncMock(return_value=[_mock_inbox("AP123")])),
        ):
            resp = await client.post(
                URL,
                headers={"Authorization": f"Bearer {admin_token}"},
                json={"identities": []},
            )

        assert resp.status_code == 200
        tokens = resp.json()["tokens"]
        assert len(tokens) == 1
        entry = tokens[0]
        assert isinstance(entry["token"], str) and entry["token"]
        assert entry["identity"].startswith(f"operator-{admin_user.id}-1-")
        assert entry["ttl"] == 3600
        assert entry["inbox_id"] == 1
        # Presence was registered on mint.
        fake_redis.zadd.assert_called_once()

    async def test_mint_voice_tokens_skips_inbox_without_twiml_app(
        self,
        client: AsyncClient,
        db: AsyncSession,
        admin_user: User,
        admin_token: str,
        fake_redis,
    ):
        """An inbox missing twiml_app_sid is silently skipped — no 503; the
        user just doesn't get a token for that inbox."""
        with (
            patch(_PATCH_SETTINGS, _mock_settings()),
            patch(
                _PATCH_RESOLVER,
                new=AsyncMock(return_value=[_mock_inbox(twiml_app_sid=None)]),
            ),
        ):
            resp = await client.post(
                URL,
                headers={"Authorization": f"Bearer {admin_token}"},
                json={"identities": []},
            )

        assert resp.status_code == 200
        assert resp.json()["tokens"] == []

    async def test_mint_voice_tokens_no_inboxes_returns_empty(
        self,
        client: AsyncClient,
        db: AsyncSession,
        admin_user: User,
        admin_token: str,
        fake_redis,
    ):
        """No accessible inboxes → empty list, not a 503."""
        with (
            patch(_PATCH_SETTINGS, _mock_settings()),
            patch(_PATCH_RESOLVER, new=AsyncMock(return_value=[])),
        ):
            resp = await client.post(
                URL,
                headers={"Authorization": f"Bearer {admin_token}"},
                json={"identities": []},
            )

        assert resp.status_code == 200
        assert resp.json()["tokens"] == []

    async def test_mint_voice_tokens_requires_auth(
        self,
        client: AsyncClient,
        db: AsyncSession,
    ):
        """No Authorization header → 401 Unauthorized."""
        resp = await client.post(URL)
        assert resp.status_code == 401

    async def test_mint_voice_tokens_reuses_identity_on_refresh(
        self,
        client: AsyncClient,
        db: AsyncSession,
        admin_user: User,
        admin_token: str,
        fake_redis,
    ):
        """When the caller passes an identity that matches an accessible
        inbox, the server reuses it so hourly token refreshes don't rotate
        the presence entry."""
        with (
            patch(_PATCH_SETTINGS, _mock_settings()),
            patch(_PATCH_RESOLVER, new=AsyncMock(return_value=[_mock_inbox("AP123")])),
        ):
            existing = f"operator-{admin_user.id}-1-deadbeef"
            resp = await client.post(
                URL,
                json={"identities": [existing]},
                headers={"Authorization": f"Bearer {admin_token}"},
            )

        assert resp.status_code == 200
        assert resp.json()["tokens"][0]["identity"] == existing

    async def test_mint_voice_tokens_rejects_foreign_identity(
        self,
        client: AsyncClient,
        db: AsyncSession,
        admin_user: User,
        admin_token: str,
        fake_redis,
    ):
        """An identity belonging to a different user is ignored — a fresh
        identity prefixed for the caller is issued instead."""
        with (
            patch(_PATCH_SETTINGS, _mock_settings()),
            patch(_PATCH_RESOLVER, new=AsyncMock(return_value=[_mock_inbox("AP123")])),
        ):
            foreign = f"operator-{admin_user.id + 999}-1-feedface"
            resp = await client.post(
                URL,
                json={"identities": [foreign]},
                headers={"Authorization": f"Bearer {admin_token}"},
            )

        assert resp.status_code == 200
        identity = resp.json()["tokens"][0]["identity"]
        assert identity != foreign
        assert identity.startswith(f"operator-{admin_user.id}-1-")


class TestMintVoiceTokensRateLimit:
    """POST /api/v1/unifiedchat/voice/tokens — per-user minute budget (ENG-890)."""

    async def test_mint_at_the_limit_is_served(
        self,
        client: AsyncClient,
        db: AsyncSession,
        admin_user: User,
        admin_token: str,
        fake_redis,
    ):
        """The last mint inside the budget still gets its tokens."""
        from src.api.v1.endpoints.uc_twilio_voice import VOICE_TOKEN_MINTS_PER_MINUTE

        fake_redis.incr.return_value = VOICE_TOKEN_MINTS_PER_MINUTE
        with (
            patch(_PATCH_SETTINGS, _mock_settings()),
            patch(_PATCH_RESOLVER, new=AsyncMock(return_value=[_mock_inbox("AP123")])),
        ):
            resp = await client.post(
                URL,
                headers={"Authorization": f"Bearer {admin_token}"},
                json={"identities": []},
            )

        assert resp.status_code == 200
        assert len(resp.json()["tokens"]) == 1
        # Counted per user and per clock minute; only the first mint of the
        # minute sets the counter's expiry.
        key = fake_redis.incr.await_args.args[0]
        assert key.startswith(f"uc:voice:mints:{admin_user.id}:")
        assert key not in [c.args[0] for c in fake_redis.expire.await_args_list]

    async def test_first_mint_of_the_minute_sets_the_counter_expiry(
        self,
        client: AsyncClient,
        db: AsyncSession,
        admin_user: User,
        admin_token: str,
        fake_redis,
    ):
        """Without an expiry every user-minute would leave a key behind."""
        with (
            patch(_PATCH_SETTINGS, _mock_settings()),
            patch(_PATCH_RESOLVER, new=AsyncMock(return_value=[_mock_inbox("AP123")])),
        ):
            resp = await client.post(
                URL,
                headers={"Authorization": f"Bearer {admin_token}"},
                json={"identities": []},
            )

        assert resp.status_code == 200
        key = fake_redis.incr.await_args.args[0]
        assert [
            c.args for c in fake_redis.expire.await_args_list if c.args[0] == key
        ] == [(key, 120)]

    async def test_mint_past_the_limit_is_refused_before_any_db_work(
        self,
        client: AsyncClient,
        db: AsyncSession,
        admin_user: User,
        admin_token: str,
        fake_redis,
    ):
        """Over budget → 429 with Retry-After, and neither the user lookup
        nor the inbox query runs: a refused call must not take a pooled
        connection, since connection exhaustion is what the limit is for."""
        from src.api.deps import get_current_active_user
        from src.api.v1.endpoints.uc_twilio_voice import VOICE_TOKEN_MINTS_PER_MINUTE

        fake_redis.incr.return_value = VOICE_TOKEN_MINTS_PER_MINUTE + 1
        # A plain function, not an AsyncMock: FastAPI reads a mock's
        # ``*args, **kwargs`` as query parameters and never calls it.
        user_lookups: list[int] = []

        async def user_lookup() -> User:
            user_lookups.append(admin_user.id)
            return admin_user

        app.dependency_overrides[get_current_active_user] = user_lookup
        resolver = AsyncMock(return_value=[_mock_inbox("AP123")])
        try:
            with (
                patch(_PATCH_SETTINGS, _mock_settings()),
                patch(_PATCH_RESOLVER, new=resolver),
            ):
                resp = await client.post(
                    URL,
                    headers={"Authorization": f"Bearer {admin_token}"},
                    json={"identities": []},
                )
        finally:
            app.dependency_overrides.pop(get_current_active_user, None)

        assert resp.status_code == 429
        assert resp.headers["Retry-After"] == "60"
        assert user_lookups == []
        resolver.assert_not_awaited()
        fake_redis.zadd.assert_not_called()

    async def test_mint_proceeds_when_the_counter_is_unavailable(
        self,
        client: AsyncClient,
        db: AsyncSession,
        admin_user: User,
        admin_token: str,
        fake_redis,
    ):
        """A Redis failure on the counter lets the mint through — the budget
        is a load guard, and failing closed would take calling down with it."""
        fake_redis.incr.side_effect = ConnectionError("redis down")
        with (
            patch(_PATCH_SETTINGS, _mock_settings()),
            patch(_PATCH_RESOLVER, new=AsyncMock(return_value=[_mock_inbox("AP123")])),
        ):
            resp = await client.post(
                URL,
                headers={"Authorization": f"Bearer {admin_token}"},
                json={"identities": []},
            )

        assert resp.status_code == 200
        assert len(resp.json()["tokens"]) == 1

    async def test_heartbeat_is_not_counted_against_the_mint_budget(
        self,
        client: AsyncClient,
        db: AsyncSession,
        admin_user: User,
        admin_token: str,
        fake_redis,
    ):
        """Presence keeps working while the user is over the mint budget."""
        from src.api.v1.endpoints.uc_twilio_voice import VOICE_TOKEN_MINTS_PER_MINUTE

        fake_redis.incr.return_value = VOICE_TOKEN_MINTS_PER_MINUTE + 50
        identity = f"operator-{admin_user.id}-1-deadbeef"
        fake_redis.smembers.return_value = {identity}
        resp = await client.post(
            HEARTBEAT_URL,
            json={"identities": [identity]},
            headers={"Authorization": f"Bearer {admin_token}"},
        )

        assert resp.status_code == 200
        fake_redis.incr.assert_not_called()


class TestVoicePresence:
    """Heartbeat / offline — presence endpoints backing the <Dial> fan-out."""

    async def test_heartbeat_rejects_foreign_identity(
        self,
        client: AsyncClient,
        admin_user: User,
        admin_token: str,
        fake_redis,
    ):
        foreign = f"operator-{admin_user.id + 1}-aabbccdd"
        resp = await client.post(
            HEARTBEAT_URL,
            json={"identity": foreign},
            headers={"Authorization": f"Bearer {admin_token}"},
        )
        assert resp.status_code == 403
        fake_redis.zadd.assert_not_called()

    async def test_heartbeat_accepts_own_identity(
        self,
        client: AsyncClient,
        admin_user: User,
        admin_token: str,
        fake_redis,
    ):
        own = f"operator-{admin_user.id}-aabbccdd"
        resp = await client.post(
            HEARTBEAT_URL,
            json={"identity": own},
            headers={"Authorization": f"Bearer {admin_token}"},
        )
        assert resp.status_code == 200
        fake_redis.zadd.assert_called_once()

    async def test_offline_rejects_foreign_identity(
        self,
        client: AsyncClient,
        admin_user: User,
        admin_token: str,
        fake_redis,
    ):
        foreign = f"operator-{admin_user.id + 1}-aabbccdd"
        resp = await client.post(
            OFFLINE_URL,
            json={"identity": foreign},
            headers={"Authorization": f"Bearer {admin_token}"},
        )
        assert resp.status_code == 403
        fake_redis.zrem.assert_not_called()

    async def test_offline_accepts_own_identity(
        self,
        client: AsyncClient,
        admin_user: User,
        admin_token: str,
        fake_redis,
    ):
        own = f"operator-{admin_user.id}-aabbccdd"
        resp = await client.post(
            OFFLINE_URL,
            json={"identity": own},
            headers={"Authorization": f"Bearer {admin_token}"},
        )
        assert resp.status_code == 200
        # /offline removes the identity from both the presence and busy
        # sorted sets so a hard-closed tab can't leave the user marked
        # engaged for the full TTL window.
        keys_called = {call.args[0] for call in fake_redis.zrem.call_args_list}
        assert keys_called == {"uc:voice:online", "uc:voice:busy"}

    async def test_heartbeat_batch_refreshes_all_identities_in_one_zadd(
        self,
        client: AsyncClient,
        admin_user: User,
        admin_token: str,
        fake_redis,
    ):
        """The batched body (one request per tick for all the browser's
        Devices) lands as a single multi-member ZADD."""
        idents = [f"operator-{admin_user.id}-{i}-aabb" for i in (1, 2, 3)]
        fake_redis.smembers.return_value = set(idents)
        resp = await client.post(
            HEARTBEAT_URL,
            json={"identities": idents},
            headers={"Authorization": f"Bearer {admin_token}"},
        )
        assert resp.status_code == 200
        assert resp.json() == {"ok": True, "count": 3}
        fake_redis.zadd.assert_called_once()
        key, mapping = fake_redis.zadd.call_args.args
        assert key == "uc:voice:online"
        assert set(mapping) == set(idents)

    async def test_heartbeat_expired_token_is_401(
        self,
        client: AsyncClient,
        fake_redis,
    ):
        """The DB-free auth path still enforces JWT validity — garbage
        tokens don't refresh presence."""
        resp = await client.post(
            HEARTBEAT_URL,
            json={"identity": "operator-1-aabb"},
            headers={"Authorization": "Bearer not-a-jwt"},
        )
        assert resp.status_code == 401
        fake_redis.zadd.assert_not_called()
