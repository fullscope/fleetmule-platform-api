"""Unit tests for the JTI replay-detection cache implementations."""

from __future__ import annotations

import asyncio
import sys
import uuid
from types import SimpleNamespace
from unittest.mock import AsyncMock, MagicMock, patch

import pytest

from src.mcp.jti_cache import InMemoryJtiCache, JtiCache, RedisJtiCache


class TestInMemoryJtiCacheProtocol:
    """Verify InMemoryJtiCache satisfies the JtiCache Protocol."""

    def test_is_jti_cache_protocol(self):
        cache = InMemoryJtiCache()
        assert isinstance(cache, JtiCache)


class TestInMemoryJtiCacheClaim:
    """Test atomic claim semantics of InMemoryJtiCache."""

    async def test_first_claim_returns_true(self):
        cache = InMemoryJtiCache()
        jti = uuid.uuid4().hex
        result = await cache.claim(jti, ttl_seconds=60)
        assert result is True

    async def test_second_claim_same_jti_returns_false(self):
        cache = InMemoryJtiCache()
        jti = uuid.uuid4().hex
        first = await cache.claim(jti, ttl_seconds=60)
        second = await cache.claim(jti, ttl_seconds=60)
        assert first is True
        assert second is False

    async def test_different_jtis_both_return_true(self):
        cache = InMemoryJtiCache()
        jti_a = uuid.uuid4().hex
        jti_b = uuid.uuid4().hex
        result_a = await cache.claim(jti_a, ttl_seconds=60)
        result_b = await cache.claim(jti_b, ttl_seconds=60)
        assert result_a is True
        assert result_b is True

    async def test_many_claims_all_unique_return_true(self):
        cache = InMemoryJtiCache()
        jtis = [uuid.uuid4().hex for _ in range(20)]
        results = [await cache.claim(jti, ttl_seconds=60) for jti in jtis]
        assert all(r is True for r in results)

    async def test_replay_of_each_unique_jti_returns_false(self):
        cache = InMemoryJtiCache()
        jtis = [uuid.uuid4().hex for _ in range(5)]
        for jti in jtis:
            await cache.claim(jti, ttl_seconds=60)
        replays = [await cache.claim(jti, ttl_seconds=60) for jti in jtis]
        assert all(r is False for r in replays)

    async def test_concurrent_claims_same_jti_only_one_succeeds(self):
        """Under concurrent access only one coroutine should claim the jti."""
        cache = InMemoryJtiCache()
        jti = uuid.uuid4().hex
        results = await asyncio.gather(
            cache.claim(jti, ttl_seconds=60),
            cache.claim(jti, ttl_seconds=60),
            cache.claim(jti, ttl_seconds=60),
        )
        # Exactly one True, two False
        assert results.count(True) == 1
        assert results.count(False) == 2


class TestInMemoryJtiCacheTtlExpiry:
    """Test that expired entries can be re-claimed."""

    async def test_expired_entry_can_be_reclaimed(self):
        """A jti with TTL=0 should expire immediately and be re-claimable."""
        import time

        cache = InMemoryJtiCache()
        jti = uuid.uuid4().hex

        # Manually insert an already-expired entry (TTL in the past)
        cache._store[jti] = time.monotonic() - 1  # expired 1 second ago

        # The entry is expired — claim should succeed
        result = await cache.claim(jti, ttl_seconds=60)
        assert result is True

    async def test_fresh_entry_not_reclaimed(self):
        """A jti with a future expiry cannot be re-claimed."""
        cache = InMemoryJtiCache()
        jti = uuid.uuid4().hex
        await cache.claim(jti, ttl_seconds=300)

        # Attempt replay — must fail
        result = await cache.claim(jti, ttl_seconds=300)
        assert result is False


# ===========================================================================
# RedisJtiCache tests
# ===========================================================================


class TestRedisJtiCacheClaim:
    """Tests for RedisJtiCache.claim() with a mocked redis client."""

    def _make_cache_with_mock_client(self) -> tuple[RedisJtiCache, AsyncMock]:
        """Create a RedisJtiCache with _client pre-set to an AsyncMock."""
        cache = RedisJtiCache("redis://fake:6379/0")
        mock_client = AsyncMock()
        cache._client = mock_client
        return cache, mock_client

    async def test_claim_newly_claimed_returns_true(self):
        """claim() returns True when SET NX returns a non-None value (success)."""
        cache, mock_client = self._make_cache_with_mock_client()
        mock_client.set = AsyncMock(return_value="OK")

        jti = uuid.uuid4().hex
        result = await cache.claim(jti, ttl_seconds=60)

        assert result is True

    async def test_claim_replay_returns_false(self):
        """claim() returns False when SET NX returns None (key already existed)."""
        cache, mock_client = self._make_cache_with_mock_client()
        mock_client.set = AsyncMock(return_value=None)

        jti = uuid.uuid4().hex
        result = await cache.claim(jti, ttl_seconds=60)

        assert result is False

    async def test_claim_connection_error_raises(self):
        """claim() re-raises any exception from the Redis client (fail-closed)."""
        cache, mock_client = self._make_cache_with_mock_client()
        mock_client.set = AsyncMock(side_effect=ConnectionError("Redis unreachable"))

        jti = uuid.uuid4().hex
        with pytest.raises(ConnectionError, match="Redis unreachable"):
            await cache.claim(jti, ttl_seconds=60)

    async def test_claim_connection_error_logs_error(self):
        """claim() emits an error-level structlog event before re-raising."""
        cache, mock_client = self._make_cache_with_mock_client()
        exc = ConnectionError("Redis unreachable")
        mock_client.set = AsyncMock(side_effect=exc)

        jti = uuid.uuid4().hex
        with patch("src.mcp.jti_cache.logger") as mock_logger:
            with pytest.raises(ConnectionError):
                await cache.claim(jti, ttl_seconds=60)

        mock_logger.error.assert_called_once_with(
            "mcp_jti_cache_unavailable",
            error=str(exc),
            jti=jti,
        )

    async def test_claim_uses_correct_key_format(self):
        """claim() passes the key ``mcp:jti:<jti>`` to client.set."""
        cache, mock_client = self._make_cache_with_mock_client()
        mock_client.set = AsyncMock(return_value="OK")

        jti = uuid.uuid4().hex
        await cache.claim(jti, ttl_seconds=60)

        mock_client.set.assert_awaited_once_with(f"mcp:jti:{jti}", "1", nx=True, ex=60)

    async def test_claim_min_ttl_is_one(self):
        """When ttl_seconds=0, ex must be 1 (max(0, 1)) to satisfy Redis EX >= 1."""
        cache, mock_client = self._make_cache_with_mock_client()
        mock_client.set = AsyncMock(return_value="OK")

        jti = uuid.uuid4().hex
        await cache.claim(jti, ttl_seconds=0)

        _, kwargs = mock_client.set.call_args
        assert kwargs.get("ex") == 1

    async def test_claim_min_ttl_negative_also_clamped(self):
        """Negative ttl_seconds is also clamped to 1."""
        cache, mock_client = self._make_cache_with_mock_client()
        mock_client.set = AsyncMock(return_value="OK")

        jti = uuid.uuid4().hex
        await cache.claim(jti, ttl_seconds=-5)

        _, kwargs = mock_client.set.call_args
        assert kwargs.get("ex") == 1


class TestRedisJtiCacheGetClient:
    """Tests for RedisJtiCache._get_client() lazy initialisation."""

    async def test_get_client_lazy_init(self):
        """_get_client() creates the redis client on first call and reuses it."""
        cache = RedisJtiCache("redis://fake:6379/0")
        assert cache._client is None

        fake_redis_client = MagicMock()
        mock_aioredis = MagicMock()
        mock_aioredis.from_url = MagicMock(return_value=fake_redis_client)

        fake_redis_module = MagicMock()
        fake_redis_module.asyncio = mock_aioredis

        with patch.dict(
            sys.modules,
            {"redis": fake_redis_module, "redis.asyncio": mock_aioredis},
        ):
            client_first = await cache._get_client()
            client_second = await cache._get_client()

        assert client_first is fake_redis_client
        assert client_second is fake_redis_client
        # from_url should only have been called once
        mock_aioredis.from_url.assert_called_once_with(
            "redis://fake:6379/0",
            decode_responses=True,
            socket_connect_timeout=2,
            socket_timeout=2,
        )

    async def test_get_client_redis_import_error_raises_runtime_error(self):
        """When redis.asyncio cannot be imported, _get_client() raises RuntimeError."""
        cache = RedisJtiCache("redis://fake:6379/0")

        with patch.dict(sys.modules, {"redis": None, "redis.asyncio": None}):
            with pytest.raises(RuntimeError, match="redis package is required"):
                await cache._get_client()


# ===========================================================================
# make_default_jti_cache factory tests
# ===========================================================================


class TestMakeDefaultJtiCache:
    """Tests for the make_default_jti_cache() factory function.

    ``get_settings`` is imported locally inside ``make_default_jti_cache``, so
    we patch it at ``src.settings.get_settings`` (the canonical location) and
    also ensure the lru_cache does not interfere by using ``create=True`` where
    needed, or by patching before the cached value is set.
    """

    def test_make_default_uses_settings_redis_url(self):
        """Factory uses REDIS_URL from settings when it is set."""
        from src.mcp.jti_cache import make_default_jti_cache

        fake_settings = SimpleNamespace(REDIS_URL="redis://prod-redis:6379/1")

        with patch("src.settings.get_settings", return_value=fake_settings):
            cache = make_default_jti_cache()

        assert isinstance(cache, RedisJtiCache)
        assert cache._redis_url == "redis://prod-redis:6379/1"

    def test_make_default_falls_back_when_no_redis_url(self):
        """Factory falls back to redis://localhost:6379/0 when REDIS_URL is None."""
        from src.mcp.jti_cache import make_default_jti_cache

        fake_settings = SimpleNamespace(REDIS_URL=None)

        with patch("src.settings.get_settings", return_value=fake_settings):
            cache = make_default_jti_cache()

        assert isinstance(cache, RedisJtiCache)
        assert cache._redis_url == "redis://localhost:6379/0"

    def test_make_default_returns_redis_jti_cache_instance(self):
        """Factory always returns a RedisJtiCache regardless of URL source."""
        from src.mcp.jti_cache import make_default_jti_cache

        fake_settings = SimpleNamespace(REDIS_URL="redis://somewhere:6379/0")

        with patch("src.settings.get_settings", return_value=fake_settings):
            cache = make_default_jti_cache()

        assert isinstance(cache, RedisJtiCache)
        assert isinstance(cache, JtiCache)
