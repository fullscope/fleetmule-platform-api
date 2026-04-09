"""Unit tests for the JTI replay-detection cache implementations."""

from __future__ import annotations

import asyncio
import uuid

import pytest

from src.mcp.jti_cache import InMemoryJtiCache, JtiCache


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
