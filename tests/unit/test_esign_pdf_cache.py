"""Unit tests for the eSign preview-pdf base-PDF in-process cache."""

from __future__ import annotations

import asyncio
import time
from unittest.mock import AsyncMock

import pytest

from src.services.esign_pdf_cache import EsignPdfCache, get_esign_pdf_cache


class TestGetOrFetchMiss:
    """Basic miss behaviour: fetch is called and the result is returned."""

    async def test_first_call_is_a_miss_and_calls_fetch(self):
        cache = EsignPdfCache()
        fetch = AsyncMock(return_value=b"pdf-bytes")

        data, cache_hit = await cache.get_or_fetch("k1", fetch)

        assert data == b"pdf-bytes"
        assert cache_hit is False
        fetch.assert_awaited_once()

    async def test_none_result_from_fetch_is_not_cached(self):
        """A fetch that returns None (e.g. S3 object missing) is not cached."""
        cache = EsignPdfCache()
        fetch = AsyncMock(return_value=None)

        data1, hit1 = await cache.get_or_fetch("missing-key", fetch)
        data2, hit2 = await cache.get_or_fetch("missing-key", fetch)

        assert data1 is None
        assert hit1 is False
        assert data2 is None
        assert hit2 is False
        assert fetch.await_count == 2


class TestGetOrFetchHit:
    """A second call for the same key must not re-invoke fetch."""

    async def test_second_call_same_key_is_a_hit(self):
        cache = EsignPdfCache()
        fetch = AsyncMock(return_value=b"pdf-bytes")

        data1, hit1 = await cache.get_or_fetch("k1", fetch)
        data2, hit2 = await cache.get_or_fetch("k1", fetch)

        assert data1 == b"pdf-bytes"
        assert data2 == b"pdf-bytes"
        assert hit1 is False
        assert hit2 is True
        fetch.assert_awaited_once()

    async def test_different_keys_each_fetch_independently(self):
        cache = EsignPdfCache()
        fetch = AsyncMock(side_effect=[b"a", b"b"])

        data_a, hit_a = await cache.get_or_fetch("key-a", fetch)
        data_b, hit_b = await cache.get_or_fetch("key-b", fetch)

        assert (data_a, hit_a) == (b"a", False)
        assert (data_b, hit_b) == (b"b", False)
        assert fetch.await_count == 2


class TestTtlExpiry:
    """Entries expire after the configured TTL and are refetched."""

    async def test_expired_entry_is_refetched(self):
        cache = EsignPdfCache(ttl_seconds=0.01)
        fetch = AsyncMock(return_value=b"pdf-bytes")

        await cache.get_or_fetch("k1", fetch)
        await asyncio.sleep(0.05)
        data, cache_hit = await cache.get_or_fetch("k1", fetch)

        assert data == b"pdf-bytes"
        assert cache_hit is False
        assert fetch.await_count == 2

    async def test_unexpired_entry_stays_a_hit(self):
        cache = EsignPdfCache(ttl_seconds=600)
        fetch = AsyncMock(return_value=b"pdf-bytes")

        await cache.get_or_fetch("k1", fetch)
        data, cache_hit = await cache.get_or_fetch("k1", fetch)

        assert data == b"pdf-bytes"
        assert cache_hit is True
        fetch.assert_awaited_once()


class TestBoundedEviction:
    """LRU eviction on entry-count and total-byte bounds."""

    async def test_entry_count_bound_evicts_lru(self):
        cache = EsignPdfCache(max_entries=2, max_bytes=10_000_000)
        fetch = AsyncMock(side_effect=[b"a", b"b", b"c"])

        await cache.get_or_fetch("k1", fetch)
        await cache.get_or_fetch("k2", fetch)
        await cache.get_or_fetch("k3", fetch)  # should evict k1 (LRU)

        assert len(cache._entries) == 2
        assert "k1" not in cache._entries
        assert "k2" in cache._entries
        assert "k3" in cache._entries

    async def test_accessing_entry_refreshes_lru_order(self):
        cache = EsignPdfCache(max_entries=2, max_bytes=10_000_000)
        fetch = AsyncMock(side_effect=[b"a", b"b", b"c"])

        await cache.get_or_fetch("k1", fetch)
        await cache.get_or_fetch("k2", fetch)
        # Touch k1 again so k2 becomes the LRU entry.
        await cache.get_or_fetch("k1", fetch)
        await cache.get_or_fetch("k3", fetch)  # should evict k2, not k1

        assert "k1" in cache._entries
        assert "k2" not in cache._entries
        assert "k3" in cache._entries

    async def test_total_byte_bound_evicts_oldest(self):
        cache = EsignPdfCache(max_entries=100, max_bytes=15)
        fetch = AsyncMock(side_effect=[b"1" * 10, b"2" * 10])

        await cache.get_or_fetch("k1", fetch)  # 10 bytes, total=10
        await cache.get_or_fetch("k2", fetch)  # 10 bytes, total would be 20 > 15

        assert "k1" not in cache._entries
        assert "k2" in cache._entries
        assert cache._total_bytes == 10

    async def test_entry_larger_than_budget_is_not_cached_but_still_returned(self):
        cache = EsignPdfCache(max_entries=100, max_bytes=5)
        fetch = AsyncMock(return_value=b"0123456789")  # 10 bytes > 5 byte budget

        data, cache_hit = await cache.get_or_fetch("k1", fetch)

        assert data == b"0123456789"
        assert cache_hit is False
        assert "k1" not in cache._entries
        assert cache._total_bytes == 0


class TestSingleFlightConcurrentMiss:
    """Concurrent misses on the same key must only trigger one fetch."""

    async def test_concurrent_miss_same_key_only_fetches_once(self):
        cache = EsignPdfCache()
        call_count = 0
        release = asyncio.Event()

        async def slow_fetch() -> bytes:
            nonlocal call_count
            call_count += 1
            await release.wait()
            return b"pdf-bytes"

        task1 = asyncio.create_task(cache.get_or_fetch("shared-key", slow_fetch))
        task2 = asyncio.create_task(cache.get_or_fetch("shared-key", slow_fetch))
        # Let both coroutines reach the "await fetch()" / "await inflight" point.
        await asyncio.sleep(0.01)
        release.set()

        (data1, hit1), (data2, hit2) = await asyncio.gather(task1, task2)

        assert call_count == 1
        assert data1 == b"pdf-bytes"
        assert data2 == b"pdf-bytes"
        # Exactly one of the two callers actually owned the fetch.
        assert {hit1, hit2} == {False}

    async def test_concurrent_miss_many_callers_single_fetch(self):
        cache = EsignPdfCache()
        call_count = 0
        release = asyncio.Event()

        async def slow_fetch() -> bytes:
            nonlocal call_count
            call_count += 1
            await release.wait()
            return b"shared-pdf"

        tasks = [
            asyncio.create_task(cache.get_or_fetch("shared-key", slow_fetch))
            for _ in range(8)
        ]
        await asyncio.sleep(0.01)
        release.set()
        results = await asyncio.gather(*tasks)

        assert call_count == 1
        assert all(data == b"shared-pdf" for data, _hit in results)

    async def test_concurrent_miss_propagates_exception_to_all_waiters(self):
        cache = EsignPdfCache()

        async def failing_fetch() -> bytes:
            await asyncio.sleep(0.02)
            raise RuntimeError("s3 boom")

        task1 = asyncio.create_task(cache.get_or_fetch("bad-key", failing_fetch))
        task2 = asyncio.create_task(cache.get_or_fetch("bad-key", failing_fetch))

        with pytest.raises(RuntimeError, match="s3 boom"):
            await task1
        with pytest.raises(RuntimeError, match="s3 boom"):
            await task2

        # The key must not be stuck "in flight" after the failure — a
        # subsequent call should retry the fetch rather than hang.
        data, cache_hit = await cache.get_or_fetch(
            "bad-key", AsyncMock(return_value=b"recovered")
        )
        assert data == b"recovered"
        assert cache_hit is False

    async def test_sequential_calls_after_first_completes_are_hits(self):
        """Once the owning fetch resolves, later (non-concurrent) callers hit cache."""
        cache = EsignPdfCache()
        fetch = AsyncMock(return_value=b"pdf-bytes")

        await cache.get_or_fetch("k1", fetch)
        data, cache_hit = await cache.get_or_fetch("k1", fetch)

        assert data == b"pdf-bytes"
        assert cache_hit is True
        fetch.assert_awaited_once()


class TestClear:
    async def test_clear_removes_all_entries(self):
        cache = EsignPdfCache()
        fetch = AsyncMock(return_value=b"pdf-bytes")
        await cache.get_or_fetch("k1", fetch)

        await cache.clear()

        data, cache_hit = await cache.get_or_fetch("k1", fetch)
        assert cache_hit is False
        assert data == b"pdf-bytes"
        assert fetch.await_count == 2


class TestSingletonAccessor:
    async def test_get_esign_pdf_cache_returns_same_instance(self):
        cache_a = get_esign_pdf_cache()
        cache_b = get_esign_pdf_cache()
        assert cache_a is cache_b

    async def test_singleton_is_an_esign_pdf_cache(self):
        assert isinstance(get_esign_pdf_cache(), EsignPdfCache)


class TestLockRecreatedAcrossEventLoops:
    """The lock must not raise when reused from a different event loop.

    This mirrors what happens across test functions (pytest-asyncio uses a
    fresh loop per test by default) and is a real production edge case if a
    cache instance were ever touched from more than one loop.
    """

    def test_reuse_across_two_separate_event_loops_does_not_raise(self):
        cache = EsignPdfCache()

        async def _use_cache():
            fetch = AsyncMock(return_value=b"x")
            return await cache.get_or_fetch("k", fetch)

        result_1 = asyncio.new_event_loop().run_until_complete(_use_cache())
        result_2 = asyncio.new_event_loop().run_until_complete(_use_cache())

        assert result_1[0] == b"x"
        assert result_2[0] == b"x"
        # Second loop hits the cache (bytes persist across loop changes).
        assert result_2[1] is True


class TestMonotonicTimeUsage:
    """Sanity-check that TTL math is based on monotonic time, not wall clock."""

    async def test_entry_expires_after_ttl_relative_to_monotonic(self):
        cache = EsignPdfCache(ttl_seconds=0.05)
        fetch = AsyncMock(return_value=b"pdf-bytes")

        start = time.monotonic()
        await cache.get_or_fetch("k1", fetch)
        while time.monotonic() - start < 0.06:
            await asyncio.sleep(0.01)

        data, cache_hit = await cache.get_or_fetch("k1", fetch)
        assert cache_hit is False
        assert data == b"pdf-bytes"
