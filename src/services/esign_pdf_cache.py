"""In-process TTL cache for eSign preview-pdf base PDF downloads from S3.

During template-editing sessions the frontend calls
``POST /api/v1/esign/preview-pdf`` on every keystroke/change, and for
``pdf_overlay`` templates that means re-downloading the same base PDF
``s3_key`` from S3 on every single call — production logs showed ~70
identical downloads of one key in a 20 minute editing session, which was
enough by itself to trip the ``api-response-time-high`` CloudWatch alarm.

This module provides a small, in-process (no Redis — deliberately, this is
per-process and does not need to be shared across replicas) cache keyed by
``s3_key`` that:

- Bounds memory by both entry count (``MAX_CACHE_ENTRIES``) and total bytes
  (``MAX_CACHE_BYTES``), evicting the least-recently-used entry first.
- Expires entries after ``CACHE_TTL_SECONDS`` so edits to the underlying S3
  object (re-uploads) are eventually reflected.
- De-duplicates concurrent misses on the same key ("cache stampede"
  protection): if two requests miss on the same ``s3_key`` at the same
  time, only one of them actually calls the fetcher; the other awaits the
  in-flight result.

Usage::

    cache = get_esign_pdf_cache()
    data, cache_hit = await cache.get_or_fetch(s3_key, fetch_from_s3)
"""

from __future__ import annotations

import asyncio
import time
from collections import OrderedDict
from collections.abc import Awaitable, Callable

import structlog

logger = structlog.get_logger()

# --- Tunables --------------------------------------------------------------
# Keep these conservative: this cache lives in every API process's memory.
MAX_CACHE_BYTES = 64 * 1024 * 1024  # 64 MB total across all cached entries
MAX_CACHE_ENTRIES = 16  # max number of distinct s3_key entries
CACHE_TTL_SECONDS = 10 * 60  # 10 minutes


class _CacheEntry:
    __slots__ = ("data", "expires_at")

    def __init__(self, data: bytes, expires_at: float) -> None:
        self.data = data
        self.expires_at = expires_at


class EsignPdfCache:
    """Bounded, TTL-based, single-flight in-process cache for PDF bytes.

    Safe for concurrent use from the asyncio event loop: all bookkeeping
    (dict reads/writes, eviction) happens while holding an internal
    ``asyncio.Lock``. The actual fetch (e.g. an S3 download run in an
    executor) happens *outside* the lock so a slow download never blocks
    unrelated cache lookups — concurrency for the same key is instead
    handled via the single-flight in-flight-future mechanism.
    """

    def __init__(
        self,
        *,
        max_bytes: int = MAX_CACHE_BYTES,
        max_entries: int = MAX_CACHE_ENTRIES,
        ttl_seconds: float = CACHE_TTL_SECONDS,
    ) -> None:
        self._max_bytes = max_bytes
        self._max_entries = max_entries
        self._ttl_seconds = ttl_seconds
        self._entries: OrderedDict[str, _CacheEntry] = OrderedDict()
        self._total_bytes = 0
        self._lock: asyncio.Lock | None = (
            None  # created lazily, bound to the running loop
        )
        self._loop: asyncio.AbstractEventLoop | None = None
        self._inflight: dict[str, asyncio.Future[bytes | None]] = {}

    def _get_lock(self) -> asyncio.Lock:
        # Create (or recreate) the lock lazily, bound to the currently
        # running loop. This is required — not just defensive — because a
        # process can run more than one event loop over its lifetime (e.g.
        # a fresh loop per test in the test suite); reusing a lock/future
        # created under a previous loop raises RuntimeError. Any in-flight
        # futures from a previous loop are orphaned along with it, so they
        # are dropped too (cached PDF *bytes* have no loop affinity and are
        # kept).
        loop = asyncio.get_running_loop()
        if self._lock is None or self._loop is not loop:
            self._lock = asyncio.Lock()
            self._loop = loop
            self._inflight.clear()
        return self._lock

    async def get_or_fetch(
        self,
        key: str,
        fetch: Callable[[], Awaitable[bytes | None]],
    ) -> tuple[bytes | None, bool]:
        """Return ``(data, cache_hit)`` for ``key``, fetching on miss.

        ``fetch`` is an async, zero-argument callable that performs the
        actual download. It is only invoked once per key even under
        concurrent misses — other callers awaiting the same key receive
        the same in-flight result instead of triggering their own
        download.

        A ``None`` result from ``fetch`` (e.g. object not found in S3) is
        never cached, so the next call retries the download.
        """
        lock = self._get_lock()
        now = time.monotonic()

        async with lock:
            entry = self._entries.get(key)
            if entry is not None:
                if entry.expires_at > now:
                    self._entries.move_to_end(key)
                    return entry.data, True
                # Expired — drop it and fall through to a fresh fetch.
                self._evict_locked(key)

            inflight = self._inflight.get(key)
            if inflight is None:
                inflight = asyncio.get_running_loop().create_future()
                self._inflight[key] = inflight
                is_owner = True
            else:
                is_owner = False

        if not is_owner:
            # Another coroutine is already downloading this key — piggyback
            # on its result instead of issuing a second S3 call.
            data = await inflight
            return data, False

        try:
            data = await fetch()
        except BaseException as exc:
            async with lock:
                fut = self._inflight.pop(key, None)
                if fut is not None and not fut.done():
                    fut.set_exception(exc)
            raise

        async with lock:
            fut = self._inflight.pop(key, None)
            if fut is not None and not fut.done():
                fut.set_result(data)
            if data is not None:
                self._put_locked(key, data, now)

        return data, False

    def _put_locked(self, key: str, data: bytes, now: float) -> None:
        size = len(data)
        if size > self._max_bytes:
            # Larger than the entire cache budget — don't cache it, just
            # let the caller use the freshly-fetched bytes for this request.
            logger.warning(
                "esign_pdf_cache_entry_too_large", s3_key=key, size_bytes=size
            )
            return

        if key in self._entries:
            self._evict_locked(key)

        self._entries[key] = _CacheEntry(data, now + self._ttl_seconds)
        self._total_bytes += size
        self._entries.move_to_end(key)
        self._enforce_bounds_locked()

    def _enforce_bounds_locked(self) -> None:
        while self._entries and (
            len(self._entries) > self._max_entries
            or self._total_bytes > self._max_bytes
        ):
            _evicted_key, evicted_entry = self._entries.popitem(last=False)
            self._total_bytes -= len(evicted_entry.data)

    def _evict_locked(self, key: str) -> None:
        entry = self._entries.pop(key, None)
        if entry is not None:
            self._total_bytes -= len(entry.data)

    async def clear(self) -> None:
        """Drop all cached entries. Intended for tests."""
        lock = self._get_lock()
        async with lock:
            self._entries.clear()
            self._total_bytes = 0
            self._inflight.clear()


_default_cache = EsignPdfCache()


def get_esign_pdf_cache() -> EsignPdfCache:
    """Return the process-wide eSign base-PDF cache singleton."""
    return _default_cache
