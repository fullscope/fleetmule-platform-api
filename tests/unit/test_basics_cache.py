"""In-process BASIC score cache key + invalidation."""

from __future__ import annotations

from src.api.v1.endpoints.compliance import (
    _basics_cache,
    _basics_cache_key,
    _CachedBasics,
    _parse_basics_cache_key,
    _stale_basics_cache,
    invalidate_basics_cache,
)


def test_cache_key_includes_flag_and_client():
    a = _basics_cache_key("123", 9, False, "0:0")
    b = _basics_cache_key("123", 9, True, "0:0")
    c = _basics_cache_key("123", 10, True, "0:0")
    assert a != b
    assert b != c
    assert _parse_basics_cache_key(a) == ("123", "9", "0", "0:0")


def test_invalidate_drops_all_flags_for_client():
    _basics_cache.clear()
    _basics_cache[_basics_cache_key("111", 1, False, "0:0")] = _CachedBasics(
        data=None,  # type: ignore[arg-type]
        expires_at=0,
    )
    _basics_cache[_basics_cache_key("111", 1, True, "2:x")] = _CachedBasics(
        data=None,  # type: ignore[arg-type]
        expires_at=0,
    )
    _basics_cache[_basics_cache_key("222", 2, True, "0:0")] = _CachedBasics(
        data=None,  # type: ignore[arg-type]
        expires_at=0,
    )

    invalidate_basics_cache(usdot_number="111", client_id=1)
    remaining = list(_basics_cache)
    assert remaining == [_basics_cache_key("222", 2, True, "0:0")]
    _basics_cache.clear()


def test_stale_fallback_does_not_cross_adjusted_flag():
    """FMCSA-down must not serve an adjusted payload to an unadjusted caller."""
    _basics_cache.clear()
    adjusted = _CachedBasics(data=None, expires_at=0)  # type: ignore[arg-type]
    _basics_cache[_basics_cache_key("111", 1, True, "2:x")] = adjusted

    assert _stale_basics_cache("111", 1, include_adjusted=True) is adjusted
    assert _stale_basics_cache("111", 1, include_adjusted=False) is None
    _basics_cache.clear()


def test_stale_fallback_accepts_older_version_of_same_flag():
    _basics_cache.clear()
    stale = _CachedBasics(data=None, expires_at=0)  # type: ignore[arg-type]
    _basics_cache[_basics_cache_key("111", 1, False, "1:old")] = stale

    assert _stale_basics_cache("111", 1, include_adjusted=False) is stale
    _basics_cache.clear()
