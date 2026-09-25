"""In-process BASIC score cache key + invalidation + core pin guards."""

from __future__ import annotations

from unittest.mock import patch

from src.api.v1.endpoints.compliance import (
    _attach_include_dispute_adjustments,
    _basics_cache,
    _basics_cache_key,
    _CachedBasics,
    _drop_superseded_basics_cache_entries,
    _parse_basics_cache_key,
    _stale_basics_cache,
    _supports_include_dispute_adjustments,
    invalidate_basics_cache,
)


def test_cache_key_includes_flag_and_client():
    a = _basics_cache_key("123", 9, False, "0:0")
    b = _basics_cache_key("123", 9, True, "0:0")
    c = _basics_cache_key("123", 10, False, "0:0")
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
    _basics_cache[_basics_cache_key("222", 2, False, "0:0")] = _CachedBasics(
        data=None,  # type: ignore[arg-type]
        expires_at=0,
    )

    invalidate_basics_cache(usdot_number="111", client_id=1)
    remaining = list(_basics_cache)
    assert remaining == [_basics_cache_key("222", 2, False, "0:0")]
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


def test_stale_fallback_picks_freshest_same_flag_entry():
    _basics_cache.clear()
    oldest = _CachedBasics(data=None, expires_at=10)  # type: ignore[arg-type]
    newest = _CachedBasics(data=None, expires_at=20)  # type: ignore[arg-type]
    _basics_cache[_basics_cache_key("111", 1, False, "1:old")] = oldest
    _basics_cache[_basics_cache_key("111", 1, False, "2:new")] = newest

    assert _stale_basics_cache("111", 1, include_adjusted=False) is newest
    _basics_cache.clear()


def test_drop_superseded_cache_entries_keeps_other_flags():
    """A new dispute_version supersedes siblings for the same flag only."""
    _basics_cache.clear()
    old_unadj = _basics_cache_key("111", 1, False, "1:old")
    new_unadj = _basics_cache_key("111", 1, False, "2:new")
    adj = _basics_cache_key("111", 1, True, "2:new")
    other = _basics_cache_key("222", 2, False, "1:old")
    for key in (old_unadj, new_unadj, adj, other):
        _basics_cache[key] = _CachedBasics(data=None, expires_at=0)  # type: ignore[arg-type]

    _drop_superseded_basics_cache_entries(
        dot="111", client_id=1, include_adjusted=False
    )

    remaining = set(_basics_cache)
    assert old_unadj not in remaining
    assert new_unadj not in remaining
    assert adj in remaining
    assert other in remaining
    _basics_cache.clear()


def test_supports_include_dispute_adjustments_detects_old_and_new_core():
    def old_core(*, client_id: int) -> None:
        return None

    def new_core(*, client_id: int, include_dispute_adjustments: bool = False) -> None:
        return None

    assert _supports_include_dispute_adjustments(old_core) is False
    assert _supports_include_dispute_adjustments(new_core) is True
    # Builtins / C callables without a Python signature must not crash.
    assert _supports_include_dispute_adjustments(len) is False


def test_attach_skips_kwarg_on_old_core_default_path():
    """Default /basics callers must not TypeError against a pre-Part-1 core pin."""

    def old_core(**kwargs):
        if "include_dispute_adjustments" in kwargs:
            raise TypeError(
                "old_core() got an unexpected keyword argument "
                "'include_dispute_adjustments'"
            )
        return kwargs

    kwargs = _attach_include_dispute_adjustments(
        {"client_id": 9},
        old_core,
        include_adjusted=False,
        client_id=9,
        unsupported_log_event="adjusted_basics_requested_but_core_does_not_support_it",
    )
    assert "include_dispute_adjustments" not in kwargs
    # Prove the kwargs are actually call-safe against the old signature.
    assert old_core(**kwargs) == {"client_id": 9}


def test_attach_skips_kwarg_and_warns_when_adjusted_requested_on_old_core():
    def old_core(*, client_id: int) -> None:
        return None

    with patch("src.api.v1.endpoints.compliance.logger.warning") as warn:
        kwargs = _attach_include_dispute_adjustments(
            {"client_id": 9},
            old_core,
            include_adjusted=True,
            client_id=9,
            unsupported_log_event=(
                "adjusted_basics_requested_but_core_does_not_support_it"
            ),
        )

    assert "include_dispute_adjustments" not in kwargs
    warn.assert_called_once_with(
        "adjusted_basics_requested_but_core_does_not_support_it",
        client_id=9,
    )


def test_attach_passes_flag_on_new_core_for_both_paths():
    def new_core(*, client_id: int, include_dispute_adjustments: bool = False) -> None:
        return None

    off = _attach_include_dispute_adjustments(
        {"client_id": 9},
        new_core,
        include_adjusted=False,
        client_id=9,
        unsupported_log_event="adjusted_basics_requested_but_core_does_not_support_it",
    )
    on = _attach_include_dispute_adjustments(
        {"client_id": 9},
        new_core,
        include_adjusted=True,
        client_id=9,
        unsupported_log_event="adjusted_basics_requested_but_core_does_not_support_it",
    )
    assert off["include_dispute_adjustments"] is False
    assert on["include_dispute_adjustments"] is True
