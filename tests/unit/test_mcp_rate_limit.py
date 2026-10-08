"""Unit tests for MCPRateLimitMiddleware (P5.6).

Tests cover:
- Key extraction (user JWT sub vs. client IP fallback)
- off / log_only / enforce modes
- Burst under limit → all pass
- Burst above limit → 429 with Retry-After (enforce mode)
- Different users share no budget
- log_only never returns 429 even when limit exceeded
"""

from __future__ import annotations

import base64
import json
import time
from typing import Any
from unittest.mock import AsyncMock, patch

import pytest
from limits.aio.storage import MemoryStorage, RedisStorage
from limits.aio.strategies import MovingWindowRateLimiter

from src.mcp.rate_limit_middleware import (
    MCPRateLimitMiddleware,
    _build_rate_limit_key,
    _build_storage_async,
    _extract_bearer_sub,
    _get_client_ip,
)

# ---------------------------------------------------------------------------
# Helpers
# ---------------------------------------------------------------------------

_SIGNING_KEY = "test-signing-key-for-rate-limit-unit"


def _make_jwt_header(sub: str) -> str:
    """Build a minimal (unsigned) JWT Authorization header value for testing.

    We only need to decode the payload, not verify the signature, because
    _extract_bearer_sub intentionally skips verification.
    """
    header = (
        base64.urlsafe_b64encode(b'{"alg":"HS256","typ":"JWT"}').rstrip(b"=").decode()
    )
    payload_bytes = json.dumps({"sub": sub, "surface": "test"}).encode()
    payload = base64.urlsafe_b64encode(payload_bytes).rstrip(b"=").decode()
    sig = base64.urlsafe_b64encode(b"fakesig").rstrip(b"=").decode()
    return f"Bearer {header}.{payload}.{sig}"


def _build_scope(
    client_ip: str = "10.0.0.1",
    auth_header: str | None = None,
    path: str = "/mcp/",
) -> dict:
    """Build a minimal ASGI HTTP scope, as ``ProxyHeadersMiddleware`` leaves it.

    The resolved address is in ``client``; the raw header is left behind with a
    different, client-written first entry, so a key built from the header
    instead of ``client`` fails these tests.
    """
    headers: list[tuple[bytes, bytes]] = [
        (b"x-forwarded-for", f"6.6.6.6, {client_ip}".encode()),
    ]
    if auth_header:
        headers.append((b"authorization", auth_header.encode()))
    return {
        "type": "http",
        "path": path,
        "headers": headers,
        "client": (client_ip, 12345),
    }


async def _run_middleware(
    middleware: MCPRateLimitMiddleware,
    scope: dict,
) -> tuple[int, dict]:
    """Invoke the ASGI middleware and return (status_code, response_headers).

    Captures the first ``http.response.start`` event emitted by the
    middleware or the downstream app.  Returns (200, {}) when the call is
    passed through to the dummy downstream app (which always responds 200).
    """
    received_status: list[int] = []
    received_headers: list[dict] = []

    async def receive():
        return {"type": "http.request", "body": b"", "more_body": False}

    async def send(event: dict) -> None:
        if event["type"] == "http.response.start":
            received_status.append(event["status"])
            received_headers.append(
                {k.decode(): v.decode() for k, v in event.get("headers", [])}
            )

    # Simple downstream app that always responds 200.
    async def downstream(scope: Any, receive: Any, send: Any) -> None:
        await send({"type": "http.response.start", "status": 200, "headers": []})
        await send({"type": "http.response.body", "body": b"ok", "more_body": False})

    # Patch the internal _app to use our downstream stub.
    original_app = middleware._app
    middleware._app = downstream
    try:
        await middleware(scope, receive, send)
    finally:
        middleware._app = original_app

    status = received_status[0] if received_status else 200
    headers = received_headers[0] if received_headers else {}
    return status, headers


# ---------------------------------------------------------------------------
# Key extraction tests
# ---------------------------------------------------------------------------


class TestExtractBearerSub:
    def test_returns_sub_from_valid_bearer_token(self):
        scope = _build_scope(auth_header=_make_jwt_header("user-42"))
        assert _extract_bearer_sub(scope) == "user-42"

    def test_returns_none_when_no_authorization_header(self):
        scope = _build_scope()
        assert _extract_bearer_sub(scope) is None

    def test_returns_none_for_non_bearer_scheme(self):
        scope = _build_scope(auth_header="Basic dXNlcjpwYXNz")
        assert _extract_bearer_sub(scope) is None

    def test_returns_none_for_malformed_jwt(self):
        scope = _build_scope(auth_header="Bearer not.a.jwt.at.all.extra")
        result = _extract_bearer_sub(scope)
        # 5 parts → invalid; sub extraction should fail gracefully
        assert result is None

    def test_returns_none_when_sub_absent_from_payload(self):
        payload_bytes = json.dumps({"role": "admin"}).encode()
        payload = base64.urlsafe_b64encode(payload_bytes).rstrip(b"=").decode()
        header = base64.urlsafe_b64encode(b'{"alg":"HS256"}').rstrip(b"=").decode()
        token = f"Bearer {header}.{payload}.fakesig"
        scope = _build_scope(auth_header=token)
        assert _extract_bearer_sub(scope) is None

    def test_numeric_sub_is_returned_as_string(self):
        scope = _build_scope(auth_header=_make_jwt_header("99"))
        result = _extract_bearer_sub(scope)
        assert result == "99"
        assert isinstance(result, str)

    def test_padding_correct_for_4aligned_payload(self):
        """Fix 6: literal '==' padding was wrong for 4-aligned payloads.

        When the base64 segment is already a multiple of 4 characters long,
        no padding is needed.  The old code always appended '==' which broke
        decoding for such payloads (base64 would raise an error or decode
        garbage).  The correct formula is ``"=" * (-len(b64) % 4)``.
        """
        import base64 as _b64

        # Craft a payload whose base64 encoding is exactly 4-aligned (mod 4 == 0).
        # Try sub values until we find one that gives a 4-aligned payload.
        for sub_val in ["x", "xy", "xyz", "abcd"]:
            payload_bytes = json.dumps({"sub": sub_val}).encode()
            encoded = _b64.urlsafe_b64encode(payload_bytes).rstrip(b"=").decode()
            if len(encoded) % 4 == 0:
                # This sub produces a 4-aligned (no-padding-needed) payload.
                token = f"Bearer header.{encoded}.sig"
                scope = _build_scope(auth_header=token)
                result = _extract_bearer_sub(scope)
                assert result == sub_val, (
                    f"4-aligned payload failed: sub={sub_val!r}, "
                    f"encoded_len={len(encoded)}"
                )
                break


class TestGetClientIp:
    def test_ignores_a_raw_x_forwarded_for(self):
        # The header's first entry is the client's own claim; the proxy-resolved
        # address is what ProxyHeadersMiddleware left in ``client``.
        scope = {
            "type": "http",
            "headers": [(b"x-forwarded-for", b"1.2.3.4, 5.6.7.8")],
            "client": ("5.6.7.8", 9000),
        }
        assert _get_client_ip(scope) == "5.6.7.8"

    def test_falls_back_to_client_tuple(self):
        scope = {
            "type": "http",
            "headers": [],
            "client": ("192.168.1.1", 9000),
        }
        assert _get_client_ip(scope) == "192.168.1.1"

    def test_returns_unknown_when_no_client_info(self):
        scope = {"type": "http", "headers": []}
        assert _get_client_ip(scope) == "unknown"


class TestBuildRateLimitKey:
    def test_authenticated_key_uses_sub_and_ip(self):
        """Fix 3: authenticated key is keyed by sub:ip to prevent sub forgery."""
        scope = _build_scope(
            auth_header=_make_jwt_header("user-7"), client_ip="10.0.0.1"
        )
        key, is_auth = _build_rate_limit_key(scope)
        assert key == "mcp:user:user-7:10.0.0.1"
        assert is_auth is True

    def test_unauthenticated_key_uses_ip_prefix(self):
        scope = _build_scope(client_ip="9.9.9.9")
        key, is_auth = _build_rate_limit_key(scope)
        assert key == "mcp:ip:9.9.9.9"
        assert is_auth is False

    def test_forged_sub_consumes_attacker_ip_budget_not_victim(self):
        """Sub forgery only burns the attacker's own IP budget (Fix 3).

        An attacker spoofing sub=victim with IP 1.1.1.1 gets key
        mcp:user:victim:1.1.1.1, which is distinct from the real victim's
        key mcp:user:victim:2.2.2.2 — so the victim's budget is unaffected.
        """
        victim_scope = _build_scope(
            auth_header=_make_jwt_header("victim"), client_ip="2.2.2.2"
        )
        attacker_scope = _build_scope(
            auth_header=_make_jwt_header("victim"), client_ip="1.1.1.1"
        )
        victim_key, _ = _build_rate_limit_key(victim_scope)
        attacker_key, _ = _build_rate_limit_key(attacker_scope)
        assert victim_key != attacker_key
        assert victim_key == "mcp:user:victim:2.2.2.2"
        assert attacker_key == "mcp:user:victim:1.1.1.1"


# ---------------------------------------------------------------------------
# Middleware mode tests
# ---------------------------------------------------------------------------


class TestMCPRateLimitMiddlewareOffMode:
    @pytest.mark.asyncio
    async def test_off_mode_never_blocks(self):
        """In 'off' mode all requests pass through even beyond the limit."""
        storage = MemoryStorage()
        mw = MCPRateLimitMiddleware(
            app=None,
            mode="off",
            limit_string="3/minute",
            storage=storage,
        )
        scope = _build_scope(auth_header=_make_jwt_header("u1"))
        for _ in range(10):
            status, _ = await _run_middleware(mw, scope)
            assert status == 200


class TestMCPRateLimitMiddlewareLogOnlyMode:
    @pytest.mark.asyncio
    async def test_log_only_allows_all_requests_within_limit(self):
        storage = MemoryStorage()
        mw = MCPRateLimitMiddleware(
            app=None,
            mode="log_only",
            limit_string="5/minute",
            storage=storage,
        )
        scope = _build_scope(auth_header=_make_jwt_header("u2"))
        for _ in range(5):
            status, _ = await _run_middleware(mw, scope)
            assert status == 200

    @pytest.mark.asyncio
    async def test_log_only_allows_requests_even_above_limit(self):
        """log_only NEVER returns 429 — excess is only logged."""
        storage = MemoryStorage()
        mw = MCPRateLimitMiddleware(
            app=None,
            mode="log_only",
            limit_string="3/minute",
            storage=storage,
        )
        scope = _build_scope(auth_header=_make_jwt_header("u3"))
        for _ in range(6):
            status, _ = await _run_middleware(mw, scope)
            assert status == 200

    @pytest.mark.asyncio
    async def test_log_only_emits_warning_log_when_limit_exceeded(self):
        storage = MemoryStorage()
        mw = MCPRateLimitMiddleware(
            app=None,
            mode="log_only",
            limit_string="2/minute",
            storage=storage,
        )
        scope = _build_scope(auth_header=_make_jwt_header("u_logtest"))
        # Exhaust the limit
        for _ in range(2):
            await _run_middleware(mw, scope)

        # hit() and get_window_stats() are now async — use AsyncMock.
        fake_stats = type("WindowStats", (), {"reset_time": time.time() + 30})()
        with patch.object(
            mw._limiter, "hit", new_callable=AsyncMock, return_value=False
        ):
            with patch.object(
                mw._limiter,
                "get_window_stats",
                new_callable=AsyncMock,
                return_value=fake_stats,
            ):
                with patch("src.mcp.rate_limit_middleware.logger") as mock_logger:
                    await _run_middleware(mw, scope)
                    # Should have logged a warning with would_block=True
                    mock_logger.warning.assert_called_once()
                    call_kwargs = mock_logger.warning.call_args[1]
                    assert call_kwargs.get("would_block") is True


class TestMCPRateLimitMiddlewareEnforceMode:
    @pytest.mark.asyncio
    async def test_enforce_allows_requests_within_limit(self):
        storage = MemoryStorage()
        mw = MCPRateLimitMiddleware(
            app=None,
            mode="enforce",
            limit_string="5/minute",
            storage=storage,
        )
        scope = _build_scope(auth_header=_make_jwt_header("u4"))
        for _ in range(5):
            status, _ = await _run_middleware(mw, scope)
            assert status == 200

    @pytest.mark.asyncio
    async def test_enforce_returns_429_when_limit_exceeded(self):
        """Burst above limit → the first over-limit request gets 429."""
        storage = MemoryStorage()
        mw = MCPRateLimitMiddleware(
            app=None,
            mode="enforce",
            limit_string="3/minute",
            storage=storage,
        )
        scope = _build_scope(auth_header=_make_jwt_header("u5"))
        # Use the allowance
        for _ in range(3):
            status, _ = await _run_middleware(mw, scope)
            assert status == 200
        # 4th request should be blocked
        status, headers = await _run_middleware(mw, scope)
        assert status == 429
        assert "retry-after" in headers

    @pytest.mark.asyncio
    async def test_enforce_retry_after_header_is_positive_integer(self):
        storage = MemoryStorage()
        mw = MCPRateLimitMiddleware(
            app=None,
            mode="enforce",
            limit_string="1/minute",
            storage=storage,
        )
        scope = _build_scope(auth_header=_make_jwt_header("u6"))
        # Use the single-request allowance
        await _run_middleware(mw, scope)
        # Next request should be blocked
        status, headers = await _run_middleware(mw, scope)
        assert status == 429
        retry_after = int(headers["retry-after"])
        assert retry_after >= 1

    @pytest.mark.asyncio
    async def test_enforce_different_users_dont_share_budget(self):
        """Two authenticated users each get their own independent limit."""
        storage = MemoryStorage()
        mw = MCPRateLimitMiddleware(
            app=None,
            mode="enforce",
            limit_string="2/minute",
            storage=storage,
        )
        scope_a = _build_scope(auth_header=_make_jwt_header("user-a"))
        scope_b = _build_scope(auth_header=_make_jwt_header("user-b"))

        # Exhaust user-a's budget
        for _ in range(2):
            status, _ = await _run_middleware(mw, scope_a)
            assert status == 200
        status_a_over, _ = await _run_middleware(mw, scope_a)
        assert status_a_over == 429

        # user-b still has full budget
        for _ in range(2):
            status, _ = await _run_middleware(mw, scope_b)
            assert status == 200

    @pytest.mark.asyncio
    async def test_enforce_ip_fallback_when_no_token(self):
        """Unauthenticated requests are keyed by IP."""
        storage = MemoryStorage()
        mw = MCPRateLimitMiddleware(
            app=None,
            mode="enforce",
            limit_string="2/minute",
            storage=storage,
        )
        scope = _build_scope(client_ip="10.1.1.1")  # no auth header
        for _ in range(2):
            status, _ = await _run_middleware(mw, scope)
            assert status == 200
        status, headers = await _run_middleware(mw, scope)
        assert status == 429
        assert "retry-after" in headers

    @pytest.mark.asyncio
    async def test_enforce_different_ips_dont_share_budget(self):
        """Two IP addresses each get independent budgets."""
        storage = MemoryStorage()
        mw = MCPRateLimitMiddleware(
            app=None,
            mode="enforce",
            limit_string="1/minute",
            storage=storage,
        )
        scope_ip1 = _build_scope(client_ip="1.1.1.1")
        scope_ip2 = _build_scope(client_ip="2.2.2.2")

        # Exhaust IP1
        await _run_middleware(mw, scope_ip1)
        status, _ = await _run_middleware(mw, scope_ip1)
        assert status == 429

        # IP2 still has budget
        status, _ = await _run_middleware(mw, scope_ip2)
        assert status == 200

    @pytest.mark.asyncio
    async def test_non_http_scope_passes_through(self):
        """WebSocket / lifespan scopes are not counted."""
        storage = MemoryStorage()
        mw = MCPRateLimitMiddleware(
            app=None,
            mode="enforce",
            limit_string="1/minute",
            storage=storage,
        )
        received_calls: list[dict] = []

        async def downstream(scope, receive, send):
            received_calls.append(scope)

        original = mw._app
        mw._app = downstream
        try:
            ws_scope = {"type": "websocket", "headers": [], "path": "/ws"}
            await mw(ws_scope, AsyncMock(), AsyncMock())
            assert len(received_calls) == 1
            assert received_calls[0]["type"] == "websocket"
        finally:
            mw._app = original


# ---------------------------------------------------------------------------
# Lines 96-97: exception path in _extract_bearer_sub
# ---------------------------------------------------------------------------


class TestExtractBearerSubInvalidPayload:
    def test_returns_none_for_invalid_base64_payload(self):
        """Payload that is not valid base64 triggers the except clause (lines 96-97)."""
        # The middle segment contains characters that cannot be base64-decoded
        # even after padding is applied ("!!!" is not valid urlsafe-base64).
        scope = _build_scope(auth_header="Bearer header.!!!invalid!!!.sig")
        result = _extract_bearer_sub(scope)
        assert result is None

    def test_returns_none_for_valid_base64_but_non_json_payload(self):
        """Valid base64 that decodes to non-JSON also triggers the except clause."""
        import base64 as _b64

        # Encode raw bytes that are not valid JSON
        raw = _b64.urlsafe_b64encode(b"not-json-at-all").rstrip(b"=").decode()
        scope = _build_scope(auth_header=f"Bearer header.{raw}.sig")
        result = _extract_bearer_sub(scope)
        assert result is None


# ---------------------------------------------------------------------------
# Lines 146-161: _build_storage_async
# ---------------------------------------------------------------------------


class TestBuildStorageAsync:
    """Built for real, with only the connectivity probe stubbed: a test that
    replaced ``RedisStorage`` itself passed for as long as production fell back
    to memory on every start, because constructing it raised."""

    @pytest.mark.asyncio
    async def test_returns_memory_storage_when_no_redis_url(self):
        result = await _build_storage_async(redis_url=None)
        assert isinstance(result, MemoryStorage)

    @pytest.mark.asyncio
    @pytest.mark.parametrize(
        "url", ["redis://localhost:6379/0", "rediss://cache.internal:6379/0"]
    )
    async def test_builds_redis_storage_on_the_installed_client(self, url):
        with patch.object(RedisStorage, "check", AsyncMock(return_value=True)):
            result = await _build_storage_async(redis_url=url)

        assert isinstance(result, RedisStorage)
        assert type(result.bridge).__name__ == "RedispyBridge"

    @pytest.mark.asyncio
    async def test_falls_back_to_memory_when_redis_does_not_answer(self):
        with patch.object(
            RedisStorage, "check", AsyncMock(side_effect=ConnectionError("refused"))
        ):
            result = await _build_storage_async(redis_url="redis://localhost:6379/0")

        assert isinstance(result, MemoryStorage)


# ---------------------------------------------------------------------------
# Lines 235-241: lazy limiter initialisation in _get_limiter()
# ---------------------------------------------------------------------------


class TestLazyLimiterInit:
    @pytest.mark.asyncio
    async def test_lazy_init_creates_limiter_on_first_call(self):
        """Middleware created without storage= uses lazy init on first _get_limiter() call."""
        # redis_url=None ensures _build_storage_async falls back to MemoryStorage
        # without attempting a real Redis connection.
        mw = MCPRateLimitMiddleware(
            app=None,
            mode="log_only",
            limit_string="10/minute",
            redis_url=None,
            # storage is intentionally NOT passed — triggers lazy path
        )
        # Before first call the limiter must be None.
        assert mw._limiter is None

        limiter = await mw._get_limiter()

        assert isinstance(limiter, MovingWindowRateLimiter)
        # After init the cached value must be set.
        assert mw._limiter is limiter

    @pytest.mark.asyncio
    async def test_lazy_init_only_runs_once(self):
        """Calling _get_limiter() twice returns the same limiter object (double-checked locking)."""
        mw = MCPRateLimitMiddleware(
            app=None,
            mode="log_only",
            limit_string="10/minute",
            redis_url=None,
        )

        limiter_first = await mw._get_limiter()
        limiter_second = await mw._get_limiter()

        assert limiter_first is limiter_second

    @pytest.mark.asyncio
    async def test_middleware_works_without_prebuilt_storage(self):
        """End-to-end: middleware with storage=None, redis_url=None still handles requests."""
        mw = MCPRateLimitMiddleware(
            app=None,
            mode="enforce",
            limit_string="5/minute",
            redis_url=None,
            # storage intentionally omitted
        )
        scope = _build_scope(auth_header=_make_jwt_header("lazy-user"))
        status, _ = await _run_middleware(mw, scope)
        assert status == 200
