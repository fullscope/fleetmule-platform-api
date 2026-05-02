"""Unit tests for P5.1 — strict JTI (JWT ID) fail-closed enforcement.

Covers MCP_STRICT_JTI=True/False behaviour when the JTI cache is
unreachable, replay detection, and ASGI-level 503 conversion in
BotApiKeyAuthMiddleware.
"""

from __future__ import annotations

import uuid
from unittest.mock import AsyncMock, patch

import pytest

from src.mcp.bot_auth_middleware import (
    BotApiKeyAuthMiddleware,
    BotTokenVerifier,
    JtiCacheUnavailableError,
    JtiReplayError,
    mint_mcp_jwt,
)

# ---------------------------------------------------------------------------
# Shared test constants
# ---------------------------------------------------------------------------

TEST_BOT_API_KEY = "test-bot-api-key-secret-pad-to-32b"  # ≥32 bytes for HS256
TEST_USER_ID = "987654321"
TEST_SURFACE = "tgbot"


def _make_jwt() -> str:
    return mint_mcp_jwt(
        sub=TEST_USER_ID,
        surface=TEST_SURFACE,
        signing_key=TEST_BOT_API_KEY,
        ttl_seconds=300,
        issuer="fleetmule-tgbot",
    )


# ===========================================================================
# BotTokenVerifier — strict-JTI flag behaviour
# ===========================================================================


class TestBotTokenVerifierStrictJti:
    """Tests for BotTokenVerifier.verify_token when MCP_STRICT_JTI varies."""

    # --- Strict mode + cache raises → JtiCacheUnavailableError ---

    async def test_strict_jti_true_cache_raises_raises_jti_unavailable(self):
        """When MCP_STRICT_JTI=True and the JTI cache raises, verify_token
        must raise JtiCacheUnavailableError (not silently allow through)."""
        from src.mcp.jti_cache import InMemoryJtiCache

        cache = InMemoryJtiCache()
        verifier = BotTokenVerifier(
            bot_api_key=TEST_BOT_API_KEY,
            jti_cache=cache,
            strict_jti=True,
        )
        token = _make_jwt()

        with patch.object(
            cache,
            "claim",
            new=AsyncMock(side_effect=ConnectionError("Redis unreachable")),
        ):
            with pytest.raises(JtiCacheUnavailableError):
                await verifier.verify_token(token)

    async def test_strict_jti_true_cache_raises_exception_carries_jti(self):
        """JtiCacheUnavailableError.jti must be populated."""
        from src.mcp.jti_cache import InMemoryJtiCache

        cache = InMemoryJtiCache()
        verifier = BotTokenVerifier(
            bot_api_key=TEST_BOT_API_KEY,
            jti_cache=cache,
            strict_jti=True,
        )
        token = _make_jwt()

        with patch.object(
            cache,
            "claim",
            new=AsyncMock(side_effect=RuntimeError("timeout")),
        ):
            with pytest.raises(JtiCacheUnavailableError) as exc_info:
                await verifier.verify_token(token)
        assert exc_info.value.jti  # must be a non-empty string
        assert isinstance(exc_info.value.cache_error, str)

    # --- Non-strict mode + cache raises → request proceeds normally ---

    async def test_strict_jti_false_cache_raises_allows_through(self):
        """When MCP_STRICT_JTI=False and the JTI cache raises, verify_token
        must not raise and must return a valid AccessToken (soft-fail)."""
        from src.mcp.jti_cache import InMemoryJtiCache

        cache = InMemoryJtiCache()
        verifier = BotTokenVerifier(
            bot_api_key=TEST_BOT_API_KEY,
            jti_cache=cache,
            strict_jti=False,
        )
        token = _make_jwt()

        with patch.object(
            cache,
            "claim",
            new=AsyncMock(side_effect=ConnectionError("Redis unreachable")),
        ):
            result = await verifier.verify_token(token)

        assert result is not None
        assert result.claims["sub"] == TEST_USER_ID

    async def test_strict_jti_default_cache_raises_allows_through(self):
        """When MCP_STRICT_JTI is explicitly forced False (log-only mode),
        cache errors must not block the request."""
        from src.mcp.jti_cache import InMemoryJtiCache

        cache = InMemoryJtiCache()
        verifier = BotTokenVerifier(
            bot_api_key=TEST_BOT_API_KEY,
            jti_cache=cache,
            strict_jti=None,
        )
        token = _make_jwt()

        # Force fail-open (log-only) mode by patching _get_strict_jti.
        with patch(
            "src.mcp.bot_auth_middleware.BotTokenVerifier._get_strict_jti",
            return_value=False,
        ):
            with patch.object(
                cache,
                "claim",
                new=AsyncMock(side_effect=RuntimeError("no redis")),
            ):
                result = await verifier.verify_token(token)

        assert result is not None

    # --- Replay detection → always rejected regardless of strict flag ---

    async def test_strict_jti_true_replay_raises_jti_replay_error(self):
        """When strict_jti=True and claim() returns False (replay), the
        verifier raises JtiReplayError.  Replay is always a hard rejection."""
        from src.mcp.jti_cache import InMemoryJtiCache

        cache = InMemoryJtiCache()
        verifier = BotTokenVerifier(
            bot_api_key=TEST_BOT_API_KEY,
            jti_cache=cache,
            strict_jti=True,
        )
        token = _make_jwt()

        # First call claims the jti.
        first = await verifier.verify_token(token)
        assert first is not None

        # Second call — jti already claimed, replay detected → raises.
        with pytest.raises(JtiReplayError):
            await verifier.verify_token(token)

    async def test_strict_jti_false_replay_also_raises_jti_replay_error(self):
        """Replay raises JtiReplayError even when strict_jti=False — the flag
        only controls cache-availability behaviour, not replay enforcement."""
        from src.mcp.jti_cache import InMemoryJtiCache

        cache = InMemoryJtiCache()
        verifier = BotTokenVerifier(
            bot_api_key=TEST_BOT_API_KEY,
            jti_cache=cache,
            strict_jti=False,
        )
        token = _make_jwt()

        await verifier.verify_token(token)  # claim
        with pytest.raises(JtiReplayError):
            await verifier.verify_token(token)  # replay

    async def test_replay_mocked_claim_returns_false_raises_jti_replay_error(self):
        """Direct mock: if claim() returns False immediately, verify_token
        raises JtiReplayError (replay path) — independent of strict_jti."""
        from src.mcp.jti_cache import InMemoryJtiCache

        cache = InMemoryJtiCache()
        verifier = BotTokenVerifier(
            bot_api_key=TEST_BOT_API_KEY,
            jti_cache=cache,
            strict_jti=True,
        )
        token = _make_jwt()

        with patch.object(
            cache,
            "claim",
            new=AsyncMock(return_value=False),
        ):
            with pytest.raises(JtiReplayError) as exc_info:
                await verifier.verify_token(token)

        assert exc_info.value.jti  # must be a non-empty string

    # --- First-use binding succeeds → 200 path ---

    async def test_strict_jti_true_first_use_binding_succeeds(self):
        """When strict_jti=True and the cache is healthy, a fresh JTI is
        claimed and the token is accepted (200-equivalent path)."""
        from src.mcp.jti_cache import InMemoryJtiCache

        cache = InMemoryJtiCache()
        verifier = BotTokenVerifier(
            bot_api_key=TEST_BOT_API_KEY,
            jti_cache=cache,
            strict_jti=True,
        )
        token = _make_jwt()

        result = await verifier.verify_token(token)

        assert result is not None
        assert result.claims["sub"] == TEST_USER_ID
        assert result.claims["jti"] is not None

    # --- Unique JTIs from different tokens do not interfere ---

    async def test_different_jtis_both_succeed(self):
        """Two separate JWTs with different jtis should both be accepted on
        first use."""
        from src.mcp.jti_cache import InMemoryJtiCache

        cache = InMemoryJtiCache()
        verifier = BotTokenVerifier(
            bot_api_key=TEST_BOT_API_KEY,
            jti_cache=cache,
            strict_jti=True,
        )

        token_a = _make_jwt()
        token_b = _make_jwt()

        result_a = await verifier.verify_token(token_a)
        result_b = await verifier.verify_token(token_b)

        assert result_a is not None
        assert result_b is not None


# ===========================================================================
# JtiCacheUnavailableError — exception attributes
# ===========================================================================


class TestJtiCacheUnavailableError:
    def test_carries_jti_and_error(self):
        jti = uuid.uuid4().hex
        err = JtiCacheUnavailableError(jti=jti, error="connection refused")
        assert err.jti == jti
        assert err.cache_error == "connection refused"
        assert "JTI cache unavailable" in str(err)

    def test_is_subclass_of_exception(self):
        err = JtiCacheUnavailableError(jti="abc", error="x")
        assert isinstance(err, Exception)


# ===========================================================================
# BotApiKeyAuthMiddleware — ASGI-level 503 conversion
# ===========================================================================


class TestBotApiKeyAuthMiddleware503:
    """Tests that BotApiKeyAuthMiddleware catches JtiCacheUnavailableError
    raised by the inner app and emits a well-formed 503 ASGI response."""

    def _make_scope(self, headers: list[tuple[bytes, bytes]]) -> dict:
        return {
            "type": "http",
            "method": "POST",
            "path": "/mcp-test/",
            "headers": headers,
        }

    async def _call_middleware_with_inner_app(
        self,
        inner_raises: Exception | None,
        headers: list[tuple[bytes, bytes]] | None = None,
    ) -> list[dict]:
        """Run BotApiKeyAuthMiddleware with a mock inner app that raises
        ``inner_raises`` (or returns normally when None).  Returns the list
        of ASGI response events emitted by the middleware."""
        if headers is None:
            headers = [(b"content-type", b"application/json")]

        response_events: list[dict] = []

        async def mock_send(event: dict) -> None:
            response_events.append(event)

        if inner_raises is not None:

            async def mock_inner(scope, receive, send):
                raise inner_raises
        else:

            async def mock_inner(scope, receive, send):
                await send(
                    {
                        "type": "http.response.start",
                        "status": 200,
                        "headers": [],
                    }
                )
                await send({"type": "http.response.body", "body": b"ok"})

        middleware = BotApiKeyAuthMiddleware(
            mock_inner,
            bot_api_key=TEST_BOT_API_KEY,
        )
        scope = self._make_scope(headers)
        await middleware(scope, None, mock_send)
        return response_events

    async def test_jti_unavailable_error_returns_503(self):
        """BotApiKeyAuthMiddleware must return HTTP 503 when the inner app
        raises JtiCacheUnavailableError."""
        exc = JtiCacheUnavailableError(jti=uuid.uuid4().hex, error="Redis down")
        events = await self._call_middleware_with_inner_app(inner_raises=exc)

        start_events = [e for e in events if e.get("type") == "http.response.start"]
        assert len(start_events) == 1
        assert start_events[0]["status"] == 503

    async def test_jti_unavailable_error_body_has_detail(self):
        """HTTP 503 body must be JSON with ``{"detail": "JTI cache unavailable; retry"}``."""
        exc = JtiCacheUnavailableError(jti=uuid.uuid4().hex, error="Redis down")
        events = await self._call_middleware_with_inner_app(inner_raises=exc)

        body_events = [e for e in events if e.get("type") == "http.response.body"]
        assert len(body_events) == 1
        assert body_events[0]["body"] == b'{"detail":"JTI cache unavailable; retry"}'

    async def test_jti_unavailable_503_has_no_www_authenticate(self):
        """503 is a service-availability error, NOT an auth failure.
        It must NOT include a WWW-Authenticate header."""
        exc = JtiCacheUnavailableError(jti=uuid.uuid4().hex, error="Redis down")
        events = await self._call_middleware_with_inner_app(inner_raises=exc)

        start_events = [e for e in events if e.get("type") == "http.response.start"]
        header_names = {k.lower() for k, _ in start_events[0].get("headers", [])}
        assert b"www-authenticate" not in header_names

    async def test_503_content_type_is_json(self):
        """503 response must declare application/json content-type."""
        exc = JtiCacheUnavailableError(jti=uuid.uuid4().hex, error="x")
        events = await self._call_middleware_with_inner_app(inner_raises=exc)

        start_events = [e for e in events if e.get("type") == "http.response.start"]
        header_dict = dict(start_events[0].get("headers", []))
        assert header_dict.get(b"content-type") == b"application/json"

    async def test_503_has_retry_after_header(self):
        """HTTP 503 must include Retry-After: 30 (RFC 7231 §7.1.3) so that
        compliant clients back off before retrying."""
        exc = JtiCacheUnavailableError(jti=uuid.uuid4().hex, error="Redis down")
        events = await self._call_middleware_with_inner_app(inner_raises=exc)

        start_events = [e for e in events if e.get("type") == "http.response.start"]
        header_dict = dict(start_events[0].get("headers", []))
        assert header_dict.get(b"retry-after") == b"30"

    async def test_503_has_cache_control_no_store(self):
        """HTTP 503 must include Cache-Control: no-store so that intermediary
        proxies do not cache the error response."""
        exc = JtiCacheUnavailableError(jti=uuid.uuid4().hex, error="Redis down")
        events = await self._call_middleware_with_inner_app(inner_raises=exc)

        start_events = [e for e in events if e.get("type") == "http.response.start"]
        header_dict = dict(start_events[0].get("headers", []))
        assert header_dict.get(b"cache-control") == b"no-store"

    async def test_normal_inner_app_response_passes_through(self):
        """When the inner app does NOT raise, the normal 200 response
        is forwarded unchanged."""
        events = await self._call_middleware_with_inner_app(inner_raises=None)

        start_events = [e for e in events if e.get("type") == "http.response.start"]
        assert len(start_events) == 1
        assert start_events[0]["status"] == 200

    async def test_non_jti_exception_propagates(self):
        """BotApiKeyAuthMiddleware must NOT swallow arbitrary exceptions —
        only JtiCacheUnavailableError and JtiReplayError are intercepted."""
        with pytest.raises(ValueError, match="unexpected"):
            await self._call_middleware_with_inner_app(
                inner_raises=ValueError("unexpected")
            )

    async def test_jti_replay_error_returns_403(self):
        """BotApiKeyAuthMiddleware must return HTTP 403 when the inner app
        raises JtiReplayError."""
        exc = JtiReplayError(jti=uuid.uuid4().hex, client_id="999")
        events = await self._call_middleware_with_inner_app(inner_raises=exc)

        start_events = [e for e in events if e.get("type") == "http.response.start"]
        assert len(start_events) == 1
        assert start_events[0]["status"] == 403

    async def test_jti_replay_error_body_has_error_field(self):
        """HTTP 403 body for JTI replay must contain an error indicator."""
        exc = JtiReplayError(jti=uuid.uuid4().hex, client_id=None)
        events = await self._call_middleware_with_inner_app(inner_raises=exc)

        body_events = [e for e in events if e.get("type") == "http.response.body"]
        assert len(body_events) == 1
        import json

        body = json.loads(body_events[0]["body"])
        assert body.get("error") == "jti_replay"
