"""Integration tests for MCP auth middleware — P0-R3 + P0-R4 fixes.

P0-R3: JTI fail-closed
  - Replayed JTI → JtiReplayError → ASGI 403
  - Redis unreachable (strict mode) → JtiCacheUnavailableError → ASGI 503
  - Redis unreachable (log-only mode) → allowed through

P0-R4: Surface claim allowlist
  - Missing surface → verify_token returns None → 401-equivalent
  - Unknown surface (e.g. "evil") → verify_token returns None → 401-equivalent
  - Valid surface ("telegram") → accepted
  - All ALLOWED_SURFACES values → accepted

These tests exercise BotTokenVerifier and BotApiKeyAuthMiddleware directly
without requiring a running MCP/FastMCP server.
"""

from __future__ import annotations

import uuid
from unittest.mock import AsyncMock, patch

import pytest

from src.mcp.bot_auth_middleware import (
    ALLOWED_SURFACES,
    BotApiKeyAuthMiddleware,
    BotTokenVerifier,
    JtiCacheUnavailableError,
    JtiReplayError,
    mint_mcp_jwt,
)
from src.mcp.jti_cache import InMemoryJtiCache

# ---------------------------------------------------------------------------
# Shared helpers
# ---------------------------------------------------------------------------

_KEY = "integration-test-bot-api-key-secret"
_USER_ID = "111222333"


def _jwt(surface: str = "telegram", sub: str = _USER_ID) -> str:
    return mint_mcp_jwt(
        sub=sub,
        surface=surface,
        signing_key=_KEY,
        ttl_seconds=300,
        issuer="fleetmule-tgbot",
    )


def _jwt_no_surface() -> str:
    """Mint a JWT whose surface claim is omitted entirely."""
    import time

    import jwt as pyjwt

    now = int(time.time())
    payload = {
        "sub": _USER_ID,
        # "surface" intentionally absent
        "iat": now,
        "exp": now + 300,
        "jti": uuid.uuid4().hex,
        "aud": "fleetmule-mcp",
        "iss": "fleetmule-tgbot",
    }
    return pyjwt.encode(payload, _KEY, algorithm="HS256")


def _verifier(strict: bool = True) -> BotTokenVerifier:
    return BotTokenVerifier(
        bot_api_key=_KEY,
        jti_cache=InMemoryJtiCache(),
        strict_jti=strict,
    )


async def _run_middleware(inner_raises: Exception | None) -> list[dict]:
    """Exercise BotApiKeyAuthMiddleware with a mock inner app."""
    response_events: list[dict] = []

    async def mock_send(event: dict) -> None:
        response_events.append(event)

    if inner_raises is not None:

        async def inner(scope, receive, send):
            raise inner_raises
    else:

        async def inner(scope, receive, send):
            await send({"type": "http.response.start", "status": 200, "headers": []})
            await send({"type": "http.response.body", "body": b"ok"})

    mw = BotApiKeyAuthMiddleware(inner, bot_api_key=_KEY)
    scope = {
        "type": "http",
        "method": "POST",
        "path": "/mcp/",
        "headers": [(b"content-type", b"application/json")],
    }
    await mw(scope, None, mock_send)
    return response_events


# ===========================================================================
# P0-R3: JTI fail-closed — replay detection
# ===========================================================================


class TestJtiReplayRejection:
    """Replayed JTI must raise JtiReplayError and produce HTTP 403 at the ASGI
    boundary, not log-and-continue."""

    async def test_replayed_jti_raises_jti_replay_error(self):
        """verify_token raises JtiReplayError on second use of the same JTI."""
        v = _verifier(strict=True)
        token = _jwt()

        # First use: succeeds.
        result = await v.verify_token(token)
        assert result is not None

        # Second use: raises.
        with pytest.raises(JtiReplayError):
            await v.verify_token(token)

    async def test_replayed_jti_replay_error_carries_jti(self):
        """JtiReplayError.jti must be non-empty."""
        v = _verifier(strict=True)
        token = _jwt()
        await v.verify_token(token)

        with pytest.raises(JtiReplayError) as exc_info:
            await v.verify_token(token)

        assert exc_info.value.jti

    async def test_replayed_jti_raises_regardless_of_strict_flag(self):
        """Replay is always a hard rejection — MCP_STRICT_JTI does not affect it."""
        v = _verifier(strict=False)
        token = _jwt()
        await v.verify_token(token)

        with pytest.raises(JtiReplayError):
            await v.verify_token(token)

    async def test_middleware_converts_replay_error_to_403(self):
        """BotApiKeyAuthMiddleware catches JtiReplayError → HTTP 403."""
        exc = JtiReplayError(jti=uuid.uuid4().hex, client_id=_USER_ID)
        events = await _run_middleware(inner_raises=exc)

        starts = [e for e in events if e.get("type") == "http.response.start"]
        assert len(starts) == 1
        assert starts[0]["status"] == 403

    async def test_403_body_has_jti_replay_error_code(self):
        """403 body must include error='jti_replay'."""
        import json

        exc = JtiReplayError(jti=uuid.uuid4().hex, client_id=None)
        events = await _run_middleware(inner_raises=exc)

        bodies = [e for e in events if e.get("type") == "http.response.body"]
        body = json.loads(bodies[0]["body"])
        assert body.get("error") == "jti_replay"

    async def test_mocked_claim_false_raises_jti_replay_error(self):
        """If cache.claim() returns False directly, replay error is raised."""
        cache = InMemoryJtiCache()
        v = BotTokenVerifier(bot_api_key=_KEY, jti_cache=cache, strict_jti=True)
        token = _jwt()

        with patch.object(cache, "claim", new=AsyncMock(return_value=False)):
            with pytest.raises(JtiReplayError):
                await v.verify_token(token)


# ===========================================================================
# P0-R3: JTI fail-closed — Redis unreachable
# ===========================================================================


class TestJtiCacheUnavailableHandling:
    """Redis errors in strict mode → 503; in log-only mode → allowed through."""

    async def test_redis_error_strict_mode_raises_unavailable(self):
        """ConnectionError during cache.claim() with strict_jti=True raises
        JtiCacheUnavailableError."""
        cache = InMemoryJtiCache()
        v = BotTokenVerifier(bot_api_key=_KEY, jti_cache=cache, strict_jti=True)
        token = _jwt()

        with patch.object(
            cache, "claim", new=AsyncMock(side_effect=ConnectionError("Redis down"))
        ):
            with pytest.raises(JtiCacheUnavailableError):
                await v.verify_token(token)

    async def test_redis_timeout_strict_mode_raises_unavailable(self):
        """TimeoutError during cache.claim() with strict_jti=True also raises."""
        cache = InMemoryJtiCache()
        v = BotTokenVerifier(bot_api_key=_KEY, jti_cache=cache, strict_jti=True)
        token = _jwt()

        with patch.object(
            cache, "claim", new=AsyncMock(side_effect=TimeoutError("timeout"))
        ):
            with pytest.raises(JtiCacheUnavailableError):
                await v.verify_token(token)

    async def test_middleware_converts_unavailable_to_503(self):
        """BotApiKeyAuthMiddleware catches JtiCacheUnavailableError → HTTP 503."""
        exc = JtiCacheUnavailableError(jti=uuid.uuid4().hex, error="Redis down")
        events = await _run_middleware(inner_raises=exc)

        starts = [e for e in events if e.get("type") == "http.response.start"]
        assert starts[0]["status"] == 503

    async def test_redis_error_log_only_mode_allows_through(self):
        """When strict_jti=False, cache errors are logged but request proceeds."""
        cache = InMemoryJtiCache()
        v = BotTokenVerifier(bot_api_key=_KEY, jti_cache=cache, strict_jti=False)
        token = _jwt()

        with patch.object(
            cache, "claim", new=AsyncMock(side_effect=ConnectionError("Redis down"))
        ):
            result = await v.verify_token(token)

        assert result is not None
        assert result.claims["sub"] == _USER_ID

    async def test_503_has_retry_after_header(self):
        """HTTP 503 must include Retry-After for compliant client back-off."""
        exc = JtiCacheUnavailableError(jti=uuid.uuid4().hex, error="down")
        events = await _run_middleware(inner_raises=exc)

        starts = [e for e in events if e.get("type") == "http.response.start"]
        header_dict = dict(starts[0].get("headers", []))
        assert header_dict.get(b"retry-after") == b"30"


# ===========================================================================
# P0-R4: Surface claim allowlist
# ===========================================================================


class TestSurfaceClaimAllowlist:
    """Surface claim in JWT must be present and in ALLOWED_SURFACES before any
    downstream routing occurs."""

    async def test_missing_surface_returns_none(self):
        """JWT without a surface claim must be rejected (verify_token → None)."""
        v = _verifier()
        token = _jwt_no_surface()

        result = await v.verify_token(token)

        assert result is None

    async def test_evil_surface_returns_none(self):
        """JWT with surface='evil' (not in allowlist) must be rejected."""
        v = _verifier()
        token = _jwt(surface="evil")

        result = await v.verify_token(token)

        assert result is None

    async def test_unknown_surface_returns_none(self):
        """JWT with an arbitrary unknown surface string must be rejected."""
        v = _verifier()
        token = _jwt(surface="totally_unknown_surface_xyz")

        result = await v.verify_token(token)

        assert result is None

    async def test_telegram_surface_accepted(self):
        """JWT with surface='telegram' (in allowlist) must be accepted."""
        v = _verifier()
        token = _jwt(surface="telegram")

        result = await v.verify_token(token)

        assert result is not None
        assert result.claims["surface"] == "telegram"

    async def test_tgbot_surface_accepted(self):
        """JWT with surface='tgbot' (legacy allowed surface) must be accepted."""
        v = _verifier()
        token = _jwt(surface="tgbot")

        result = await v.verify_token(token)

        assert result is not None

    async def test_all_allowed_surfaces_accepted(self):
        """Every surface value in ALLOWED_SURFACES must be accepted by
        verify_token."""
        cache = InMemoryJtiCache()
        v = BotTokenVerifier(bot_api_key=_KEY, jti_cache=cache, strict_jti=True)

        for surface in sorted(ALLOWED_SURFACES):
            token = mint_mcp_jwt(
                sub=_USER_ID,
                surface=surface,
                signing_key=_KEY,
                ttl_seconds=300,
                issuer="fleetmule-tgbot",
            )
            result = await v.verify_token(token)
            assert result is not None, f"surface '{surface}' should be accepted"

    async def test_valid_surface_is_stored_in_access_token_claims(self):
        """Accepted AccessToken.claims['surface'] must equal the JWT surface."""
        v = _verifier()
        token = _jwt(surface="web")

        result = await v.verify_token(token)

        assert result is not None
        assert result.claims["surface"] == "web"

    async def test_surface_check_before_jti_check(self):
        """An invalid surface claim must be rejected before JTI is even checked.
        This ensures the cache is not polluted with bad-surface tokens."""
        cache = InMemoryJtiCache()
        claim_calls: list[str] = []

        original_claim = cache.claim

        async def tracking_claim(jti: str, ttl_seconds: int) -> bool:
            claim_calls.append(jti)
            return await original_claim(jti, ttl_seconds)

        cache.claim = tracking_claim  # type: ignore[method-assign]
        v = BotTokenVerifier(bot_api_key=_KEY, jti_cache=cache, strict_jti=True)
        token = _jwt(surface="evil")

        result = await v.verify_token(token)

        assert result is None
        # cache.claim must NOT have been called
        assert len(claim_calls) == 0
