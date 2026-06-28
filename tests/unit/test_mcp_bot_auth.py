"""Unit tests for MCP bot API key authentication middleware and token verifier.

Covers both the legacy ``bot:<id>:<hmac>`` path (while
MCP_LEGACY_BOT_TOKEN_ACCEPTED=True) and the new JWT path.
"""

from __future__ import annotations

import time
import uuid

import jwt
import pytest
from pydantic import SecretStr

from src.mcp.bot_auth_middleware import (
    _MCP_JWT_AUDIENCE,
    BotApiKeyAuthMiddleware,
    BotTokenVerifier,
    _make_bot_token,
    _verify_bot_token,
    _verify_mcp_jwt,
    mint_mcp_jwt,
)

# ---------------------------------------------------------------------------
# Shared constants
# ---------------------------------------------------------------------------

TEST_BOT_API_KEY = "test-bot-api-key-secret-pad-to-32b"  # ≥32 bytes for HS256
TEST_TELEGRAM_USER_ID = "123456789"
TEST_SURFACE = "tgbot"


# ===========================================================================
# Legacy token helpers (kept — existing behaviour must not regress)
# ===========================================================================


class TestMakeBotToken:
    def test_make_bot_token_returns_bot_prefixed_string(self):
        token = _make_bot_token(TEST_TELEGRAM_USER_ID, TEST_BOT_API_KEY)
        assert token.startswith("bot:")

    def test_make_bot_token_contains_telegram_user_id(self):
        token = _make_bot_token(TEST_TELEGRAM_USER_ID, TEST_BOT_API_KEY)
        assert TEST_TELEGRAM_USER_ID in token

    def test_make_bot_token_has_three_parts(self):
        token = _make_bot_token(TEST_TELEGRAM_USER_ID, TEST_BOT_API_KEY)
        # Format: bot:<telegram_user_id>:<hmac_hex>
        parts = token.split(":")
        assert len(parts) == 3

    def test_make_bot_token_deterministic_for_same_inputs(self):
        token1 = _make_bot_token(TEST_TELEGRAM_USER_ID, TEST_BOT_API_KEY)
        token2 = _make_bot_token(TEST_TELEGRAM_USER_ID, TEST_BOT_API_KEY)
        assert token1 == token2

    def test_make_bot_token_different_for_different_user_ids(self):
        token1 = _make_bot_token("111", TEST_BOT_API_KEY)
        token2 = _make_bot_token("222", TEST_BOT_API_KEY)
        assert token1 != token2

    def test_make_bot_token_different_for_different_keys(self):
        token1 = _make_bot_token(TEST_TELEGRAM_USER_ID, "key-one")
        token2 = _make_bot_token(TEST_TELEGRAM_USER_ID, "key-two")
        assert token1 != token2


class TestVerifyBotToken:
    def test_verify_bot_token_returns_user_id_for_valid_token(self):
        token = _make_bot_token(TEST_TELEGRAM_USER_ID, TEST_BOT_API_KEY)
        result = _verify_bot_token(token, TEST_BOT_API_KEY)
        assert result == TEST_TELEGRAM_USER_ID

    def test_verify_bot_token_returns_none_for_wrong_key(self):
        token = _make_bot_token(TEST_TELEGRAM_USER_ID, TEST_BOT_API_KEY)
        result = _verify_bot_token(token, "wrong-key")
        assert result is None

    def test_verify_bot_token_returns_none_for_non_bot_token(self):
        result = _verify_bot_token("some.jwt.token", TEST_BOT_API_KEY)
        assert result is None

    def test_verify_bot_token_returns_none_for_empty_string(self):
        result = _verify_bot_token("", TEST_BOT_API_KEY)
        assert result is None

    def test_verify_bot_token_returns_none_for_bot_prefix_only(self):
        result = _verify_bot_token("bot:", TEST_BOT_API_KEY)
        assert result is None

    def test_verify_bot_token_returns_none_for_tampered_signature(self):
        token = _make_bot_token(TEST_TELEGRAM_USER_ID, TEST_BOT_API_KEY)
        # Flip last character of the hex signature
        tampered = token[:-1] + ("0" if token[-1] != "0" else "1")
        result = _verify_bot_token(tampered, TEST_BOT_API_KEY)
        assert result is None

    def test_verify_bot_token_returns_none_for_tampered_user_id(self):
        token = _make_bot_token(TEST_TELEGRAM_USER_ID, TEST_BOT_API_KEY)
        # Swap in a different user ID — keeps the original signature
        parts = token.split(":")
        tampered = f"bot:999999999:{parts[2]}"
        result = _verify_bot_token(tampered, TEST_BOT_API_KEY)
        assert result is None

    def test_verify_bot_token_accepts_different_user_ids(self):
        for uid in ["111", "999999999", "0"]:
            token = _make_bot_token(uid, TEST_BOT_API_KEY)
            result = _verify_bot_token(token, TEST_BOT_API_KEY)
            assert result == uid


# ===========================================================================
# JWT helpers
# ===========================================================================


class TestMintMcpJwt:
    def test_mint_returns_string(self):
        token = mint_mcp_jwt(
            sub=TEST_TELEGRAM_USER_ID,
            surface=TEST_SURFACE,
            signing_key=TEST_BOT_API_KEY,
        )
        assert isinstance(token, str)
        assert len(token.split(".")) == 3  # header.payload.signature

    def test_mint_claims_are_correct(self):
        token = mint_mcp_jwt(
            sub=TEST_TELEGRAM_USER_ID,
            surface=TEST_SURFACE,
            signing_key=TEST_BOT_API_KEY,
            ttl_seconds=300,
            issuer="fleetmule-tgbot",
        )
        claims = jwt.decode(
            token,
            TEST_BOT_API_KEY,
            algorithms=["HS256"],
            audience=_MCP_JWT_AUDIENCE,
        )
        assert claims["sub"] == TEST_TELEGRAM_USER_ID
        assert claims["surface"] == TEST_SURFACE
        assert claims["aud"] == _MCP_JWT_AUDIENCE
        assert claims["iss"] == "fleetmule-tgbot"
        assert "iat" in claims
        assert "exp" in claims
        assert "jti" in claims

    def test_mint_exp_is_iat_plus_ttl(self):
        ttl = 300
        before = int(time.time())
        token = mint_mcp_jwt(
            sub="42",
            surface="web_chat",
            signing_key=TEST_BOT_API_KEY,
            ttl_seconds=ttl,
        )
        after = int(time.time())
        claims = jwt.decode(
            token,
            TEST_BOT_API_KEY,
            algorithms=["HS256"],
            audience=_MCP_JWT_AUDIENCE,
        )
        assert claims["exp"] - claims["iat"] == ttl
        assert before <= claims["iat"] <= after

    def test_mint_jti_is_unique(self):
        tokens = [
            mint_mcp_jwt(sub="1", surface="tgbot", signing_key=TEST_BOT_API_KEY)
            for _ in range(5)
        ]
        jtis = [
            jwt.decode(
                t, TEST_BOT_API_KEY, algorithms=["HS256"], audience=_MCP_JWT_AUDIENCE
            )["jti"]
            for t in tokens
        ]
        assert len(set(jtis)) == 5  # all unique


class TestVerifyMcpJwt:
    def test_valid_jwt_returns_claims(self):
        token = mint_mcp_jwt(
            sub=TEST_TELEGRAM_USER_ID,
            surface=TEST_SURFACE,
            signing_key=TEST_BOT_API_KEY,
        )
        claims = _verify_mcp_jwt(token, TEST_BOT_API_KEY)
        assert claims is not None
        assert claims["sub"] == TEST_TELEGRAM_USER_ID
        assert claims["surface"] == TEST_SURFACE

    def test_expired_jwt_returns_none(self):
        # Mint with ttl=-1 so it is immediately expired
        now = int(time.time())
        payload = {
            "sub": TEST_TELEGRAM_USER_ID,
            "surface": TEST_SURFACE,
            "iat": now - 600,
            "exp": now - 300,  # expired 5 min ago
            "jti": uuid.uuid4().hex,
            "aud": _MCP_JWT_AUDIENCE,
            "iss": "fleetmule-tgbot",
        }
        token = jwt.encode(payload, TEST_BOT_API_KEY, algorithm="HS256")
        result = _verify_mcp_jwt(token, TEST_BOT_API_KEY)
        assert result is None

    def test_tampered_signature_returns_none(self):
        token = mint_mcp_jwt(
            sub=TEST_TELEGRAM_USER_ID,
            surface=TEST_SURFACE,
            signing_key=TEST_BOT_API_KEY,
        )
        # Corrupt the signature part
        parts = token.split(".")
        parts[2] = parts[2][:-4] + "XXXX"
        tampered = ".".join(parts)
        result = _verify_mcp_jwt(tampered, TEST_BOT_API_KEY)
        assert result is None

    def test_wrong_audience_returns_none(self):
        now = int(time.time())
        payload = {
            "sub": TEST_TELEGRAM_USER_ID,
            "surface": TEST_SURFACE,
            "iat": now,
            "exp": now + 300,
            "jti": uuid.uuid4().hex,
            "aud": "wrong-audience",
            "iss": "fleetmule-tgbot",
        }
        token = jwt.encode(payload, TEST_BOT_API_KEY, algorithm="HS256")
        result = _verify_mcp_jwt(token, TEST_BOT_API_KEY)
        assert result is None

    def test_wrong_issuer_returns_none(self):
        now = int(time.time())
        payload = {
            "sub": TEST_TELEGRAM_USER_ID,
            "surface": TEST_SURFACE,
            "iat": now,
            "exp": now + 300,
            "jti": uuid.uuid4().hex,
            "aud": _MCP_JWT_AUDIENCE,
            "iss": "evil-issuer",
        }
        token = jwt.encode(payload, TEST_BOT_API_KEY, algorithm="HS256")
        result = _verify_mcp_jwt(token, TEST_BOT_API_KEY)
        assert result is None

    def test_wrong_signing_key_returns_none(self):
        token = mint_mcp_jwt(
            sub=TEST_TELEGRAM_USER_ID,
            surface=TEST_SURFACE,
            signing_key="different-signing-key-padded-32b",
        )
        result = _verify_mcp_jwt(token, TEST_BOT_API_KEY)
        assert result is None

    def test_garbage_string_returns_none(self):
        result = _verify_mcp_jwt("not.a.jwt", TEST_BOT_API_KEY)
        assert result is None

    def test_legacy_bot_token_returns_none(self):
        legacy = _make_bot_token(TEST_TELEGRAM_USER_ID, TEST_BOT_API_KEY)
        result = _verify_mcp_jwt(legacy, TEST_BOT_API_KEY)
        assert result is None


# ===========================================================================
# BotTokenVerifier — JWT path
# ===========================================================================


class TestBotTokenVerifierJWT:
    @pytest.fixture
    def verifier(self):
        from src.mcp.jti_cache import InMemoryJtiCache

        return BotTokenVerifier(
            bot_api_key=TEST_BOT_API_KEY,
            legacy_accepted=True,
            jti_cache=InMemoryJtiCache(),
        )

    @pytest.fixture
    def strict_verifier(self):
        """Verifier with legacy compat disabled."""
        from src.mcp.jti_cache import InMemoryJtiCache

        return BotTokenVerifier(
            bot_api_key=TEST_BOT_API_KEY,
            legacy_accepted=False,
            jti_cache=InMemoryJtiCache(),
        )

    async def test_valid_jwt_passes_and_claims_surface(self, verifier):
        token = mint_mcp_jwt(
            sub=TEST_TELEGRAM_USER_ID,
            surface="tgbot",
            signing_key=TEST_BOT_API_KEY,
        )
        result = await verifier.verify_token(token)
        assert result is not None
        assert result.claims["sub"] == TEST_TELEGRAM_USER_ID
        assert result.claims["surface"] == "tgbot"
        assert result.claims["jti"] is not None
        assert result.claims["bot_auth"] is True

    async def test_valid_jwt_has_expires_at(self, verifier):
        token = mint_mcp_jwt(
            sub=TEST_TELEGRAM_USER_ID,
            surface="tgbot",
            signing_key=TEST_BOT_API_KEY,
            ttl_seconds=300,
        )
        result = await verifier.verify_token(token)
        assert result is not None
        assert result.expires_at is not None

    async def test_expired_jwt_returns_401(self, verifier):
        now = int(time.time())
        payload = {
            "sub": TEST_TELEGRAM_USER_ID,
            "surface": "tgbot",
            "iat": now - 600,
            "exp": now - 120,  # expired 2 minutes ago — well beyond any leeway
            "jti": uuid.uuid4().hex,
            "aud": _MCP_JWT_AUDIENCE,
            "iss": "fleetmule-tgbot",
        }
        token = jwt.encode(payload, TEST_BOT_API_KEY, algorithm="HS256")
        result = await verifier.verify_token(token)
        assert result is None

    async def test_tampered_signature_returns_none(self, verifier):
        token = mint_mcp_jwt(
            sub=TEST_TELEGRAM_USER_ID,
            surface="tgbot",
            signing_key=TEST_BOT_API_KEY,
        )
        parts = token.split(".")
        parts[2] = parts[2][:-4] + "XXXX"
        tampered = ".".join(parts)
        result = await verifier.verify_token(tampered)
        assert result is None

    async def test_wrong_audience_returns_none(self, verifier):
        now = int(time.time())
        payload = {
            "sub": TEST_TELEGRAM_USER_ID,
            "surface": "tgbot",
            "iat": now,
            "exp": now + 300,
            "jti": uuid.uuid4().hex,
            "aud": "not-fleetmule-mcp",
            "iss": "fleetmule-tgbot",
        }
        token = jwt.encode(payload, TEST_BOT_API_KEY, algorithm="HS256")
        result = await verifier.verify_token(token)
        assert result is None

    async def test_wrong_issuer_returns_none(self, verifier):
        now = int(time.time())
        payload = {
            "sub": TEST_TELEGRAM_USER_ID,
            "surface": "tgbot",
            "iat": now,
            "exp": now + 300,
            "jti": uuid.uuid4().hex,
            "aud": _MCP_JWT_AUDIENCE,
            "iss": "attacker",
        }
        token = jwt.encode(payload, TEST_BOT_API_KEY, algorithm="HS256")
        result = await verifier.verify_token(token)
        assert result is None

    async def test_valid_jwt_has_openid_scope(self, verifier):
        token = mint_mcp_jwt(
            sub=TEST_TELEGRAM_USER_ID,
            surface="tgbot",
            signing_key=TEST_BOT_API_KEY,
        )
        result = await verifier.verify_token(token)
        assert result is not None
        assert "openid" in result.scopes


# ===========================================================================
# BotTokenVerifier — legacy bot:<id>:<hmac> path
# ===========================================================================


class TestBotTokenVerifierLegacy:
    @pytest.fixture
    def verifier_legacy_on(self):
        from src.mcp.jti_cache import InMemoryJtiCache

        return BotTokenVerifier(
            bot_api_key=TEST_BOT_API_KEY,
            legacy_accepted=True,
            jti_cache=InMemoryJtiCache(),
        )

    @pytest.fixture
    def verifier_legacy_off(self):
        from src.mcp.jti_cache import InMemoryJtiCache

        return BotTokenVerifier(
            bot_api_key=TEST_BOT_API_KEY,
            legacy_accepted=False,
            jti_cache=InMemoryJtiCache(),
        )

    async def test_legacy_token_accepted_when_flag_on(self, verifier_legacy_on):
        token = _make_bot_token(TEST_TELEGRAM_USER_ID, TEST_BOT_API_KEY)
        result = await verifier_legacy_on.verify_token(token)
        assert result is not None
        assert result.claims["sub"] == TEST_TELEGRAM_USER_ID
        assert result.claims["surface"] == "tgbot_legacy"

    async def test_legacy_token_rejected_when_flag_off(self, verifier_legacy_off):
        token = _make_bot_token(TEST_TELEGRAM_USER_ID, TEST_BOT_API_KEY)
        result = await verifier_legacy_off.verify_token(token)
        assert result is None

    async def test_legacy_verifier_still_accepts_valid_jwt(self, verifier_legacy_on):
        """A valid JWT should always pass regardless of legacy flag."""
        token = mint_mcp_jwt(
            sub=TEST_TELEGRAM_USER_ID,
            surface="tgbot",
            signing_key=TEST_BOT_API_KEY,
        )
        result = await verifier_legacy_on.verify_token(token)
        assert result is not None
        assert result.claims["surface"] == "tgbot"

    async def test_legacy_token_has_no_expiry(self, verifier_legacy_on):
        token = _make_bot_token(TEST_TELEGRAM_USER_ID, TEST_BOT_API_KEY)
        result = await verifier_legacy_on.verify_token(token)
        assert result is not None
        assert result.expires_at is None

    async def test_legacy_token_invalid_signature_returns_none(
        self, verifier_legacy_on
    ):
        token = _make_bot_token(TEST_TELEGRAM_USER_ID, "different-key")
        result = await verifier_legacy_on.verify_token(token)
        assert result is None

    async def test_verify_token_stores_token_string_on_access_token(
        self, verifier_legacy_on
    ):
        token = _make_bot_token(TEST_TELEGRAM_USER_ID, TEST_BOT_API_KEY)
        result = await verifier_legacy_on.verify_token(token)
        assert result is not None
        assert result.token == token

    async def test_empty_string_returns_none(self, verifier_legacy_on):
        result = await verifier_legacy_on.verify_token("")
        assert result is None

    async def test_non_bot_token_returns_none(self, verifier_legacy_on):
        result = await verifier_legacy_on.verify_token("Bearer some.jwt.token")
        assert result is None


# ===========================================================================
# BotApiKeyAuthMiddleware — legacy header path
# ===========================================================================


class TestBotApiKeyAuthMiddleware:
    """Tests for the ASGI middleware using a simple mock ASGI app."""

    def _make_scope(self, headers: list[tuple[bytes, bytes]]) -> dict:
        return {
            "type": "http",
            "method": "POST",
            "path": "/mcp-test/",
            "headers": headers,
        }

    async def _call_middleware(
        self,
        headers: list[tuple[bytes, bytes]],
        bot_api_key: str = TEST_BOT_API_KEY,
        legacy_accepted: bool = True,
    ) -> tuple[dict, list]:
        """Run the middleware and return (final_scope, response_events)."""
        captured_scope: dict = {}
        response_events: list = []

        async def mock_app(scope, receive, send):
            captured_scope.update(scope)

        async def mock_send(event):
            response_events.append(event)

        middleware = BotApiKeyAuthMiddleware(
            mock_app,
            bot_api_key=bot_api_key,
            legacy_accepted=legacy_accepted,
        )
        scope = self._make_scope(headers)
        await middleware(scope, None, mock_send)
        return captured_scope, response_events

    # --- no-op passthrough ---

    async def test_no_bot_headers_passes_through_unchanged(self):
        headers = [(b"content-type", b"application/json")]
        scope, events = await self._call_middleware(headers)
        assert events == []
        auth_headers = [v for k, v in scope.get("headers", []) if k == b"authorization"]
        assert auth_headers == []

    async def test_non_http_scope_passes_through(self):
        captured: dict = {}

        async def mock_app(scope, receive, send):
            captured.update(scope)

        middleware = BotApiKeyAuthMiddleware(mock_app, bot_api_key=TEST_BOT_API_KEY)
        ws_scope = {"type": "websocket", "headers": []}
        await middleware(ws_scope, None, None)
        assert captured["type"] == "websocket"

    async def test_api_key_only_no_user_id_passes_through(self):
        headers = [(b"x-bot-api-key", TEST_BOT_API_KEY.encode())]
        scope, events = await self._call_middleware(headers)
        assert events == []
        auth_headers = [v for k, v in scope.get("headers", []) if k == b"authorization"]
        assert auth_headers == []

    # --- new X-Fleetmule-User-Id + X-Fleetmule-Surface path ---

    async def test_new_headers_inject_jwt_authorization(self):
        headers = [
            (b"x-bot-api-key", TEST_BOT_API_KEY.encode()),
            (b"x-fleetmule-user-id", TEST_TELEGRAM_USER_ID.encode()),
            (b"x-fleetmule-surface", b"tgbot"),
        ]
        scope, events = await self._call_middleware(headers)
        assert events == []  # no error response

        auth_headers = [v for k, v in scope.get("headers", []) if k == b"authorization"]
        assert len(auth_headers) == 1
        bearer_value = auth_headers[0].decode()
        assert bearer_value.startswith("Bearer ")
        # It must be a JWT, not the legacy bot: format
        jwt_token = bearer_value.removeprefix("Bearer ")
        assert not jwt_token.startswith("bot:")
        assert len(jwt_token.split(".")) == 3

    async def test_new_headers_jwt_is_verifiable(self):
        headers = [
            (b"x-bot-api-key", TEST_BOT_API_KEY.encode()),
            (b"x-fleetmule-user-id", TEST_TELEGRAM_USER_ID.encode()),
            (b"x-fleetmule-surface", b"tgbot"),
        ]
        scope, _ = await self._call_middleware(headers)

        auth_headers = [v for k, v in scope.get("headers", []) if k == b"authorization"]
        jwt_token = auth_headers[0].decode().removeprefix("Bearer ")

        from src.mcp.jti_cache import InMemoryJtiCache

        verifier = BotTokenVerifier(
            bot_api_key=TEST_BOT_API_KEY, jti_cache=InMemoryJtiCache()
        )
        access_token = await verifier.verify_token(jwt_token)
        assert access_token is not None
        assert access_token.claims["sub"] == TEST_TELEGRAM_USER_ID
        assert access_token.claims["surface"] == "tgbot"

    # --- legacy X-Telegram-User-Id header (accepted when flag on) ---

    async def test_legacy_telegram_user_id_accepted_when_flag_on(self):
        headers = [
            (b"x-bot-api-key", TEST_BOT_API_KEY.encode()),
            (b"x-telegram-user-id", TEST_TELEGRAM_USER_ID.encode()),
            (b"x-fleetmule-surface", b"tgbot"),
        ]
        scope, events = await self._call_middleware(headers, legacy_accepted=True)
        assert events == []
        auth_headers = [v for k, v in scope.get("headers", []) if k == b"authorization"]
        assert len(auth_headers) == 1

    async def test_legacy_telegram_user_id_ignored_when_flag_off(self):
        """With legacy off, the presence of X-Bot-Api-Key triggers an immediate
        401 deprecation rejection — the middleware never reaches user-id resolution.
        P5.4: flag-off gate fires before any legacy header processing."""
        headers = [
            (b"x-bot-api-key", TEST_BOT_API_KEY.encode()),
            (b"x-telegram-user-id", TEST_TELEGRAM_USER_ID.encode()),
        ]
        scope, events = await self._call_middleware(headers, legacy_accepted=False)
        # The downstream app must NOT have been called.
        assert scope == {}
        # A 401 deprecation response must have been sent.
        assert any(e.get("status") == 401 for e in events)

    # --- missing X-Fleetmule-Surface ---

    async def test_missing_surface_defaults_to_tgbot_legacy_when_flag_on(self):
        """When X-Fleetmule-Surface is absent and legacy is enabled, surface defaults
        to 'tgbot_legacy' and the request proceeds normally."""
        headers = [
            (b"x-bot-api-key", TEST_BOT_API_KEY.encode()),
            (b"x-fleetmule-user-id", TEST_TELEGRAM_USER_ID.encode()),
            # No X-Fleetmule-Surface
        ]
        scope, events = await self._call_middleware(headers, legacy_accepted=True)
        assert events == []  # no 400 error
        auth_headers = [v for k, v in scope.get("headers", []) if k == b"authorization"]
        assert len(auth_headers) == 1

        # Verify the minted JWT carries surface=tgbot_legacy
        jwt_token = auth_headers[0].decode().removeprefix("Bearer ")
        from src.mcp.jti_cache import InMemoryJtiCache

        verifier = BotTokenVerifier(
            bot_api_key=TEST_BOT_API_KEY, jti_cache=InMemoryJtiCache()
        )
        access_token = await verifier.verify_token(jwt_token)
        assert access_token is not None
        assert access_token.claims["surface"] == "tgbot_legacy"

    async def test_missing_surface_rejected_when_flag_off(self):
        """When legacy is disabled, X-Bot-Api-Key triggers a 401 deprecation
        rejection before the surface header is inspected — so the response is
        401 (not 400 bad_request). P5.4: gate fires first."""
        headers = [
            (b"x-bot-api-key", TEST_BOT_API_KEY.encode()),
            (b"x-fleetmule-user-id", TEST_TELEGRAM_USER_ID.encode()),
            # No X-Fleetmule-Surface
        ]
        scope, events = await self._call_middleware(headers, legacy_accepted=False)
        # app was NOT called (scope empty)
        assert scope == {}
        # 401 deprecation response was sent (flag-off gate fires before surface check)
        assert any(e.get("status") == 401 for e in events)

    # --- invalid API key ---

    async def test_invalid_bot_api_key_returns_403(self):
        headers = [
            (b"x-bot-api-key", b"wrong-key"),
            (b"x-fleetmule-user-id", TEST_TELEGRAM_USER_ID.encode()),
            (b"x-fleetmule-surface", b"tgbot"),
        ]
        scope, events = await self._call_middleware(headers)
        assert scope == {}
        assert any(e.get("status") == 403 for e in events)

    async def test_invalid_bot_api_key_response_has_forbidden_body(self):
        headers = [
            (b"x-bot-api-key", b"bad-key"),
            (b"x-fleetmule-user-id", TEST_TELEGRAM_USER_ID.encode()),
            (b"x-fleetmule-surface", b"tgbot"),
        ]
        _, events = await self._call_middleware(headers)
        body_events = [e for e in events if e.get("type") == "http.response.body"]
        assert len(body_events) == 1
        assert b"forbidden" in body_events[0]["body"]

    async def test_existing_authorization_header_replaced_for_bot_request(self):
        headers = [
            (b"authorization", b"Bearer old-oauth-token"),
            (b"x-bot-api-key", TEST_BOT_API_KEY.encode()),
            (b"x-fleetmule-user-id", TEST_TELEGRAM_USER_ID.encode()),
            (b"x-fleetmule-surface", b"tgbot"),
        ]
        scope, events = await self._call_middleware(headers)
        assert events == []

        auth_headers = [v for k, v in scope.get("headers", []) if k == b"authorization"]
        assert len(auth_headers) == 1
        assert b"old-oauth-token" not in auth_headers[0]

    # --- legacy regression: old X-Telegram-User-Id still worked ---

    async def test_valid_legacy_headers_injects_authorization_header(self):
        """Legacy path: X-Bot-Api-Key + X-Telegram-User-Id (no surface) should
        still inject auth when legacy_accepted=True."""
        headers = [
            (b"x-bot-api-key", TEST_BOT_API_KEY.encode()),
            (b"x-telegram-user-id", TEST_TELEGRAM_USER_ID.encode()),
        ]
        scope, events = await self._call_middleware(headers, legacy_accepted=True)
        assert events == []

        auth_headers = [v for k, v in scope.get("headers", []) if k == b"authorization"]
        assert len(auth_headers) == 1
        assert auth_headers[0].startswith(b"Bearer ")

    async def test_user_id_only_no_api_key_passes_through(self):
        """If only telegram user id header is present without API key, treat as non-bot."""
        headers = [(b"x-telegram-user-id", TEST_TELEGRAM_USER_ID.encode())]
        scope, events = await self._call_middleware(headers)
        assert events == []
        auth_headers = [v for k, v in scope.get("headers", []) if k == b"authorization"]
        assert auth_headers == []

    # --- Fix 4: RFC 7235 WWW-Authenticate on 401 responses ---

    async def test_legacy_disabled_401_has_www_authenticate_header(self):
        """Fix 4: 401 responses from the bot-auth middleware must include
        WWW-Authenticate per RFC 7235 §4.1."""
        headers = [
            (b"x-bot-api-key", TEST_BOT_API_KEY.encode()),
            (b"x-fleetmule-user-id", TEST_TELEGRAM_USER_ID.encode()),
        ]
        _, events = await self._call_middleware(headers, legacy_accepted=False)

        start_events = [e for e in events if e.get("type") == "http.response.start"]
        assert len(start_events) == 1
        assert start_events[0]["status"] == 401

        header_names = {k.lower() for k, _ in start_events[0].get("headers", [])}
        assert b"www-authenticate" in header_names, (
            "RFC 7235: 401 must include a WWW-Authenticate header"
        )

    async def test_403_does_not_have_www_authenticate_header(self):
        """Only 401 requires WWW-Authenticate — 403 must not include it."""
        headers = [
            (b"x-bot-api-key", b"wrong-key"),
            (b"x-fleetmule-user-id", TEST_TELEGRAM_USER_ID.encode()),
            (b"x-fleetmule-surface", b"tgbot"),
        ]
        _, events = await self._call_middleware(headers)

        start_events = [e for e in events if e.get("type") == "http.response.start"]
        assert len(start_events) == 1
        assert start_events[0]["status"] == 403

        header_names = {k.lower() for k, _ in start_events[0].get("headers", [])}
        assert b"www-authenticate" not in header_names


# ===========================================================================
# _resolve_user_by_surface — user lookup routing (no isdigit fallback)
# ===========================================================================


class TestResolveUserBySurface:
    """Tests for the surface-aware user resolution helper in deps.py.

    Uses an AsyncMock DB to avoid requiring an actual database session.
    The key invariant: a numeric user-id string passed with surface="tgbot"
    MUST NOT resolve via users.id — only via users.telegram_chat_id.
    This proves the old isdigit() fallback is gone.
    """

    async def test_tgbot_surface_routes_to_telegram_chat_id(self):
        """tgbot surface looks up via telegram_chat_id, not users.id."""
        from unittest.mock import AsyncMock, MagicMock, patch

        from fleetmule_core.models.user import User

        from src.api.deps import _resolve_user_by_surface

        fake_user = MagicMock(spec=User)
        fake_user.id = 99
        fake_user.telegram_chat_id = TEST_TELEGRAM_USER_ID

        mock_db = AsyncMock()

        with patch(
            "src.api.deps.user_service.find_by_telegram_id",
            new_callable=AsyncMock,
            return_value=fake_user,
        ) as mock_find:
            result = await _resolve_user_by_surface(
                mock_db, TEST_TELEGRAM_USER_ID, "tgbot"
            )
            assert result is fake_user
            mock_find.assert_called_once_with(mock_db, TEST_TELEGRAM_USER_ID)

    async def test_telegram_surface_routes_to_telegram_chat_id(self):
        """telegram surface (used by Tier-2 REST tools from tgbot) also looks
        up via telegram_chat_id, not users.id."""
        from unittest.mock import AsyncMock, MagicMock, patch

        from fleetmule_core.models.user import User

        from src.api.deps import _resolve_user_by_surface

        fake_user = MagicMock(spec=User)
        fake_user.id = 99
        fake_user.telegram_chat_id = TEST_TELEGRAM_USER_ID

        mock_db = AsyncMock()

        with patch(
            "src.api.deps.user_service.find_by_telegram_id",
            new_callable=AsyncMock,
            return_value=fake_user,
        ) as mock_find:
            result = await _resolve_user_by_surface(
                mock_db, TEST_TELEGRAM_USER_ID, "telegram"
            )
            assert result is fake_user
            mock_find.assert_called_once_with(mock_db, TEST_TELEGRAM_USER_ID)

    async def test_tgbot_legacy_surface_routes_to_telegram_chat_id(self):
        """tgbot_legacy surface also looks up via telegram_chat_id."""
        from unittest.mock import AsyncMock, MagicMock, patch

        from fleetmule_core.models.user import User

        from src.api.deps import _resolve_user_by_surface

        fake_user = MagicMock(spec=User)
        mock_db = AsyncMock()

        with patch(
            "src.api.deps.user_service.find_by_telegram_id",
            new_callable=AsyncMock,
            return_value=fake_user,
        ) as mock_find:
            result = await _resolve_user_by_surface(
                mock_db, TEST_TELEGRAM_USER_ID, "tgbot_legacy"
            )
            assert result is fake_user
            mock_find.assert_called_once_with(mock_db, TEST_TELEGRAM_USER_ID)

    async def test_numeric_user_id_on_tgbot_surface_does_not_use_users_id(self):
        """A numeric X-Fleetmule-User-Id with surface=tgbot MUST NOT resolve
        via users.id lookup — the old isdigit() fallback is intentionally gone.

        Here the telegram_chat_id lookup returns None (user not linked to
        telegram), and we assert that the result is also None (no fallback
        to users.id).
        """
        from unittest.mock import AsyncMock, patch

        from src.api.deps import _resolve_user_by_surface

        mock_db = AsyncMock()

        with patch(
            "src.api.deps.user_service.find_by_telegram_id",
            new_callable=AsyncMock,
            return_value=None,
        ) as mock_find:
            # "42" is a numeric string — old code would have fallen back to
            # User.find(db, id=42); new code must NOT do that for tgbot surface.
            result = await _resolve_user_by_surface(mock_db, "42", "tgbot")
            assert result is None
            # Only one service call (find_by_telegram_id), no fallback
            mock_find.assert_called_once_with(mock_db, "42")

    async def test_non_telegram_surface_routes_to_users_id(self):
        """A non-telegram surface (e.g. web_chat) uses integer PK lookup."""
        from unittest.mock import AsyncMock, MagicMock, patch

        from fleetmule_core.models.user import User

        from src.api.deps import _resolve_user_by_surface

        fake_user = MagicMock(spec=User)

        mock_db = AsyncMock()

        with patch(
            "fleetmule_core.models.user.User.find", AsyncMock(return_value=fake_user)
        ):
            result = await _resolve_user_by_surface(mock_db, "42", "web_chat")

        assert result is fake_user

    async def test_non_telegram_surface_non_numeric_id_returns_none(self):
        """A non-telegram surface with a non-numeric id string → None (no lookup)."""
        from unittest.mock import AsyncMock

        from src.api.deps import _resolve_user_by_surface

        mock_db = AsyncMock()
        result = await _resolve_user_by_surface(mock_db, "not-a-number", "web_chat")
        assert result is None
        mock_db.execute.assert_not_called()


# ===========================================================================
# get_current_user() — Path 2 integration (isdigit() fallback is gone)
# ===========================================================================


class TestGetCurrentUserPath2NoIsdigitFallback:
    """Tests that directly exercise Path 2 of get_current_user() through the
    FastAPI dependency stack, confirming that the legacy isdigit() fallback
    has been removed.

    The old code in Path 2 (when X-Telegram-User-Id carried a numeric value)
    would fall back to ``User.find(db, id=int(x_telegram_user_id))`` if the
    telegram_chat_id lookup returned nothing.  The new code has NO such
    fallback — a numeric user-id on surface=tgbot is resolved ONLY via
    users.telegram_chat_id.
    """

    async def test_numeric_user_id_on_tgbot_surface_returns_none_when_no_chat_id_match(
        self,
    ):
        """A numeric user-id on tgbot surface does NOT fallback to users.id.

        Proves the isdigit() fallback is gone: even though the id "42" is a
        valid integer, the tgbot surface ONLY looks up by telegram_chat_id.
        When telegram_chat_id lookup returns None the helper returns None (no
        second lookup by PK happens).
        """
        from unittest.mock import AsyncMock, patch

        from src.api.deps import _resolve_user_by_surface

        mock_db = AsyncMock()

        with patch(
            "src.api.deps.user_service.find_by_telegram_id",
            new_callable=AsyncMock,
            return_value=None,
        ) as mock_find:
            # "42" is a numeric string — old code would have done a second
            # lookup via User.find(db, id=42); new code must NOT do that for
            # tgbot.
            result = await _resolve_user_by_surface(mock_db, "42", "tgbot")
            assert result is None
            # Only one service call (find_by_telegram_id), no fallback
            mock_find.assert_called_once_with(mock_db, "42")

    async def test_numeric_user_id_on_tgbot_surface_via_get_current_user_returns_401(
        self,
    ):
        """get_current_user() with a numeric X-Fleetmule-User-Id on surface=tgbot
        raises 401 when no telegram_chat_id match exists — the numeric ID is
        NOT treated as a users.id PK (isdigit() fallback is gone).
        """
        from unittest.mock import AsyncMock, MagicMock, patch

        import pytest
        from fastapi import HTTPException

        from src.api.deps import get_current_user

        mock_db = AsyncMock()

        mock_settings = MagicMock()
        mock_settings.BOT_API_KEY = SecretStr(TEST_BOT_API_KEY)
        mock_settings.MCP_LEGACY_BOT_TOKEN_ACCEPTED = True
        mock_settings.SECRET_KEY = SecretStr("test-secret-key-for-hmac-sha256!")
        mock_settings.ALGORITHM = "HS256"

        with patch(
            "src.api.deps.user_service.find_by_telegram_id",
            new_callable=AsyncMock,
            return_value=None,
        ):
            with pytest.raises(HTTPException) as exc_info:
                await get_current_user(
                    db=mock_db,
                    token=None,
                    settings=mock_settings,
                    x_fleetmule_user_id="42",  # numeric, but tgbot surface
                    x_telegram_user_id=None,
                    x_bot_api_key=TEST_BOT_API_KEY,
                    x_fleetmule_surface="tgbot",
                )
            assert exc_info.value.status_code == 401


# ===========================================================================
# Issue #2 — Clock-skew leeway and issuer/audience enforcement
# ===========================================================================


class TestClockSkewLeeway:
    """Verify that clock-skew leeway is honoured in BotTokenVerifier."""

    def _make_verifier(self, leeway: int) -> BotTokenVerifier:
        from src.mcp.jti_cache import InMemoryJtiCache

        return BotTokenVerifier(
            bot_api_key=TEST_BOT_API_KEY,
            legacy_accepted=False,
            jti_cache=InMemoryJtiCache(),
            leeway_seconds=leeway,
        )

    def _mint_with_skew(self, skew_seconds: int) -> str:
        """Mint a JWT whose exp is ``skew_seconds`` seconds in the past."""
        now = int(time.time())
        payload = {
            "sub": TEST_TELEGRAM_USER_ID,
            "surface": TEST_SURFACE,
            "iat": now - 300,
            "exp": now - skew_seconds,  # negative = already expired
            "jti": uuid.uuid4().hex,
            "aud": _MCP_JWT_AUDIENCE,
            "iss": "fleetmule-tgbot",
        }
        return jwt.encode(payload, TEST_BOT_API_KEY, algorithm="HS256")

    async def test_token_within_leeway_window_passes(self):
        """A token expired 10 seconds ago passes with leeway=30."""
        verifier = self._make_verifier(leeway=30)
        token = self._mint_with_skew(skew_seconds=10)
        result = await verifier.verify_token(token)
        assert result is not None

    async def test_token_beyond_leeway_window_fails(self):
        """A token expired 60 seconds ago is rejected with leeway=30."""
        verifier = self._make_verifier(leeway=30)
        token = self._mint_with_skew(skew_seconds=60)
        result = await verifier.verify_token(token)
        assert result is None

    async def test_zero_leeway_rejects_expired_token(self):
        """With leeway=0, any expired token is rejected."""
        verifier = self._make_verifier(leeway=0)
        token = self._mint_with_skew(skew_seconds=1)
        result = await verifier.verify_token(token)
        assert result is None


class TestAudienceAndIssuerEnforcement:
    """Verify that aud and iss mismatches are rejected by BotTokenVerifier."""

    def _make_verifier(self) -> BotTokenVerifier:
        from src.mcp.jti_cache import InMemoryJtiCache

        return BotTokenVerifier(
            bot_api_key=TEST_BOT_API_KEY,
            legacy_accepted=False,
            jti_cache=InMemoryJtiCache(),
            leeway_seconds=0,
        )

    async def test_wrong_audience_rejected(self):
        now = int(time.time())
        payload = {
            "sub": TEST_TELEGRAM_USER_ID,
            "surface": TEST_SURFACE,
            "iat": now,
            "exp": now + 300,
            "jti": uuid.uuid4().hex,
            "aud": "wrong-audience",
            "iss": "fleetmule-tgbot",
        }
        token = jwt.encode(payload, TEST_BOT_API_KEY, algorithm="HS256")
        verifier = self._make_verifier()
        result = await verifier.verify_token(token)
        assert result is None

    async def test_wrong_issuer_rejected(self):
        now = int(time.time())
        payload = {
            "sub": TEST_TELEGRAM_USER_ID,
            "surface": TEST_SURFACE,
            "iat": now,
            "exp": now + 300,
            "jti": uuid.uuid4().hex,
            "aud": _MCP_JWT_AUDIENCE,
            "iss": "evil-attacker",
        }
        token = jwt.encode(payload, TEST_BOT_API_KEY, algorithm="HS256")
        verifier = self._make_verifier()
        result = await verifier.verify_token(token)
        assert result is None

    async def test_valid_issuer_fleetmule_agents_accepted(self):
        now = int(time.time())
        payload = {
            "sub": TEST_TELEGRAM_USER_ID,
            "surface": "web_chat",
            "iat": now,
            "exp": now + 300,
            "jti": uuid.uuid4().hex,
            "aud": _MCP_JWT_AUDIENCE,
            "iss": "fleetmule-agents",
        }
        token = jwt.encode(payload, TEST_BOT_API_KEY, algorithm="HS256")
        verifier = self._make_verifier()
        result = await verifier.verify_token(token)
        assert result is not None
        assert result.claims["iss"] == "fleetmule-agents"


# ===========================================================================
# Issue #3 — Replay cache integration in BotTokenVerifier
# ===========================================================================


class TestReplayCache:
    """Verify that BotTokenVerifier correctly uses the jti cache."""

    def _make_verifier(self, cache=None) -> BotTokenVerifier:
        from src.mcp.jti_cache import InMemoryJtiCache

        return BotTokenVerifier(
            bot_api_key=TEST_BOT_API_KEY,
            legacy_accepted=False,
            jti_cache=cache if cache is not None else InMemoryJtiCache(),
            leeway_seconds=0,
        )

    async def test_first_use_of_jti_passes(self):
        """A fresh token with a new jti is accepted."""
        verifier = self._make_verifier()
        token = mint_mcp_jwt(
            sub=TEST_TELEGRAM_USER_ID,
            surface=TEST_SURFACE,
            signing_key=TEST_BOT_API_KEY,
        )
        result = await verifier.verify_token(token)
        assert result is not None

    async def test_second_use_of_same_jti_is_rejected_as_replay(self):
        """Reusing the same JWT a second time must be rejected as a replay.

        P0-R4: replay detection always raises JtiReplayError regardless of the
        MCP_STRICT_JTI flag.  The first use claims the jti; the second use
        sees the jti is already claimed and raises JtiReplayError."""
        from src.mcp.bot_auth_middleware import JtiReplayError
        from src.mcp.jti_cache import InMemoryJtiCache

        # Share one cache across two verifier calls to simulate reuse
        shared_cache = InMemoryJtiCache()
        verifier = self._make_verifier(cache=shared_cache)

        token = mint_mcp_jwt(
            sub=TEST_TELEGRAM_USER_ID,
            surface=TEST_SURFACE,
            signing_key=TEST_BOT_API_KEY,
            ttl_seconds=300,
        )

        # First use — must succeed
        result = await verifier.verify_token(token)
        assert result is not None

        # Second use of same JTI — replay, must raise JtiReplayError
        with pytest.raises(JtiReplayError):
            await verifier.verify_token(token)

    async def test_redis_failure_rejects_token_when_strict_jti_default(
        self,
    ):
        """P0-R3: when MCP_STRICT_JTI=True (default fail-closed) and the JTI
        cache backend is unreachable, verify_token must raise
        JtiCacheUnavailableError — the token is rejected, not accepted."""
        import redis

        from src.mcp.bot_auth_middleware import JtiCacheUnavailableError

        class BrokenCache:
            async def claim(self, jti: str, ttl_seconds: int) -> bool:
                raise redis.ConnectionError("Redis unreachable")

        # strict_jti=True (default) → fail-closed
        verifier = BotTokenVerifier(
            bot_api_key=TEST_BOT_API_KEY,
            legacy_accepted=False,
            jti_cache=BrokenCache(),
            leeway_seconds=0,
            strict_jti=True,
        )
        token = mint_mcp_jwt(
            sub=TEST_TELEGRAM_USER_ID,
            surface=TEST_SURFACE,
            signing_key=TEST_BOT_API_KEY,
        )
        with pytest.raises(JtiCacheUnavailableError):
            await verifier.verify_token(token)

    async def test_redis_failure_accepts_token_when_strict_jti_disabled(
        self,
    ):
        """Fail-open escape hatch: when strict_jti=False and the JTI cache
        backend is unreachable, the token is accepted (audit-only log-only
        mode for gradual rollout).  Replay detection still raises
        JtiReplayError even in fail-open mode."""
        import redis

        class BrokenCache:
            async def claim(self, jti: str, ttl_seconds: int) -> bool:
                raise redis.ConnectionError("Redis unreachable")

        # strict_jti=False → fail-open, log only
        verifier = BotTokenVerifier(
            bot_api_key=TEST_BOT_API_KEY,
            legacy_accepted=False,
            jti_cache=BrokenCache(),
            leeway_seconds=0,
            strict_jti=False,
        )
        token = mint_mcp_jwt(
            sub=TEST_TELEGRAM_USER_ID,
            surface=TEST_SURFACE,
            signing_key=TEST_BOT_API_KEY,
        )
        # Must return a valid AccessToken (fail-open, audit-only).
        result = await verifier.verify_token(token)
        assert result is not None
        assert result.claims["sub"] == TEST_TELEGRAM_USER_ID

    async def test_injected_cache_is_used_not_redis(self):
        """BotTokenVerifier with an injected cache must use that cache,
        not try to connect to Redis."""

        class TrackingCache:
            def __init__(self):
                self.claimed: list[str] = []

            async def claim(self, jti: str, ttl_seconds: int) -> bool:
                self.claimed.append(jti)
                return True

        tracking_cache = TrackingCache()
        verifier = self._make_verifier(cache=tracking_cache)
        token = mint_mcp_jwt(
            sub=TEST_TELEGRAM_USER_ID,
            surface=TEST_SURFACE,
            signing_key=TEST_BOT_API_KEY,
        )
        await verifier.verify_token(token)
        assert len(tracking_cache.claimed) == 1  # cache was consulted

    async def test_different_tokens_each_pass(self):
        """Two distinct tokens with unique jtis both pass."""
        from src.mcp.jti_cache import InMemoryJtiCache

        cache = InMemoryJtiCache()
        verifier = self._make_verifier(cache=cache)

        token_a = mint_mcp_jwt(
            sub=TEST_TELEGRAM_USER_ID,
            surface=TEST_SURFACE,
            signing_key=TEST_BOT_API_KEY,
        )
        token_b = mint_mcp_jwt(
            sub=TEST_TELEGRAM_USER_ID,
            surface=TEST_SURFACE,
            signing_key=TEST_BOT_API_KEY,
        )
        # Both tokens are fresh with unique jtis
        result_a = await verifier.verify_token(token_a)
        result_b = await verifier.verify_token(token_b)
        assert result_a is not None
        assert result_b is not None
