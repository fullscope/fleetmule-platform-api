"""Unit tests for MCP bot API key authentication middleware and token verifier."""

from __future__ import annotations

import pytest

from src.mcp.bot_auth_middleware import (
    BotApiKeyAuthMiddleware,
    BotTokenVerifier,
    _make_bot_token,
    _verify_bot_token,
)

# ---------------------------------------------------------------------------
# Token helpers
# ---------------------------------------------------------------------------

TEST_BOT_API_KEY = "test-bot-api-key-secret"
TEST_TELEGRAM_USER_ID = "123456789"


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


# ---------------------------------------------------------------------------
# BotTokenVerifier
# ---------------------------------------------------------------------------


class TestBotTokenVerifier:
    @pytest.fixture
    def verifier(self):
        return BotTokenVerifier(bot_api_key=TEST_BOT_API_KEY)

    async def test_verify_token_valid_bot_token_returns_access_token(self, verifier):
        token = _make_bot_token(TEST_TELEGRAM_USER_ID, TEST_BOT_API_KEY)
        result = await verifier.verify_token(token)
        assert result is not None
        assert result.claims["telegram_user_id"] == TEST_TELEGRAM_USER_ID
        assert result.claims["bot_auth"] is True
        assert result.client_id == "bot"

    async def test_verify_token_valid_bot_token_has_openid_scope(self, verifier):
        token = _make_bot_token(TEST_TELEGRAM_USER_ID, TEST_BOT_API_KEY)
        result = await verifier.verify_token(token)
        assert result is not None
        assert "openid" in result.scopes

    async def test_verify_token_invalid_signature_returns_none(self, verifier):
        token = _make_bot_token(TEST_TELEGRAM_USER_ID, "different-key")
        result = await verifier.verify_token(token)
        assert result is None

    async def test_verify_token_non_bot_token_returns_none(self, verifier):
        result = await verifier.verify_token("Bearer some.jwt.token")
        assert result is None

    async def test_verify_token_empty_string_returns_none(self, verifier):
        result = await verifier.verify_token("")
        assert result is None

    async def test_verify_token_stores_token_string_on_access_token(self, verifier):
        token = _make_bot_token(TEST_TELEGRAM_USER_ID, TEST_BOT_API_KEY)
        result = await verifier.verify_token(token)
        assert result is not None
        assert result.token == token

    async def test_verify_token_has_no_expiry(self, verifier):
        token = _make_bot_token(TEST_TELEGRAM_USER_ID, TEST_BOT_API_KEY)
        result = await verifier.verify_token(token)
        assert result is not None
        assert result.expires_at is None


# ---------------------------------------------------------------------------
# BotApiKeyAuthMiddleware
# ---------------------------------------------------------------------------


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
    ) -> tuple[dict, list]:
        """Run the middleware and return (final_scope, response_events)."""
        captured_scope: dict = {}
        response_events: list = []

        async def mock_app(scope, receive, send):
            captured_scope.update(scope)

        async def mock_send(event):
            response_events.append(event)

        middleware = BotApiKeyAuthMiddleware(mock_app, bot_api_key=bot_api_key)
        scope = self._make_scope(headers)
        await middleware(scope, None, mock_send)
        return captured_scope, response_events

    async def test_no_bot_headers_passes_through_unchanged(self):
        headers = [(b"content-type", b"application/json")]
        scope, events = await self._call_middleware(headers)
        # app was called, no response events from middleware
        assert events == []
        # no authorization injected
        auth_headers = [v for k, v in scope.get("headers", []) if k == b"authorization"]
        assert auth_headers == []

    async def test_valid_bot_headers_injects_authorization_header(self):
        headers = [
            (b"x-bot-api-key", TEST_BOT_API_KEY.encode()),
            (b"x-telegram-user-id", TEST_TELEGRAM_USER_ID.encode()),
        ]
        scope, events = await self._call_middleware(headers)
        assert events == []  # no 403

        auth_headers = [v for k, v in scope.get("headers", []) if k == b"authorization"]
        assert len(auth_headers) == 1
        auth_value = auth_headers[0].decode()
        assert auth_value.startswith("Bearer bot:")

    async def test_valid_bot_headers_authorization_token_is_verifiable(self):
        headers = [
            (b"x-bot-api-key", TEST_BOT_API_KEY.encode()),
            (b"x-telegram-user-id", TEST_TELEGRAM_USER_ID.encode()),
        ]
        scope, _ = await self._call_middleware(headers)

        auth_headers = [v for k, v in scope.get("headers", []) if k == b"authorization"]
        bearer_token = auth_headers[0].decode().removeprefix("Bearer ")

        # The injected token must be verifiable by BotTokenVerifier
        verifier = BotTokenVerifier(bot_api_key=TEST_BOT_API_KEY)
        access_token = await verifier.verify_token(bearer_token)
        assert access_token is not None
        assert access_token.claims["telegram_user_id"] == TEST_TELEGRAM_USER_ID

    async def test_invalid_bot_api_key_returns_403(self):
        headers = [
            (b"x-bot-api-key", b"wrong-key"),
            (b"x-telegram-user-id", TEST_TELEGRAM_USER_ID.encode()),
        ]
        scope, events = await self._call_middleware(headers)

        # app was NOT called (scope empty)
        assert scope == {}
        # 403 response was sent
        assert any(e.get("status") == 403 for e in events)

    async def test_invalid_bot_api_key_response_has_forbidden_body(self):
        headers = [
            (b"x-bot-api-key", b"bad-key"),
            (b"x-telegram-user-id", TEST_TELEGRAM_USER_ID.encode()),
        ]
        _, events = await self._call_middleware(headers)
        body_events = [e for e in events if e.get("type") == "http.response.body"]
        assert len(body_events) == 1
        assert b"forbidden" in body_events[0]["body"]

    async def test_existing_authorization_header_replaced_for_bot_request(self):
        headers = [
            (b"authorization", b"Bearer old-oauth-token"),
            (b"x-bot-api-key", TEST_BOT_API_KEY.encode()),
            (b"x-telegram-user-id", TEST_TELEGRAM_USER_ID.encode()),
        ]
        scope, events = await self._call_middleware(headers)
        assert events == []

        auth_headers = [v for k, v in scope.get("headers", []) if k == b"authorization"]
        assert len(auth_headers) == 1
        # Old OAuth token is gone; synthetic bot token is present
        assert b"old-oauth-token" not in auth_headers[0]
        assert auth_headers[0].startswith(b"Bearer bot:")

    async def test_non_http_scope_passes_through(self):
        """WebSocket and lifespan scopes must not be touched."""
        captured: dict = {}

        async def mock_app(scope, receive, send):
            captured.update(scope)

        middleware = BotApiKeyAuthMiddleware(mock_app, bot_api_key=TEST_BOT_API_KEY)
        ws_scope = {"type": "websocket", "headers": []}
        await middleware(ws_scope, None, None)
        assert captured["type"] == "websocket"

    async def test_api_key_present_but_no_user_id_passes_through(self):
        """If only one of the two bot headers is present, treat as non-bot."""
        headers = [(b"x-bot-api-key", TEST_BOT_API_KEY.encode())]
        scope, events = await self._call_middleware(headers)
        # Middleware should pass through; no 403, no auth injection
        assert events == []
        auth_headers = [v for k, v in scope.get("headers", []) if k == b"authorization"]
        assert auth_headers == []

    async def test_user_id_present_but_no_api_key_passes_through(self):
        """If only telegram user id header is present, treat as non-bot."""
        headers = [(b"x-telegram-user-id", TEST_TELEGRAM_USER_ID.encode())]
        scope, events = await self._call_middleware(headers)
        assert events == []
        auth_headers = [v for k, v in scope.get("headers", []) if k == b"authorization"]
        assert auth_headers == []
