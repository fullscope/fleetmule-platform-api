"""Unit tests for MCP openapi_proxy_auth and ToolCallLoggingMiddleware.

Covers:
- ``src/mcp/openapi_proxy_auth.py``: all 4 code paths of
  ``forward_bot_auth_to_internal_call``
- ``src/mcp/logging_middleware.py``: ``ToolCallLoggingMiddleware._sanitize``
  (pure function) and ``on_call_tool`` (success + exception paths)
"""

from __future__ import annotations

from dataclasses import dataclass, field
from datetime import datetime, timezone
from typing import Any
from unittest.mock import AsyncMock, MagicMock, patch

import httpx
import mcp.types as mt
import pytest
from fastmcp.server.dependencies import AccessToken
from fastmcp.server.middleware import MiddlewareContext
from fastmcp.tools.tool import ToolResult
from pydantic import SecretStr

# ---------------------------------------------------------------------------
# Helpers — build real httpx.Request objects
# ---------------------------------------------------------------------------


def _make_request(
    headers: dict[str, str] | None = None,
    method: str = "GET",
    url: str = "http://testserver/api/v1/drivers",
) -> httpx.Request:
    """Build a real httpx.Request (mutable headers supported)."""
    return httpx.Request(method, url, headers=headers or {})


# ---------------------------------------------------------------------------
# Helpers — build MiddlewareContext for on_call_tool tests
# ---------------------------------------------------------------------------


def _make_tool_context(
    tool_name: str = "list_drivers",
    arguments: dict[str, Any] | None = None,
) -> MiddlewareContext[mt.CallToolRequestParams]:
    params = mt.CallToolRequestParams(name=tool_name, arguments=arguments)
    return MiddlewareContext(message=params)


def _make_access_token(claims: dict[str, Any]) -> AccessToken:
    return AccessToken(
        token="dummy-token",
        client_id="test-client",
        scopes=["openid"],
        claims=claims,
    )


# ===========================================================================
# TestForwardBotAuthToInternalCall — openapi_proxy_auth.py
# ===========================================================================

_PROXY_AUTH_MODULE = "src.mcp.openapi_proxy_auth"


def _as_bot(sub: str, surface: str):
    """Patch the verified MCP token to be a bot token for *sub* / *surface*."""
    return patch(
        f"{_PROXY_AUTH_MODULE}._verified_bot_claims",
        return_value={"bot_auth": True, "sub": sub, "surface": surface},
    )


def _as_bot_for(request: httpx.Request):
    """A verified bot token matching the identity *request*'s headers name."""
    return _as_bot(
        request.headers.get("x-fleetmule-user-id", ""),
        request.headers.get("x-fleetmule-surface", ""),
    )


def _as_oauth_client():
    """No bot token: an OAuth MCP client (e.g. Claude Desktop), or none."""
    return patch(f"{_PROXY_AUTH_MODULE}._verified_bot_claims", return_value=None)


class TestForwardBotAuthToInternalCall:
    """Tests for ``forward_bot_auth_to_internal_call`` httpx request hook.

    Four code paths:
      P1 - no user_id or surface → no secret
      P2 - get_settings() raises → no secret
      P3 - bot_api_key is empty → no secret
      P4 - verified bot session → identity headers set from its token's
           claims, x-bot-api-key injected (a header naming anyone else is
           overridden)
      P5 - no verified bot token (OAuth caller, none) → identity headers
           stripped, no secret (impersonation guard)
    """

    # -----------------------------------------------------------------------
    # P1 — missing x-fleetmule-user-id / x-fleetmule-surface
    # -----------------------------------------------------------------------

    async def test_no_headers_returns_early_without_calling_get_settings(self):
        """No bot headers → get_settings is never called; request unchanged."""
        from src.mcp.openapi_proxy_auth import forward_bot_auth_to_internal_call

        request = _make_request()
        with (
            _as_oauth_client(),
            patch(f"{_PROXY_AUTH_MODULE}.get_settings") as mock_get_settings,
        ):
            await forward_bot_auth_to_internal_call(request)

        mock_get_settings.assert_not_called()
        assert "x-bot-api-key" not in request.headers

    async def test_user_id_present_but_no_surface_returns_early(self):
        """user_id without surface → early return, request unchanged."""
        from src.mcp.openapi_proxy_auth import forward_bot_auth_to_internal_call

        request = _make_request(headers={"x-fleetmule-user-id": "123"})
        with patch(f"{_PROXY_AUTH_MODULE}.get_settings") as mock_get_settings:
            await forward_bot_auth_to_internal_call(request)

        mock_get_settings.assert_not_called()
        assert "x-bot-api-key" not in request.headers

    async def test_surface_present_but_no_user_id_returns_early(self):
        """surface without user_id → early return, request unchanged."""
        from src.mcp.openapi_proxy_auth import forward_bot_auth_to_internal_call

        request = _make_request(headers={"x-fleetmule-surface": "tgbot"})
        with patch(f"{_PROXY_AUTH_MODULE}.get_settings") as mock_get_settings:
            await forward_bot_auth_to_internal_call(request)

        mock_get_settings.assert_not_called()
        assert "x-bot-api-key" not in request.headers

    # -----------------------------------------------------------------------
    # P2 — get_settings() raises
    # -----------------------------------------------------------------------

    async def test_get_settings_raises_returns_early_without_injecting_header(self):
        """get_settings() raising any exception → request unchanged, no re-raise."""
        from src.mcp.openapi_proxy_auth import forward_bot_auth_to_internal_call

        request = _make_request(
            headers={
                "x-fleetmule-user-id": "456",
                "x-fleetmule-surface": "tgbot",
            }
        )
        with (
            _as_bot_for(request),
            patch(
                f"{_PROXY_AUTH_MODULE}.get_settings",
                side_effect=RuntimeError("settings unavailable"),
            ),
        ):
            # Must not raise — swallows the exception
            await forward_bot_auth_to_internal_call(request)

        assert "x-bot-api-key" not in request.headers

    async def test_get_settings_raises_various_exceptions_all_swallowed(self):
        """Both RuntimeError and Exception subtypes are swallowed silently."""
        from src.mcp.openapi_proxy_auth import forward_bot_auth_to_internal_call

        request = _make_request(
            headers={
                "x-fleetmule-user-id": "789",
                "x-fleetmule-surface": "web_chat",
            }
        )
        for exc in (ValueError("bad"), KeyError("missing"), Exception("generic")):
            request = _make_request(
                headers={
                    "x-fleetmule-user-id": "789",
                    "x-fleetmule-surface": "web_chat",
                }
            )
            with (
                _as_bot_for(request),
                patch(f"{_PROXY_AUTH_MODULE}.get_settings", side_effect=exc),
            ):
                await forward_bot_auth_to_internal_call(request)
            assert "x-bot-api-key" not in request.headers

    # -----------------------------------------------------------------------
    # P3 — bot_api_key is empty / falsy
    # -----------------------------------------------------------------------

    async def test_empty_bot_api_key_returns_early_without_injecting_header(self):
        """Empty BOT_API_KEY → early return, no header injected."""
        from src.mcp.openapi_proxy_auth import forward_bot_auth_to_internal_call

        request = _make_request(
            headers={
                "x-fleetmule-user-id": "111",
                "x-fleetmule-surface": "tgbot",
            }
        )
        mock_settings = MagicMock()
        mock_settings.BOT_API_KEY = SecretStr("")

        with (
            _as_bot_for(request),
            patch(f"{_PROXY_AUTH_MODULE}.get_settings", return_value=mock_settings),
        ):
            await forward_bot_auth_to_internal_call(request)

        assert "x-bot-api-key" not in request.headers

    # -----------------------------------------------------------------------
    # P4 — success path
    # -----------------------------------------------------------------------

    async def test_success_path_injects_x_bot_api_key_header(self):
        """Both headers present + valid key → x-bot-api-key is injected."""
        from src.mcp.openapi_proxy_auth import forward_bot_auth_to_internal_call

        request = _make_request(
            headers={
                "x-fleetmule-user-id": "222",
                "x-fleetmule-surface": "tgbot",
            }
        )
        mock_settings = MagicMock()
        mock_settings.BOT_API_KEY = SecretStr("super-secret-bot-key")

        with (
            _as_bot_for(request),
            patch(f"{_PROXY_AUTH_MODULE}.get_settings", return_value=mock_settings),
        ):
            await forward_bot_auth_to_internal_call(request)

        assert request.headers["x-bot-api-key"] == "super-secret-bot-key"

    async def test_success_path_injects_correct_key_value(self):
        """Injected key value exactly matches the secret value from settings."""
        from src.mcp.openapi_proxy_auth import forward_bot_auth_to_internal_call

        expected_key = "my-fleet-bot-key-xyz-9876"
        request = _make_request(
            headers={
                "x-fleetmule-user-id": "333",
                "x-fleetmule-surface": "web_chat",
            }
        )
        mock_settings = MagicMock()
        mock_settings.BOT_API_KEY = SecretStr(expected_key)

        with (
            _as_bot_for(request),
            patch(f"{_PROXY_AUTH_MODULE}.get_settings", return_value=mock_settings),
        ):
            await forward_bot_auth_to_internal_call(request)

        assert request.headers["x-bot-api-key"] == expected_key

    async def test_success_path_does_not_raise(self):
        """Success path completes without raising any exception."""
        from src.mcp.openapi_proxy_auth import forward_bot_auth_to_internal_call

        request = _make_request(
            headers={
                "x-fleetmule-user-id": "444",
                "x-fleetmule-surface": "tgbot",
            }
        )
        mock_settings = MagicMock()
        mock_settings.BOT_API_KEY = SecretStr("valid-key")

        with (
            _as_bot_for(request),
            patch(f"{_PROXY_AUTH_MODULE}.get_settings", return_value=mock_settings),
        ):
            result = await forward_bot_auth_to_internal_call(request)

        assert result is None  # function returns None

    async def test_success_path_preserves_existing_headers(self):
        """Injecting x-bot-api-key does not remove other request headers."""
        from src.mcp.openapi_proxy_auth import forward_bot_auth_to_internal_call

        request = _make_request(
            headers={
                "x-fleetmule-user-id": "555",
                "x-fleetmule-surface": "tgbot",
                "content-type": "application/json",
            }
        )
        mock_settings = MagicMock()
        mock_settings.BOT_API_KEY = SecretStr("key-abc")

        with (
            _as_bot_for(request),
            patch(f"{_PROXY_AUTH_MODULE}.get_settings", return_value=mock_settings),
        ):
            await forward_bot_auth_to_internal_call(request)

        # Original header still present
        assert request.headers["content-type"] == "application/json"
        # New header injected
        assert request.headers["x-bot-api-key"] == "key-abc"

    # -----------------------------------------------------------------------
    # P5 — impersonation guard
    # -----------------------------------------------------------------------

    async def test_oauth_client_cannot_name_another_user(self):
        """An OAuth MCP caller sending bot identity headers gets no secret,
        and the headers are removed so Path 2 cannot pick them up."""
        from src.mcp.openapi_proxy_auth import forward_bot_auth_to_internal_call

        request = _make_request(
            headers={
                "x-fleetmule-user-id": "999",
                "x-fleetmule-surface": "tgbot",
                "x-telegram-user-id": "999",
            }
        )
        with (
            _as_oauth_client(),
            patch(f"{_PROXY_AUTH_MODULE}.get_settings") as mock_get_settings,
        ):
            await forward_bot_auth_to_internal_call(request)

        mock_get_settings.assert_not_called()
        for name in (
            "x-bot-api-key",
            "x-fleetmule-user-id",
            "x-fleetmule-surface",
            "x-telegram-user-id",
        ):
            assert name not in request.headers

    async def test_bot_naming_a_different_user_acts_as_itself(self):
        """A verified bot token for user 222 that sends user 999 (a header or
        a tool argument) is rewritten to 222: it keeps its key, never 999's."""
        from src.mcp.openapi_proxy_auth import forward_bot_auth_to_internal_call

        request = _make_request(
            headers={
                "x-fleetmule-user-id": "999",
                "x-fleetmule-surface": "web_chat",
                "x-telegram-user-id": "999",
            }
        )
        mock_settings = MagicMock()
        mock_settings.BOT_API_KEY = SecretStr("k")
        with (
            _as_bot("222", "tgbot"),
            patch(f"{_PROXY_AUTH_MODULE}.get_settings", return_value=mock_settings),
        ):
            await forward_bot_auth_to_internal_call(request)

        assert request.headers["x-fleetmule-user-id"] == "222"
        assert request.headers["x-fleetmule-surface"] == "tgbot"
        assert "x-telegram-user-id" not in request.headers
        assert request.headers["x-bot-api-key"] == "k"

    async def test_bot_with_no_identity_headers_gets_its_own(self):
        from src.mcp.openapi_proxy_auth import forward_bot_auth_to_internal_call

        request = _make_request(headers={"x-bot-api-key": "forwarded"})
        mock_settings = MagicMock()
        mock_settings.BOT_API_KEY = SecretStr("real")
        with (
            _as_bot("222", "tgbot"),
            patch(f"{_PROXY_AUTH_MODULE}.get_settings", return_value=mock_settings),
        ):
            await forward_bot_auth_to_internal_call(request)

        assert request.headers["x-fleetmule-user-id"] == "222"
        assert request.headers["x-bot-api-key"] == "real"

    async def test_bot_with_no_headers_at_all_still_gets_its_identity(self):
        """Round-2 R1: a bot sending only its token keeps the policy path."""
        from src.mcp.openapi_proxy_auth import forward_bot_auth_to_internal_call

        request = _make_request()
        mock_settings = MagicMock()
        mock_settings.BOT_API_KEY = SecretStr("real")
        with (
            _as_bot("222", "tgbot"),
            patch(f"{_PROXY_AUTH_MODULE}.get_settings", return_value=mock_settings),
        ):
            await forward_bot_auth_to_internal_call(request)

        assert request.headers["x-fleetmule-user-id"] == "222"
        assert request.headers["x-fleetmule-surface"] == "tgbot"
        assert request.headers["x-bot-api-key"] == "real"

    async def test_a_forwarded_bot_key_from_a_non_bot_is_removed(self):
        from src.mcp.openapi_proxy_auth import forward_bot_auth_to_internal_call

        request = _make_request(headers={"x-bot-api-key": "guessed"})
        with _as_oauth_client():
            await forward_bot_auth_to_internal_call(request)

        assert "x-bot-api-key" not in request.headers

    def test_verified_claims_ignore_an_oauth_token(self):
        from src.mcp.openapi_proxy_auth import _verified_bot_claims

        token = _make_access_token({"sub": "999", "surface": "tgbot", "email": "a@b.c"})
        with patch("fastmcp.server.dependencies.get_access_token", return_value=token):
            assert _verified_bot_claims() is None

    def test_verified_claims_accept_a_bot_token(self):
        from src.mcp.openapi_proxy_auth import _verified_bot_claims

        token = _make_access_token({"sub": "222", "surface": "tgbot", "bot_auth": True})
        with patch("fastmcp.server.dependencies.get_access_token", return_value=token):
            assert _verified_bot_claims() == token.claims

    def test_verified_claims_without_context_is_none(self):
        from src.mcp.openapi_proxy_auth import _verified_bot_claims

        with patch(
            "fastmcp.server.dependencies.get_access_token",
            side_effect=RuntimeError("no context"),
        ):
            assert _verified_bot_claims() is None


# ===========================================================================
# TestToolCallLoggingMiddlewareSanitize — pure function, no async needed
# ===========================================================================


class TestToolCallLoggingMiddlewareSanitize:
    """Tests for ``ToolCallLoggingMiddleware._sanitize``.

    The method is a pure dict transformation — no async, no side effects.
    """

    @pytest.fixture
    def middleware(self):
        from src.mcp.logging_middleware import ToolCallLoggingMiddleware

        return ToolCallLoggingMiddleware()

    def test_non_sensitive_keys_pass_through_unchanged(self, middleware):
        """Regular keys retain their original values."""
        args = {"driver_id": 42, "carrier_id": 7, "limit": 100}
        result = middleware._sanitize(args)
        assert result == {"driver_id": 42, "carrier_id": 7, "limit": 100}

    def test_exact_sensitive_key_is_redacted(self, middleware):
        """A key that exactly matches a SENSITIVE_KEYS entry is redacted."""
        args = {"password": "hunter2"}
        result = middleware._sanitize(args)
        assert result["password"] == "[REDACTED]"

    def test_key_containing_sensitive_word_is_redacted(self, middleware):
        """Keys that contain a sensitive word as a substring are redacted."""
        args = {
            "api_key": "my-api-key",
            "user_token": "tok_abc",
            "auth_header": "Bearer xyz",
            "db_password": "pg_secret",
        }
        result = middleware._sanitize(args)
        assert result["api_key"] == "[REDACTED]"
        assert result["user_token"] == "[REDACTED]"
        assert result["auth_header"] == "[REDACTED]"
        assert result["db_password"] == "[REDACTED]"

    def test_sensitive_key_matching_is_case_insensitive(self, middleware):
        """Matching ignores case — PASSWORD, Token, SECRET are all redacted."""
        args = {
            "PASSWORD": "abc",
            "Token": "tok",
            "SECRET": "shh",
            "Api_Key": "k",
        }
        result = middleware._sanitize(args)
        for k in args:
            assert result[k] == "[REDACTED]", f"Expected {k!r} to be redacted"

    def test_empty_dict_returns_empty_dict(self, middleware):
        """Empty input produces empty output."""
        assert middleware._sanitize({}) == {}

    def test_mixed_args_partial_redaction(self, middleware):
        """Sensitive and non-sensitive keys coexist correctly."""
        args = {
            "driver_id": 1,
            "auth_token": "Bearer abc",
            "name": "John",
            "secret_key": "s3cr3t",
        }
        result = middleware._sanitize(args)
        assert result["driver_id"] == 1
        assert result["name"] == "John"
        assert result["auth_token"] == "[REDACTED]"
        assert result["secret_key"] == "[REDACTED]"

    def test_an_ssn_argument_is_redacted(self, middleware):
        """``update_driver`` takes one (ENG-1048); the log line must not."""
        result = middleware._sanitize({"driver_id": 7, "ssn": "123-45-6789"})
        assert result["ssn"] == "[REDACTED]"
        assert result["driver_id"] == 7

    def test_all_sensitive_keys_from_constant_are_redacted(self, middleware):
        """Every entry in SENSITIVE_KEYS triggers redaction."""
        from src.mcp.logging_middleware import SENSITIVE_KEYS

        args = {k: f"value-{k}" for k in SENSITIVE_KEYS}
        result = middleware._sanitize(args)
        for k in SENSITIVE_KEYS:
            assert result[k] == "[REDACTED]", f"Expected {k!r} to be redacted"

    def test_non_string_values_pass_through_for_safe_keys(self, middleware):
        """Non-string values (int, list, None) survive unchanged for safe keys."""
        args = {"count": 5, "tags": ["a", "b"], "notes": None}
        result = middleware._sanitize(args)
        assert result == {"count": 5, "tags": ["a", "b"], "notes": None}

    def test_redacted_value_is_always_string_literal(self, middleware):
        """The redacted placeholder is always the string '[REDACTED]'."""
        args = {"password": 12345}
        result = middleware._sanitize(args)
        assert result["password"] == "[REDACTED]"
        assert isinstance(result["password"], str)


# ===========================================================================
# TestToolCallLoggingMiddlewareOnCallTool — async, mocked context
# ===========================================================================

_LOGGING_MW_MODULE = "src.mcp.logging_middleware"


class TestToolCallLoggingMiddlewareOnCallTool:
    """Tests for ``ToolCallLoggingMiddleware.on_call_tool``.

    Uses mocked MiddlewareContext, call_next, and get_access_token.
    """

    @pytest.fixture
    def middleware(self):
        from src.mcp.logging_middleware import ToolCallLoggingMiddleware

        return ToolCallLoggingMiddleware()

    def _make_fake_result(self) -> ToolResult:
        """Build a minimal ToolResult to return from call_next."""
        return MagicMock(spec=ToolResult)

    # -----------------------------------------------------------------------
    # Success path
    # -----------------------------------------------------------------------

    async def test_success_path_returns_result_from_call_next(self, middleware):
        """on_call_tool returns the result produced by call_next."""
        context = _make_tool_context(tool_name="get_driver", arguments={"id": 1})
        expected_result = self._make_fake_result()
        call_next = AsyncMock(return_value=expected_result)

        with patch(f"{_LOGGING_MW_MODULE}.get_access_token", return_value=None):
            result = await middleware.on_call_tool(context, call_next)

        assert result is expected_result

    async def test_success_path_calls_call_next_with_context(self, middleware):
        """call_next is invoked exactly once with the original context."""
        context = _make_tool_context(tool_name="list_drivers")
        call_next = AsyncMock(return_value=self._make_fake_result())

        with patch(f"{_LOGGING_MW_MODULE}.get_access_token", return_value=None):
            await middleware.on_call_tool(context, call_next)

        call_next.assert_awaited_once_with(context)

    async def test_success_path_logs_info(self, middleware):
        """A successful call logs an info-level event."""
        context = _make_tool_context(
            tool_name="create_driver", arguments={"name": "Bob"}
        )
        call_next = AsyncMock(return_value=self._make_fake_result())

        with (
            patch(f"{_LOGGING_MW_MODULE}.get_access_token", return_value=None),
            patch(f"{_LOGGING_MW_MODULE}.logger") as mock_logger,
        ):
            await middleware.on_call_tool(context, call_next)

        mock_logger.info.assert_called_once()
        call_args = mock_logger.info.call_args
        assert call_args[0][0] == "mcp_tool_call"
        assert call_args[1]["status"] == "success"
        assert call_args[1]["tool"] == "create_driver"

    async def test_success_path_includes_duration_ms_in_log(self, middleware):
        """duration_ms is included and is a non-negative number."""
        context = _make_tool_context(tool_name="list_vehicles")
        call_next = AsyncMock(return_value=self._make_fake_result())

        with (
            patch(f"{_LOGGING_MW_MODULE}.get_access_token", return_value=None),
            patch(f"{_LOGGING_MW_MODULE}.logger") as mock_logger,
        ):
            await middleware.on_call_tool(context, call_next)

        _, kwargs = mock_logger.info.call_args
        assert "duration_ms" in kwargs
        assert kwargs["duration_ms"] >= 0

    async def test_success_path_extracts_user_email_from_token(self, middleware):
        """user_email from token.claims is included in the info log."""
        context = _make_tool_context(tool_name="assign_driver")
        call_next = AsyncMock(return_value=self._make_fake_result())

        token = _make_access_token(
            {
                "email": "driver@fleetmule.com",
                "sub": "user-123",
                "surface": "tgbot",
                "jti": "jti-abc",
            }
        )

        with (
            patch(f"{_LOGGING_MW_MODULE}.get_access_token", return_value=token),
            patch(f"{_LOGGING_MW_MODULE}.logger") as mock_logger,
        ):
            await middleware.on_call_tool(context, call_next)

        _, kwargs = mock_logger.info.call_args
        assert kwargs["user_email"] == "driver@fleetmule.com"
        assert kwargs["user_sub"] == "user-123"
        assert kwargs["surface"] == "tgbot"
        assert kwargs["jti"] == "jti-abc"

    async def test_success_path_null_token_logs_none_identity(self, middleware):
        """When get_access_token returns None, user identity fields are None."""
        context = _make_tool_context(tool_name="list_carriers")
        call_next = AsyncMock(return_value=self._make_fake_result())

        with (
            patch(f"{_LOGGING_MW_MODULE}.get_access_token", return_value=None),
            patch(f"{_LOGGING_MW_MODULE}.logger") as mock_logger,
        ):
            await middleware.on_call_tool(context, call_next)

        _, kwargs = mock_logger.info.call_args
        assert kwargs["user_email"] is None
        assert kwargs["user_sub"] is None
        assert kwargs["surface"] is None
        assert kwargs["jti"] is None

    async def test_success_path_sanitizes_arguments_in_log(self, middleware):
        """Sensitive argument keys are redacted in the log entry."""
        context = _make_tool_context(
            tool_name="authenticate",
            arguments={"username": "alice", "password": "s3cr3t"},
        )
        call_next = AsyncMock(return_value=self._make_fake_result())

        with (
            patch(f"{_LOGGING_MW_MODULE}.get_access_token", return_value=None),
            patch(f"{_LOGGING_MW_MODULE}.logger") as mock_logger,
        ):
            await middleware.on_call_tool(context, call_next)

        _, kwargs = mock_logger.info.call_args
        logged_args = kwargs["arguments"]
        assert logged_args["username"] == "alice"
        assert logged_args["password"] == "[REDACTED]"

    async def test_success_path_handles_none_arguments(self, middleware):
        """Tool calls with no arguments (None) are handled without error."""
        context = _make_tool_context(tool_name="ping", arguments=None)
        call_next = AsyncMock(return_value=self._make_fake_result())

        with (
            patch(f"{_LOGGING_MW_MODULE}.get_access_token", return_value=None),
            patch(f"{_LOGGING_MW_MODULE}.logger") as mock_logger,
        ):
            result = await middleware.on_call_tool(context, call_next)

        # Verify no error was raised and the result was returned
        assert result is not None
        mock_logger.info.assert_called_once()

    # -----------------------------------------------------------------------
    # Exception path
    # -----------------------------------------------------------------------

    async def test_exception_path_reraises_original_exception(self, middleware):
        """When call_next raises, on_call_tool re-raises the same exception."""
        context = _make_tool_context(tool_name="failing_tool")
        exc = RuntimeError("downstream tool exploded")
        call_next = AsyncMock(side_effect=exc)

        with patch(f"{_LOGGING_MW_MODULE}.get_access_token", return_value=None):
            with pytest.raises(RuntimeError, match="downstream tool exploded"):
                await middleware.on_call_tool(context, call_next)

    async def test_exception_path_logs_error_with_status_error(self, middleware):
        """Exception path logs an error-level event with status='error'."""
        context = _make_tool_context(tool_name="broken_tool")
        call_next = AsyncMock(side_effect=ValueError("bad input"))

        with (
            patch(f"{_LOGGING_MW_MODULE}.get_access_token", return_value=None),
            patch(f"{_LOGGING_MW_MODULE}.logger") as mock_logger,
        ):
            with pytest.raises(ValueError):
                await middleware.on_call_tool(context, call_next)

        mock_logger.error.assert_called_once()
        _, kwargs = mock_logger.error.call_args
        assert kwargs["status"] == "error"
        assert kwargs["tool"] == "broken_tool"

    async def test_exception_path_logs_error_type_and_message(self, middleware):
        """Error log includes the exception type name and message string."""
        context = _make_tool_context(tool_name="bad_tool")
        call_next = AsyncMock(side_effect=TypeError("wrong type"))

        with (
            patch(f"{_LOGGING_MW_MODULE}.get_access_token", return_value=None),
            patch(f"{_LOGGING_MW_MODULE}.logger") as mock_logger,
        ):
            with pytest.raises(TypeError):
                await middleware.on_call_tool(context, call_next)

        _, kwargs = mock_logger.error.call_args
        assert kwargs["error"] == "wrong type"
        assert kwargs["error_type"] == "TypeError"

    async def test_exception_path_includes_duration_ms_in_error_log(self, middleware):
        """duration_ms is present and non-negative even on exception path."""
        context = _make_tool_context(tool_name="slow_crash")
        call_next = AsyncMock(side_effect=Exception("kaboom"))

        with (
            patch(f"{_LOGGING_MW_MODULE}.get_access_token", return_value=None),
            patch(f"{_LOGGING_MW_MODULE}.logger") as mock_logger,
        ):
            with pytest.raises(Exception):
                await middleware.on_call_tool(context, call_next)

        _, kwargs = mock_logger.error.call_args
        assert "duration_ms" in kwargs
        assert kwargs["duration_ms"] >= 0

    async def test_exception_path_does_not_log_info(self, middleware):
        """On exception, info is NOT logged (only error)."""
        context = _make_tool_context(tool_name="raises_tool")
        call_next = AsyncMock(side_effect=Exception("err"))

        with (
            patch(f"{_LOGGING_MW_MODULE}.get_access_token", return_value=None),
            patch(f"{_LOGGING_MW_MODULE}.logger") as mock_logger,
        ):
            with pytest.raises(Exception):
                await middleware.on_call_tool(context, call_next)

        mock_logger.info.assert_not_called()
        mock_logger.error.assert_called_once()

    async def test_exception_path_extracts_user_identity_from_token(self, middleware):
        """User identity from token is captured even on the error path."""
        context = _make_tool_context(tool_name="exc_with_auth")
        call_next = AsyncMock(side_effect=RuntimeError("auth error"))

        token = _make_access_token(
            {"email": "op@fleetmule.com", "sub": "sub-456", "surface": "web_chat"}
        )

        with (
            patch(f"{_LOGGING_MW_MODULE}.get_access_token", return_value=token),
            patch(f"{_LOGGING_MW_MODULE}.logger") as mock_logger,
        ):
            with pytest.raises(RuntimeError):
                await middleware.on_call_tool(context, call_next)

        _, kwargs = mock_logger.error.call_args
        assert kwargs["user_email"] == "op@fleetmule.com"
        assert kwargs["user_sub"] == "sub-456"
        assert kwargs["surface"] == "web_chat"


# ===========================================================================
# get_current_user: Path 2 never outranks a verified MCP token
# ===========================================================================


class TestVerifiedMcpTokenPresent:
    def test_true_with_a_verified_token(self):
        from src.api.deps import _verified_mcp_token_present

        token = _make_access_token({"email": "a@b.c"})
        with patch("fastmcp.server.dependencies.get_access_token", return_value=token):
            assert _verified_mcp_token_present() is True

    def test_false_without_one(self):
        from src.api.deps import _verified_mcp_token_present

        with patch("fastmcp.server.dependencies.get_access_token", return_value=None):
            assert _verified_mcp_token_present() is False

    def test_false_outside_an_mcp_request(self):
        from src.api.deps import _verified_mcp_token_present

        with patch(
            "fastmcp.server.dependencies.get_access_token",
            side_effect=RuntimeError("no context"),
        ):
            assert _verified_mcp_token_present() is False
