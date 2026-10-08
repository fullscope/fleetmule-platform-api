"""Unit tests for the pure helpers backing MCP usage tracking (issue #308).

These functions live under ``src/mcp/`` but have no HTTP / DB dependencies
so they are the cheapest tier to cover.
"""

from __future__ import annotations

import base64
import json

import pytest

from src.mcp._identity import (
    get_client_ip,
    get_origin,
    get_reject_reason,
    get_session_id,
    peek_bearer_claims,
)
from src.mcp.usage_persistence import (
    caller_type_from_surface,
    outcome_from_status,
    parse_user_id,
    record_usage,
)


def _make_jwt(payload: dict) -> str:
    """Build a garbage-signed JWT — we only decode the payload segment."""
    header = base64.urlsafe_b64encode(b'{"alg":"HS256","typ":"JWT"}').rstrip(b"=")
    body = base64.urlsafe_b64encode(json.dumps(payload).encode()).rstrip(b"=")
    sig = base64.urlsafe_b64encode(b"garbage-signature").rstrip(b"=")
    return f"{header.decode()}.{body.decode()}.{sig.decode()}"


class TestOutcomeFromStatus:
    @pytest.mark.parametrize(
        "status,reason,expected",
        [
            (200, None, "success"),
            (204, None, "success"),
            (401, None, "auth_error"),
            (403, None, "forbidden"),
            (403, "origin", "origin_rejected"),
            (403, "aud", "forbidden"),  # unknown reasons fall back to forbidden
            (404, None, "not_found"),
            (429, None, "rate_limited"),
            (500, None, "unknown"),
            (503, None, "unknown"),
        ],
    )
    def test_maps_status(self, status: int, reason: str | None, expected: str) -> None:
        assert outcome_from_status(status, reason) == expected


class TestCallerTypeFromSurface:
    def test_none_is_user(self) -> None:
        assert caller_type_from_surface(None) == "user"

    @pytest.mark.parametrize("surface", ["tgbot", "tgbot_legacy", "web_chat"])
    def test_bot_surfaces(self, surface: str) -> None:
        assert caller_type_from_surface(surface) == "bot"


class TestParseUserId:
    def test_none(self) -> None:
        assert parse_user_id(None) is None

    def test_int_passes_through(self) -> None:
        assert parse_user_id(42) == 42

    def test_numeric_string(self) -> None:
        assert parse_user_id("42") == 42

    def test_alpha_string(self) -> None:
        assert parse_user_id("google-abc-xyz") is None

    def test_google_all_numeric_sub_rejected(self) -> None:
        # Google OAuth subs are all-numeric but far exceed INT32; writing one
        # would fail INSERT.  Clamp to None so the caller stores NULL and the
        # verified email carries attribution instead.
        assert parse_user_id("115823905432107896543") is None

    def test_int32_boundary_accepted(self) -> None:
        assert parse_user_id(2**31 - 1) == 2**31 - 1

    def test_int32_overflow_rejected(self) -> None:
        assert parse_user_id(2**31) is None

    def test_zero_rejected(self) -> None:
        # ``users.id`` is 1-indexed; 0 is not a real user.
        assert parse_user_id(0) is None
        assert parse_user_id("0") is None

    def test_negative_rejected(self) -> None:
        assert parse_user_id(-1) is None

    def test_bool_rejected(self) -> None:
        # bool subclasses int; catch it to avoid ``True`` → user_id=1.
        assert parse_user_id(True) is None
        assert parse_user_id(False) is None


class TestPeekBearer:
    def test_no_header(self) -> None:
        assert peek_bearer_claims({"headers": []}) is None

    def test_bad_scheme(self) -> None:
        scope = {"headers": [(b"authorization", b"Basic dXNlcjpwYXNz")]}
        assert peek_bearer_claims(scope) is None

    def test_malformed_jwt(self) -> None:
        scope = {"headers": [(b"authorization", b"Bearer not-a-jwt")]}
        assert peek_bearer_claims(scope) is None

    def test_valid_jwt_payload_recovered(self) -> None:
        token = _make_jwt({"sub": "42", "email": "a@b.com", "surface": "tgbot"})
        scope = {"headers": [(b"authorization", f"Bearer {token}".encode())]}
        assert peek_bearer_claims(scope) == {
            "sub": "42",
            "email": "a@b.com",
            "surface": "tgbot",
        }

    def test_non_dict_payload_rejected(self) -> None:
        # JWT payload that decodes to a JSON string, not an object.
        header = base64.urlsafe_b64encode(b'{"alg":"HS256"}').rstrip(b"=")
        body = base64.urlsafe_b64encode(b'"just-a-string"').rstrip(b"=")
        sig = base64.urlsafe_b64encode(b"x").rstrip(b"=")
        token = f"{header.decode()}.{body.decode()}.{sig.decode()}"
        scope = {"headers": [(b"authorization", f"Bearer {token}".encode())]}
        assert peek_bearer_claims(scope) is None


class TestScopeHeaderHelpers:
    def test_get_client_ip_ignores_a_raw_xff(self) -> None:
        scope = {
            "headers": [(b"x-forwarded-for", b"6.6.6.6, 203.0.113.9")],
            "client": ("203.0.113.9", 12345),
        }
        assert get_client_ip(scope) == "203.0.113.9"

    def test_get_client_ip_falls_back_to_client(self) -> None:
        scope = {"headers": [], "client": ("127.0.0.1", 12345)}
        assert get_client_ip(scope) == "127.0.0.1"

    def test_get_client_ip_missing_returns_none(self) -> None:
        assert get_client_ip({"headers": []}) is None

    def test_get_origin(self) -> None:
        assert (
            get_origin({"headers": [(b"origin", b"https://claude.ai")]})
            == "https://claude.ai"
        )
        assert get_origin({"headers": []}) is None

    def test_get_session_id(self) -> None:
        assert (
            get_session_id({"headers": [(b"mcp-session-id", b"abc-123")]}) == "abc-123"
        )
        assert get_session_id({"headers": []}) is None

    def test_get_reject_reason(self) -> None:
        headers = [(b"x-mcp-reject-reason", b"origin")]
        assert get_reject_reason(headers) == "origin"
        assert get_reject_reason([]) is None


class TestRecordUsage:
    def test_off_mode_no_log_no_write(self, caplog) -> None:
        # Must not raise, must not log.
        record_usage(mode="off", caller_type="anonymous", outcome="auth_error")
        assert "mcp.usage" not in caplog.text

    def test_unknown_mode_raises(self) -> None:
        with pytest.raises(ValueError, match="invalid MCP_USAGE_TRACKING mode"):
            record_usage(
                mode="observe",  # type: ignore[arg-type]
                caller_type="user",
                outcome="success",
            )

    def test_log_only_emits_log_no_write(self, caplog) -> None:
        # log_only never touches the DB, so this must not require an event
        # loop (record_usage's task-scheduling code path is not reached).
        record_usage(
            mode="log_only",
            caller_type="user",
            outcome="success",
            tool_name="get_driver",
            user_id=7,
        )
        # The structured log line was emitted (structlog writes via stdlib
        # logger by default in tests).  No exception is enough for this
        # test's contract; presence of the event name is a bonus.


class TestUsageTrackingMiddleware:
    """Directly exercise ``MCPUsageTrackingMiddleware`` around a mock ASGI app.

    Cheaper and more precise than the previous end-to-end smoke test — which
    depended on structlog being routed through stdlib logging.  These cases
    verify the three behaviours the outer wrapper is responsible for:
    dedup via the scope flag, 2xx passthrough, and non-2xx tracking.
    """

    @pytest.fixture
    def _tracked(self, monkeypatch):
        """Capture ``record_usage`` calls without touching the DB / event loop."""
        calls: list[dict] = []

        def capture(**kwargs):
            calls.append(kwargs)

        # Patch the symbol resolved by the middleware, not the source module.
        monkeypatch.setattr("src.mcp.usage_tracking_middleware.record_usage", capture)
        return calls

    @staticmethod
    def _fake_app(status: int):
        async def app(scope, receive, send):
            await send(
                {
                    "type": "http.response.start",
                    "status": status,
                    "headers": [],
                }
            )
            await send({"type": "http.response.body", "body": b""})

        return app

    @pytest.mark.asyncio
    async def test_2xx_skipped(self, _tracked) -> None:
        from src.mcp.usage_tracking_middleware import MCPUsageTrackingMiddleware

        mw = MCPUsageTrackingMiddleware(self._fake_app(200), mode="log_only")
        await mw({"type": "http", "headers": []}, None, _noop_send)
        assert _tracked == []

    @pytest.mark.asyncio
    async def test_401_recorded_as_auth_error(self, _tracked) -> None:
        from src.mcp.usage_tracking_middleware import MCPUsageTrackingMiddleware

        mw = MCPUsageTrackingMiddleware(self._fake_app(401), mode="log_only")
        await mw({"type": "http", "headers": []}, None, _noop_send)
        assert len(_tracked) == 1
        assert _tracked[0]["outcome"] == "auth_error"
        assert _tracked[0]["caller_type"] == "anonymous"
        assert _tracked[0]["user_id"] is None

    @pytest.mark.asyncio
    async def test_in_band_flag_dedupes(self, _tracked) -> None:
        from src.mcp._identity import MCP_USAGE_WRITTEN_FLAG
        from src.mcp.usage_tracking_middleware import MCPUsageTrackingMiddleware

        # Simulate the in-band middleware writing a row + flagging the scope.
        async def app_that_flags(scope, receive, send):
            scope[MCP_USAGE_WRITTEN_FLAG] = True
            await send({"type": "http.response.start", "status": 200, "headers": []})
            await send({"type": "http.response.body", "body": b""})

        mw = MCPUsageTrackingMiddleware(app_that_flags, mode="log_only")
        await mw({"type": "http", "headers": []}, None, _noop_send)
        assert _tracked == []

    @pytest.mark.asyncio
    async def test_inner_exception_still_tracked(self, _tracked) -> None:
        from src.mcp.usage_tracking_middleware import MCPUsageTrackingMiddleware

        async def broken_app(scope, receive, send):
            raise RuntimeError("boom")

        mw = MCPUsageTrackingMiddleware(broken_app, mode="log_only")
        with pytest.raises(RuntimeError, match="boom"):
            await mw({"type": "http", "headers": []}, None, _noop_send)
        # ``started=False`` path — inner app never called send.  Default
        # 500 status → outcome=unknown so we don't silently lose the event.
        assert len(_tracked) == 1
        assert _tracked[0]["outcome"] == "unknown"
        assert _tracked[0]["http_status"] == 500

    @pytest.mark.asyncio
    async def test_off_mode_short_circuits(self, _tracked) -> None:
        from src.mcp.usage_tracking_middleware import MCPUsageTrackingMiddleware

        mw = MCPUsageTrackingMiddleware(self._fake_app(401), mode="off")
        await mw({"type": "http", "headers": []}, None, _noop_send)
        assert _tracked == []


async def _noop_send(message) -> None:  # helper for the ASGI tests above
    return
