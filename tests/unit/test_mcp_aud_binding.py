"""Unit tests for RFC 8707 MCP audience-binding middleware (P5.3).

Covers all three modes: ``off``, ``log_only``, and ``enforce``, plus the
JWT payload decoder helper and settings integration.

Tests use a minimal ASGI stub that records whether the downstream app was
reached and returns a 200 response, allowing assertion on both blocking
behaviour (enforce → 401) and pass-through behaviour (off / log_only → 200).
"""

from __future__ import annotations

import base64
import json
from typing import Any

import pytest

from src.mcp.aud_binding_middleware import (
    AudBindingMiddleware,
    _decode_jwt_payload_unverified,
    compute_default_expected_aud,
)

# ---------------------------------------------------------------------------
# ASGI test infrastructure (mirrors test_mcp_origin_middleware.py)
# ---------------------------------------------------------------------------

_DOWNSTREAM_RESPONSE_STATUS = 200
_DOWNSTREAM_RESPONSE_BODY = b'{"ok": true}'

_EXPECTED_AUD = "https://api.fleetmule.com/mcp"
_OTHER_AUD = "https://other.example.com/mcp"


class _RecordingApp:
    """Minimal ASGI app that records calls and returns a static 200."""

    def __init__(self) -> None:
        self.called: bool = False

    async def __call__(self, scope, receive, send) -> None:
        self.called = True
        await send(
            {
                "type": "http.response.start",
                "status": _DOWNSTREAM_RESPONSE_STATUS,
                "headers": [(b"content-type", b"application/json")],
            }
        )
        await send(
            {
                "type": "http.response.body",
                "body": _DOWNSTREAM_RESPONSE_BODY,
                "more_body": False,
            }
        )


class _CollectingSend:
    """Captures all ASGI send events."""

    def __init__(self) -> None:
        self.events: list[dict[str, Any]] = []

    async def __call__(self, event: dict) -> None:
        self.events.append(event)

    @property
    def status(self) -> int | None:
        for e in self.events:
            if e.get("type") == "http.response.start":
                return e["status"]
        return None

    @property
    def body(self) -> dict | None:
        for e in self.events:
            if e.get("type") == "http.response.body":
                try:
                    return json.loads(e["body"])
                except Exception:
                    return None
        return None


async def _noop_receive():
    return {}


def _make_jwt_token(aud: str | list[str] | None = _EXPECTED_AUD) -> str:
    """Build a fake JWT string with the given aud claim (no real signature)."""
    header = base64.urlsafe_b64encode(b'{"alg":"HS256","typ":"JWT"}').rstrip(b"=")
    payload: dict[str, Any] = {"sub": "user123", "exp": 9999999999}
    if aud is not None:
        payload["aud"] = aud
    payload_enc = base64.urlsafe_b64encode(json.dumps(payload).encode()).rstrip(b"=")
    sig = base64.urlsafe_b64encode(b"fakesig").rstrip(b"=")
    return f"{header.decode()}.{payload_enc.decode()}.{sig.decode()}"


def _make_scope(
    token: str | None = None,
    scope_type: str = "http",
) -> dict:
    """Build a minimal ASGI scope, optionally with an Authorization header."""
    headers: list[tuple[bytes, bytes]] = []
    if token is not None:
        headers.append((b"authorization", f"Bearer {token}".encode("latin-1")))
    return {
        "type": scope_type,
        "method": "POST",
        "path": "/",
        "headers": headers,
    }


async def _run(
    middleware: AudBindingMiddleware,
    scope: dict,
) -> tuple[bool, _CollectingSend]:
    """Invoke middleware; return (downstream_called, send_collector)."""
    downstream = _RecordingApp()
    send = _CollectingSend()

    mw = AudBindingMiddleware.__new__(AudBindingMiddleware)
    mw._app = downstream
    mw._mode = middleware._mode
    mw._expected_aud = middleware._expected_aud

    await mw(scope, _noop_receive, send)
    return downstream.called, send


# ===========================================================================
# _decode_jwt_payload_unverified helper
# ===========================================================================


class TestDecodeJwtPayloadUnverified:
    def test_decodes_aud_string(self):
        token = _make_jwt_token(aud="https://api.example.com/mcp")
        claims = _decode_jwt_payload_unverified(token)
        assert claims is not None
        assert claims["aud"] == "https://api.example.com/mcp"

    def test_decodes_aud_list(self):
        token = _make_jwt_token(aud=["https://a.com", "https://b.com"])
        claims = _decode_jwt_payload_unverified(token)
        assert claims is not None
        assert claims["aud"] == ["https://a.com", "https://b.com"]

    def test_decodes_token_without_aud(self):
        token = _make_jwt_token(aud=None)
        claims = _decode_jwt_payload_unverified(token)
        assert claims is not None
        assert "aud" not in claims

    def test_returns_none_for_non_jwt(self):
        result = _decode_jwt_payload_unverified("not.a.jwt.at.all.with.too.many.dots")
        assert result is None

    def test_returns_none_for_empty_string(self):
        result = _decode_jwt_payload_unverified("")
        assert result is None

    def test_returns_none_for_two_part_token(self):
        result = _decode_jwt_payload_unverified("header.payload")
        assert result is None

    def test_returns_none_for_invalid_base64_payload(self):
        result = _decode_jwt_payload_unverified("aaa.!!!.ccc")
        assert result is None

    def test_returns_none_for_valid_base64_non_json(self):
        garbage = base64.urlsafe_b64encode(b"not json at all").rstrip(b"=").decode()
        token = f"header.{garbage}.sig"
        result = _decode_jwt_payload_unverified(token)
        assert result is None


# ===========================================================================
# Mode: off
# ===========================================================================


class TestOffMode:
    def _make_mw(self) -> AudBindingMiddleware:
        return AudBindingMiddleware(None, mode="off", expected_aud=_EXPECTED_AUD)

    async def test_off_passes_correct_aud(self):
        mw = self._make_mw()
        token = _make_jwt_token(aud=_EXPECTED_AUD)
        called, send = await _run(mw, _make_scope(token=token))
        assert called is True
        assert send.status == _DOWNSTREAM_RESPONSE_STATUS

    async def test_off_passes_wrong_aud(self):
        mw = self._make_mw()
        token = _make_jwt_token(aud=_OTHER_AUD)
        called, send = await _run(mw, _make_scope(token=token))
        assert called is True
        assert send.status == _DOWNSTREAM_RESPONSE_STATUS

    async def test_off_passes_missing_aud(self):
        mw = self._make_mw()
        token = _make_jwt_token(aud=None)
        called, send = await _run(mw, _make_scope(token=token))
        assert called is True
        assert send.status == _DOWNSTREAM_RESPONSE_STATUS

    async def test_off_passes_no_token(self):
        mw = self._make_mw()
        called, send = await _run(mw, _make_scope(token=None))
        assert called is True
        assert send.status == _DOWNSTREAM_RESPONSE_STATUS

    async def test_off_passes_non_http_scope(self):
        mw = self._make_mw()
        scope = _make_scope(scope_type="lifespan")
        called, send = await _run(mw, scope)
        assert called is True


# ===========================================================================
# Mode: log_only
# ===========================================================================


class TestLogOnlyMode:
    def _make_mw(
        self, expected_aud: str | None = _EXPECTED_AUD
    ) -> AudBindingMiddleware:
        return AudBindingMiddleware(None, mode="log_only", expected_aud=expected_aud)

    async def test_log_only_passes_correct_aud(self):
        mw = self._make_mw()
        token = _make_jwt_token(aud=_EXPECTED_AUD)
        called, send = await _run(mw, _make_scope(token=token))
        assert called is True
        assert send.status == _DOWNSTREAM_RESPONSE_STATUS

    async def test_log_only_passes_wrong_aud(self):
        """Token with wrong aud in log_only → 200 (pass-through)."""
        mw = self._make_mw()
        token = _make_jwt_token(aud=_OTHER_AUD)
        called, send = await _run(mw, _make_scope(token=token))
        assert called is True
        assert send.status == _DOWNSTREAM_RESPONSE_STATUS

    async def test_log_only_passes_missing_aud(self):
        """Token without aud claim in log_only → 200 (pass-through)."""
        mw = self._make_mw()
        token = _make_jwt_token(aud=None)
        called, send = await _run(mw, _make_scope(token=token))
        assert called is True
        assert send.status == _DOWNSTREAM_RESPONSE_STATUS

    async def test_log_only_passes_no_token(self):
        """Request without any bearer token passes through."""
        mw = self._make_mw()
        called, send = await _run(mw, _make_scope(token=None))
        assert called is True
        assert send.status == _DOWNSTREAM_RESPONSE_STATUS

    async def test_log_only_passes_when_expected_aud_is_none(self):
        """log_only with MCP_EXPECTED_AUD=None still passes all requests."""
        mw = self._make_mw(expected_aud=None)
        token = _make_jwt_token(aud=_EXPECTED_AUD)
        called, send = await _run(mw, _make_scope(token=token))
        assert called is True
        assert send.status == _DOWNSTREAM_RESPONSE_STATUS

    async def test_log_only_passes_non_http_scope(self):
        mw = self._make_mw()
        scope = _make_scope(scope_type="lifespan")
        called, send = await _run(mw, scope)
        assert called is True

    async def test_log_only_emits_mcp_aud_observed_event(self, caplog):
        """log_only mode emits a structured mcp_aud_observed log."""
        import logging

        mw = self._make_mw()
        token = _make_jwt_token(aud=_OTHER_AUD)
        with caplog.at_level(logging.INFO):
            await _run(mw, _make_scope(token=token))
        assert "mcp_aud_observed" in caplog.text

    async def test_log_only_emits_event_for_correct_aud(self, caplog):
        """log_only logs even when aud matches (observation mode)."""
        import logging

        mw = self._make_mw()
        token = _make_jwt_token(aud=_EXPECTED_AUD)
        with caplog.at_level(logging.INFO):
            await _run(mw, _make_scope(token=token))
        assert "mcp_aud_observed" in caplog.text


# ===========================================================================
# Mode: enforce
# ===========================================================================


class TestEnforceMode:
    def _make_mw(
        self, expected_aud: str | None = _EXPECTED_AUD
    ) -> AudBindingMiddleware:
        return AudBindingMiddleware(None, mode="enforce", expected_aud=expected_aud)

    async def test_enforce_allows_correct_aud(self):
        """Token with correct aud in enforce → 200."""
        mw = self._make_mw()
        token = _make_jwt_token(aud=_EXPECTED_AUD)
        called, send = await _run(mw, _make_scope(token=token))
        assert called is True
        assert send.status == _DOWNSTREAM_RESPONSE_STATUS

    async def test_enforce_allows_correct_aud_as_list(self):
        """Token carrying aud as a list where first element matches → 200."""
        mw = self._make_mw()
        token = _make_jwt_token(aud=[_EXPECTED_AUD, _OTHER_AUD])
        called, send = await _run(mw, _make_scope(token=token))
        assert called is True
        assert send.status == _DOWNSTREAM_RESPONSE_STATUS

    async def test_enforce_blocks_wrong_aud(self):
        """Token with wrong aud in enforce → 401."""
        mw = self._make_mw()
        token = _make_jwt_token(aud=_OTHER_AUD)
        called, send = await _run(mw, _make_scope(token=token))
        assert called is False
        assert send.status == 401

    async def test_enforce_blocks_missing_aud(self):
        """Legacy token without aud claim in enforce → 401."""
        mw = self._make_mw()
        token = _make_jwt_token(aud=None)
        called, send = await _run(mw, _make_scope(token=token))
        assert called is False
        assert send.status == 401

    async def test_enforce_401_body_contains_error(self):
        """401 response body includes error and error_description fields."""
        mw = self._make_mw()
        token = _make_jwt_token(aud=_OTHER_AUD)
        _, send = await _run(mw, _make_scope(token=token))
        body = send.body
        assert body is not None
        assert body.get("error") == "invalid_token"

    async def test_enforce_401_has_www_authenticate_header(self):
        """401 response includes WWW-Authenticate header."""
        mw = self._make_mw()
        token = _make_jwt_token(aud=_OTHER_AUD)
        _, send = await _run(mw, _make_scope(token=token))
        start_event = next(
            e for e in send.events if e.get("type") == "http.response.start"
        )
        header_names = {k.lower() for k, _ in start_event["headers"]}
        assert b"www-authenticate" in header_names

    async def test_enforce_blocks_when_expected_aud_is_none(self):
        """enforce with MCP_EXPECTED_AUD=None rejects all tokens (fail-closed)."""
        mw = self._make_mw(expected_aud=None)
        token = _make_jwt_token(aud=_EXPECTED_AUD)
        called, send = await _run(mw, _make_scope(token=token))
        assert called is False
        assert send.status == 401

    async def test_enforce_passes_no_bearer_token(self):
        """Request without bearer token passes through — FastMCP enforces auth."""
        mw = self._make_mw()
        called, send = await _run(mw, _make_scope(token=None))
        assert called is True

    async def test_enforce_passes_non_http_scope(self):
        mw = self._make_mw()
        scope = _make_scope(scope_type="websocket")
        called, send = await _run(mw, scope)
        assert called is True

    async def test_enforce_logs_mismatch_event(self, caplog):
        """enforce mode logs mcp.aud.mismatch on rejection."""
        import logging

        mw = self._make_mw()
        token = _make_jwt_token(aud=_OTHER_AUD)
        with caplog.at_level(logging.WARNING):
            await _run(mw, _make_scope(token=token))
        assert "mcp.aud.mismatch" in caplog.text


# ===========================================================================
# Settings integration
# ===========================================================================


class TestSecuritySettingsAudFields:
    def test_default_strict_aud_is_log_only(self):
        from src.settings.security import SecuritySettings

        s = SecuritySettings()
        assert s.MCP_STRICT_AUD == "log_only"

    def test_default_expected_aud_is_none(self):
        from src.settings.security import SecuritySettings

        s = SecuritySettings()
        assert s.MCP_EXPECTED_AUD is None

    def test_strict_aud_accepts_off(self):
        from src.settings.security import SecuritySettings

        s = SecuritySettings(MCP_STRICT_AUD="off")
        assert s.MCP_STRICT_AUD == "off"

    def test_strict_aud_accepts_enforce(self):
        from src.settings.security import SecuritySettings

        s = SecuritySettings(MCP_STRICT_AUD="enforce")
        assert s.MCP_STRICT_AUD == "enforce"

    def test_expected_aud_accepts_url_string(self):
        from src.settings.security import SecuritySettings

        s = SecuritySettings(MCP_EXPECTED_AUD="https://api.fleetmule.com/mcp")
        assert s.MCP_EXPECTED_AUD == "https://api.fleetmule.com/mcp"

    def test_expected_aud_accepts_none(self):
        from src.settings.security import SecuritySettings

        s = SecuritySettings(MCP_EXPECTED_AUD=None)
        assert s.MCP_EXPECTED_AUD is None


# ===========================================================================
# compute_default_expected_aud — default audience derivation (main.py wiring)
# ===========================================================================


class TestComputeDefaultExpectedAud:
    def test_matches_production_observed_aud(self):
        """Exact repro of the CloudWatch log line that motivated this helper.

        observed_aud="https://api-sharp-elion.fleetmule.com/mcp/" with
        MCP_BASE_URL="https://api-sharp-elion.fleetmule.com" and the default
        MCP_PATH="/mcp".
        """
        result = compute_default_expected_aud(
            "https://api-sharp-elion.fleetmule.com", "/mcp"
        )
        assert result == "https://api-sharp-elion.fleetmule.com/mcp/"

    def test_appends_exactly_one_trailing_slash(self):
        result = compute_default_expected_aud("https://api.fleetmule.com", "/mcp")
        assert result.endswith("/")
        assert not result.endswith("//")

    def test_matches_main_py_base_url_construction_exactly(self):
        """The helper must concatenate identically to how main.py builds the
        GoogleProvider ``base_url`` — ``f"{MCP_BASE_URL}{MCP_PATH}"`` — with
        no extra normalization. If an operator's ``MCP_BASE_URL`` carries a
        trailing slash, that same quirk (double slash) shows up in *both*
        GoogleProvider's own minted ``aud`` and our derived default, so the
        two never drift out of sync — which is the property under test here,
        not "clean" output.
        """
        base_url = "https://api.fleetmule.com/"
        mcp_path = "/mcp"
        result = compute_default_expected_aud(base_url, mcp_path)
        assert result == f"{base_url}{mcp_path}".rstrip("/") + "/"

    def test_handles_custom_mcp_path(self):
        result = compute_default_expected_aud(
            "https://api.fleetmule.com", "/custom-mcp-path"
        )
        assert result == "https://api.fleetmule.com/custom-mcp-path/"

    def test_returns_string(self):
        result = compute_default_expected_aud("https://api.fleetmule.com", "/mcp")
        assert isinstance(result, str)
