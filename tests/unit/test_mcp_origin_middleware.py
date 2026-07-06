"""Unit tests for MCP Origin header validation middleware (P5.2).

Covers all three modes: ``off``, ``log_only``, and ``enforce``.

Tests use a minimal ASGI stub that records whether the downstream app was
reached and returns a 200 response, allowing assertion on both blocking
behaviour (enforce → 403) and pass-through behaviour (off / log_only → 200).
"""

from __future__ import annotations

import json
from collections.abc import Callable
from typing import Any

import pytest

from src.mcp._identity import get_origin as _get_origin
from src.mcp.origin_middleware import MCPOriginMiddleware

# ---------------------------------------------------------------------------
# ASGI test infrastructure
# ---------------------------------------------------------------------------

_DOWNSTREAM_RESPONSE_STATUS = 200
_DOWNSTREAM_RESPONSE_BODY = b'{"ok": true}'


class _RecordingApp:
    """Minimal ASGI app that records calls and returns a static 200."""

    def __init__(self) -> None:
        self.called: bool = False
        self.scopes: list[dict] = []

    async def __call__(self, scope, receive, send) -> None:
        self.called = True
        self.scopes.append(scope)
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


def _make_scope(origin: str | None = None, scope_type: str = "http") -> dict:
    """Build a minimal ASGI scope, optionally including an Origin header."""
    headers: list[tuple[bytes, bytes]] = []
    if origin is not None:
        headers.append((b"origin", origin.encode("latin-1")))
    return {
        "type": scope_type,
        "method": "POST",
        "path": "/",
        "headers": headers,
    }


async def _noop_receive():
    return {}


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
                return json.loads(e["body"])
        return None


# ---------------------------------------------------------------------------
# Helper to run the middleware against a scope
# ---------------------------------------------------------------------------


async def _run(
    middleware: MCPOriginMiddleware,
    scope: dict,
) -> tuple[bool, _CollectingSend]:
    """Invoke middleware; return (downstream_called, send_collector)."""
    downstream = _RecordingApp()
    send = _CollectingSend()

    # Patch middleware's app reference to our recording app.
    mw = MCPOriginMiddleware.__new__(MCPOriginMiddleware)
    mw._app = downstream
    mw._mode = middleware._mode
    mw._allowlist = middleware._allowlist

    await mw(scope, _noop_receive, send)
    return downstream.called, send


# ===========================================================================
# _get_origin helper
# ===========================================================================


class TestGetOrigin:
    def test_returns_origin_when_present(self):
        scope = _make_scope(origin="https://claude.ai")
        assert _get_origin(scope) == "https://claude.ai"

    def test_returns_none_when_absent(self):
        scope = _make_scope(origin=None)
        assert _get_origin(scope) is None

    def test_header_name_is_case_insensitive(self):
        scope = _make_scope()
        # Inject mixed-case Origin header manually
        scope["headers"] = [(b"Origin", b"https://cursor.sh")]
        assert _get_origin(scope) == "https://cursor.sh"

    def test_returns_none_on_empty_headers(self):
        scope = {"type": "http", "headers": []}
        assert _get_origin(scope) is None


# ===========================================================================
# Mode: off
# ===========================================================================


class TestOffMode:
    def _make_mw(self) -> MCPOriginMiddleware:
        return MCPOriginMiddleware(None, mode="off", allowlist=["https://claude.ai"])

    @pytest.mark.asyncio
    async def test_off_passes_allowed_origin(self):
        mw = self._make_mw()
        called, send = await _run(mw, _make_scope(origin="https://claude.ai"))
        assert called is True
        assert send.status == _DOWNSTREAM_RESPONSE_STATUS

    @pytest.mark.asyncio
    async def test_off_passes_disallowed_origin(self):
        mw = self._make_mw()
        called, send = await _run(mw, _make_scope(origin="https://evil.example"))
        assert called is True
        assert send.status == _DOWNSTREAM_RESPONSE_STATUS

    @pytest.mark.asyncio
    async def test_off_passes_missing_origin(self):
        mw = self._make_mw()
        called, send = await _run(mw, _make_scope(origin=None))
        assert called is True
        assert send.status == _DOWNSTREAM_RESPONSE_STATUS

    @pytest.mark.asyncio
    async def test_off_passes_non_http_scope(self):
        mw = self._make_mw()
        scope = _make_scope(scope_type="websocket")
        called, send = await _run(mw, scope)
        assert called is True

    @pytest.mark.asyncio
    async def test_off_does_not_log(self, caplog):
        import logging

        mw = self._make_mw()
        with caplog.at_level(logging.INFO):
            await _run(mw, _make_scope(origin="https://evil.example"))
        # structlog routes through stdlib logger in test mode
        assert "mcp.origin" not in caplog.text


# ===========================================================================
# Mode: log_only
# ===========================================================================


class TestLogOnlyMode:
    def _make_mw(self, allowlist: list[str] | None = None) -> MCPOriginMiddleware:
        return MCPOriginMiddleware(
            None, mode="log_only", allowlist=allowlist or ["https://claude.ai"]
        )

    # (c) Same disallowed Origin logged in log_only mode, not blocked.
    @pytest.mark.asyncio
    async def test_log_only_passes_disallowed_origin(self):
        mw = self._make_mw()
        called, send = await _run(mw, _make_scope(origin="https://evil.example"))
        assert called is True
        assert send.status == _DOWNSTREAM_RESPONSE_STATUS

    @pytest.mark.asyncio
    async def test_log_only_passes_allowed_origin(self):
        mw = self._make_mw()
        called, send = await _run(mw, _make_scope(origin="https://claude.ai"))
        assert called is True
        assert send.status == _DOWNSTREAM_RESPONSE_STATUS

    # Missing Origin is explicitly handled: treated as null, logged, allowed in log_only.
    @pytest.mark.asyncio
    async def test_log_only_passes_missing_origin(self):
        mw = self._make_mw()
        called, send = await _run(mw, _make_scope(origin=None))
        assert called is True
        assert send.status == _DOWNSTREAM_RESPONSE_STATUS

    @pytest.mark.asyncio
    async def test_log_only_passes_empty_allowlist(self):
        mw = MCPOriginMiddleware(None, mode="log_only", allowlist=[])
        called, send = await _run(mw, _make_scope(origin="https://anywhere.example"))
        assert called is True
        assert send.status == _DOWNSTREAM_RESPONSE_STATUS

    @pytest.mark.asyncio
    async def test_log_only_passes_non_http_scope(self):
        mw = self._make_mw()
        scope = _make_scope(scope_type="lifespan")
        called, send = await _run(mw, scope)
        assert called is True


# ===========================================================================
# Mode: enforce
# ===========================================================================


class TestEnforceMode:
    def _make_mw(self, allowlist: list[str] | None = None) -> MCPOriginMiddleware:
        return MCPOriginMiddleware(
            None,
            mode="enforce",
            allowlist=allowlist or ["https://claude.ai", "https://cursor.sh"],
        )

    # (a) Allowed Origin passes in enforce mode.
    @pytest.mark.asyncio
    async def test_enforce_allows_origin_in_allowlist(self):
        mw = self._make_mw()
        called, send = await _run(mw, _make_scope(origin="https://claude.ai"))
        assert called is True
        assert send.status == _DOWNSTREAM_RESPONSE_STATUS

    @pytest.mark.asyncio
    async def test_enforce_allows_second_origin_in_allowlist(self):
        mw = self._make_mw()
        called, send = await _run(mw, _make_scope(origin="https://cursor.sh"))
        assert called is True
        assert send.status == _DOWNSTREAM_RESPONSE_STATUS

    # (b) Disallowed Origin rejected in enforce mode → 403.
    @pytest.mark.asyncio
    async def test_enforce_blocks_disallowed_origin(self):
        mw = self._make_mw()
        called, send = await _run(mw, _make_scope(origin="https://evil.example"))
        assert called is False
        assert send.status == 403

    @pytest.mark.asyncio
    async def test_enforce_blocks_disallowed_origin_body_contains_detail(self):
        mw = self._make_mw()
        _, send = await _run(mw, _make_scope(origin="https://evil.example"))
        assert send.body is not None
        assert "detail" in send.body

    # (d) Missing Origin in enforce → 403.
    @pytest.mark.asyncio
    async def test_enforce_blocks_missing_origin(self):
        mw = self._make_mw()
        called, send = await _run(mw, _make_scope(origin=None))
        assert called is False
        assert send.status == 403

    @pytest.mark.asyncio
    async def test_enforce_blocks_missing_origin_body_contains_detail(self):
        mw = self._make_mw()
        _, send = await _run(mw, _make_scope(origin=None))
        assert send.body is not None
        assert "Missing Origin" in send.body.get("detail", "")

    @pytest.mark.asyncio
    async def test_enforce_empty_allowlist_blocks_all_origins(self):
        # Fail-closed: empty allowlist → every origin is rejected.
        mw = MCPOriginMiddleware(None, mode="enforce", allowlist=[])
        called, send = await _run(mw, _make_scope(origin="https://claude.ai"))
        assert called is False
        assert send.status == 403

    @pytest.mark.asyncio
    async def test_enforce_passes_non_http_scope(self):
        # WebSocket / lifespan scopes bypass origin validation.
        mw = self._make_mw()
        scope = _make_scope(scope_type="websocket")
        called, send = await _run(mw, scope)
        assert called is True

    @pytest.mark.asyncio
    async def test_enforce_case_sensitive_origin_match(self):
        # Origin comparison is exact/case-sensitive (per RFC 6454).
        mw = MCPOriginMiddleware(None, mode="enforce", allowlist=["https://Claude.ai"])
        called, send = await _run(mw, _make_scope(origin="https://claude.ai"))
        assert called is False
        assert send.status == 403


# ===========================================================================
# Settings integration — confirm fields parse correctly
# ===========================================================================


class TestSecuritySettingsFields:
    def test_default_validate_origin_is_log_only(self):
        from src.settings.security import SecuritySettings

        s = SecuritySettings()
        assert s.MCP_VALIDATE_ORIGIN == "log_only"

    def test_default_origin_allowlist_is_empty(self):
        from src.settings.security import SecuritySettings

        s = SecuritySettings()
        assert s.MCP_ORIGIN_ALLOWLIST == []

    def test_validate_origin_accepts_off(self):
        from src.settings.security import SecuritySettings

        s = SecuritySettings(MCP_VALIDATE_ORIGIN="off")
        assert s.MCP_VALIDATE_ORIGIN == "off"

    def test_validate_origin_accepts_enforce(self):
        from src.settings.security import SecuritySettings

        s = SecuritySettings(MCP_VALIDATE_ORIGIN="enforce")
        assert s.MCP_VALIDATE_ORIGIN == "enforce"

    def test_origin_allowlist_accepts_list(self):
        from src.settings.security import SecuritySettings

        s = SecuritySettings(
            MCP_ORIGIN_ALLOWLIST=["https://claude.ai", "https://cursor.sh"]
        )
        assert "https://claude.ai" in s.MCP_ORIGIN_ALLOWLIST
        assert len(s.MCP_ORIGIN_ALLOWLIST) == 2
