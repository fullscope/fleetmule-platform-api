"""Unit tests for DeprecatedPathMiddleware (P5.8).

Covers:
- Middleware emits a WARNING log event ``mcp.deprecated_path.hit`` with the
  correct fields (path, canonical_path, user_agent, client_ip).
- Middleware is fully transparent: the inner app's status code and body reach
  the caller unchanged.
- Non-HTTP scopes (websocket, lifespan) are forwarded without any logging.
"""

from __future__ import annotations

import json
import logging
from typing import Any

import pytest

from src.mcp.deprecated_path_middleware import (
    DeprecatedPathMiddleware,
    _get_client_ip,
    _get_header,
)

# ---------------------------------------------------------------------------
# Minimal ASGI helpers
# ---------------------------------------------------------------------------

_DOWNSTREAM_STATUS = 202
_DOWNSTREAM_BODY = b'{"result": "ok"}'


class _RecordingApp:
    """Minimal ASGI app that records calls and returns a static 202."""

    def __init__(self) -> None:
        self.called: bool = False
        self.scopes: list[dict] = []

    async def __call__(self, scope: dict, receive: Any, send: Any) -> None:
        self.called = True
        self.scopes.append(scope)
        await send(
            {
                "type": "http.response.start",
                "status": _DOWNSTREAM_STATUS,
                "headers": [(b"content-type", b"application/json")],
            }
        )
        await send(
            {
                "type": "http.response.body",
                "body": _DOWNSTREAM_BODY,
                "more_body": False,
            }
        )


class _CollectingSend:
    """Captures all ASGI send events so we can assert on status/body."""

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
    def body(self) -> bytes | None:
        for e in self.events:
            if e.get("type") == "http.response.body":
                return e["body"]
        return None


async def _noop_receive() -> dict:
    return {}


def _make_scope(
    *,
    scope_type: str = "http",
    path: str = "/",
    user_agent: str | None = None,
    client: tuple[str, int] | None = ("127.0.0.1", 54321),
    xff: str | None = None,
) -> dict:
    headers: list[tuple[bytes, bytes]] = []
    if user_agent is not None:
        headers.append((b"user-agent", user_agent.encode("latin-1")))
    if xff is not None:
        headers.append((b"x-forwarded-for", xff.encode("latin-1")))
    return {
        "type": scope_type,
        "method": "POST",
        "path": path,
        "headers": headers,
        "client": client,
    }


async def _run(
    middleware: DeprecatedPathMiddleware,
    scope: dict,
) -> tuple[bool, _CollectingSend]:
    """Invoke middleware; return (downstream_was_called, send_collector).

    A fresh ``_RecordingApp`` is used as the inner app so that each test gets
    a clean call-count and scope-recording, while all other middleware settings
    (canonical_path, sunset_date, pre-computed headers) are inherited from the
    ``middleware`` template instance passed by the caller.
    """
    downstream = _RecordingApp()
    send = _CollectingSend()

    # Construct a real instance so __init__ runs and _deprecation_headers is
    # populated.  Copy canonical_path and sunset_date from the template.
    mw = DeprecatedPathMiddleware(
        downstream,
        canonical_path=middleware._canonical_path,
        sunset_date=middleware._sunset_date,
    )

    await mw(scope, _noop_receive, send)
    return downstream.called, send


# ---------------------------------------------------------------------------
# _get_header helper
# ---------------------------------------------------------------------------


class TestGetHeader:
    def test_returns_value_when_present(self):
        scope = _make_scope(user_agent="Claude/1.0")
        assert _get_header(scope, b"user-agent") == "Claude/1.0"

    def test_returns_none_when_absent(self):
        scope = _make_scope(user_agent=None)
        assert _get_header(scope, b"user-agent") is None

    def test_header_name_case_insensitive(self):
        scope = _make_scope()
        scope["headers"] = [(b"User-Agent", b"Cursor/2.0")]
        assert _get_header(scope, b"user-agent") == "Cursor/2.0"

    def test_returns_none_on_empty_headers(self):
        scope = {"type": "http", "headers": []}
        assert _get_header(scope, b"user-agent") is None


# ---------------------------------------------------------------------------
# _get_client_ip helper
# ---------------------------------------------------------------------------


class TestGetClientIp:
    def test_returns_first_xff_when_present(self):
        scope = _make_scope(xff="10.0.0.1, 192.168.1.1")
        assert _get_client_ip(scope) == "10.0.0.1"

    def test_falls_back_to_client_tuple(self):
        scope = _make_scope(client=("203.0.113.5", 443))
        assert _get_client_ip(scope) == "203.0.113.5"

    def test_returns_unknown_when_no_client_info(self):
        scope = {"type": "http", "headers": [], "client": None}
        assert _get_client_ip(scope) == "unknown"

    def test_xff_takes_precedence_over_client_tuple(self):
        scope = _make_scope(xff="1.2.3.4", client=("5.6.7.8", 1234))
        assert _get_client_ip(scope) == "1.2.3.4"


# ---------------------------------------------------------------------------
# Core behaviour: logging
# ---------------------------------------------------------------------------


class TestDeprecatedPathMiddlewareLogging:
    """Middleware emits a structured WARNING on every HTTP request."""

    @pytest.mark.asyncio
    async def test_logs_deprecation_warning_on_http_request(self, caplog):
        mw = DeprecatedPathMiddleware(None, canonical_path="/mcp")
        scope = _make_scope(path="/mcp-9f7b2c4e1a3d")
        with caplog.at_level(logging.WARNING):
            await _run(mw, scope)
        assert "mcp.deprecated_path.hit" in caplog.text

    @pytest.mark.asyncio
    async def test_log_contains_path_field(self, caplog):
        mw = DeprecatedPathMiddleware(None, canonical_path="/mcp")
        scope = _make_scope(path="/mcp-9f7b2c4e1a3d/tools/list")
        with caplog.at_level(logging.WARNING):
            await _run(mw, scope)
        assert "/mcp-9f7b2c4e1a3d/tools/list" in caplog.text

    @pytest.mark.asyncio
    async def test_log_contains_canonical_path_field(self, caplog):
        mw = DeprecatedPathMiddleware(None, canonical_path="/mcp")
        scope = _make_scope(path="/mcp-9f7b2c4e1a3d")
        with caplog.at_level(logging.WARNING):
            await _run(mw, scope)
        assert "/mcp" in caplog.text

    @pytest.mark.asyncio
    async def test_log_contains_user_agent_field(self, caplog):
        mw = DeprecatedPathMiddleware(None, canonical_path="/mcp")
        scope = _make_scope(user_agent="Claude-Desktop/1.0")
        with caplog.at_level(logging.WARNING):
            await _run(mw, scope)
        assert "Claude-Desktop/1.0" in caplog.text

    @pytest.mark.asyncio
    async def test_log_contains_client_ip_from_xff(self, caplog):
        mw = DeprecatedPathMiddleware(None, canonical_path="/mcp")
        scope = _make_scope(xff="198.51.100.42")
        with caplog.at_level(logging.WARNING):
            await _run(mw, scope)
        assert "198.51.100.42" in caplog.text

    @pytest.mark.asyncio
    async def test_log_contains_client_ip_from_client_tuple(self, caplog):
        mw = DeprecatedPathMiddleware(None, canonical_path="/mcp")
        scope = _make_scope(client=("203.0.113.7", 12345))
        with caplog.at_level(logging.WARNING):
            await _run(mw, scope)
        assert "203.0.113.7" in caplog.text

    @pytest.mark.asyncio
    async def test_log_level_is_warning(self, caplog):
        mw = DeprecatedPathMiddleware(None, canonical_path="/mcp")
        scope = _make_scope()
        with caplog.at_level(logging.DEBUG):
            await _run(mw, scope)
        warning_records = [r for r in caplog.records if r.levelno == logging.WARNING]
        assert any("mcp.deprecated_path.hit" in r.getMessage() for r in warning_records)


# ---------------------------------------------------------------------------
# Core behaviour: transparency (inner app response passes through unchanged)
# ---------------------------------------------------------------------------


class TestDeprecatedPathMiddlewareTransparency:
    """Middleware does NOT alter the inner app's response."""

    @pytest.mark.asyncio
    async def test_inner_app_is_called(self):
        mw = DeprecatedPathMiddleware(None, canonical_path="/mcp")
        called, _ = await _run(mw, _make_scope())
        assert called is True

    @pytest.mark.asyncio
    async def test_inner_app_status_passes_through(self):
        mw = DeprecatedPathMiddleware(None, canonical_path="/mcp")
        _, send = await _run(mw, _make_scope())
        assert send.status == _DOWNSTREAM_STATUS

    @pytest.mark.asyncio
    async def test_inner_app_body_passes_through(self):
        mw = DeprecatedPathMiddleware(None, canonical_path="/mcp")
        _, send = await _run(mw, _make_scope())
        assert send.body == _DOWNSTREAM_BODY

    @pytest.mark.asyncio
    async def test_inner_app_body_is_valid_json(self):
        mw = DeprecatedPathMiddleware(None, canonical_path="/mcp")
        _, send = await _run(mw, _make_scope())
        assert send.body is not None
        parsed = json.loads(send.body)
        assert parsed == {"result": "ok"}


# ---------------------------------------------------------------------------
# Non-HTTP scopes: transparent pass-through, no logging
# ---------------------------------------------------------------------------


class TestDeprecatedPathMiddlewareNonHttpScopes:
    """Websocket / lifespan scopes are forwarded without any side effects."""

    @pytest.mark.asyncio
    async def test_websocket_scope_forwarded(self, caplog):
        mw = DeprecatedPathMiddleware(None, canonical_path="/mcp")
        scope = _make_scope(scope_type="websocket")
        with caplog.at_level(logging.WARNING):
            called, _ = await _run(mw, scope)
        assert called is True
        assert "mcp.deprecated_path.hit" not in caplog.text

    @pytest.mark.asyncio
    async def test_lifespan_scope_forwarded(self, caplog):
        mw = DeprecatedPathMiddleware(None, canonical_path="/mcp")
        scope = {"type": "lifespan", "headers": []}
        with caplog.at_level(logging.WARNING):
            called, _ = await _run(mw, scope)
        assert called is True
        assert "mcp.deprecated_path.hit" not in caplog.text

    @pytest.mark.asyncio
    async def test_websocket_scope_does_not_log(self, caplog):
        """Exactly zero log records emitted for websocket scope."""
        mw = DeprecatedPathMiddleware(None, canonical_path="/mcp")
        scope = _make_scope(scope_type="websocket")
        initial_count = len(caplog.records)
        with caplog.at_level(logging.DEBUG):
            await _run(mw, scope)
        new_records = caplog.records[initial_count:]
        assert all(
            "deprecated_path" not in r.getMessage() for r in new_records
        )


# ---------------------------------------------------------------------------
# Settings integration
# ---------------------------------------------------------------------------


class TestSecuritySettingsDeprecatedPath:
    """Confirm the new SecuritySettings fields parse with correct defaults."""

    def test_default_mcp_path_is_canonical(self):
        from src.settings.security import SecuritySettings

        s = SecuritySettings()
        assert s.MCP_PATH == "/mcp"

    def test_default_deprecated_path_is_old_obscured_path(self):
        from src.settings.security import SecuritySettings

        s = SecuritySettings()
        assert s.MCP_DEPRECATED_PATH == "/mcp-9f7b2c4e1a3d"

    def test_deprecated_path_can_be_disabled_with_empty_string(self):
        from src.settings.security import SecuritySettings

        s = SecuritySettings(MCP_DEPRECATED_PATH="")
        assert s.MCP_DEPRECATED_PATH == ""

    def test_custom_deprecated_path_accepted(self):
        from src.settings.security import SecuritySettings

        s = SecuritySettings(MCP_DEPRECATED_PATH="/old-mcp")
        assert s.MCP_DEPRECATED_PATH == "/old-mcp"

    def test_default_sunset_date_is_set(self):
        from src.settings.security import SecuritySettings

        s = SecuritySettings()
        assert s.MCP_DEPRECATED_SUNSET_DATE == "Wed, 01 Jul 2026 00:00:00 GMT"

    def test_custom_sunset_date_accepted(self):
        from src.settings.security import SecuritySettings

        custom = "Sat, 01 Jan 2027 00:00:00 GMT"
        s = SecuritySettings(MCP_DEPRECATED_SUNSET_DATE=custom)
        assert s.MCP_DEPRECATED_SUNSET_DATE == custom


# ---------------------------------------------------------------------------
# RFC 8594 Deprecation / Sunset / Link headers
# ---------------------------------------------------------------------------


class TestDeprecatedPathMiddlewareRfc8594Headers:
    """Middleware injects Deprecation, Sunset, and Link headers on HTTP responses."""

    @pytest.mark.asyncio
    async def test_deprecation_header_is_true(self):
        mw = DeprecatedPathMiddleware(None, canonical_path="/mcp")
        _, send = await _run(mw, _make_scope())
        start = next(
            e for e in send.events if e.get("type") == "http.response.start"
        )
        header_dict = dict(start["headers"])
        assert header_dict.get(b"deprecation") == b"true"

    @pytest.mark.asyncio
    async def test_link_header_rel_successor_version(self):
        mw = DeprecatedPathMiddleware(None, canonical_path="/mcp")
        _, send = await _run(mw, _make_scope())
        start = next(
            e for e in send.events if e.get("type") == "http.response.start"
        )
        header_dict = dict(start["headers"])
        link = header_dict.get(b"link", b"").decode()
        assert 'rel="successor-version"' in link
        assert "/mcp" in link

    @pytest.mark.asyncio
    async def test_link_header_uses_canonical_path(self):
        """Link header path must reflect settings.MCP_PATH, not a hardcoded value."""
        mw = DeprecatedPathMiddleware(None, canonical_path="/mcp-custom")
        _, send = await _run(mw, _make_scope())
        start = next(
            e for e in send.events if e.get("type") == "http.response.start"
        )
        header_dict = dict(start["headers"])
        link = header_dict.get(b"link", b"").decode()
        assert "/mcp-custom" in link

    @pytest.mark.asyncio
    async def test_sunset_header_default_date(self):
        mw = DeprecatedPathMiddleware(None, canonical_path="/mcp")
        _, send = await _run(mw, _make_scope())
        start = next(
            e for e in send.events if e.get("type") == "http.response.start"
        )
        header_dict = dict(start["headers"])
        assert header_dict.get(b"sunset") == b"Wed, 01 Jul 2026 00:00:00 GMT"

    @pytest.mark.asyncio
    async def test_sunset_header_custom_date(self):
        custom_date = "Sat, 01 Jan 2027 00:00:00 GMT"
        mw = DeprecatedPathMiddleware(
            None, canonical_path="/mcp", sunset_date=custom_date
        )
        _, send = await _run(mw, _make_scope())
        start = next(
            e for e in send.events if e.get("type") == "http.response.start"
        )
        header_dict = dict(start["headers"])
        assert header_dict.get(b"sunset") == custom_date.encode("latin-1")

    @pytest.mark.asyncio
    async def test_all_three_rfc8594_headers_present(self):
        """All three required RFC 8594 headers must appear on every HTTP response."""
        mw = DeprecatedPathMiddleware(None, canonical_path="/mcp")
        _, send = await _run(mw, _make_scope())
        start = next(
            e for e in send.events if e.get("type") == "http.response.start"
        )
        header_names = {k.lower() for k, _ in start["headers"]}
        assert b"deprecation" in header_names
        assert b"link" in header_names
        assert b"sunset" in header_names

    @pytest.mark.asyncio
    async def test_rfc8594_headers_not_injected_on_non_http_scope(self):
        """RFC 8594 headers must NOT be present for websocket scopes."""
        mw = DeprecatedPathMiddleware(None, canonical_path="/mcp")
        scope = _make_scope(scope_type="websocket")
        _, send = await _run(mw, scope)
        # The _RecordingApp sends http.response.start — but for websocket
        # the middleware skips injection, so no deprecation headers are added.
        for event in send.events:
            if event.get("type") == "http.response.start":
                header_names = {k.lower() for k, _ in event.get("headers", [])}
                assert b"deprecation" not in header_names

    @pytest.mark.asyncio
    async def test_body_passes_through_unchanged_with_rfc8594_headers(self):
        """Inner app body must be identical even when RFC 8594 headers are injected."""
        mw = DeprecatedPathMiddleware(None, canonical_path="/mcp")
        _, send = await _run(mw, _make_scope())
        assert send.body == _DOWNSTREAM_BODY

    @pytest.mark.asyncio
    async def test_inner_app_status_preserved_with_rfc8594_headers(self):
        """Inner app status code must be unchanged after header injection."""
        mw = DeprecatedPathMiddleware(None, canonical_path="/mcp")
        _, send = await _run(mw, _make_scope())
        assert send.status == _DOWNSTREAM_STATUS
