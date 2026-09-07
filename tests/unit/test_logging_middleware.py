"""Unit tests for src/middleware/logging_middleware.py."""

from __future__ import annotations

from typing import Any
from unittest.mock import AsyncMock, MagicMock, call, patch

import pytest

_MODULE = "src.middleware.logging_middleware"


# ---------------------------------------------------------------------------
# ASGI helpers
# ---------------------------------------------------------------------------


def _make_http_scope(
    path: str = "/api/v1/drivers",
    method: str = "GET",
    client: tuple[str, int] | None = ("10.0.0.1", 12345),
    headers: list[tuple[bytes, bytes]] | None = None,
) -> dict[str, Any]:
    return {
        "type": "http",
        "method": method,
        "path": path,
        "client": client,
        "headers": headers or [],
    }


def _make_websocket_scope(path: str = "/ws") -> dict[str, Any]:
    return {
        "type": "websocket",
        "path": path,
        "headers": [],
    }


def _make_lifespan_scope() -> dict[str, Any]:
    return {"type": "lifespan"}


async def _noop_receive() -> dict:
    return {}


class _CollectingSend:
    """Captures all ASGI send events."""

    def __init__(self) -> None:
        self.events: list[dict[str, Any]] = []

    async def __call__(self, event: dict) -> None:
        self.events.append(event)

    @property
    def response_start(self) -> dict | None:
        for ev in self.events:
            if ev.get("type") == "http.response.start":
                return ev
        return None


def _make_fake_app(status: int = 200) -> Any:
    """Return an async ASGI callable that sends a response.start + body."""

    async def _app(scope, receive, send) -> None:
        await send({"type": "http.response.start", "status": status, "headers": []})
        await send({"type": "http.response.body", "body": b"", "more_body": False})

    return _app


def _make_raising_app(exc: Exception | None = None) -> Any:
    """Return an async ASGI callable that raises after emitting response.start."""
    if exc is None:
        exc = RuntimeError("inner app error")
    captured = exc

    async def _app(scope, receive, send) -> None:
        raise captured

    return _app


# ---------------------------------------------------------------------------
# TestRequestIDMiddleware
# ---------------------------------------------------------------------------


class TestRequestIDMiddleware:
    """Tests for RequestIDMiddleware."""

    async def test_generates_uuid_when_no_header(self):
        """When no X-Request-ID header is present, a UUID4 is generated."""
        from src.middleware.logging_middleware import RequestIDMiddleware

        collecting_send = _CollectingSend()
        inner = _make_fake_app(200)
        middleware = RequestIDMiddleware(inner)

        scope = _make_http_scope(headers=[])

        with (
            patch(f"{_MODULE}.structlog.contextvars.clear_contextvars"),
            patch(f"{_MODULE}.structlog.contextvars.bind_contextvars") as mock_bind,
        ):
            await middleware(scope, _noop_receive, collecting_send)

        # bind_contextvars should have been called with a request_id
        mock_bind.assert_called_once()
        call_kwargs = mock_bind.call_args[1]
        assert "request_id" in call_kwargs
        rid = call_kwargs["request_id"]
        # UUID4 format: 8-4-4-4-12 hex chars
        assert len(rid) == 36
        assert rid.count("-") == 4

    async def test_uses_existing_request_id_header(self):
        """Uses the X-Request-ID header value from the request when present."""
        from src.middleware.logging_middleware import RequestIDMiddleware

        collecting_send = _CollectingSend()
        inner = _make_fake_app(200)
        middleware = RequestIDMiddleware(inner)

        existing_id = "my-custom-request-id-abc"
        scope = _make_http_scope(
            headers=[(b"x-request-id", existing_id.encode("latin-1"))]
        )

        with (
            patch(f"{_MODULE}.structlog.contextvars.clear_contextvars"),
            patch(f"{_MODULE}.structlog.contextvars.bind_contextvars") as mock_bind,
        ):
            await middleware(scope, _noop_receive, collecting_send)

        mock_bind.assert_called_once_with(request_id=existing_id)

    async def test_adds_request_id_to_response_headers(self):
        """X-Request-ID header is appended to the http.response.start message."""
        from src.middleware.logging_middleware import RequestIDMiddleware

        collecting_send = _CollectingSend()
        inner = _make_fake_app(200)
        middleware = RequestIDMiddleware(inner)

        existing_id = "response-id-xyz"
        scope = _make_http_scope(
            headers=[(b"x-request-id", existing_id.encode("latin-1"))]
        )

        with (
            patch(f"{_MODULE}.structlog.contextvars.clear_contextvars"),
            patch(f"{_MODULE}.structlog.contextvars.bind_contextvars"),
        ):
            await middleware(scope, _noop_receive, collecting_send)

        response_start = collecting_send.response_start
        assert response_start is not None
        resp_headers = dict(response_start.get("headers", []))
        assert b"x-request-id" in resp_headers
        assert resp_headers[b"x-request-id"] == existing_id.encode("latin-1")

    async def test_passes_through_non_http_scope(self):
        """Lifespan scope is forwarded to inner app without any modification."""
        from src.middleware.logging_middleware import RequestIDMiddleware

        inner = AsyncMock()
        middleware = RequestIDMiddleware(inner)

        scope = _make_lifespan_scope()

        with (
            patch(f"{_MODULE}.structlog.contextvars.clear_contextvars") as mock_clear,
            patch(f"{_MODULE}.structlog.contextvars.bind_contextvars") as mock_bind,
        ):
            await middleware(scope, _noop_receive, AsyncMock())

        # Inner app called as-is; no contextvars operations
        inner.assert_awaited_once()
        mock_clear.assert_not_called()
        mock_bind.assert_not_called()

    async def test_binds_to_structlog_contextvars(self):
        """structlog.contextvars.bind_contextvars is called with request_id."""
        from src.middleware.logging_middleware import RequestIDMiddleware

        inner = _make_fake_app(200)
        middleware = RequestIDMiddleware(inner)
        scope = _make_http_scope(headers=[])

        with (
            patch(f"{_MODULE}.structlog.contextvars.clear_contextvars"),
            patch(f"{_MODULE}.structlog.contextvars.bind_contextvars") as mock_bind,
        ):
            await middleware(scope, _noop_receive, _CollectingSend())

        mock_bind.assert_called_once()
        assert "request_id" in mock_bind.call_args[1]

    async def test_clears_contextvars_before_binding(self):
        """structlog.contextvars.clear_contextvars is called before bind."""
        from src.middleware.logging_middleware import RequestIDMiddleware

        inner = _make_fake_app(200)
        middleware = RequestIDMiddleware(inner)
        scope = _make_http_scope(headers=[])

        call_order: list[str] = []

        with (
            patch(
                f"{_MODULE}.structlog.contextvars.clear_contextvars",
                side_effect=lambda: call_order.append("clear"),
            ),
            patch(
                f"{_MODULE}.structlog.contextvars.bind_contextvars",
                side_effect=lambda **kw: call_order.append("bind"),
            ),
        ):
            await middleware(scope, _noop_receive, _CollectingSend())

        assert call_order[0] == "clear", "clear must be called before bind"
        assert call_order[1] == "bind"


# ---------------------------------------------------------------------------
# TestAccessLogMiddleware
# ---------------------------------------------------------------------------


class TestAccessLogMiddleware:
    """Tests for AccessLogMiddleware."""

    async def test_passes_through_non_http_scope(self):
        """WebSocket scope passes through to inner app with no logging."""
        from src.middleware.logging_middleware import AccessLogMiddleware

        inner = AsyncMock()
        middleware = AccessLogMiddleware(inner)
        scope = _make_websocket_scope()

        with patch(f"{_MODULE}.access_logger") as mock_logger:
            await middleware(scope, _noop_receive, AsyncMock())

        inner.assert_awaited_once()
        mock_logger.info.assert_not_called()
        mock_logger.warning.assert_not_called()
        mock_logger.error.assert_not_called()

    async def test_skips_health_path(self):
        """Requests to /health are forwarded without any access logging."""
        from src.middleware.logging_middleware import AccessLogMiddleware

        inner = _make_fake_app(200)
        middleware = AccessLogMiddleware(inner)
        scope = _make_http_scope(path="/health")

        with patch(f"{_MODULE}.access_logger") as mock_logger:
            await middleware(scope, _noop_receive, _CollectingSend())

        mock_logger.info.assert_not_called()
        mock_logger.warning.assert_not_called()
        mock_logger.error.assert_not_called()

    async def test_logs_info_for_2xx(self):
        """access_logger.info is called for a 200 response."""
        from src.middleware.logging_middleware import AccessLogMiddleware

        inner = _make_fake_app(200)
        middleware = AccessLogMiddleware(inner)
        scope = _make_http_scope(path="/api/v1/drivers", method="GET")

        with patch(f"{_MODULE}.access_logger") as mock_logger:
            await middleware(scope, _noop_receive, _CollectingSend())

        mock_logger.info.assert_called_once()
        args, kwargs = mock_logger.info.call_args
        assert args[0] == "http_request"
        assert kwargs["status_code"] == 200
        assert kwargs["method"] == "GET"
        assert kwargs["path"] == "/api/v1/drivers"
        mock_logger.warning.assert_not_called()
        mock_logger.error.assert_not_called()

    async def test_logs_warning_for_4xx(self):
        """access_logger.warning is called for a 404 response."""
        from src.middleware.logging_middleware import AccessLogMiddleware

        inner = _make_fake_app(404)
        middleware = AccessLogMiddleware(inner)
        scope = _make_http_scope(path="/api/v1/missing")

        with patch(f"{_MODULE}.access_logger") as mock_logger:
            await middleware(scope, _noop_receive, _CollectingSend())

        mock_logger.warning.assert_called_once()
        _, kwargs = mock_logger.warning.call_args
        assert kwargs["status_code"] == 404
        mock_logger.info.assert_not_called()
        mock_logger.error.assert_not_called()

    async def test_logs_error_for_5xx(self):
        """access_logger.error is called for a 500 response."""
        from src.middleware.logging_middleware import AccessLogMiddleware

        inner = _make_fake_app(500)
        middleware = AccessLogMiddleware(inner)
        scope = _make_http_scope(path="/api/v1/crash")

        with patch(f"{_MODULE}.access_logger") as mock_logger:
            await middleware(scope, _noop_receive, _CollectingSend())

        mock_logger.error.assert_called_once()
        _, kwargs = mock_logger.error.call_args
        assert kwargs["status_code"] == 500
        mock_logger.info.assert_not_called()
        mock_logger.warning.assert_not_called()

    async def test_logs_error_on_exception(self):
        """When inner app raises, status_code defaults to 500, error is logged, exception re-raised."""
        from src.middleware.logging_middleware import AccessLogMiddleware

        exc = RuntimeError("boom")
        inner = _make_raising_app(exc)
        middleware = AccessLogMiddleware(inner)
        scope = _make_http_scope(path="/api/v1/boom")

        with patch(f"{_MODULE}.access_logger") as mock_logger:
            with pytest.raises(RuntimeError, match="boom"):
                await middleware(scope, _noop_receive, _CollectingSend())

        mock_logger.error.assert_called_once()
        _, kwargs = mock_logger.error.call_args
        assert kwargs["status_code"] == 500

    async def test_captures_status_from_response(self):
        """status_code is extracted from the http.response.start message sent by the inner app."""
        from src.middleware.logging_middleware import AccessLogMiddleware

        inner = _make_fake_app(201)
        middleware = AccessLogMiddleware(inner)
        scope = _make_http_scope(path="/api/v1/drivers", method="POST")

        with patch(f"{_MODULE}.access_logger") as mock_logger:
            await middleware(scope, _noop_receive, _CollectingSend())

        mock_logger.info.assert_called_once()
        _, kwargs = mock_logger.info.call_args
        assert kwargs["status_code"] == 201

    async def test_extracts_client_ip_from_scope(self):
        """client_ip is extracted from scope['client']."""
        from src.middleware.logging_middleware import AccessLogMiddleware

        inner = _make_fake_app(200)
        middleware = AccessLogMiddleware(inner)
        scope = _make_http_scope(client=("192.168.5.10", 9999))

        with patch(f"{_MODULE}.access_logger") as mock_logger:
            await middleware(scope, _noop_receive, _CollectingSend())

        _, kwargs = mock_logger.info.call_args
        assert kwargs["client_ip"] == "192.168.5.10"

    async def test_client_ip_unknown_when_no_client(self):
        """client_ip is 'unknown' when scope has no 'client' key."""
        from src.middleware.logging_middleware import AccessLogMiddleware

        inner = _make_fake_app(200)
        middleware = AccessLogMiddleware(inner)
        scope = _make_http_scope(client=None)

        with patch(f"{_MODULE}.access_logger") as mock_logger:
            await middleware(scope, _noop_receive, _CollectingSend())

        _, kwargs = mock_logger.info.call_args
        assert kwargs["client_ip"] == "unknown"


# ---------------------------------------------------------------------------
# Credential redaction
# ---------------------------------------------------------------------------


class TestRedactPath:
    """Several public surfaces authenticate with a token in the URL path.

    That is the intended access-control model — a roadside inspector opening a
    binder has no account to sign into. It does mean the raw path is a live
    credential, so logging it verbatim writes working links into the log store,
    readable by anyone with log access until they expire.
    """

    def test_a_binder_token_is_replaced_but_the_route_survives(self):
        from src.middleware.logging_middleware import redact_path

        assert (
            redact_path(
                "/api/v1/public/binder/0YhKToMinDwtkTD3zP6XJNQSHssrbjhJ/documents/1/files/1"
            )
            == "/api/v1/public/binder/<redacted>/documents/1/files/1"
        )

    def test_binder_sub_surfaces_are_covered(self):
        from src.middleware.logging_middleware import redact_path

        for suffix in ("", "/cover", "/pdf", "/qr.png", "/logo"):
            assert (
                redact_path(f"/api/v1/public/binder/sekret{suffix}")
                == f"/api/v1/public/binder/<redacted>{suffix}"
            )

    def test_an_application_token_is_replaced(self):
        from src.middleware.logging_middleware import redact_path

        assert (
            redact_path("/api/v1/public/apply/sekret/application/employment")
            == "/api/v1/public/apply/<redacted>/application/employment"
        )

    def test_a_signer_token_is_replaced_and_the_agreement_id_is_not(self):
        from src.middleware.logging_middleware import redact_path

        assert (
            redact_path("/api/v1/public/sign/agr-uuid-123/sekret")
            == "/api/v1/public/sign/agr-uuid-123/<redacted>"
        )

    def test_the_package_signing_route_redacts_the_token_not_the_package(self):
        """The longer prefix has to win, or this redacts the wrong segment."""
        from src.middleware.logging_middleware import redact_path

        assert (
            redact_path("/api/v1/public/sign/package/pkg-uuid-9/sekret")
            == "/api/v1/public/sign/package/pkg-uuid-9/<redacted>"
        )

    def test_ordinary_paths_are_untouched(self):
        from src.middleware.logging_middleware import redact_path

        for path in (
            "/api/v1/carriers/3/binder/vehicles/7",
            "/api/v1/drivers",
            "/health",
            "/",
        ):
            assert redact_path(path) == path

    def test_a_truncated_public_path_does_not_blow_up(self):
        from src.middleware.logging_middleware import redact_path

        assert redact_path("/api/v1/public/binder") == "/api/v1/public/binder"
        assert redact_path("/api/v1/public/sign/only-one") == (
            "/api/v1/public/sign/only-one"
        )

    def test_a_trailing_slash_is_preserved(self):
        from src.middleware.logging_middleware import redact_path

        assert (
            redact_path("/api/v1/public/binder/sekret/")
            == "/api/v1/public/binder/<redacted>/"
        )
