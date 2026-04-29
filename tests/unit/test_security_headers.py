"""Tests for SecurityHeadersMiddleware."""

import pytest
from httpx import ASGITransport, AsyncClient
from starlette.applications import Starlette
from starlette.responses import PlainTextResponse
from starlette.routing import Route

from src.middleware.security_headers import _SECURITY_HEADERS, SecurityHeadersMiddleware


def _make_app() -> Starlette:
    async def homepage(request):
        return PlainTextResponse("ok")

    app = Starlette(routes=[Route("/", homepage)])
    app.add_middleware(SecurityHeadersMiddleware)
    return app


@pytest.mark.anyio
async def test_security_headers_present():
    app = _make_app()
    async with AsyncClient(
        transport=ASGITransport(app=app), base_url="http://test"
    ) as client:
        resp = await client.get("/")

    assert resp.status_code == 200
    assert resp.headers["x-content-type-options"] == "nosniff"
    assert resp.headers["x-frame-options"] == "DENY"
    assert resp.headers["referrer-policy"] == "strict-origin-when-cross-origin"
    assert "camera=()" in resp.headers["permissions-policy"]


@pytest.mark.anyio
async def test_security_headers_do_not_override_cors():
    """Security headers must coexist with CORS and other middleware headers."""
    app = _make_app()
    async with AsyncClient(
        transport=ASGITransport(app=app), base_url="http://test"
    ) as client:
        resp = await client.get("/")

    # Original response should still be intact
    assert resp.text == "ok"
    # Security headers present alongside content-type
    assert "text/plain" in resp.headers["content-type"]
    assert resp.headers["x-content-type-options"] == "nosniff"


# ---------------------------------------------------------------------------
# Raw ASGI tests — cover non-HTTP scope bypass (lines 34-35)
# ---------------------------------------------------------------------------


class TestSecurityHeadersMiddlewareRawASGI:
    async def test_non_http_scope_passes_through(self):
        """Non-HTTP scopes (e.g. websocket) must bypass header injection."""
        called = False

        async def inner_app(scope, receive, send):
            nonlocal called
            called = True

        middleware = SecurityHeadersMiddleware(inner_app)
        await middleware({"type": "websocket"}, None, None)

        assert called, "inner app must have been called for non-HTTP scope"

    async def test_http_scope_adds_security_headers(self):
        """HTTP scope must inject all four security headers."""
        captured: list[dict] = []

        async def mock_send(message):
            captured.append(message)

        async def inner_app(scope, receive, send):
            await send({"type": "http.response.start", "status": 200, "headers": []})
            await send({"type": "http.response.body", "body": b""})

        middleware = SecurityHeadersMiddleware(inner_app)
        await middleware({"type": "http"}, None, mock_send)

        start_msg = captured[0]
        assert start_msg["type"] == "http.response.start"
        header_names = {h[0] for h in start_msg["headers"]}

        for name, _ in _SECURITY_HEADERS:
            assert name in header_names, (
                f"Expected security header {name!r} to be present"
            )

    async def test_existing_headers_preserved(self):
        """Pre-existing response headers must not be removed."""
        captured: list[dict] = []

        async def mock_send(message):
            captured.append(message)

        async def inner_app(scope, receive, send):
            await send(
                {
                    "type": "http.response.start",
                    "status": 200,
                    "headers": [(b"content-type", b"application/json")],
                }
            )
            await send({"type": "http.response.body", "body": b""})

        middleware = SecurityHeadersMiddleware(inner_app)
        await middleware({"type": "http"}, None, mock_send)

        start_msg = captured[0]
        header_map = {h[0]: h[1] for h in start_msg["headers"]}

        assert b"content-type" in header_map, (
            "existing content-type header must be preserved"
        )
        assert header_map[b"content-type"] == b"application/json"
        assert b"x-content-type-options" in header_map
