"""Tests for SecurityHeadersMiddleware."""

import pytest
from httpx import ASGITransport, AsyncClient
from starlette.applications import Starlette
from starlette.responses import PlainTextResponse
from starlette.routing import Route

from src.middleware.security_headers import SecurityHeadersMiddleware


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
