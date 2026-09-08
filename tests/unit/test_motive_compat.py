"""Unit tests for the Motive X-API-Key compat shim."""

from __future__ import annotations

from unittest.mock import patch

import httpx
import pytest
from fleetmule_core.integrations.motive.motive_service import (
    MotiveApiError,
    MotiveAuthError,
    MotiveService,
)

from src.services.motive_compat import get_motive_service


@pytest.mark.asyncio
async def test_compat_sends_x_api_key():
    seen: list[httpx.Request] = []

    def handler(request: httpx.Request) -> httpx.Response:
        seen.append(request)
        return httpx.Response(200, json={"ok": True})

    real_client = httpx.AsyncClient

    def factory(*args, **kwargs):
        kwargs["transport"] = httpx.MockTransport(handler)
        return real_client(*args, **kwargs)

    svc = MotiveService()
    with patch(
        "src.services.motive_compat._core_get_motive_service", return_value=svc
    ):
        with patch("src.services.motive_compat.httpx.AsyncClient", factory):
            wrapped = get_motive_service()
            await wrapped._request("KEY-1", "GET", "/v1/users")

    assert seen[0].headers["X-API-Key"] == "KEY-1"
    assert "Authorization" not in seen[0].headers


@pytest.mark.asyncio
async def test_compat_401_is_auth_error():
    def handler(request: httpx.Request) -> httpx.Response:
        return httpx.Response(401, json={"error": "nope"})

    real_client = httpx.AsyncClient

    def factory(*args, **kwargs):
        kwargs["transport"] = httpx.MockTransport(handler)
        return real_client(*args, **kwargs)

    svc = MotiveService()
    with patch(
        "src.services.motive_compat._core_get_motive_service", return_value=svc
    ):
        with patch("src.services.motive_compat.httpx.AsyncClient", factory):
            wrapped = get_motive_service()
            with pytest.raises(MotiveAuthError):
                await wrapped._request("KEY-1", "GET", "/v1/users")


@pytest.mark.asyncio
async def test_compat_500_is_api_error():
    def handler(request: httpx.Request) -> httpx.Response:
        return httpx.Response(500, json={"error": "boom"})

    real_client = httpx.AsyncClient

    def factory(*args, **kwargs):
        kwargs["transport"] = httpx.MockTransport(handler)
        return real_client(*args, **kwargs)

    svc = MotiveService()
    with patch(
        "src.services.motive_compat._core_get_motive_service", return_value=svc
    ):
        with patch("src.services.motive_compat.httpx.AsyncClient", factory):
            wrapped = get_motive_service()
            with pytest.raises(MotiveApiError):
                await wrapped._request("KEY-1", "GET", "/v1/users")
