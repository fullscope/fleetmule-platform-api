"""Unit tests for RBACCacheMiddleware."""

from __future__ import annotations

from unittest.mock import AsyncMock, patch

import pytest

from src.middleware.rbac_cache import RBACCacheMiddleware

_MODULE = "src.middleware.rbac_cache"


class TestRBACCacheMiddleware:
    """Tests for RBACCacheMiddleware ASGI lifecycle."""

    @pytest.mark.asyncio
    async def test_clears_cache_before_and_after_http_request(self):
        """HTTP scope: clear_request_cache called twice (before + after)."""
        inner_app = AsyncMock()
        mw = RBACCacheMiddleware(inner_app)
        scope = {"type": "http"}

        with patch(f"{_MODULE}.clear_request_cache") as mock_clear:
            await mw(scope, AsyncMock(), AsyncMock())

        assert mock_clear.call_count == 2

    @pytest.mark.asyncio
    async def test_clears_cache_before_and_after_websocket(self):
        """WebSocket scope: clear_request_cache called twice."""
        inner_app = AsyncMock()
        mw = RBACCacheMiddleware(inner_app)
        scope = {"type": "websocket"}

        with patch(f"{_MODULE}.clear_request_cache") as mock_clear:
            await mw(scope, AsyncMock(), AsyncMock())

        assert mock_clear.call_count == 2

    @pytest.mark.asyncio
    async def test_passes_through_lifespan_without_clearing(self):
        """Lifespan scope: no cache clearing, passthrough only."""
        inner_app = AsyncMock()
        mw = RBACCacheMiddleware(inner_app)
        scope = {"type": "lifespan"}
        receive = AsyncMock()
        send = AsyncMock()

        with patch(f"{_MODULE}.clear_request_cache") as mock_clear:
            await mw(scope, receive, send)

        mock_clear.assert_not_called()
        inner_app.assert_called_once_with(scope, receive, send)

    @pytest.mark.asyncio
    async def test_clears_cache_even_on_exception(self):
        """If inner app raises, cache is still cleared in finally block."""
        inner_app = AsyncMock(side_effect=RuntimeError("app crashed"))
        mw = RBACCacheMiddleware(inner_app)
        scope = {"type": "http"}

        with patch(f"{_MODULE}.clear_request_cache") as mock_clear:
            with pytest.raises(RuntimeError, match="app crashed"):
                await mw(scope, AsyncMock(), AsyncMock())

        # Still cleared twice: once before, once in finally
        assert mock_clear.call_count == 2

    @pytest.mark.asyncio
    async def test_calls_inner_app_with_correct_args(self):
        """Middleware passes scope, receive, send to the inner app."""
        inner_app = AsyncMock()
        mw = RBACCacheMiddleware(inner_app)
        scope = {"type": "http"}
        receive = AsyncMock()
        send = AsyncMock()

        with patch(f"{_MODULE}.clear_request_cache"):
            await mw(scope, receive, send)

        inner_app.assert_called_once_with(scope, receive, send)

    @pytest.mark.asyncio
    async def test_clear_called_before_app(self):
        """First clear happens before inner app is called."""
        call_order = []

        async def tracking_app(scope, receive, send):
            call_order.append("app")

        mw = RBACCacheMiddleware(tracking_app)
        scope = {"type": "http"}

        with patch(f"{_MODULE}.clear_request_cache") as mock_clear:
            mock_clear.side_effect = lambda: call_order.append("clear")
            await mw(scope, AsyncMock(), AsyncMock())

        assert call_order == ["clear", "app", "clear"]
