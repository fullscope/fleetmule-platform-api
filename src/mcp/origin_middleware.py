"""ASGI middleware for MCP ``Origin`` header validation (P5.2).

Protects the MCP sub-app against DNS-rebinding / browser-based CSRF by
inspecting the HTTP ``Origin`` header on every request.

Three operating modes controlled by ``MCP_VALIDATE_ORIGIN``:

``off``
    Middleware is a transparent pass-through — no logging, no blocking.
    Use this if you want to disable origin checking entirely.

``log_only``  *(default)*
    Every request is allowed through, but a structured log event
    ``mcp.origin.observed`` is emitted carrying the raw origin value and a
    boolean ``in_allowlist`` flag.  Run in this mode for a 48-hour
    observation window to collect the actual Origin strings sent by Claude
    Desktop and Cursor before flipping to ``enforce``.

``enforce``
    Requests whose ``Origin`` header is absent *or* whose value is not in
    ``MCP_ORIGIN_ALLOWLIST`` are rejected with ``403 Forbidden``.
    An allowlist that is still empty acts as fail-closed: all origins are
    blocked, which forces an explicit decision before any external client
    can reach the MCP surface.

Usage in main.py::

    from src.mcp.origin_middleware import MCPOriginMiddleware

    _mcp_http_app_with_origin = MCPOriginMiddleware(
        _mcp_http_app_with_bot_auth,
        mode=settings.MCP_VALIDATE_ORIGIN,
        allowlist=settings.MCP_ORIGIN_ALLOWLIST,
    )
    app.mount(settings.MCP_PATH, _mcp_http_app_with_origin)
"""

from __future__ import annotations

import json
from typing import Any, Literal

import structlog

from src.mcp._identity import (
    MCP_REJECT_REASON_HEADER,
    MCP_REJECT_REASON_ORIGIN,
    get_origin,
)

logger = structlog.get_logger(__name__)


async def _send_403(send: Any, detail: str) -> None:
    """Emit a minimal ``403 Forbidden`` ASGI response.

    The ``X-MCP-Reject-Reason: origin`` header lets outer middlewares (e.g.
    ``MCPUsageTrackingMiddleware``) distinguish an origin-rejection 403
    from other 403 sources (audience binding, JTI replay, RBAC).
    """
    body = json.dumps({"detail": detail}).encode()
    await send(
        {
            "type": "http.response.start",
            "status": 403,
            "headers": [
                (b"content-type", b"application/json"),
                (b"content-length", str(len(body)).encode()),
                # latin-1 per ASGI spec (RFC 7230 §3.2.4).  ``origin`` is
                # ASCII-only so latin-1 == UTF-8, but future reject-reason
                # values may not be — keep the encoding explicit.
                (MCP_REJECT_REASON_HEADER, MCP_REJECT_REASON_ORIGIN.encode("latin-1")),
            ],
        }
    )
    await send({"type": "http.response.body", "body": body, "more_body": False})


class MCPOriginMiddleware:
    """ASGI middleware that validates (or observes) the HTTP ``Origin`` header.

    Parameters
    ----------
    app:
        The wrapped ASGI application.
    mode:
        ``"off"`` | ``"log_only"`` | ``"enforce"`` — controls behaviour.
    allowlist:
        Sequence of permitted origin strings, e.g.
        ``["https://claude.ai", "https://cursor.sh"]``.
        Ignored when ``mode`` is ``"off"``.
    """

    def __init__(
        self,
        app: Any,
        *,
        mode: Literal["off", "log_only", "enforce"] = "log_only",
        allowlist: list[str] | None = None,
    ) -> None:
        self._app = app
        self._mode = mode
        self._allowlist: frozenset[str] = frozenset(allowlist or [])

    async def __call__(self, scope: dict[str, Any], receive: Any, send: Any) -> None:
        # Only inspect HTTP requests — pass WebSocket / lifespan scopes through.
        if scope["type"] != "http" or self._mode == "off":
            await self._app(scope, receive, send)
            return

        origin = get_origin(scope)
        in_allowlist = origin in self._allowlist if origin is not None else False

        if self._mode == "log_only":
            logger.info(
                "mcp.origin.observed",
                origin=origin,
                in_allowlist=in_allowlist,
            )
            await self._app(scope, receive, send)
            return

        # enforce mode
        if origin is None:
            logger.warning(
                "mcp.origin.blocked",
                origin=None,
                reason="missing_origin",
            )
            await _send_403(send, "Missing Origin header")
            return

        if not in_allowlist:
            logger.warning(
                "mcp.origin.blocked",
                origin=origin,
                reason="origin_not_in_allowlist",
            )
            await _send_403(send, f"Origin not permitted: {origin}")
            return

        logger.info(
            "mcp.origin.observed",
            origin=origin,
            in_allowlist=True,
        )
        await self._app(scope, receive, send)
