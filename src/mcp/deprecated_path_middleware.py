"""ASGI middleware that logs a structured deprecation warning for the old
obscured MCP path (``/mcp-9f7b2c4e1a3d``).

Background
----------
Prior to P5.8 the MCP sub-app was mounted at an obscured path as a
security-through-obscurity measure.  The canonical path is now ``/mcp``.
During the one-release deprecation window the old path is kept alive via this
middleware so that stale clients (Claude Desktop configs, Cursor settings) can
continue to connect while being identified in logs for migration tracking.

Behaviour
---------
- On every HTTP request arriving at the deprecated path, a WARNING log event
  ``mcp.deprecated_path.hit`` is emitted with the following fields:

  * ``path``           — the request path as seen by this middleware.
  * ``canonical_path`` — the new canonical MCP path (e.g. ``/mcp``).
  * ``user_agent``     — the ``User-Agent`` header value (or ``None``).
  * ``client_ip``      — the best-effort client IP (``X-Forwarded-For`` first,
                         then the raw ASGI ``client`` tuple).

- The request is **not** blocked, redirected, or modified in any way.  Claude
  Desktop and Cursor may not follow HTTP 308 redirects on SSE streams, so a
  transparent pass-through is the safest migration strategy.

- Non-HTTP scopes (WebSocket, lifespan) are forwarded unchanged without any
  logging — the middleware must remain transparent for the FastMCP lifespan
  handshake.

Usage in main.py
----------------
::

    from src.mcp.deprecated_path_middleware import DeprecatedPathMiddleware

    if settings.MCP_DEPRECATED_PATH and settings.MCP_DEPRECATED_PATH != settings.MCP_PATH:
        _deprecated_mcp_app = DeprecatedPathMiddleware(
            _mcp_http_app_with_rate_limit,
            canonical_path=settings.MCP_PATH,
        )
        app.mount(settings.MCP_DEPRECATED_PATH, _deprecated_mcp_app)
"""

from __future__ import annotations

from typing import Any

import structlog

logger = structlog.get_logger(__name__)


def _get_header(scope: dict[str, Any], name: bytes) -> str | None:
    """Return the first matching header value (case-insensitive on ``name``)."""
    name_lower = name.lower()
    for key, value in scope.get("headers", []):
        if key.lower() == name_lower:
            return value.decode("latin-1")
    return None


def _get_client_ip(scope: dict[str, Any]) -> str:
    """Extract the best-effort client IP from an ASGI scope.

    Tries ``X-Forwarded-For`` first (set by ProxyHeadersMiddleware in prod),
    then falls back to the raw ``client`` tuple in the ASGI scope.
    """
    xff = _get_header(scope, b"x-forwarded-for")
    if xff:
        return xff.split(",")[0].strip()
    client = scope.get("client")
    if client and isinstance(client, (list, tuple)) and len(client) >= 1:
        return str(client[0])
    return "unknown"


class DeprecatedPathMiddleware:
    """ASGI middleware that logs a deprecation warning on every HTTP request.

    Parameters
    ----------
    app:
        The inner ASGI application (the MCP app with its full middleware stack).
    canonical_path:
        The new canonical MCP mount path — included in every log event so that
        ops teams and individual client owners know where to migrate.
    """

    def __init__(self, app: Any, *, canonical_path: str) -> None:
        self._app = app
        self._canonical_path = canonical_path

    async def __call__(
        self, scope: dict[str, Any], receive: Any, send: Any
    ) -> None:
        # Only log for HTTP requests — forward WebSocket / lifespan unchanged.
        if scope["type"] == "http":
            path = scope.get("path", "")
            user_agent = _get_header(scope, b"user-agent")
            client_ip = _get_client_ip(scope)

            logger.warning(
                "mcp.deprecated_path.hit",
                path=path,
                canonical_path=self._canonical_path,
                user_agent=user_agent,
                client_ip=client_ip,
            )

        await self._app(scope, receive, send)
