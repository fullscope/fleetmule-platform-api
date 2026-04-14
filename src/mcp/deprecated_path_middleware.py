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

- Three RFC 8594 headers are injected onto the outgoing response (HTTP only):

  * ``Deprecation: true``
  * ``Link: </mcp>; rel="successor-version"`` (path taken from ``canonical_path``)
  * ``Sunset: <date>`` (RFC 1123 format, configured via
    ``settings.MCP_DEPRECATED_SUNSET_DATE``)

  These headers are appended in a ``send`` wrapper that intercepts only the
  ``http.response.start`` event — the response body is never touched.

- The request is **not** blocked, redirected, or modified in any way.  Claude
  Desktop and Cursor may not follow HTTP 308 redirects on SSE streams, so a
  transparent pass-through is the safest migration strategy.

- Non-HTTP scopes (WebSocket, lifespan) are forwarded unchanged without any
  logging or header injection — the middleware must remain transparent for the
  FastMCP lifespan handshake.

Usage in main.py
----------------
::

    from src.mcp.deprecated_path_middleware import DeprecatedPathMiddleware

    if settings.MCP_DEPRECATED_PATH and settings.MCP_DEPRECATED_PATH != settings.MCP_PATH:
        _deprecated_mcp_app = DeprecatedPathMiddleware(
            _mcp_http_app_with_rate_limit,
            canonical_path=settings.MCP_PATH,
            sunset_date=settings.MCP_DEPRECATED_SUNSET_DATE,
        )
        app.mount(settings.MCP_DEPRECATED_PATH, _deprecated_mcp_app)
"""

from __future__ import annotations

from typing import Any

import structlog

logger = structlog.get_logger(__name__)

# Default sunset date used when no value is supplied at construction time.
# RFC 1123 format as required by RFC 8594 §3.
_DEFAULT_SUNSET_DATE = "Wed, 01 Jul 2026 00:00:00 GMT"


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
    """ASGI middleware that logs a deprecation warning on every HTTP request
    and injects RFC 8594 ``Deprecation``, ``Sunset``, and ``Link`` headers.

    Parameters
    ----------
    app:
        The inner ASGI application (the MCP app with its full middleware stack).
    canonical_path:
        The new canonical MCP mount path — included in every log event and in
        the ``Link`` header so that clients know where to migrate.
    sunset_date:
        RFC 1123 date string for the ``Sunset`` header.  Defaults to
        ``"Wed, 01 Jul 2026 00:00:00 GMT"``.  Override via
        ``settings.MCP_DEPRECATED_SUNSET_DATE``.
    """

    def __init__(
        self,
        app: Any,
        *,
        canonical_path: str,
        sunset_date: str = _DEFAULT_SUNSET_DATE,
    ) -> None:
        self._app = app
        self._canonical_path = canonical_path
        self._sunset_date = sunset_date

        # Pre-compute the three RFC 8594 header tuples so they are not rebuilt
        # on every request.
        link_value = f'<{canonical_path}>; rel="successor-version"'
        self._deprecation_headers: list[tuple[bytes, bytes]] = [
            (b"deprecation", b"true"),
            (b"link", link_value.encode("latin-1")),
            (b"sunset", sunset_date.encode("latin-1")),
        ]

    async def __call__(
        self, scope: dict[str, Any], receive: Any, send: Any
    ) -> None:
        # Only log / inject headers for HTTP requests.
        # Forward WebSocket / lifespan unchanged.
        if scope["type"] != "http":
            await self._app(scope, receive, send)
            return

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

        # Wrap ``send`` so that RFC 8594 headers are appended to the
        # ``http.response.start`` event before it reaches the client.
        # The body events are forwarded verbatim.
        deprecation_headers = self._deprecation_headers

        async def _send_with_deprecation_headers(event: dict[str, Any]) -> None:
            if event.get("type") == "http.response.start":
                existing = list(event.get("headers", []))
                event = {**event, "headers": existing + deprecation_headers}
            await send(event)

        await self._app(scope, receive, _send_with_deprecation_headers)
