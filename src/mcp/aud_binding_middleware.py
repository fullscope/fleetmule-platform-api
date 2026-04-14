"""RFC 8707 audience-binding middleware for the MCP sub-app.

Validates the ``aud`` claim on incoming bearer tokens to prevent cross-resource
token replay.  A token issued for resource A cannot be replayed against resource
B because it carries an ``aud`` that does not match B's expected audience.

Three modes (controlled by ``MCP_STRICT_AUD`` setting):

``off``
    Middleware is a no-op.  All requests pass through unchanged.

``log_only``  (DEFAULT)
    Every request emits a ``mcp_aud_observed`` structured log event with the
    token's ``aud`` claim and whether it matches ``MCP_EXPECTED_AUD``.  The
    request is always allowed through.  Use this for the 48-hour observation
    window.

``enforce``
    Requests whose ``aud`` is absent or does not match ``MCP_EXPECTED_AUD``
    are rejected with HTTP 401.  Legacy tokens without an ``aud`` claim are
    also rejected in this mode.

The middleware only peeks at the ``aud`` claim — it does NOT fully verify the
token signature (that is FastMCP's job downstream).  We decode the JWT without
signature verification solely to extract the claim before FastMCP's
``BearerAuthBackend`` runs.  This is safe because:

- A malicious actor cannot forge a valid ``aud`` to pass the downstream
  signature check; they can only lie about ``aud`` in the header/payload.
- In ``enforce`` mode, a token with a forged ``aud`` matching our expected
  audience will still fail FastMCP's signature verification downstream.
- In ``log_only`` mode, the worst case is a missed log — no security boundary
  is bypassed.
"""

from __future__ import annotations

import base64
import json
import struct

import structlog
from starlette.types import ASGIApp, Receive, Scope, Send

logger = structlog.get_logger(__name__)


def _decode_jwt_payload_unverified(token: str) -> dict | None:
    """Decode a JWT payload without signature verification.

    Returns the decoded claims dict, or None if the token is not a
    well-formed JWT.  Never raises — caller gets None on any error.
    """
    try:
        parts = token.split(".")
        if len(parts) != 3:
            return None
        # JWT uses URL-safe base64 without padding — add it back.
        payload_b64 = parts[1]
        padding = 4 - len(payload_b64) % 4
        if padding != 4:
            payload_b64 += "=" * padding
        decoded = base64.urlsafe_b64decode(payload_b64)
        return json.loads(decoded)
    except (ValueError, KeyError, struct.error, json.JSONDecodeError, Exception):
        return None


def _send_401(send: Send):
    """Coroutine that sends a minimal HTTP 401 response."""

    async def _inner():
        body = (
            b'{"error":"invalid_token","error_description":"Token audience mismatch"}'
        )
        await send(
            {
                "type": "http.response.start",
                "status": 401,
                "headers": [
                    (b"content-type", b"application/json"),
                    (b"content-length", str(len(body)).encode()),
                    (b"www-authenticate", b'Bearer error="invalid_token"'),
                ],
            }
        )
        await send({"type": "http.response.body", "body": body})

    return _inner()


class AudBindingMiddleware:
    """ASGI middleware that enforces RFC 8707 audience binding on MCP tokens.

    Wrap the MCP ASGI app with this middleware **before** mounting it::

        from src.mcp.aud_binding_middleware import AudBindingMiddleware

        _mcp_http_app_with_aud = AudBindingMiddleware(
            _mcp_http_app_with_bot_auth,
            mode=settings.MCP_STRICT_AUD,
            expected_aud=settings.MCP_EXPECTED_AUD,
        )
        app.mount(settings.MCP_PATH, _mcp_http_app_with_aud)

    Args:
        app: The inner ASGI application (MCP HTTP app).
        mode: One of ``"off"``, ``"log_only"``, ``"enforce"``.
        expected_aud: The audience value tokens must carry.  When ``None`` in
            ``log_only`` mode, every token is logged with ``expected=None``.
            When ``None`` in ``enforce`` mode, ALL tokens are rejected
            (fail-closed — configure ``MCP_EXPECTED_AUD`` before enforcing).
    """

    def __init__(
        self,
        app: ASGIApp,
        mode: str = "log_only",
        expected_aud: str | None = None,
    ) -> None:
        self._app = app
        self._mode = mode
        self._expected_aud = expected_aud

    async def __call__(self, scope: Scope, receive: Receive, send: Send) -> None:
        if scope["type"] != "http" or self._mode == "off":
            await self._app(scope, receive, send)
            return

        headers: dict[bytes, bytes] = dict(scope.get("headers", []))
        auth_header = headers.get(b"authorization", b"").decode("latin-1")

        if not auth_header.lower().startswith("bearer "):
            # No bearer token present — pass through (FastMCP will reject it if
            # auth is required).
            await self._app(scope, receive, send)
            return

        raw_token = auth_header[len("bearer ") :].strip()
        claims = _decode_jwt_payload_unverified(raw_token)

        observed_aud: str | None = None
        if claims is not None:
            aud_val = claims.get("aud")
            # JWT ``aud`` may be a string or list[str] per RFC 7519.
            if isinstance(aud_val, list):
                observed_aud = aud_val[0] if aud_val else None
            elif isinstance(aud_val, str):
                observed_aud = aud_val

        aud_matches = (
            observed_aud is not None
            and self._expected_aud is not None
            and observed_aud == self._expected_aud
        )

        # Determine user_id for structured log context (best-effort).
        user_id: str | None = None
        if claims is not None:
            user_id = claims.get("sub") or claims.get("client_id")

        if self._mode == "log_only":
            logger.info(
                "mcp_aud_observed",
                observed_aud=observed_aud,
                expected_aud=self._expected_aud,
                aud_match=aud_matches,
                user_id=user_id,
            )
            await self._app(scope, receive, send)
            return

        # enforce mode
        if not aud_matches:
            logger.warning(
                "mcp.aud.mismatch",
                expected=self._expected_aud,
                got=observed_aud,
                user_id=user_id,
            )
            await _send_401(send)
            return

        await self._app(scope, receive, send)
