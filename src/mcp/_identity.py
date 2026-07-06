"""Shared identity + scope helpers for MCP middlewares.

Every value returned here is *unverified* — no signature check, no expiry,
no audience.  Safe to use for rate-limit keying, tracking buckets, and
observability; NEVER for authorisation.  Two verification paths live
downstream:

- **OAuth (Claude Desktop)** — ``BearerAuthBackend`` verifies the same
  bytes we peeked.
- **Bot API key** — ``BotApiKeyAuthMiddleware`` mints a synthetic JWT and
  replaces the ``Authorization`` header before ``BotTokenVerifier`` runs.
  The peeked and verified bytes are different strings; the ``sub``,
  ``email``, ``surface``, ``iss`` we saw came from the incoming bearer,
  not from what got verified.  Writing any peeked value into a durable
  attribution (e.g. ``user_id``) is unsafe.
"""

from __future__ import annotations

import base64
import json
from typing import Any

import structlog
from starlette.requests import Request

logger = structlog.get_logger(__name__)


# Response header set by ``MCPOriginMiddleware`` on origin 403s and read by
# ``MCPUsageTrackingMiddleware`` to tell origin rejections apart from other
# 403 sources (aud, jti_replay, rbac).  Shared constant so producer and
# consumer cannot drift.
MCP_REJECT_REASON_HEADER = b"x-mcp-reject-reason"
MCP_REJECT_REASON_ORIGIN = "origin"

# ASGI scope flag written by the in-band ``ToolCallLoggingMiddleware`` and
# honoured by the outer ``MCPUsageTrackingMiddleware`` to avoid double-
# counting the same request.
MCP_USAGE_WRITTEN_FLAG = "mcp_usage_written"


def peek_bearer_claims(scope: dict[str, Any]) -> dict[str, Any] | None:
    """Decode a Bearer JWT payload without signature verification.

    Returns ``None`` for a missing / malformed / non-object payload.
    """
    auth_value: str | None = None
    for name, value in scope.get("headers", []):
        if name.lower() == b"authorization":
            auth_value = value.decode("latin-1")
            break

    if not auth_value or not auth_value.startswith("Bearer "):
        return None

    raw_token = auth_value[len("Bearer ") :]
    try:
        parts = raw_token.split(".")
        if len(parts) != 3:
            return None
        payload_b64 = parts[1] + "=" * (-len(parts[1]) % 4)
        claims = json.loads(base64.urlsafe_b64decode(payload_b64))
        return claims if isinstance(claims, dict) else None
    except Exception:
        logger.debug("mcp_identity_peek_failed", exc_info=True)
        return None


def get_client_ip(scope: dict[str, Any]) -> str | None:
    """Best-effort client IP from an ASGI HTTP scope.

    Prefers ``X-Forwarded-For`` (set by ``ProxyHeadersMiddleware``) over
    the raw ASGI ``client`` tuple.  ``None`` when neither is present —
    keeps the ``ip`` column semantically clean (NULL = "no data") rather
    than storing a magic ``"unknown"`` string.
    """
    for name, value in scope.get("headers", []):
        if name.lower() == b"x-forwarded-for":
            first_ip = value.decode("latin-1").split(",")[0].strip()
            if first_ip:
                return first_ip

    client = scope.get("client")
    if client and isinstance(client, (list, tuple)) and len(client) >= 1:
        return str(client[0])

    return None


def get_origin(scope: dict[str, Any]) -> str | None:
    for name, value in scope.get("headers", []):
        if name.lower() == b"origin":
            return value.decode("latin-1")
    return None


def get_session_id(scope: dict[str, Any]) -> str | None:
    for name, value in scope.get("headers", []):
        if name.lower() == b"mcp-session-id":
            return value.decode("latin-1")
    return None


def get_reject_reason(response_headers: list[tuple[bytes, bytes]]) -> str | None:
    for name, value in response_headers:
        if name.lower() == MCP_REJECT_REASON_HEADER:
            return value.decode("latin-1")
    return None


def get_mcp_http_scope() -> dict[str, Any] | None:
    """Return the ASGI scope of the current MCP HTTP request, or ``None``.

    FastMCP's ``get_http_request()`` wraps the same mutable ``scope`` dict
    that outer ASGI middlewares see, so a flag written on it here is
    visible upstream.  Returns ``None`` outside an HTTP context (stdio
    transport, unit tests).
    """
    try:
        from fastmcp.server.dependencies import get_http_request  # noqa: PLC0415

        request: Request | None = get_http_request()
    except Exception:
        return None
    if request is None:
        return None
    return getattr(request, "scope", None)
