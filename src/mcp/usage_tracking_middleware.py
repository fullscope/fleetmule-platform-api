"""ASGI middleware capturing MCP failures that never reach the tool call.

The in-band ``ToolCallLoggingMiddleware`` records ``success`` and
``tool_error`` outcomes with tool-name context; but requests rejected by
earlier layers (rate-limit, origin, aud, bot-auth, session-binding, or
FastMCP's bearer auth) get a 401 / 403 / 429 straight from the failing
layer and never reach the tool call.  This wrapper sits at the outermost
MCP layer, observes the response status, and records a row for non-2xx
responses.  The in-band middleware sets ``scope["mcp_usage_written"]`` to
dedupe.

Trust boundary: this layer runs before signature verification.  The
``sub`` / ``email`` / ``surface`` / ``iss`` from the peeked JWT are
unverified; an attacker could forge them.  Rows written here therefore
never populate ``user_id``, always record ``caller_type="anonymous"``,
and write ``surface`` / ``iss`` as NULL.  Peeked values go under
``metadata_["unverified_*"]`` so ``recent`` can surface them for
debugging without them being mistaken for verified attribution.
"""

from __future__ import annotations

import time
from typing import Any

from src.mcp._identity import (
    MCP_USAGE_WRITTEN_FLAG,
    get_client_ip,
    get_origin,
    get_reject_reason,
    get_session_id,
    peek_bearer_claims,
)
from src.mcp.usage_persistence import Mode, outcome_from_status, record_usage


class MCPUsageTrackingMiddleware:
    """Persist a row for every non-2xx MCP response the in-band layer misses."""

    def __init__(self, app: Any, *, mode: Mode = "log_only") -> None:
        self._app = app
        self._mode = mode

    async def __call__(self, scope: dict[str, Any], receive: Any, send: Any) -> None:
        if scope["type"] != "http" or self._mode == "off":
            await self._app(scope, receive, send)
            return

        started = False
        status_code = 500
        response_headers: list[tuple[bytes, bytes]] = []

        async def send_wrapper(message: dict[str, Any]) -> None:
            nonlocal started, status_code, response_headers
            if message["type"] == "http.response.start":
                started = True
                status_code = message["status"]
                response_headers = list(message.get("headers", []) or [])
            await send(message)

        start = time.perf_counter()
        try:
            await self._app(scope, receive, send_wrapper)
        finally:
            # ``started=False`` means the inner app raised before responding.
            # Starlette will translate that to a 500 downstream; track it as
            # such rather than silently dropping the event.  Bare ``return``
            # in ``finally`` would swallow that exception (B012), so gate the
            # write on conditions instead of early-returning.
            in_band_wrote = scope.get(MCP_USAGE_WRITTEN_FLAG, False)
            is_success_chatter = started and 200 <= status_code < 300
            if not in_band_wrote and not is_success_chatter:
                reject_reason = get_reject_reason(response_headers)
                record_usage(
                    mode=self._mode,
                    user_id=None,
                    caller_type="anonymous",
                    surface=None,
                    iss=None,
                    tool_name=None,
                    outcome=outcome_from_status(status_code, reject_reason),
                    http_status=status_code,
                    ip=get_client_ip(scope),
                    origin=get_origin(scope),
                    duration_ms=round((time.perf_counter() - start) * 1000),
                    metadata=_build_metadata(scope, reject_reason) or None,
                )


def _build_metadata(scope: dict[str, Any], reject_reason: str | None) -> dict[str, Any]:
    """Assemble the ``metadata_`` payload for an outer-layer row.

    Trustworthy fields (``jti``, ``session_id``, ``reject_reason`` — the
    last set by an in-process middleware) are written under their natural
    names; everything peeked from the unverified JWT is prefixed
    ``unverified_`` so callers cannot mistake it for a verified claim.
    """
    claims = peek_bearer_claims(scope) or {}
    metadata: dict[str, Any] = {}

    if (jti := claims.get("jti")) is not None:
        metadata["jti"] = str(jti)
    if reject_reason:
        metadata["reject_reason"] = reject_reason
    if (sub := claims.get("sub")) is not None:
        metadata["unverified_sub"] = str(sub)
    if email := claims.get("email"):
        metadata["unverified_email"] = str(email)
    if isinstance(surface := claims.get("surface"), str):
        metadata["unverified_surface"] = surface
    if isinstance(iss := claims.get("iss"), str):
        metadata["unverified_iss"] = iss
    if session_id := get_session_id(scope):
        metadata["session_id"] = session_id

    return metadata
