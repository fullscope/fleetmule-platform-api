import time
from typing import Any

import mcp.types as mt
import structlog
from fastmcp.server.dependencies import get_access_token
from fastmcp.server.middleware import CallNext, Middleware, MiddlewareContext
from fastmcp.tools.tool import ToolResult

from src.mcp._identity import (
    MCP_USAGE_WRITTEN_FLAG,
    get_client_ip,
    get_mcp_http_scope,
    get_origin,
)
from src.mcp.file_bridge import redact_inline_content
from src.mcp.usage_persistence import (
    Mode,
    Outcome,
    caller_type_from_surface,
    parse_user_id,
    record_usage,
)

logger = structlog.get_logger(__name__)

SENSITIVE_KEYS = {
    "password",
    "token",
    "secret",
    "api_key",
    "auth",
    "key",
    "credential",
    # A tool taking an SSN (update_driver, update_candidate_application,
    # the AccuSource order forms) must not put it in the log line.
    "ssn",
}


class ToolCallLoggingMiddleware(Middleware):
    """Log MCP tool calls and persist an ``mcp_tool_usage`` row (issue #308).

    Runs inside FastMCP's tool dispatcher, so:
      - identity comes from ``get_access_token()`` — the token FastMCP's
        auth backend already verified; ``user_id`` on rows written here is
        trustworthy.
      - ``http_status`` is hard-coded to ``200``: Streamable HTTP wraps
        both success and tool-side errors in a 200 with a JSON-RPC body,
        and this layer cannot observe the outgoing HTTP status.  The
        ``outcome`` column carries the actual result.
      - ``scope[MCP_USAGE_WRITTEN_FLAG]`` is set so the outermost
        ``MCPUsageTrackingMiddleware`` skips this request.  Safe because
        FastMCP's ``RequestContextMiddleware`` wraps the *same* ASGI scope
        dict, so the write propagates upstream — otherwise a tool
        exception FastMCP fails to catch (rare; escapes as HTTP 500) would
        be double-counted.
    """

    def __init__(self, *, mode: Mode = "log_only") -> None:
        super().__init__()
        self._mode = mode

    def _sanitize(self, args: dict[str, Any]) -> dict[str, Any]:
        return {
            k: "[REDACTED]"
            if any(s in k.lower() for s in SENSITIVE_KEYS)
            else redact_inline_content(v)
            for k, v in args.items()
        }

    async def on_call_tool(
        self,
        context: MiddlewareContext[mt.CallToolRequestParams],
        call_next: CallNext[mt.CallToolRequestParams, ToolResult],
    ) -> ToolResult:
        tool_name = context.message.name
        safe_args = self._sanitize(context.message.arguments or {})
        claims = _peek_verified_claims()
        scope = get_mcp_http_scope()
        ip = get_client_ip(scope) if scope is not None else None
        origin = get_origin(scope) if scope is not None else None

        start = time.perf_counter()
        outcome: Outcome = "success"
        exc: Exception | None = None
        try:
            result = await call_next(context)
        except Exception as e:
            outcome, exc = "tool_error", e
            raise
        finally:
            self._log_and_track(
                tool_name=tool_name,
                safe_args=safe_args,
                claims=claims,
                ip=ip,
                origin=origin,
                scope=scope,
                duration_ms=round((time.perf_counter() - start) * 1000, 2),
                outcome=outcome,
                exc=exc,
            )
        return result

    def _log_and_track(
        self,
        *,
        tool_name: str,
        safe_args: dict[str, Any],
        claims: dict[str, Any],
        ip: str | None,
        origin: str | None,
        scope: dict[str, Any] | None,
        duration_ms: float,
        outcome: Outcome,
        exc: Exception | None,
    ) -> None:
        user_sub = claims.get("sub")
        user_email = claims.get("email")
        surface = _str_claim(claims, "surface")
        iss = _str_claim(claims, "iss")
        jti = claims.get("jti")

        log_kwargs: dict[str, Any] = {
            "tool": tool_name,
            "arguments": safe_args,
            "user_email": user_email,
            "user_sub": user_sub,
            "surface": surface,
            "jti": jti,
            "duration_ms": duration_ms,
        }
        if exc is None:
            logger.info("mcp_tool_call", status="success", **log_kwargs)
        else:
            logger.error(
                "mcp_tool_call",
                status="error",
                error=str(exc),
                error_type=type(exc).__name__,
                **log_kwargs,
            )

        if scope is not None:
            scope[MCP_USAGE_WRITTEN_FLAG] = True

        user_id = parse_user_id(user_sub)

        metadata: dict[str, Any] = {}
        if jti:
            metadata["jti"] = str(jti)
        # OAuth callers get ``user_id=None`` (sub is a Google opaque id);
        # keep the verified email so ``by_email`` can attribute the row.
        if user_email and user_id is None:
            metadata["email"] = str(user_email)
        if exc is not None:
            metadata["error_type"] = type(exc).__name__

        record_usage(
            mode=self._mode,
            user_id=user_id,
            caller_type=caller_type_from_surface(surface),
            surface=surface,
            iss=iss,
            tool_name=tool_name,
            outcome=outcome,
            http_status=200,
            ip=ip,
            origin=origin,
            duration_ms=round(duration_ms),
            metadata=metadata or None,
        )


def _str_claim(claims: dict[str, Any], key: str) -> str | None:
    """JWT payloads are arbitrary JSON; refuse non-strings where we expect one."""
    v = claims.get(key)
    return v if isinstance(v, str) else None


def _peek_verified_claims() -> dict[str, Any]:
    """Verified JWT claims for the current tool call, or ``{}``.

    ``get_access_token()`` raises when no token context is active (stdio
    transport, unauth'd tools).
    """
    try:
        token = get_access_token()
    except Exception:
        return {}
    return token.claims if token and token.claims else {}
