import time
from typing import Any

import mcp.types as mt
import structlog
from fastmcp.server.dependencies import get_access_token
from fastmcp.server.middleware import CallNext, Middleware, MiddlewareContext
from fastmcp.tools.tool import ToolResult

logger = structlog.get_logger(__name__)

SENSITIVE_KEYS = {"password", "token", "secret", "api_key", "auth", "key", "credential"}


class ToolCallLoggingMiddleware(Middleware):
    """Log all MCP tool calls with user identity, arguments, and timing."""

    def _sanitize(self, args: dict[str, Any]) -> dict[str, Any]:
        return {
            k: "[REDACTED]" if any(s in k.lower() for s in SENSITIVE_KEYS) else v
            for k, v in args.items()
        }

    async def on_call_tool(
        self,
        context: MiddlewareContext[mt.CallToolRequestParams],
        call_next: CallNext[mt.CallToolRequestParams, ToolResult],
    ) -> ToolResult:
        tool_name = context.message.name
        raw_args = context.message.arguments or {}
        safe_args = self._sanitize(raw_args)

        token = get_access_token()
        user_email = token.claims.get("email") if token and token.claims else None
        user_sub = token.claims.get("sub") if token and token.claims else None
        # surface and jti are present on bot JWT tokens; may be absent on OAuth
        # tokens.  Log as None when missing — do NOT raise.
        surface = token.claims.get("surface") if token and token.claims else None
        jti = token.claims.get("jti") if token and token.claims else None

        start = time.perf_counter()
        try:
            result = await call_next(context)
            duration_ms = round((time.perf_counter() - start) * 1000, 2)
            logger.info(
                "mcp_tool_call",
                tool=tool_name,
                arguments=safe_args,
                user_email=user_email,
                user_sub=user_sub,
                surface=surface,
                jti=jti,
                duration_ms=duration_ms,
                status="success",
            )
            return result
        except Exception as exc:
            duration_ms = round((time.perf_counter() - start) * 1000, 2)
            logger.error(
                "mcp_tool_call",
                tool=tool_name,
                arguments=safe_args,
                user_email=user_email,
                user_sub=user_sub,
                surface=surface,
                jti=jti,
                duration_ms=duration_ms,
                status="error",
                error=str(exc),
                error_type=type(exc).__name__,
            )
            raise
