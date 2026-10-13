"""Live MCP handshake used to validate a pasted API key.

``list_tool_names`` opens the connector's MCP server with the candidate
headers and lists its tools. The outcome is classified so the endpoint can
tell "the key is wrong" (401/403 -> 422 ``invalid_api_key``) from "the server
is unreachable" (502; nothing is stored either way).
"""

from __future__ import annotations

import re
from typing import Any

import httpx
import structlog
from pydantic_ai.mcp import MCPToolset

from src.services.connectors import http

logger = structlog.get_logger(__name__)

PROBE_TIMEOUT_SECONDS = 15.0
_AUTH_MARKER_RE = re.compile(
    r"\b(401|403)\b|unauthori[sz]ed|forbidden|invalid (oauth |api |access )?"
    r"(key|token)|re-?authenticate|authentication (failed|required)|"
    r"not authenticated|bad credentials",
    re.IGNORECASE,
)


class ProbeAuthRejected(Exception):
    """The server answered 401/403 to the supplied credentials."""


class ProbeFailed(Exception):
    """The server could not be reached or spoke nonsense (not a credential issue)."""


def _walk(exc: BaseException) -> list[BaseException]:
    """*exc* plus its causes and any exception-group members, depth-first."""
    seen: list[BaseException] = []
    stack: list[BaseException] = [exc]
    while stack:
        current = stack.pop()
        if current in seen:
            continue
        seen.append(current)
        for nested in getattr(current, "exceptions", ()) or ():
            stack.append(nested)
        for linked in (current.__cause__, current.__context__):
            if linked is not None:
                stack.append(linked)
    return seen


def is_auth_failure(exc: BaseException) -> bool:
    for item in _walk(exc):
        if isinstance(item, httpx.HTTPStatusError) and item.response.status_code in (
            401,
            403,
        ):
            return True
        if _AUTH_MARKER_RE.search(str(item)):
            return True
        if _json_rpc_auth_status(item) in (401, 403):
            return True
    return False


def _json_rpc_auth_status(exc: BaseException) -> int | None:
    """``error.data.authError.status`` of a JSON-RPC error, when present."""
    error = getattr(exc, "error", None)
    data = getattr(error, "data", None)
    if isinstance(data, dict):
        auth = data.get("authError")
        if isinstance(auth, dict) and isinstance(auth.get("status"), int):
            return auth["status"]
    return None


async def list_tool_names(url: str, headers: dict[str, str]) -> list[str]:
    """Tool names the server exposes with *headers*.

    Raises ``ProbeAuthRejected`` on 401/403 and ``ProbeFailed`` otherwise.
    """
    await http.guard_url(url)
    server: Any = MCPToolset(
        url,
        headers=headers or None,
        init_timeout=PROBE_TIMEOUT_SECONDS,
        read_timeout=PROBE_TIMEOUT_SECONDS,
        max_retries=1,
    )
    try:
        async with server:
            tools = await server.list_tools()
    except Exception as e:
        logger.info("connector_probe_list_tools_failed", url=url, error=str(e)[:200])
        if is_auth_failure(e):
            raise ProbeAuthRejected(str(e)[:200]) from e
        raise ProbeFailed(f"{type(e).__name__}: {str(e)[:200]}") from e
    return sorted(tool.name for tool in tools)
