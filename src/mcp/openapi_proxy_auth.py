"""Internal auth completion for the FastMCP OpenAPI proxy.

Background
----------
``FastMCP.from_fastapi(app)`` generates MCP tools from the FastAPI OpenAPI
spec.  When a tool is invoked, FastMCP sends an HTTP request through an
in-process ``httpx2.ASGITransport`` back into the same FastAPI app.

The bot's ``MCPServerStreamableHTTP`` connection already sends
``X-Fleetmule-User-Id`` and ``X-Fleetmule-Surface`` headers on every MCP
request (see ``fleetmule_agents.core.bundle.UserAgentBundle._build_mcp``).
FastMCP's ``get_http_headers()`` forwards those onto the internal ASGI call
because they are NOT in the default exclude set — but it DOES strip the
``Authorization`` header as a safety measure, and the bot deliberately does
not send ``X-Bot-Api-Key`` (it authenticates the outer MCP session with a
signed JWT instead of the shared secret).

So the internal call arrives with two of the three Path 2 headers and the
third missing, and ``get_current_user()`` returns 401.

The fix
-------
Register a tiny request event hook on the OpenAPI proxy's ``AsyncClient``
(fastmcp 4 builds it on httpx2, so the hook receives ``httpx2.Request``, not
``httpx.Request``).  When the outgoing request already carries the bot's
``X-Fleetmule-User-Id`` + ``X-Fleetmule-Surface`` headers, add the
``X-Bot-Api-Key`` shared-secret to complete the Path 2 auth triple.

Non-bot MCP callers (e.g. Claude Desktop over OAuth) do not carry those
headers, so the hook no-ops for them and existing OAuth / JWT auth paths
apply unchanged.

Wired into ``src/main.py`` via
``FastMCP.from_fastapi(httpx_client_kwargs={"event_hooks": ...})``.
"""

from __future__ import annotations

import httpx2
import structlog

from src.settings import get_settings

logger = structlog.get_logger(__name__)


async def forward_bot_auth_to_internal_call(request: httpx2.Request) -> None:
    """httpx2 request hook: inject ``X-Bot-Api-Key`` on outgoing OpenAPI-proxy
    calls that already carry the bot's ``X-Fleetmule-User-Id`` +
    ``X-Fleetmule-Surface`` headers, completing Path 2 shared-secret auth.

    Never raises — on any error the request is left unchanged and existing
    auth paths apply.
    """
    user_id = request.headers.get("x-fleetmule-user-id")
    surface = request.headers.get("x-fleetmule-surface")
    if not user_id or not surface:
        # Not a bot-authenticated MCP call — leave the request alone.
        return

    try:
        bot_api_key = get_settings().BOT_API_KEY.get_secret_value()
    except Exception:
        logger.debug("openapi_proxy_auth_error", exc_info=True)
        return
    if not bot_api_key:
        return

    request.headers["x-bot-api-key"] = bot_api_key

    logger.debug(
        "mcp_openapi_proxy_auth_completed",
        user_id=user_id,
        surface=surface,
        method=request.method,
        path=str(request.url.path),
    )
