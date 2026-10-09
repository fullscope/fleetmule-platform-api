"""Internal auth completion for the FastMCP OpenAPI proxy.

Background
----------
``FastMCP.from_fastapi(app)`` generates MCP tools from the FastAPI OpenAPI
spec.  When a tool is invoked, FastMCP sends an HTTP request through an
in-process ``httpx.ASGITransport`` back into the same FastAPI app.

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
Register a tiny ``httpx`` request event hook on the OpenAPI proxy's
``AsyncClient``.  When the outgoing request already carries the bot's
``X-Fleetmule-User-Id`` + ``X-Fleetmule-Surface`` headers, add the
``X-Bot-Api-Key`` shared-secret to complete the Path 2 auth triple.

Only for a verified bot session
-------------------------------
The two headers are caller-supplied, and FastMCP forwards them from the
outer MCP request whatever authenticated it. ``get_current_user`` checks
Path 2 (identity header + shared secret) *before* Path 3 (the verified MCP
token), so injecting the secret on headers alone let any OAuth-authenticated
MCP client (Claude Desktop) send ``X-Fleetmule-User-Id: <someone else>`` and
``X-Fleetmule-Surface: tgbot`` and have the internal call resolve as that
user.

So the secret is added only when the MCP access token the auth backend
verified for this request is a bot token (``BotTokenVerifier`` sets
``bot_auth: True``) whose ``sub`` and ``surface`` claims are the ones the
headers name. In every other case the identity headers (and any forwarded
``X-Bot-Api-Key``) are removed from the internal call, so it authenticates on
the verified token alone (Path 3): an OAuth caller as themselves, never as
the user a header names.

Wired into ``src/main.py`` via
``FastMCP.from_fastapi(httpx_client_kwargs={"event_hooks": ...})``.
"""

from __future__ import annotations

import httpx
import structlog

from src.settings import get_settings

logger = structlog.get_logger(__name__)


#: Headers that select an identity on Path 2. Removed from an internal call
#: that is not a verified bot session for that identity.
_IDENTITY_HEADERS = (
    "x-fleetmule-user-id",
    "x-fleetmule-surface",
    "x-telegram-user-id",
    "x-bot-api-key",
)


def _verified_bot_claims() -> dict | None:
    """Claims of this request's verified MCP token when it is a bot token.

    ``None`` for an OAuth token, no token, or no MCP request context.
    """
    try:
        from fastmcp.server.dependencies import get_access_token  # noqa: PLC0415

        token = get_access_token()
    except Exception:
        return None
    claims = (token.claims if token else None) or {}
    if claims.get("bot_auth") is not True:
        return None
    return claims


def _strip_identity_headers(request: httpx.Request) -> list[str]:
    stripped = [name for name in _IDENTITY_HEADERS if name in request.headers]
    for name in stripped:
        del request.headers[name]
    return stripped


async def forward_bot_auth_to_internal_call(request: httpx.Request) -> None:
    """httpx request hook: complete Path 2 auth for a verified bot session only.

    Injects ``X-Bot-Api-Key`` when the request's verified MCP token is a bot
    token whose ``sub`` / ``surface`` match the ``X-Fleetmule-User-Id`` /
    ``X-Fleetmule-Surface`` headers. Otherwise removes those identity headers so
    the internal call authenticates on the verified token alone. See the module
    docstring.

    Never raises — on any error the request is left without the secret.
    """
    user_id = request.headers.get("x-fleetmule-user-id")
    surface = request.headers.get("x-fleetmule-surface")
    if not any(name in request.headers for name in _IDENTITY_HEADERS):
        return

    claims = _verified_bot_claims()
    is_matching_bot = (
        claims is not None
        and bool(user_id)
        and bool(surface)
        and str(claims.get("sub")) == user_id
        and claims.get("surface") == surface
    )
    if not is_matching_bot:
        stripped = _strip_identity_headers(request)
        # Names only, never values: a header value here is caller-controlled.
        logger.warning(
            "mcp_openapi_proxy_identity_headers_stripped",
            headers=stripped,
            verified_bot=claims is not None,
            method=request.method,
            path=str(request.url.path),
        )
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
