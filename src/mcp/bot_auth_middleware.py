"""Dual-auth support for the MCP server: OAuth 2.1 AND bot API key.

When OAuth 2.1 is enabled on the FastMCP server (APP_MCP_BASE_URL is set)
every request must present a valid OAuth bearer token.  The Telegram
agent-tgbot does NOT have an OAuth token — it authenticates with a shared-
secret pair of custom headers:

    X-Bot-Api-Key: <BOT_API_KEY>
    X-Telegram-User-Id: <telegram_chat_id>

This module provides two cooperating pieces:

1.  BotApiKeyAuthMiddleware (ASGI wrapper)
    Runs *before* FastMCP's Starlette app (and therefore before
    AuthenticationMiddleware).  When it sees the bot headers it:
    - Validates the API key against settings.BOT_API_KEY.
    - Synthesises a signed bearer token of the form
      ``bot:<telegram_user_id>:<hmac_hex>`` and injects it as the
      Authorization header so that FastMCP's BearerAuthBackend picks it up.
    Requests without bot headers are passed through unchanged.

2.  BotTokenVerifier (FastMCP TokenVerifier)
    Validates the synthetic bearer tokens produced by the middleware.  It
    checks the HMAC signature, so only tokens created by a peer that knows
    BOT_API_KEY are accepted.  The verified AccessToken carries
    ``telegram_user_id`` in its claims so that get_current_user() (Path 2
    in src/api/deps.py) can look up the User row from the database.

Usage in main.py::

    from src.mcp.bot_auth_middleware import BotApiKeyAuthMiddleware, BotTokenVerifier
    from fastmcp.server.auth.auth import MultiAuth

    if settings.MCP_BASE_URL:
        _google_provider = GoogleProvider(...)
        _mcp_auth = MultiAuth(
            server=_google_provider,
            verifiers=[BotTokenVerifier(bot_api_key=settings.BOT_API_KEY)],
        )
    else:
        _mcp_auth = None

    _mcp_http_app = _mcp_server.http_app(path="/")
    _mounted = BotApiKeyAuthMiddleware(_mcp_http_app, bot_api_key=settings.BOT_API_KEY)
    app.mount(settings.MCP_PATH, _mounted)
"""

from __future__ import annotations

import hashlib
import hmac

import structlog
from fastmcp.server.auth import AccessToken, TokenVerifier
from starlette.types import ASGIApp, Receive, Scope, Send

logger = structlog.get_logger(__name__)

# Token prefix used to identify synthetic bot bearer tokens.
_BOT_TOKEN_PREFIX = "bot:"

# Scopes granted to bot sessions — must satisfy FastMCP's required_scopes list.
# Must include all scopes that the GoogleProvider requires, otherwise MultiAuth
# inherits the server's required_scopes and rejects the bot token with 403.
_BOT_SCOPES: list[str] = [
    "openid",
    "https://www.googleapis.com/auth/userinfo.email",
]


# ---------------------------------------------------------------------------
# Helpers
# ---------------------------------------------------------------------------


def _make_bot_token(telegram_user_id: str, bot_api_key: str) -> str:
    """Create a signed synthetic bearer token for a bot session.

    Format: ``bot:<telegram_user_id>:<hmac_hex>``

    The HMAC-SHA256 is computed with ``bot_api_key`` as key and
    ``telegram_user_id`` as message, which makes the token unforgeable
    without knowledge of the key.
    """
    sig = hmac.new(
        bot_api_key.encode(),
        telegram_user_id.encode(),
        hashlib.sha256,
    ).hexdigest()
    return f"{_BOT_TOKEN_PREFIX}{telegram_user_id}:{sig}"


def _verify_bot_token(token: str, bot_api_key: str) -> str | None:
    """Validate a synthetic bot bearer token.

    Returns the telegram_user_id if the token is valid, or None otherwise.
    Comparison is constant-time to prevent timing attacks.
    """
    if not token.startswith(_BOT_TOKEN_PREFIX):
        return None
    rest = token[len(_BOT_TOKEN_PREFIX):]
    parts = rest.split(":", 1)
    if len(parts) != 2:
        return None
    telegram_user_id, provided_sig = parts[0], parts[1]
    expected_sig = hmac.new(
        bot_api_key.encode(),
        telegram_user_id.encode(),
        hashlib.sha256,
    ).hexdigest()
    if not hmac.compare_digest(provided_sig, expected_sig):
        return None
    return telegram_user_id


# ---------------------------------------------------------------------------
# BotTokenVerifier — FastMCP TokenVerifier
# ---------------------------------------------------------------------------


class BotTokenVerifier(TokenVerifier):
    """FastMCP TokenVerifier for synthetic bot bearer tokens.

    Used with MultiAuth so that the MCP server accepts BOTH Google OAuth
    tokens (from Claude Desktop) and synthetic bot tokens (from the
    Telegram agent-tgbot).

    Example::

        from fastmcp.server.auth.auth import MultiAuth
        from src.mcp.bot_auth_middleware import BotTokenVerifier

        auth = MultiAuth(
            server=google_provider,
            verifiers=[BotTokenVerifier(bot_api_key=settings.BOT_API_KEY)],
        )
    """

    def __init__(self, bot_api_key: str) -> None:
        super().__init__(required_scopes=None)
        self._bot_api_key = bot_api_key

    async def verify_token(self, token: str) -> AccessToken | None:
        """Accept HMAC-signed synthetic bot tokens; reject everything else."""
        telegram_user_id = _verify_bot_token(token, self._bot_api_key)
        if telegram_user_id is None:
            return None

        return AccessToken(
            token=token,
            client_id="bot",
            scopes=_BOT_SCOPES,
            expires_at=None,
            claims={
                "sub": telegram_user_id,
                "telegram_user_id": telegram_user_id,
                "bot_auth": True,
            },
        )


# ---------------------------------------------------------------------------
# BotApiKeyAuthMiddleware — ASGI wrapper
# ---------------------------------------------------------------------------


class BotApiKeyAuthMiddleware:
    """ASGI wrapper that converts bot header auth into a synthetic bearer token.

    Intercepts requests carrying X-Bot-Api-Key and X-Telegram-User-Id
    headers.  If the API key matches it synthesises a signed bearer token
    and injects it as the Authorization header so that FastMCP's
    BearerAuthBackend (inside AuthenticationMiddleware) picks it up and
    calls BotTokenVerifier.verify_token().

    Requests without bot headers are passed through unchanged, preserving
    the normal OAuth flow.

    Requests with bot headers but a wrong API key receive a 403 immediately.
    """

    def __init__(self, app: ASGIApp, bot_api_key: str) -> None:
        self._app = app
        self._bot_api_key = bot_api_key

    async def __call__(self, scope: Scope, receive: Receive, send: Send) -> None:
        if scope["type"] == "http":
            headers: dict[bytes, bytes] = dict(scope.get("headers", []))
            api_key = headers.get(b"x-bot-api-key", b"").decode()
            telegram_user_id = headers.get(b"x-telegram-user-id", b"").decode()

            if api_key and telegram_user_id:
                if api_key != self._bot_api_key:
                    logger.warning(
                        "mcp_bot_auth_invalid_key",
                        telegram_user_id=telegram_user_id,
                    )
                    await _send_forbidden(send)
                    return

                # Replace or inject the Authorization header with a signed
                # synthetic bearer token so FastMCP's middleware picks it up.
                bot_token = _make_bot_token(telegram_user_id, self._bot_api_key)
                bearer_value = f"Bearer {bot_token}".encode()

                raw_headers: list[tuple[bytes, bytes]] = list(
                    scope.get("headers", [])
                )
                # Remove any existing Authorization header to avoid conflicts.
                raw_headers = [
                    (k, v)
                    for k, v in raw_headers
                    if k.lower() != b"authorization"
                ]
                raw_headers.append((b"authorization", bearer_value))
                scope = {**scope, "headers": raw_headers}

                logger.debug(
                    "mcp_bot_auth_token_injected",
                    telegram_user_id=telegram_user_id,
                )

        await self._app(scope, receive, send)


async def _send_forbidden(send: Send) -> None:
    body = b'{"error":"forbidden","error_description":"Invalid bot API key"}'
    await send(
        {
            "type": "http.response.start",
            "status": 403,
            "headers": [
                (b"content-type", b"application/json"),
                (b"content-length", str(len(body)).encode()),
            ],
        }
    )
    await send({"type": "http.response.body", "body": body})
