"""Dual-auth support for the MCP server: OAuth 2.1 AND bot API key / JWT.

When OAuth 2.1 is enabled on the FastMCP server (APP_MCP_BASE_URL is set)
every request must present a valid OAuth bearer token.  External callers
(Telegram agent-tgbot, future surfaces) authenticate with one of two formats:

New path (JWT):
    Authorization: Bearer <signed-jwt>

    JWT claims:
        sub      — external user id (telegram_chat_id or web user.id)
        surface  — "tgbot" | "web_chat" | ... (the calling surface)
        iat      — issued-at unix timestamp
        exp      — expiry (iat + MCP_TOKEN_TTL_SECONDS, default 300 s)
        jti      — uuid4 hex nonce (for replay detection / audit)
        aud      — "fleetmule-mcp"
        iss      — "fleetmule-agents" | "fleetmule-tgbot"

    Signed with settings.BOT_API_KEY (HS256).

Legacy path (DEPRECATED — will be removed in the next release):
    Gated behind ``settings.MCP_LEGACY_BOT_TOKEN_ACCEPTED=True``.
    Each use emits a ``deprecated_bot_token_used=true`` warning log so
    operators can monitor and migrate before the flag is removed.

    X-Bot-Api-Key: <BOT_API_KEY>
    X-Fleetmule-User-Id: <user_id>        (preferred)
    X-Telegram-User-Id: <user_id>          (deprecated alias, still accepted)
    X-Fleetmule-Surface: tgbot             (optional in legacy mode; defaults to
                                            "tgbot_legacy" when absent)

    BotApiKeyAuthMiddleware validates the API key, mints a JWT internally, and
    injects it as the Authorization header so that BotTokenVerifier picks it up.

This module provides two cooperating pieces:

1.  BotApiKeyAuthMiddleware (ASGI wrapper)
    Runs *before* FastMCP's Starlette app (and therefore before
    AuthenticationMiddleware).  When it sees the legacy bot headers it:
    - Validates the API key against settings.BOT_API_KEY.
    - Mints a short-lived JWT and injects it as the Authorization header so
      that FastMCP's BearerAuthBackend picks it up.
    Requests without bot headers are passed through unchanged (they may carry
    a real JWT or an OAuth token).

2.  BotTokenVerifier (FastMCP TokenVerifier)
    Validates JWT tokens minted by the middleware (or by external callers).
    Verified AccessTokens carry ``surface``, ``jti``, and ``sub`` in their
    claims so that get_current_user() and ToolCallLoggingMiddleware can use
    them.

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
    _mounted = BotApiKeyAuthMiddleware(
        _mcp_http_app,
        bot_api_key=settings.BOT_API_KEY,
        legacy_accepted=settings.MCP_LEGACY_BOT_TOKEN_ACCEPTED,
        token_ttl_seconds=settings.MCP_TOKEN_TTL_SECONDS,
    )
    app.mount(settings.MCP_PATH, _mounted)
"""

from __future__ import annotations

import hashlib
import hmac
import json
import uuid
from datetime import UTC, datetime
from typing import TYPE_CHECKING

import jwt
import structlog
from fastmcp.server.auth import AccessToken, TokenVerifier
from starlette.types import ASGIApp, Receive, Scope, Send

from src.utils.secret_compare import secrets_equal

if TYPE_CHECKING:
    from src.mcp.jti_cache import JtiCache

logger = structlog.get_logger(__name__)

# Token prefix used to identify legacy synthetic bot bearer tokens.
_BOT_TOKEN_PREFIX = "bot:"

# JWT audience for MCP tokens — must match in both minting and verification.
_MCP_JWT_AUDIENCE = "fleetmule-mcp"

# Accepted JWT issuers.
_VALID_ISSUERS = {"fleetmule-agents", "fleetmule-tgbot"}

# Scopes granted to bot sessions — must satisfy FastMCP's required_scopes list.
# Must include all scopes that the GoogleProvider requires, otherwise MultiAuth
# inherits the server's required_scopes and rejects the bot token with 403.
_BOT_SCOPES: list[str] = [
    "openid",
    "https://www.googleapis.com/auth/userinfo.email",
]

# Allowlist of surface claim values accepted in MCP JWTs (P0-R4).
# Any surface value not in this set is rejected with 401 before reaching
# _resolve_user_by_surface, preventing attacker-controlled routing.
ALLOWED_SURFACES: frozenset[str] = frozenset(
    {"telegram", "whatsapp", "slack", "web", "web_chat", "api", "tgbot", "tgbot_legacy"}
)


# ---------------------------------------------------------------------------
# Legacy helpers (kept for backward-compat; used internally by the middleware
# and still exported so existing unit tests continue to pass)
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
    rest = token[len(_BOT_TOKEN_PREFIX) :]
    parts = rest.split(":", 1)
    if len(parts) != 2:
        return None
    telegram_user_id, provided_sig = parts[0], parts[1]
    expected_sig = hmac.new(
        bot_api_key.encode(),
        telegram_user_id.encode(),
        hashlib.sha256,
    ).hexdigest()
    if not secrets_equal(provided_sig, expected_sig):
        return None
    return telegram_user_id


# ---------------------------------------------------------------------------
# JWT helpers
# ---------------------------------------------------------------------------


def mint_mcp_jwt(
    sub: str,
    surface: str,
    signing_key: str,
    ttl_seconds: int = 300,
    issuer: str = "fleetmule-tgbot",
) -> str:
    """Mint a short-lived MCP JWT for a given subject and surface.

    Args:
        sub: External user id (telegram_chat_id or web user.id as string).
        surface: Calling surface label, e.g. ``"tgbot"`` or ``"web_chat"``.
        signing_key: The shared ``BOT_API_KEY`` used as the HS256 signing key.
        ttl_seconds: Token lifetime in seconds (default 300).
        issuer: JWT ``iss`` claim (``"fleetmule-tgbot"`` or
                ``"fleetmule-agents"``).

    Returns:
        Compact JWT string.
    """
    now = int(datetime.now(UTC).timestamp())
    payload = {
        "sub": sub,
        "surface": surface,
        "iat": now,
        "exp": now + ttl_seconds,
        "jti": uuid.uuid4().hex,
        "aud": _MCP_JWT_AUDIENCE,
        "iss": issuer,
    }
    return jwt.encode(payload, signing_key, algorithm="HS256")


def _verify_mcp_jwt(
    token: str,
    signing_key: str,
    leeway_seconds: int = 0,
) -> dict | None:
    """Verify and decode an MCP JWT.

    Returns the decoded claims dict on success, or None if the token is
    invalid (wrong signature, expired, wrong audience/issuer, etc.).

    Args:
        token: Compact JWT string.
        signing_key: The shared ``BOT_API_KEY`` used as the HS256 signing key.
        leeway_seconds: Clock-skew tolerance added to expiry/not-before checks.
            Defaults to 0 (no leeway) for backward compatibility; callers that
            need skew tolerance (e.g. ``BotTokenVerifier``) pass the value from
            ``settings.MCP_JWT_LEEWAY_SECONDS``.
    """
    try:
        claims = jwt.decode(
            token,
            signing_key,
            algorithms=["HS256"],
            audience=_MCP_JWT_AUDIENCE,
            # issuer allowlist: pyjwt verifies the ``iss`` claim only when
            # ``issuer`` is provided.  Passing the full set as a list ensures
            # all valid issuers are accepted without a separate post-check.
            issuer=list(_VALID_ISSUERS),
            leeway=leeway_seconds,
        )
        return claims
    except jwt.ExpiredSignatureError:
        logger.warning("mcp_jwt_expired")
        return None
    except jwt.InvalidAudienceError:
        logger.warning("mcp_jwt_invalid_audience")
        return None
    except jwt.InvalidIssuerError:
        logger.warning("mcp_jwt_invalid_issuer")
        return None
    except jwt.PyJWTError as exc:
        logger.warning("mcp_jwt_invalid", error=str(exc))
        return None


# ---------------------------------------------------------------------------
# BotTokenVerifier — FastMCP TokenVerifier
# ---------------------------------------------------------------------------


class JtiCacheUnavailableError(Exception):
    """Raised by BotTokenVerifier when MCP_STRICT_JTI=True and the JTI cache
    backend is unreachable.

    ``BotApiKeyAuthMiddleware`` catches this exception at the ASGI boundary and
    converts it to an HTTP 503 response so that callers can retry once the
    Redis backend recovers.
    """

    def __init__(self, jti: str, error: str) -> None:
        super().__init__(f"JTI cache unavailable: {error}")
        self.jti = jti
        self.cache_error = error


class JtiReplayError(Exception):
    """Raised by BotTokenVerifier when a JTI nonce has already been used.

    ``BotApiKeyAuthMiddleware`` catches this exception at the ASGI boundary and
    converts it to an HTTP 403 response.  This is always a hard rejection —
    the MCP_STRICT_JTI flag governs cache-unavailability behaviour, not replay
    enforcement.
    """

    def __init__(self, jti: str, client_id: str | None = None) -> None:
        super().__init__(f"JTI replay detected: {jti}")
        self.jti = jti
        self.client_id = client_id


class BotTokenVerifier(TokenVerifier):
    """FastMCP TokenVerifier for MCP JWT tokens (and legacy bot tokens).

    Used with MultiAuth so that the MCP server accepts BOTH Google OAuth
    tokens (from Claude Desktop) and signed bot tokens (from the Telegram
    agent-tgbot and fleetmule-agents).

    Token acceptance order:
    1. HS256 JWT with aud="fleetmule-mcp" and a whitelisted iss — always.
    2. Legacy ``bot:<id>:<hmac>`` format — only when legacy_accepted=True.

    Replay protection
    -----------------
    Each JWT carries a ``jti`` claim (UUID4 hex nonce).  After the signature
    and expiry are verified the ``jti`` is atomically claimed in the JTI cache.
    A second request with the same ``jti`` is rejected (returns ``None``) with
    a structured ``mcp.jti.replay_detected`` log.

    The JTI cache backend is injected via ``__init__`` so that tests can pass
    a deterministic ``InMemoryJtiCache`` without needing a Redis server.
    Production callers omit ``jti_cache`` and the default Redis-backed
    implementation is used.

    Fail-closed (MCP_STRICT_JTI=True, default)
    -------------------------------------------
    If the cache backend raises (e.g. Redis is unreachable) and
    ``MCP_STRICT_JTI=True``, ``JtiCacheUnavailableError`` is raised.
    ``BotApiKeyAuthMiddleware`` wraps the inner app and converts this to HTTP
    503 with body ``{"detail": "JTI cache unavailable; retry"}``.

    Replay detection is always a hard rejection regardless of MCP_STRICT_JTI:
    ``JtiReplayError`` is raised and the middleware converts it to HTTP 403.

    Fail-open (MCP_STRICT_JTI=False)
    ---------------------------------
    When the flag is False, a cache *error* is logged at error level and the
    token is allowed through (log-only mode for gradual rollout).  Replay
    detection remains a hard rejection even in fail-open mode.

    Example::

        from fastmcp.server.auth.auth import MultiAuth
        from src.mcp.bot_auth_middleware import BotTokenVerifier

        auth = MultiAuth(
            server=google_provider,
            verifiers=[BotTokenVerifier(
                bot_api_key=settings.BOT_API_KEY,
                legacy_accepted=settings.MCP_LEGACY_BOT_TOKEN_ACCEPTED,
            )],
        )
    """

    def __init__(
        self,
        bot_api_key: str,
        legacy_accepted: bool = True,
        jti_cache: JtiCache | None = None,
        leeway_seconds: int | None = None,
        strict_jti: bool | None = None,
    ) -> None:
        super().__init__(required_scopes=None)
        self._bot_api_key = bot_api_key
        self._legacy_accepted = legacy_accepted
        self._jti_cache = jti_cache  # None → lazy-init from settings
        self._leeway_seconds = leeway_seconds  # None → lazy-init from settings
        self._strict_jti = strict_jti  # None → lazy-init from settings

    def _get_leeway(self) -> int:
        if self._leeway_seconds is not None:
            return self._leeway_seconds
        try:
            from src.settings import get_settings  # noqa: PLC0415

            return get_settings().MCP_JWT_LEEWAY_SECONDS
        except Exception:
            return 30  # safe fallback

    def _get_strict_jti(self) -> bool:
        if self._strict_jti is not None:
            return self._strict_jti
        try:
            from src.settings import get_settings  # noqa: PLC0415

            return get_settings().MCP_STRICT_JTI
        except Exception:
            return True  # fail-closed when settings unavailable

    def _get_jti_cache(self) -> JtiCache:
        if self._jti_cache is not None:
            return self._jti_cache
        from src.mcp.jti_cache import make_default_jti_cache  # noqa: PLC0415

        cache = make_default_jti_cache()
        self._jti_cache = cache
        return cache

    async def verify_token(self, token: str) -> AccessToken | None:
        """Accept JWT or (when legacy_accepted) legacy bot tokens.

        Raises:
            JtiCacheUnavailableError: when MCP_STRICT_JTI=True and the JTI
                cache backend is unreachable.  Callers should convert this to
                HTTP 503.
            JtiReplayError: when a JTI nonce has already been claimed (always
                a hard rejection regardless of MCP_STRICT_JTI).  Callers should
                convert this to HTTP 403.
        """
        # --- Primary path: JWT ---
        leeway = self._get_leeway()
        claims = _verify_mcp_jwt(token, self._bot_api_key, leeway_seconds=leeway)
        if claims is not None:
            # --- Surface claim allowlist (P0-R4) ---
            # Validate BEFORE any downstream use so attacker-controlled values
            # cannot influence _resolve_user_by_surface routing.
            surface = claims.get("surface")
            if not surface:
                logger.warning(
                    "mcp.surface_claim.missing",
                    sub=claims.get("sub"),
                )
                return None
            if surface not in ALLOWED_SURFACES:
                logger.warning(
                    "mcp.surface_claim.invalid",
                    surface=surface,
                    sub=claims.get("sub"),
                )
                return None

            jti = claims.get("jti")
            if jti:
                exp = claims.get("exp", 0)
                now = int(datetime.now(UTC).timestamp())
                ttl = max(int(exp - now), 1)
                try:
                    cache = self._get_jti_cache()
                    newly_claimed = await cache.claim(jti, ttl_seconds=ttl)
                except Exception as exc:
                    if self._get_strict_jti():
                        # Fail-closed: cache unavailable is a hard rejection.
                        logger.error(
                            "mcp.jti.cache_error",
                            jti=jti,
                            error=str(exc),
                            user_id=claims.get("sub"),
                        )
                        raise JtiCacheUnavailableError(jti=jti, error=str(exc)) from exc
                    # Fail-open (log-only rollout mode): log at error level and
                    # allow through so operators can observe before enforcing.
                    logger.error(
                        "mcp_jti_cache_unavailable",
                        error=str(exc),
                        jti=jti,
                        sub=claims.get("sub"),
                        surface=claims.get("surface"),
                    )
                else:
                    if not newly_claimed:
                        # Replay detected — same JTI has already been claimed.
                        # Always a hard rejection regardless of MCP_STRICT_JTI.
                        logger.warning(
                            "mcp.jti.replay_detected",
                            jti=jti,
                            sub=claims.get("sub"),
                            surface=claims.get("surface"),
                        )
                        raise JtiReplayError(jti=jti, client_id=claims.get("sub"))

            expires_at = claims.get("exp")
            return AccessToken(
                token=token,
                client_id="bot",
                scopes=_BOT_SCOPES,
                expires_at=expires_at,
                claims={
                    "sub": claims["sub"],
                    "surface": surface,
                    "jti": claims.get("jti"),
                    "iss": claims.get("iss"),
                    "bot_auth": True,
                },
            )

        # --- Legacy path: bot:<id>:<hmac> ---
        if self._legacy_accepted:
            telegram_user_id = _verify_bot_token(token, self._bot_api_key)
            if telegram_user_id is not None:
                logger.warning(
                    "deprecated_bot_token_used",
                    legacy_bot_token=True,
                    sub=telegram_user_id,
                )
                return AccessToken(
                    token=token,
                    client_id="bot",
                    scopes=_BOT_SCOPES,
                    expires_at=None,
                    claims={
                        "sub": telegram_user_id,
                        "telegram_user_id": telegram_user_id,
                        "surface": "tgbot_legacy",
                        "jti": None,
                        "bot_auth": True,
                    },
                )

        return None


# ---------------------------------------------------------------------------
# BotApiKeyAuthMiddleware — ASGI wrapper
# ---------------------------------------------------------------------------


class BotApiKeyAuthMiddleware:
    """ASGI wrapper that converts bot header auth into a signed JWT bearer token.

    Intercepts requests carrying legacy bot headers and — when the API key
    is valid — mints a short-lived JWT and injects it as the Authorization
    header so that FastMCP's BearerAuthBackend calls BotTokenVerifier.

    Header precedence (all accepted when legacy_accepted=True):

    User-id header:
        ``X-Fleetmule-User-Id`` is preferred.
        ``X-Telegram-User-Id`` is a deprecated alias (accepted when
        legacy_accepted=True, logs deprecation warning).

    Surface header:
        ``X-Fleetmule-Surface`` carries the calling surface.
        When absent and legacy_accepted=True, defaults to ``"tgbot_legacy"``
        and a deprecation warning is logged.
        When absent and legacy_accepted=False, the request is rejected (400).

    Requests without bot headers are passed through unchanged, preserving the
    normal OAuth / JWT flow.

    Requests with bot headers but a wrong API key receive a 403 immediately.
    """

    def __init__(
        self,
        app: ASGIApp,
        bot_api_key: str,
        legacy_accepted: bool = True,
        token_ttl_seconds: int = 300,
    ) -> None:
        self._app = app
        self._bot_api_key = bot_api_key
        self._legacy_accepted = legacy_accepted
        self._token_ttl_seconds = token_ttl_seconds

    async def __call__(self, scope: Scope, receive: Receive, send: Send) -> None:
        if scope["type"] == "http":
            headers: dict[bytes, bytes] = dict(scope.get("headers", []))
            api_key = headers.get(b"x-bot-api-key", b"").decode()

            # Gate the entire legacy header path behind the feature flag.
            # When the flag is off and a caller still presents X-Bot-Api-Key,
            # reject immediately with a structured deprecation error so that
            # operators can identify stale callers without ambiguity.
            if api_key and not self._legacy_accepted:
                logger.warning(
                    "mcp.legacy_bot_token.rejected",
                    reason="MCP_LEGACY_BOT_TOKEN_ACCEPTED=False",
                    deprecated_header="X-Bot-Api-Key",
                )
                await _send_error(
                    send,
                    401,
                    "legacy_auth_disabled",
                    "X-Bot-Api-Key is no longer accepted. "
                    "Migrate to signed JWT (Authorization: Bearer <jwt>). "
                    "See MCP_LEGACY_BOT_TOKEN_ACCEPTED setting.",
                )
                return

            # Prefer new header name; fall back to deprecated alias when legacy mode
            user_id = headers.get(b"x-fleetmule-user-id", b"").decode()
            legacy_user_id_header = False
            if not user_id:
                telegram_user_id_val = headers.get(b"x-telegram-user-id", b"").decode()
                if telegram_user_id_val:
                    if self._legacy_accepted:
                        user_id = telegram_user_id_val
                        legacy_user_id_header = True
                    # If not legacy_accepted and only X-Telegram-User-Id present with
                    # an API key, we fall through — the API-key + missing user-id path
                    # below handles the rejection cleanly.

            if api_key and user_id:
                if not hmac.compare_digest(
                    api_key.encode(), self._bot_api_key.encode()
                ):
                    logger.warning(
                        "mcp_bot_auth_invalid_key",
                        user_id=user_id,
                    )
                    await _send_error(send, 403, "forbidden", "Invalid bot API key")
                    return

                # Determine surface
                surface = headers.get(b"x-fleetmule-surface", b"").decode()
                if not surface:
                    if self._legacy_accepted:
                        surface = "tgbot_legacy"
                        logger.warning(
                            "deprecated_bot_token_used",
                            legacy_bot_token=True,
                            sub=user_id,
                            reason="missing_surface_header",
                        )
                    else:
                        logger.warning(
                            "mcp_bot_auth_missing_surface",
                            user_id=user_id,
                        )
                        await _send_error(
                            send,
                            400,
                            "bad_request",
                            "X-Fleetmule-Surface header is required",
                        )
                        return

                # Surface claim allowlist (P0-R4) — validate BEFORE minting the
                # JWT so that attacker-controlled header values cannot be embedded
                # in tokens that downstream code trusts.  BotTokenVerifier also
                # validates the surface on verify, but rejecting at mint time
                # provides defence in depth and prevents the invalid value from
                # ever entering the signed token.
                if surface not in ALLOWED_SURFACES:
                    logger.warning(
                        "mcp.surface_claim.invalid_header",
                        surface=surface,
                        user_id=user_id,
                    )
                    await _send_error(
                        send,
                        400,
                        "bad_request",
                        f"X-Fleetmule-Surface value '{surface}' is not allowed. "
                        f"Allowed surfaces: {', '.join(sorted(ALLOWED_SURFACES))}",
                    )
                    return

                if legacy_user_id_header:
                    logger.warning(
                        "deprecated_bot_token_used",
                        legacy_bot_token=True,
                        sub=user_id,
                        reason="deprecated_telegram_user_id_header",
                    )

                # Mint a short-lived JWT and inject it as the Authorization header.
                jwt_token = mint_mcp_jwt(
                    sub=user_id,
                    surface=surface,
                    signing_key=self._bot_api_key,
                    ttl_seconds=self._token_ttl_seconds,
                    issuer="fleetmule-tgbot",
                )
                bearer_value = f"Bearer {jwt_token}".encode()

                raw_headers: list[tuple[bytes, bytes]] = list(scope.get("headers", []))
                # Remove any existing Authorization header to avoid conflicts.
                raw_headers = [
                    (k, v) for k, v in raw_headers if k.lower() != b"authorization"
                ]
                raw_headers.append((b"authorization", bearer_value))
                scope = {**scope, "headers": raw_headers}

                logger.debug(
                    "mcp_bot_auth_token_injected",
                    user_id=user_id,
                    surface=surface,
                )

        try:
            await self._app(scope, receive, send)
        except JtiCacheUnavailableError:
            # BotTokenVerifier raised this when MCP_STRICT_JTI=True and Redis
            # is unreachable.  Convert to 503 at the ASGI boundary so the
            # response is well-formed regardless of what FastMCP emits.
            await _send_jti_unavailable(send)
        except JtiReplayError as exc:
            # BotTokenVerifier raised this when a JTI nonce was already claimed.
            # Always a hard 403 regardless of MCP_STRICT_JTI.
            logger.warning(
                "mcp.jti.replay_rejected",
                jti=exc.jti,
                client_id=exc.client_id,
            )
            await _send_error(send, 403, "jti_replay", "JTI replay detected")


async def _send_error(send: Send, status: int, error: str, description: str) -> None:
    body = json.dumps({"error": error, "error_description": description}).encode()
    headers: list[tuple[bytes, bytes]] = [
        (b"content-type", b"application/json"),
        (b"content-length", str(len(body)).encode()),
    ]
    # RFC 7235 §4.1: 401 responses MUST include WWW-Authenticate.
    if status == 401:
        headers.append((b"www-authenticate", b'Bearer error="invalid_token"'))
    await send(
        {
            "type": "http.response.start",
            "status": status,
            "headers": headers,
        }
    )
    await send({"type": "http.response.body", "body": body})


async def _send_jti_unavailable(send: Send) -> None:
    """Send HTTP 503 when the JTI cache is unavailable in strict mode.

    Uses the FastAPI-style ``{"detail": ...}`` body shape so that clients
    handle it consistently with other API error responses.  No
    ``WWW-Authenticate`` header is included because this is a service
    availability error, not an authentication failure.

    ``Retry-After: 30`` (RFC 7231 §7.1.3) tells compliant clients to back off
    for 30 seconds before retrying — long enough for Redis to recover from a
    brief blip, short enough that a human-driven session does not feel stalled.

    ``Cache-Control: no-store`` prevents intermediary proxies (CloudFront,
    nginx caches) from serving a stale 503 to subsequent requests that arrive
    after the cache backend has recovered.
    """
    body = b'{"detail":"JTI cache unavailable; retry"}'
    headers: list[tuple[bytes, bytes]] = [
        (b"content-type", b"application/json"),
        (b"content-length", str(len(body)).encode()),
        (b"retry-after", b"30"),
        (b"cache-control", b"no-store"),
    ]
    await send(
        {
            "type": "http.response.start",
            "status": 503,
            "headers": headers,
        }
    )
    await send({"type": "http.response.body", "body": body})


# ---------------------------------------------------------------------------
# Backward-compat shim — keep _send_forbidden so any external code that
# imported it by name continues to work during the transition.
# ---------------------------------------------------------------------------


async def _send_forbidden(send: Send) -> None:
    await _send_error(send, 403, "forbidden", "Invalid bot API key")
