"""Google OAuth token lifecycle for user tool connections.

Owns everything that touches Google's OAuth endpoints: building the consent
URL, exchanging the authorization code, minting short-lived access tokens
from the stored refresh token, and revocation. The refresh token itself never
leaves this module's callers — agents only ever see access tokens.

Scope of the Google assumption: every provider here shares ONE OAuth vendor,
so the endpoints and client credentials are module constants rather than a
per-vendor table. The public functions are already vendor-neutral in shape
(``build_authorize_url`` / ``exchange_code`` / ``get_access_token`` /
``revoke_refresh_token`` all key off ``ConnectorProvider``), so adding a
non-Google MCP server means lifting the three ``GOOGLE_*_URL`` constants and
the client id/secret lookup into a vendor record beside ``PROVIDER_SCOPES``
— not reworking callers. Deliberately not abstracted ahead of that need.

Access tokens are cached in-process until shortly before expiry, so a
multi-step agent turn does one refresh, not one per tool call. The cache is
per-worker by design: workers refreshing independently is harmless (Google
does not rotate refresh tokens for web-app clients on refresh), and it keeps
this module free of Redis plumbing.
"""

from __future__ import annotations

import asyncio
import time
from typing import Literal, NamedTuple
from urllib.parse import urlencode

import httpx
import jwt
import structlog
from fleetmule_core.models.user_connection import ConnectorProvider
from fleetmule_core.services import user_connection_service
from sqlalchemy.ext.asyncio import AsyncSession

from src.settings import get_settings

logger = structlog.get_logger(__name__)

GOOGLE_AUTH_URL = "https://accounts.google.com/o/oauth2/v2/auth"
GOOGLE_TOKEN_URL = "https://oauth2.googleapis.com/token"
GOOGLE_REVOKE_URL = "https://oauth2.googleapis.com/revoke"

# Per-provider OAuth scopes for Google's hosted MCP servers. These are
# currently read scopes; the agent layer no longer filters tools, so these
# scopes are what bound what Molly can do in a Google account. Widening them
# is a separate product decision (and a Google verification matter).
#
# ``userinfo.email`` rides along on every provider so the UI can show which
# Google account is connected.
_EMAIL_SCOPE = "https://www.googleapis.com/auth/userinfo.email"

PROVIDER_SCOPES: dict[ConnectorProvider, tuple[str, ...]] = {
    ConnectorProvider.google_calendar: (
        "https://www.googleapis.com/auth/calendar.calendarlist.readonly",
        "https://www.googleapis.com/auth/calendar.events.freebusy",
        "https://www.googleapis.com/auth/calendar.events.readonly",
    ),
    ConnectorProvider.google_gmail: (
        # RESTRICTED scope — production use by external users requires Google
        # app verification plus an annual third-party security assessment.
        "https://www.googleapis.com/auth/gmail.readonly",
    ),
    ConnectorProvider.google_drive: (
        # RESTRICTED scope — same verification requirement as gmail.readonly.
        "https://www.googleapis.com/auth/drive.readonly",
    ),
    ConnectorProvider.google_docs: (
        "https://www.googleapis.com/auth/drive.readonly",
        "https://www.googleapis.com/auth/documents.readonly",
    ),
    ConnectorProvider.google_sheets: (
        "https://www.googleapis.com/auth/drive.readonly",
        "https://www.googleapis.com/auth/spreadsheets.readonly",
    ),
    ConnectorProvider.google_slides: (
        "https://www.googleapis.com/auth/drive.readonly",
        "https://www.googleapis.com/auth/presentations.readonly",
    ),
    ConnectorProvider.google_chat: (
        "https://www.googleapis.com/auth/chat.spaces.readonly",
        "https://www.googleapis.com/auth/chat.memberships.readonly",
        "https://www.googleapis.com/auth/chat.messages.readonly",
        "https://www.googleapis.com/auth/chat.users.readstate.readonly",
    ),
    ConnectorProvider.google_people: (
        "https://www.googleapis.com/auth/contacts.readonly",
        "https://www.googleapis.com/auth/directory.readonly",
    ),
}

# URL path segment per provider, e.g. /connections/google-calendar/callback.
PROVIDER_SLUGS: dict[str, ConnectorProvider] = {
    provider.value.replace("_", "-"): provider for provider in PROVIDER_SCOPES
}


def provider_scopes(provider: ConnectorProvider) -> tuple[str, ...]:
    """Read-only scopes to request for *provider*, plus the email scope."""
    return (*PROVIDER_SCOPES[provider], _EMAIL_SCOPE)


def provider_slug(provider: ConnectorProvider) -> str:
    """URL path segment for *provider* (``google_calendar`` → ``google-calendar``)."""
    return provider.value.replace("_", "-")


# Consent-flow state tokens are single-purpose JWTs: they carry the user id
# through Google's redirect and expire quickly.
_STATE_TOKEN_EXPIRE_SECONDS = 600
_STATE_TOKEN_TYPE = "connector_oauth_state"

ReturnTo = Literal["settings", "onboarding"]
_DEFAULT_RETURN_TO: ReturnTo = "settings"
_VALID_RETURN_TO: frozenset[str] = frozenset({"settings", "onboarding"})


class StateTokenPayload(NamedTuple):
    """Decoded consent-flow state token: who granted consent, and where the
    callback should send them back to (Settings page vs. the "Meet Molly"
    onboarding wizard)."""

    user_id: int
    return_to: ReturnTo


# Refresh a cached access token this many seconds before Google's expiry so
# a token handed to an agent turn cannot die mid-turn.
_EXPIRY_SLACK_SECONDS = 300

_HTTP_TIMEOUT_SECONDS = 15.0

# (user_id, provider) → (monotonic_expiry, access_token). Per-worker cache.
_token_cache: dict[tuple[int, str], tuple[float, str]] = {}
_cache_lock = asyncio.Lock()


class ConnectorOAuthError(Exception):
    """A Google OAuth call failed in a way the caller should surface."""


def _jwt_secret() -> str:
    secret = get_settings().SECRET_KEY
    if hasattr(secret, "get_secret_value"):
        secret = secret.get_secret_value()
    return secret


def redirect_uri(provider: ConnectorProvider) -> str:
    """The callback URL registered in the Google Cloud console for *provider*.

    One URI per provider: Google matches the redirect exactly, and a shared
    callback would leave the exchange unable to tell which product's tokens
    it just received without trusting a caller-supplied parameter.
    """
    settings = get_settings()
    base = settings.API_BASE_URL or f"http://localhost:{settings.API_PORT}"
    return f"{base}/api/v1/connections/{provider_slug(provider)}/callback"


def create_state_token(user_id: int, return_to: ReturnTo = _DEFAULT_RETURN_TO) -> str:
    """Mint the ``state`` JWT that survives the round-trip through Google.

    ``return_to`` tells the callback where to send the browser once the
    connection is stored — back to Settings (default) or back to the "Meet
    Molly" onboarding wizard.
    """
    from datetime import UTC, datetime, timedelta  # noqa: PLC0415

    settings = get_settings()
    payload = {
        "exp": datetime.now(UTC) + timedelta(seconds=_STATE_TOKEN_EXPIRE_SECONDS),
        "sub": str(user_id),
        "type": _STATE_TOKEN_TYPE,
        "return_to": return_to,
    }
    return jwt.encode(payload, _jwt_secret(), algorithm=settings.ALGORITHM)


def decode_state_token(token: str) -> StateTokenPayload:
    """Validate a consent-flow state token and return the user id + return_to.

    Raises ``jwt.InvalidTokenError`` if expired, malformed, or of a
    different token type (an access token must not pass as state). A
    missing or unrecognized ``return_to`` claim falls back to ``"settings"``
    so state tokens minted before this claim existed (in-flight OAuth
    round-trips at deploy time) keep working.
    """
    settings = get_settings()
    payload = jwt.decode(token, _jwt_secret(), algorithms=[settings.ALGORITHM])
    if payload.get("type") != _STATE_TOKEN_TYPE:
        raise jwt.InvalidTokenError("Not a connector OAuth state token")
    return_to = payload.get("return_to")
    if return_to not in _VALID_RETURN_TO:
        return_to = _DEFAULT_RETURN_TO
    return StateTokenPayload(user_id=int(payload["sub"]), return_to=return_to)


def build_authorize_url(
    user_id: int,
    provider: ConnectorProvider,
    return_to: ReturnTo = _DEFAULT_RETURN_TO,
) -> str:
    """Build Google's consent URL for *provider*.

    ``access_type=offline`` + ``prompt=consent`` force a refresh token to be
    issued even on re-connects — without them Google returns one only on the
    very first consent, and a user re-connecting after a disconnect would
    land in a connection row with nothing to refresh from.
    """
    settings = get_settings()
    params = {
        "client_id": settings.GOOGLE_CLIENT_ID,
        "redirect_uri": redirect_uri(provider),
        "response_type": "code",
        "scope": " ".join(provider_scopes(provider)),
        "access_type": "offline",
        "prompt": "consent",
        "state": create_state_token(user_id, return_to=return_to),
    }
    return f"{GOOGLE_AUTH_URL}?{urlencode(params)}"


async def exchange_code(code: str, provider: ConnectorProvider) -> dict:
    """Exchange an authorization code for tokens.

    Returns Google's token response dict (``refresh_token``, ``access_token``,
    ``expires_in``, ``scope``, ``id_token``). Raises ``ConnectorOAuthError``
    on any non-200 or a response missing a refresh token.
    """
    settings = get_settings()
    async with httpx.AsyncClient(timeout=_HTTP_TIMEOUT_SECONDS) as client:
        response = await client.post(
            GOOGLE_TOKEN_URL,
            data={
                "client_id": settings.GOOGLE_CLIENT_ID,
                "client_secret": settings.GOOGLE_CLIENT_SECRET.get_secret_value(),
                "code": code,
                "grant_type": "authorization_code",
                "redirect_uri": redirect_uri(provider),
            },
        )
    if response.status_code != 200:
        logger.warning(
            "connector_code_exchange_failed",
            status_code=response.status_code,
            body=response.text[:200],
        )
        raise ConnectorOAuthError("Google rejected the authorization code")
    payload = response.json()
    if not payload.get("refresh_token"):
        # Can happen if a client-side flow stripped access_type=offline.
        raise ConnectorOAuthError("Google returned no refresh token")
    return payload


def email_from_id_token(id_token: str | None) -> str | None:
    """Extract the account email from the token response's ``id_token``.

    Signature verification is deliberately skipped: the JWT arrived in the
    body of a direct TLS response from Google's token endpoint moments ago —
    it is trusted transport, not an inbound credential.
    """
    if not id_token:
        return None
    try:
        claims = jwt.decode(id_token, options={"verify_signature": False})
        return claims.get("email")
    except jwt.InvalidTokenError:
        return None


async def get_access_token(
    db: AsyncSession,
    user_id: int,
    provider: ConnectorProvider,
) -> str | None:
    """Return a valid access token for the user's connection, or ``None``.

    ``None`` means "no working connection" — never connected, disconnected,
    or the refresh token died (the connection row is flagged ``error`` in
    that case so the UI prompts a reconnect).
    """
    cache_key = (user_id, provider.value)
    async with _cache_lock:
        cached = _token_cache.get(cache_key)
        if cached and cached[0] > time.monotonic():
            return cached[1]

    connection = await user_connection_service.get_connection(db, user_id, provider)
    if connection is None:
        return None
    refresh_token = connection.refresh_token_decrypted
    if not refresh_token:
        return None

    settings = get_settings()
    async with httpx.AsyncClient(timeout=_HTTP_TIMEOUT_SECONDS) as client:
        response = await client.post(
            GOOGLE_TOKEN_URL,
            data={
                "client_id": settings.GOOGLE_CLIENT_ID,
                "client_secret": settings.GOOGLE_CLIENT_SECRET.get_secret_value(),
                "refresh_token": refresh_token,
                "grant_type": "refresh_token",
            },
        )

    if response.status_code != 200:
        body = response.text[:200]
        logger.warning(
            "connector_token_refresh_failed",
            user_id=user_id,
            provider=provider.value,
            status_code=response.status_code,
            body=body,
        )
        # invalid_grant = the refresh token is dead (revoked at Google,
        # expired, or account password reset). Flag the row so the UI can
        # prompt a reconnect. Other statuses (5xx, network blips at Google)
        # are transient: return None for this turn but leave the row active.
        if response.status_code == 400 and "invalid_grant" in body:
            await user_connection_service.mark_connection_error(
                db, user_id, provider, "Google revoked the connection (invalid_grant)"
            )
        return None

    payload = response.json()
    access_token = payload.get("access_token")
    if not access_token:
        return None
    expires_in = int(payload.get("expires_in", 3600))
    ttl = max(expires_in - _EXPIRY_SLACK_SECONDS, 60)

    async with _cache_lock:
        _token_cache[cache_key] = (time.monotonic() + ttl, access_token)

    await user_connection_service.touch_connection(db, user_id, provider)
    return access_token


def drop_cached_token(user_id: int, provider: ConnectorProvider) -> None:
    """Forget a cached access token (used on disconnect).

    Sync + lock-free on purpose: a plain dict.pop is atomic under the GIL,
    and disconnect must not await a lock held across a slow refresh.
    """
    _token_cache.pop((user_id, provider.value), None)


async def revoke_refresh_token(refresh_token: str) -> bool:
    """Best-effort revocation at Google. Returns True when Google confirmed.

    Failure is logged, not raised — the caller deletes the stored connection
    either way, and a revoke that Google missed only leaves a token that can
    do nothing once its row (and thus any future refresh) is gone.
    """
    try:
        async with httpx.AsyncClient(timeout=_HTTP_TIMEOUT_SECONDS) as client:
            # In the form body, never the query: the request URL is logged.
            response = await client.post(
                GOOGLE_REVOKE_URL, data={"token": refresh_token}
            )
        if response.status_code == 200:
            return True
        logger.warning(
            "connector_revoke_failed",
            status_code=response.status_code,
            body=response.text[:200],
        )
    except httpx.HTTPError:
        logger.warning("connector_revoke_failed", exc_info=True)
    return False
