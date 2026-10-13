"""Wire credentials (HTTP headers) for any connector auth kind.

``headers_for(db, user, slug)`` is the single answer to "what do I send to
this connector's MCP server for this user":

=====================  ======================================================
google                 ``Authorization: Bearer`` from ``connector_token_service``
mcp_oauth /            cached access token; refreshed (and the rotated refresh
oauth_preregistered    token stored) when it expires within 60 s
api_key                ``{header_name: value_prefix + key}``
platform_key           the platform's own key from env (no per-user state)
carrier_integration    not applicable (no MCP server) -> ``NotConnected``
=====================  ======================================================

``invalid_grant`` marks the connection ``error`` and raises ``ReconnectRequired``.
"""

from __future__ import annotations

from datetime import UTC, datetime, timedelta
from typing import Any

import structlog
from fleetmule_core.connectors.catalog import get_connector
from fleetmule_core.connectors.types import ConnectorAuthKind, ConnectorDefinition
from fleetmule_core.models.user_connection import ConnectionStatus, ConnectorProvider
from fleetmule_core.services import user_connection_service
from sqlalchemy.ext.asyncio import AsyncSession

from src.services import connector_token_service
from src.services.connectors import oauth_flow, token_cache
from src.services.connectors.env import env_value
from src.services.connectors.errors import (
    ConnectorUnavailable,
    NotConnected,
    ReconnectRequired,
)

logger = structlog.get_logger(__name__)

#: Refresh when the token expires within this many seconds.
REFRESH_SKEW_SECONDS = token_cache.EXPIRY_SLACK_SECONDS
#: Cache ceiling for tokens that report no expiry.
_NO_EXPIRY_CACHE_SECONDS = 900


def _user_id(user: Any) -> int:
    return int(getattr(user, "id", user))


def _bearer(token: str) -> dict[str, str]:
    return {"Authorization": f"Bearer {token}"}


def _valid_access_token(connection: Any) -> str | None:
    """The stored access token if it outlives the refresh skew."""
    token = getattr(connection, "access_token_decrypted", None)
    if not token:
        return None
    expires_at = connection.access_token_expires_at
    if expires_at is None:
        return token
    if expires_at.tzinfo is None:
        expires_at = expires_at.replace(tzinfo=UTC)
    if expires_at > datetime.now(UTC) + timedelta(seconds=REFRESH_SKEW_SECONDS):
        return token
    return None


def _cache_ttl(connection: Any) -> int:
    expires_at = connection.access_token_expires_at
    if expires_at is None:
        return _NO_EXPIRY_CACHE_SECONDS
    if expires_at.tzinfo is None:
        expires_at = expires_at.replace(tzinfo=UTC)
    return int((expires_at - datetime.now(UTC)).total_seconds()) - REFRESH_SKEW_SECONDS


async def _mark_dead(
    db: AsyncSession, user_id: int, slug: str, reason: str
) -> ReconnectRequired:
    await user_connection_service.mark_connection_error(db, user_id, slug, reason)
    # Committed here, not left to the caller: the exception we raise next
    # makes most callers roll back, and the flag is the whole point. Side
    # effect: whatever else the caller session holds commits with it.
    await db.commit()
    await token_cache.drop(user_id, slug)
    return ReconnectRequired(reason)


async def _oauth_headers(
    db: AsyncSession, user_id: int, defn: ConnectorDefinition
) -> dict[str, str]:
    slug = defn.slug
    cached = await token_cache.get(user_id, slug)
    if cached:
        return _bearer(cached)

    # One refresh at a time per (user, connector) across processes: with
    # rotating refresh tokens a second concurrent refresh would spend a token
    # the first already replaced.
    async with token_cache.refresh_lock(user_id, slug):
        cached = await token_cache.get(user_id, slug)
        if cached:
            return _bearer(cached)

        connection = await user_connection_service.get_connection(db, user_id, slug)
        if connection is None:
            raise NotConnected(f"{slug} is not connected")
        # Re-read: another process may have refreshed while we waited.
        await db.refresh(connection)
        if connection.status == ConnectionStatus.error:
            raise ReconnectRequired(connection.last_error or "connection is in error")

        token = _valid_access_token(connection)
        if token:
            await token_cache.put(user_id, slug, token, _cache_ttl(connection))
            return _bearer(token)

        refresh_token = connection.refresh_token_decrypted
        if not refresh_token:
            raise await _mark_dead(
                db, user_id, slug, "access token expired, no refresh token"
            )

        try:
            client = oauth_flow.client_from_connection(connection, defn)
        except ReconnectRequired as exc:
            raise await _mark_dead(db, user_id, slug, str(exc)) from exc

        tokens = None
        for _attempt in range(2):
            try:
                tokens = await oauth_flow.refresh_access_token(client, refresh_token)
                break
            except oauth_flow.OAuthExchangeError as exc:
                if exc.code != "invalid_client":
                    raise
                # The server forgot the client this grant was issued to: only
                # reconnecting helps, so say so instead of failing every call.
                raise await _mark_dead(
                    db, user_id, slug, "client registration no longer valid"
                ) from exc
            except oauth_flow.InvalidGrant:
                # A concurrent refresh may have rotated the token under us.
                # Only a refresh token that is unchanged since we read it is
                # proof the grant is dead.
                await db.refresh(connection)
                current = _valid_access_token(connection)
                if current:
                    await token_cache.put(
                        user_id, slug, current, _cache_ttl(connection)
                    )
                    return _bearer(current)
                latest = connection.refresh_token_decrypted
                if latest and latest != refresh_token:
                    refresh_token = latest
                    continue
                raise await _mark_dead(
                    db, user_id, slug, "Provider revoked the connection (invalid_grant)"
                ) from None
        if tokens is None:  # pragma: no cover - loop always breaks or raises
            raise await _mark_dead(db, user_id, slug, "refresh failed")

        await user_connection_service.update_access_token(
            db,
            user_id,
            slug,
            access_token=tokens.access_token,
            access_token_expires_at=tokens.expires_at,
            refresh_token=tokens.refresh_token,
        )
        await user_connection_service.touch_connection(db, user_id, slug)
        await db.commit()
        ttl = (
            int((tokens.expires_at - datetime.now(UTC)).total_seconds())
            - REFRESH_SKEW_SECONDS
            if tokens.expires_at
            else _NO_EXPIRY_CACHE_SECONDS
        )
        await token_cache.put(user_id, slug, tokens.access_token, ttl)
        return _bearer(tokens.access_token)


async def _google_headers(
    db: AsyncSession, user_id: int, defn: ConnectorDefinition
) -> dict[str, str]:
    provider = ConnectorProvider(defn.slug)
    token = await connector_token_service.get_access_token(db, user_id, provider)
    await db.commit()  # persist last_used_at / error flag from the mint
    if token is None:
        connection = await user_connection_service.get_connection(db, user_id, provider)
        if connection is not None and connection.status == ConnectionStatus.error:
            raise ReconnectRequired(connection.last_error or "connection is in error")
        raise NotConnected(f"{defn.slug} is not connected")
    return _bearer(token)


async def _api_key_headers(
    db: AsyncSession, user_id: int, defn: ConnectorDefinition
) -> dict[str, str]:
    cfg = defn.api_key
    if cfg is None:
        raise ConnectorUnavailable(f"{defn.slug} has no API key config")
    connection = await user_connection_service.get_connection(db, user_id, defn.slug)
    if connection is None:
        raise NotConnected(f"{defn.slug} is not connected")
    key = getattr(connection, "access_token_decrypted", None)
    if not key:
        raise ReconnectRequired("stored API key could not be read")
    await user_connection_service.touch_connection(db, user_id, defn.slug)
    await db.commit()
    return {cfg.header_name: f"{cfg.value_prefix}{key}"}


def platform_key_headers(defn: ConnectorDefinition) -> dict[str, str]:
    key = env_value(defn.platform_key_env or "")
    if not key:
        raise ConnectorUnavailable(f"{defn.slug} platform key is not configured")
    header = defn.platform_key_header or "Authorization"
    return {header: f"Bearer {key}" if header.lower() == "authorization" else key}


async def headers_for(db: AsyncSession, user: Any, slug: str) -> dict[str, str]:
    """Wire headers for *slug* on behalf of *user* (a ``User`` or a user id)."""
    defn = get_connector(slug)
    if defn is None:
        raise NotConnected(f"unknown connector {slug}", code="unknown_connector")
    user_id = _user_id(user)
    match defn.auth_kind:
        case ConnectorAuthKind.GOOGLE:
            return await _google_headers(db, user_id, defn)
        case ConnectorAuthKind.MCP_OAUTH | ConnectorAuthKind.OAUTH_PREREGISTERED:
            return await _oauth_headers(db, user_id, defn)
        case ConnectorAuthKind.API_KEY:
            return await _api_key_headers(db, user_id, defn)
        case ConnectorAuthKind.PLATFORM_KEY:
            return platform_key_headers(defn)
        case _:
            raise NotConnected(f"{slug} has no MCP credentials", code="not_applicable")
