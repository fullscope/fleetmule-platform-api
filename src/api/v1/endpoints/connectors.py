"""Molly connectors directory: catalog, connect/disconnect, credentials.

Two routers:

- ``router`` mounted at ``/users/me/connectors`` (authorize, api-key, delete,
  credentials), user-scoped like ``/users/me/connections``.
- ``public_router`` mounted at ``/connectors``: the authenticated catalog and
  the unauthenticated OAuth callback (identity comes from the signed state).

No ``agent:*`` tags anywhere: Molly must never be able to list, connect,
sever or read credentials of a connector through the MCP tool surface.

Google connectors keep their legacy routes and per-product callback URI
(``/connections/{slug}/callback``, registered in the Google console); this
module only *starts* a Google flow through the legacy service so the web
directory can treat every connector uniformly.

``credentials`` uses ``CurrentUser`` exactly like
``GET /users/me/connections/{slug}/token``: the Telegram bot authenticates
with its shared key + user headers, which ``CurrentUser`` already resolves.
"""

from __future__ import annotations

import jwt
import structlog
from fastapi import APIRouter, HTTPException, status
from fastapi.responses import RedirectResponse
from fleetmule_core.connectors.catalog import connector_availability, get_connector
from fleetmule_core.connectors.types import (
    ConnectorAuthKind,
    ConnectorAvailability,
    ConnectorDefinition,
)
from fleetmule_core.exceptions import NotFound, PermissionDenied
from fleetmule_core.models.user_connection import ConnectorProvider
from fleetmule_core.services import (
    client_service,
    mcp_oauth_client_service,
    user_connection_service,
)

from src.api.deps import AsyncSessionDep, CurrentUser
from src.schemas.connector_catalog import (
    ConnectorApiKeyRequest,
    ConnectorAuthorizeRequest,
    ConnectorAuthorizeResponse,
    ConnectorCard,
    ConnectorCatalogRead,
    ConnectorCredentialsRead,
)
from src.services import connector_token_service
from src.services.connectors import cards, credentials, oauth_flow, probe, token_cache
from src.services.connectors.env import connector_env
from src.services.connectors.errors import (
    ConnectorError,
    ConnectorUnavailable,
    DiscoveryError,
    NotConnected,
    OAuthExchangeError,
    ReconnectRequired,
    RegistrationError,
)
from src.settings import get_settings

router = APIRouter()
public_router = APIRouter()
logger = structlog.get_logger(__name__)

_OAUTH_KINDS = {
    ConnectorAuthKind.GOOGLE,
    ConnectorAuthKind.MCP_OAUTH,
    ConnectorAuthKind.OAUTH_PREREGISTERED,
}
_RETURN_PATHS = {
    "settings": "/settings/connectors",
    "onboarding": "/welcome",
    "chat": "/chat",
}


def _error(code: int, error_code: str, message: str = "") -> HTTPException:
    return HTTPException(
        status_code=code, detail={"code": error_code, "message": message or error_code}
    )


def _definition(slug: str) -> ConnectorDefinition:
    defn = get_connector(slug)
    if defn is None:
        raise _error(status.HTTP_404_NOT_FOUND, "unknown_connector")
    return defn


def _redirect(
    return_to: str, slug: str, *, error: str | None = None
) -> RedirectResponse:
    base = get_settings().FRONTEND_BASE_URL
    path = _RETURN_PATHS.get(return_to, _RETURN_PATHS["settings"])
    query = (
        f"connected={slug}"
        if error is None
        else f"connect_error={error}&connector={slug}"
    )
    return RedirectResponse(
        url=f"{base}{path}?{query}", status_code=status.HTTP_302_FOUND
    )


# ── catalog ──────────────────────────────────────────────────────────────────


@public_router.get("/catalog", response_model=ConnectorCatalogRead)
async def get_catalog(
    db: AsyncSessionDep,
    current_user: CurrentUser,
    client_id: int | None = None,
) -> ConnectorCatalogRead:
    """Every connector with the caller's connection state.

    With ``client_id`` the caller must belong to that carrier; Fleet connectors
    then also report the carrier's Carrier Integrations status.
    """
    if client_id is not None:
        try:
            await client_service.resolve_for_user(db, current_user, hint=client_id)
        except NotFound as exc:
            raise _error(status.HTTP_404_NOT_FOUND, "carrier_not_found") from exc
        except PermissionDenied as exc:
            raise _error(status.HTTP_403_FORBIDDEN, "no_carrier_access") from exc
    return await cards.build_catalog(db, current_user.id, client_id)


# ── authorize / callback ─────────────────────────────────────────────────────


@router.post("/{slug}/authorize", response_model=ConnectorAuthorizeResponse)
async def authorize_connector(
    slug: str,
    db: AsyncSessionDep,
    current_user: CurrentUser,
    body: ConnectorAuthorizeRequest | None = None,
) -> ConnectorAuthorizeResponse:
    """Start consent for a google / mcp_oauth / oauth_preregistered connector."""
    defn = _definition(slug)
    if defn.auth_kind not in _OAUTH_KINDS:
        raise _error(status.HTTP_400_BAD_REQUEST, "wrong_auth_kind")
    availability = connector_availability(defn, connector_env())
    if availability == ConnectorAvailability.COMING_SOON:
        raise _error(status.HTTP_409_CONFLICT, "coming_soon")
    if availability == ConnectorAvailability.NOT_CONFIGURED:
        raise _error(status.HTTP_409_CONFLICT, "not_configured")

    return_to = body.return_to if body is not None else "settings"
    if defn.auth_kind == ConnectorAuthKind.GOOGLE:
        # Legacy flow + legacy callback URI; it only knows two return targets.
        legacy_return = "onboarding" if return_to == "onboarding" else "settings"
        return ConnectorAuthorizeResponse(
            authorize_url=connector_token_service.build_authorize_url(
                current_user.id, ConnectorProvider(slug), return_to=legacy_return
            )
        )
    try:
        url = await oauth_flow.build_authorize_url(
            db, current_user.id, defn, return_to=return_to
        )
        await db.commit()  # persists a fresh dynamic registration
    except ConnectorUnavailable as exc:
        raise _error(status.HTTP_409_CONFLICT, "not_configured") from exc
    except RegistrationError as exc:
        logger.warning("connector_registration_failed", slug=slug, error=str(exc))
        raise _error(status.HTTP_502_BAD_GATEWAY, exc.code) from exc
    except DiscoveryError as exc:
        logger.warning("connector_discovery_failed", slug=slug, error=str(exc))
        raise _error(status.HTTP_502_BAD_GATEWAY, "discovery_failed") from exc
    return ConnectorAuthorizeResponse(authorize_url=url)


@public_router.get("/{slug}/callback", include_in_schema=False)
async def connector_callback(
    slug: str,
    db: AsyncSessionDep,
    state: str | None = None,
    code: str | None = None,
    error: str | None = None,
    iss: str | None = None,
) -> RedirectResponse:
    """OAuth landing. Every failure redirects back to the web app."""
    decoded: oauth_flow.StatePayload | None = None
    if state:
        try:
            decoded = oauth_flow.decode_state(state)
        except jwt.InvalidTokenError:
            decoded = None
    return_to = decoded.return_to if decoded else "settings"

    if error:
        reason = "consent_denied" if error == "access_denied" else "provider_error"
        return _redirect(return_to, slug, error=reason)
    if decoded is None:
        return _redirect("settings", slug, error="expired_state")
    if not code or decoded.slug != slug:
        return _redirect(return_to, slug, error="invalid_callback")

    defn = get_connector(slug)
    if defn is None or defn.auth_kind not in (
        ConnectorAuthKind.MCP_OAUTH,
        ConnectorAuthKind.OAUTH_PREREGISTERED,
    ):
        return _redirect(return_to, slug, error="invalid_callback")

    try:
        if iss and defn.auth_kind == ConnectorAuthKind.MCP_OAUTH:
            # RFC 9207 mix-up defence: the response must come from the issuer
            # we registered with.
            registered = await mcp_oauth_client_service.get_by_slug(db, slug)
            if registered is not None and registered.issuer.rstrip("/") != iss.rstrip(
                "/"
            ):
                return _redirect(return_to, slug, error="issuer_mismatch")
        await oauth_flow.complete_authorization(db, defn, decoded, code)
        await token_cache.drop(decoded.user_id, slug)
        await db.commit()
    except OAuthExchangeError as exc:
        await db.rollback()
        logger.warning("connector_callback_exchange_failed", slug=slug, error=str(exc))
        return _redirect(
            return_to,
            slug,
            error="registration_stale"
            if exc.code == "invalid_client"
            else "exchange_failed",
        )
    except ConnectorError as exc:
        await db.rollback()
        logger.warning("connector_callback_failed", slug=slug, error=str(exc))
        return _redirect(return_to, slug, error="exchange_failed")
    except Exception:
        logger.exception("connector_callback_store_failed", slug=slug)
        await db.rollback()
        return _redirect(return_to, slug, error="server_error")
    logger.info("connector_connected", user_id=decoded.user_id, slug=slug)
    return _redirect(return_to, slug)


# ── api key ──────────────────────────────────────────────────────────────────


@router.put("/{slug}/api-key", response_model=ConnectorCard)
async def put_api_key(
    slug: str,
    body: ConnectorApiKeyRequest,
    db: AsyncSessionDep,
    current_user: CurrentUser,
) -> ConnectorCard:
    """Validate a pasted key with a live ``list_tools`` and store it encrypted."""
    defn = _definition(slug)
    if defn.auth_kind != ConnectorAuthKind.API_KEY or defn.api_key is None:
        raise _error(status.HTTP_400_BAD_REQUEST, "wrong_auth_kind")
    if defn.coming_soon or not defn.mcp_url:
        raise _error(status.HTTP_409_CONFLICT, "coming_soon")
    api_key = body.api_key.strip()
    if not api_key:
        raise _error(status.HTTP_422_UNPROCESSABLE_ENTITY, "invalid_api_key")

    headers = {defn.api_key.header_name: f"{defn.api_key.value_prefix}{api_key}"}
    try:
        await probe.list_tool_names(defn.mcp_url, headers)
    except probe.ProbeAuthRejected as exc:
        raise _error(
            status.HTTP_422_UNPROCESSABLE_ENTITY,
            "invalid_api_key",
            "The service rejected this key.",
        ) from exc
    except (probe.ProbeFailed, DiscoveryError) as exc:
        raise _error(
            status.HTTP_502_BAD_GATEWAY,
            "connector_unreachable",
            "Couldn't reach the service to verify the key.",
        ) from exc

    await user_connection_service.upsert_api_key_connection(
        db, current_user.id, slug, api_key=api_key
    )
    await db.commit()
    await token_cache.drop(current_user.id, slug)
    logger.info("connector_api_key_saved", user_id=current_user.id, slug=slug)
    return await cards.build_card(db, current_user.id, defn)


# ── disconnect ───────────────────────────────────────────────────────────────


@router.delete("/{slug}", status_code=status.HTTP_204_NO_CONTENT)
async def disconnect_connector(
    slug: str,
    db: AsyncSessionDep,
    current_user: CurrentUser,
) -> None:
    """Best-effort revoke at the provider, then delete the stored connection."""
    defn = _definition(slug)
    if defn.auth_kind in (
        ConnectorAuthKind.PLATFORM_KEY,
        ConnectorAuthKind.CARRIER_INTEGRATION,
    ):
        raise _error(status.HTTP_400_BAD_REQUEST, "not_disconnectable")
    provider: ConnectorProvider | str = (
        ConnectorProvider(slug) if defn.auth_kind == ConnectorAuthKind.GOOGLE else slug
    )
    connection = await user_connection_service.get_connection(
        db, current_user.id, provider
    )
    if connection is None:
        raise _error(status.HTTP_404_NOT_FOUND, "not_connected")

    refresh_token = connection.refresh_token_decrypted
    if defn.auth_kind == ConnectorAuthKind.GOOGLE:
        if refresh_token:
            await connector_token_service.revoke_refresh_token(refresh_token)
        connector_token_service.drop_cached_token(current_user.id, provider)  # type: ignore[arg-type]
    elif defn.auth_kind in (
        ConnectorAuthKind.MCP_OAUTH,
        ConnectorAuthKind.OAUTH_PREREGISTERED,
    ):
        token = refresh_token or connection.access_token_decrypted
        if token:
            await oauth_flow.revoke(
                db, defn, token=token, is_refresh_token=bool(refresh_token)
            )
    await token_cache.drop(current_user.id, slug)
    await user_connection_service.delete_connection(db, current_user.id, provider)
    await db.commit()
    logger.info("connector_disconnected", user_id=current_user.id, slug=slug)


# ── credentials (bot / in-process consumers) ─────────────────────────────────


@router.get("/{slug}/credentials", response_model=ConnectorCredentialsRead)
async def get_connector_credentials(
    slug: str,
    db: AsyncSessionDep,
    current_user: CurrentUser,
) -> ConnectorCredentialsRead:
    """Wire headers for one connector's MCP server, for the calling user.

    Same auth as ``GET /users/me/connections/{slug}/token`` (the Telegram bot's
    shared key + user headers resolve through ``CurrentUser``).
    """
    defn = _definition(slug)
    try:
        headers = await credentials.headers_for(db, current_user, slug)
    except ReconnectRequired as exc:
        raise _error(status.HTTP_409_CONFLICT, "reconnect_required") from exc
    except ConnectorUnavailable as exc:
        raise _error(status.HTTP_404_NOT_FOUND, "not_configured") from exc
    except NotConnected as exc:
        raise _error(status.HTTP_404_NOT_FOUND, exc.code) from exc
    except OAuthExchangeError as exc:
        # Transient token-endpoint trouble: not a reason to flag the grant.
        raise _error(status.HTTP_502_BAD_GATEWAY, "token_refresh_failed") from exc
    return ConnectorCredentialsRead(
        slug=slug,
        mcp_url=defn.mcp_url,
        transport=str(getattr(defn.transport, "value", defn.transport)),
        headers=headers,
    )
