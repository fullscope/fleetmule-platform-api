"""Molly connectors directory: catalog, connect/disconnect, credentials.

Two routers:

- ``router`` mounted at ``/users/me/connectors`` (authorize, complete,
  api-key, delete, credentials), user-scoped like ``/users/me/connections``.
- ``public_router`` mounted at ``/connectors``: the authenticated catalog and
  the unauthenticated OAuth callback (identity comes from the signed state).

No ``agent:*`` tags anywhere: Molly must never be able to list, connect,
sever or read credentials of a connector through the MCP tool surface.

OAuth completion is split in two so the browser that finishes consent is the
signed-in user who started it (RFC 6749 section 10.12): the unauthenticated
``/connectors/{slug}/callback`` only validates the state and redirects to the
web app, which then calls the authenticated ``POST .../complete``. That is the
step that checks the state belongs to the caller, claims its nonce once, and
exchanges the code.

Google connectors keep their legacy routes and per-product callback URI
(``/connections/{slug}/callback``, registered in the Google console); this
module only *starts* a Google flow through the legacy service so the web
directory can treat every connector uniformly.

``credentials`` uses ``CurrentUser`` exactly like
``GET /users/me/connections/{slug}/token``: the Telegram bot authenticates
with its shared key + user headers, which ``CurrentUser`` already resolves.
"""

from __future__ import annotations

from urllib.parse import urlencode

import jwt
import structlog
from fastapi import APIRouter, Depends, HTTPException, status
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
    user_connection_service,
)

from src.api.deps import AsyncSessionDep, CurrentUser
from src.api.v1.endpoints.mcp_connectors import require_bot_key
from src.schemas.connector_catalog import (
    ConnectorApiKeyRequest,
    ConnectorAuthorizeRequest,
    ConnectorAuthorizeResponse,
    ConnectorCard,
    ConnectorCatalogRead,
    ConnectorCompleteRequest,
    ConnectorCompleteResponse,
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


_MESSAGES = {
    "unknown_connector": "Unknown connector.",
    "wrong_auth_kind": "This connector does not connect that way.",
    "coming_soon": "This connector is coming soon.",
    "not_configured": "This connector is not available yet.",
    "carrier_not_found": "Carrier not found.",
    "no_carrier_access": "You do not have access to this carrier.",
    "expired_state": "The connection attempt expired. Please try again.",
    "invalid_callback": "The connection response was not valid. Please try again.",
    "state_user_mismatch": "This connection attempt belongs to a different user.",
    "state_already_used": "This connection attempt was already used. Please start again.",
    "registration_stale": "The service reset its registration. Please try connecting again.",
    "issuer_mismatch": "The service response could not be verified.",
    "exchange_failed": "The service rejected the connection. Please try again.",
    "server_error": "Something went wrong. Please try again.",
    "not_disconnectable": "This connector cannot be disconnected.",
    "not_connected": "This connector is not connected.",
    "discovery_failed": "Could not reach the service. Please try again later.",
    "registration_failed": "Could not register with the service. Please try again later.",
    "registration_unsupported": "This service does not support automatic connection yet.",
}


def _error(code: int, error_code: str, message: str = "") -> HTTPException:
    text = message or _MESSAGES.get(error_code, "Request failed.")
    return HTTPException(status_code=code, detail={"code": error_code, "message": text})


def _definition(slug: str) -> ConnectorDefinition:
    defn = get_connector(slug)
    if defn is None:
        raise _error(status.HTTP_404_NOT_FOUND, "unknown_connector")
    return defn


def _web_redirect(path: str, params: dict[str, str]) -> RedirectResponse:
    base = get_settings().FRONTEND_BASE_URL
    return RedirectResponse(
        url=f"{base}{path}?{urlencode(params)}", status_code=status.HTTP_302_FOUND
    )


def _redirect(
    return_to: str, slug: str, *, error: str | None = None
) -> RedirectResponse:
    """302 to the web app. *slug* is validated against the catalog first."""
    path = _RETURN_PATHS.get(return_to, _RETURN_PATHS["settings"])
    known = slug if get_connector(slug) is not None else ""
    if error is None:
        return _web_redirect(path, {"connected": known})
    params = {"connect_error": error}
    if known:
        params["connector"] = known
    return _web_redirect(path, params)


# ── catalog ──────────────────────────────────────────────────────────────────


@public_router.get(
    "/catalog",
    response_model=ConnectorCatalogRead,
    operation_id="get_connector_catalog",
)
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


@router.post(
    "/{slug}/authorize",
    response_model=ConnectorAuthorizeResponse,
    operation_id="authorize_connector",
)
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
    state: str | None = None,
    code: str | None = None,
    error: str | None = None,
    iss: str | None = None,
) -> RedirectResponse:
    """OAuth landing (unauthenticated). Exchanges nothing.

    Whoever lands here is whichever browser the provider redirected, not
    necessarily the user who started the flow. So this only checks the state's
    signature, expiry and slug and hands ``code`` + ``state`` to the web app,
    which posts them to the authenticated ``/complete`` endpoint.
    """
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
    defn = get_connector(slug)
    if (
        not code
        or defn is None
        or decoded.slug != slug
        or defn.auth_kind
        not in (ConnectorAuthKind.MCP_OAUTH, ConnectorAuthKind.OAUTH_PREREGISTERED)
    ):
        return _redirect(return_to, slug, error="invalid_callback")

    params = {"slug": slug, "code": code, "state": state or ""}
    if iss:
        params["iss"] = iss
    return _web_redirect(f"{_RETURN_PATHS['settings']}/complete", params)


@router.post(
    "/{slug}/complete",
    response_model=ConnectorCompleteResponse,
    operation_id="complete_connector",
)
async def complete_connector(
    slug: str,
    body: ConnectorCompleteRequest,
    db: AsyncSessionDep,
    current_user: CurrentUser,
) -> ConnectorCompleteResponse:
    """Finish an OAuth flow as the signed-in user.

    The state must have been minted for *this* user and connector, still be
    valid, and not have been used before; only then is the code exchanged and
    the connection stored.
    """
    defn = _definition(slug)
    if defn.auth_kind not in (
        ConnectorAuthKind.MCP_OAUTH,
        ConnectorAuthKind.OAUTH_PREREGISTERED,
    ):
        raise _error(status.HTTP_400_BAD_REQUEST, "wrong_auth_kind")
    try:
        decoded = oauth_flow.decode_state(body.state)
    except jwt.InvalidTokenError as exc:
        raise _error(status.HTTP_400_BAD_REQUEST, "expired_state") from exc
    if decoded.slug != slug:
        raise _error(status.HTTP_400_BAD_REQUEST, "invalid_callback")
    if decoded.user_id != current_user.id:
        # Someone else's flow (the account-linking CSRF shape). Checked before
        # the nonce is claimed so it cannot burn the legitimate user's state.
        logger.warning(
            "connector_complete_state_user_mismatch",
            slug=slug,
            user_id=current_user.id,
        )
        raise _error(status.HTTP_403_FORBIDDEN, "state_user_mismatch")
    if not await token_cache.claim_once(
        f"state:{decoded.nonce}", oauth_flow.STATE_EXPIRE_SECONDS
    ):
        raise _error(status.HTTP_409_CONFLICT, "state_already_used")

    try:
        await oauth_flow.complete_authorization(
            db, defn, decoded, body.code, iss=body.iss
        )
        await db.commit()
    except OAuthExchangeError as exc:
        await db.rollback()
        logger.warning("connector_complete_exchange_failed", slug=slug, code=exc.code)
        code = (
            exc.code
            if exc.code in ("registration_stale", "issuer_mismatch")
            else "exchange_failed"
        )
        raise _error(status.HTTP_400_BAD_REQUEST, code) from exc
    except ConnectorUnavailable as exc:
        await db.rollback()
        raise _error(status.HTTP_409_CONFLICT, "not_configured") from exc
    except ConnectorError as exc:
        await db.rollback()
        logger.warning("connector_complete_failed", slug=slug, error=str(exc))
        raise _error(status.HTTP_400_BAD_REQUEST, "exchange_failed") from exc
    except Exception as exc:
        logger.exception("connector_complete_store_failed", slug=slug)
        await db.rollback()
        raise _error(status.HTTP_500_INTERNAL_SERVER_ERROR, "server_error") from exc
    await token_cache.drop(current_user.id, slug)
    logger.info("connector_connected", user_id=current_user.id, slug=slug)
    return ConnectorCompleteResponse(
        card=await cards.build_card(db, current_user.id, defn),
        return_to=decoded.return_to,
    )


# ── api key ──────────────────────────────────────────────────────────────────


@router.put("/{slug}/api-key", response_model=ConnectorCard, operation_id="put_api_key")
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


@router.delete(
    "/{slug}",
    status_code=status.HTTP_204_NO_CONTENT,
    operation_id="disconnect_connector",
)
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
                connection, defn, token=token, is_refresh_token=bool(refresh_token)
            )
    await token_cache.drop(current_user.id, slug)
    await user_connection_service.delete_connection(db, current_user.id, provider)
    await db.commit()
    logger.info("connector_disconnected", user_id=current_user.id, slug=slug)


# ── credentials (bot / in-process consumers) ─────────────────────────────────


@router.get(
    "/{slug}/credentials",
    response_model=ConnectorCredentialsRead,
    operation_id="get_connector_credentials",
    dependencies=[Depends(require_bot_key)],
    include_in_schema=False,
)
async def get_connector_credentials(
    slug: str,
    db: AsyncSessionDep,
    current_user: CurrentUser,
) -> ConnectorCredentialsRead:
    """Wire headers for one connector's MCP server, for the calling user.

    Tier-2 bot back-channel only (the Telegram bot and other REST agents): the
    shared bot key is required in addition to the resolved user, exactly like
    ``mcp-connectors/{id}/auth-headers``. A browser JWT alone is refused with
    403, because this route returns raw OAuth access tokens, pasted API keys
    and the platform's own keys; a user must never be able to read them back.
    Web chat mints headers in-process and never calls this route.
    """
    defn = _definition(slug)
    try:
        headers = await credentials.headers_for(db, current_user, slug)
    except ReconnectRequired as exc:
        raise _error(
            status.HTTP_409_CONFLICT,
            "reconnect_required",
            "The connection needs to be reconnected.",
        ) from exc
    except ConnectorUnavailable as exc:
        raise _error(
            status.HTTP_404_NOT_FOUND, "not_configured", "Not configured."
        ) from exc
    except NotConnected as exc:
        raise _error(status.HTTP_404_NOT_FOUND, exc.code, "Not connected.") from exc
    except OAuthExchangeError as exc:
        # Transient token-endpoint trouble: not a reason to flag the grant.
        raise _error(
            status.HTTP_502_BAD_GATEWAY,
            "token_refresh_failed",
            "The provider could not refresh the token.",
        ) from exc
    # Audit trail; never the headers themselves.
    logger.info(
        "connector_credentials_served",
        user_id=current_user.id,
        slug=slug,
        auth_kind=str(defn.auth_kind),
    )
    return ConnectorCredentialsRead(
        slug=slug,
        mcp_url=defn.mcp_url,
        transport=str(getattr(defn.transport, "value", defn.transport)),
        headers=headers,
    )
