"""Per-user external tool connections (Google Workspace products).

Two routers:

- ``router`` — authenticated, mounted at ``/users/me/connections``. List,
  start the consent flow, fetch a short-lived access token, disconnect.
  User-scoped like billing: no carrier context, a user manages only their
  own connections. Deliberately carries no ``agent:*`` tags — Molly must
  never be able to enumerate, mint tokens for, or sever a user's
  connections, so none of these routes may reach the MCP tool surface.

- ``callback_router`` — unauthenticated, mounted at ``/connections``.
  Google's browser redirect lands here with no bearer token; identity comes
  from the signed ``state`` JWT minted at authorize time. Ends in a redirect
  back to the web app's settings page either way.

Every route takes the provider as a path segment (``google-calendar``,
``google-gmail``, …) resolved against the registry in
``connector_token_service`` — a provider is added there, not here.
"""

import jwt
import structlog
from fastapi import APIRouter, HTTPException, status
from fastapi.responses import RedirectResponse
from fleetmule_core.models.user_connection import ConnectorProvider
from fleetmule_core.services import user_connection_service

from src.api.deps import AsyncSessionDep, CurrentUser
from src.schemas.user_connection import (
    ConnectionAuthorizeRequest,
    ConnectionAuthorizeResponse,
    ConnectorTokenRead,
    UserConnectionRead,
)
from src.services import connector_token_service
from src.services.connector_token_service import ReturnTo
from src.settings import get_settings

router = APIRouter()
callback_router = APIRouter()
logger = structlog.get_logger(__name__)


def _resolve_provider(provider_slug: str) -> ConnectorProvider:
    """Map a URL slug to a provider, 404-ing on anything unknown."""
    provider = connector_token_service.PROVIDER_SLUGS.get(provider_slug)
    if provider is None:
        raise HTTPException(
            status_code=status.HTTP_404_NOT_FOUND,
            detail=f"Unknown connection provider '{provider_slug}'",
        )
    return provider


def _require_google_oauth_configured() -> None:
    """Refuse early when the server has no Google OAuth client.

    Without this the authorize endpoint hands back a consent URL carrying an
    empty ``client_id``, and Google answers with an opaque "Missing required
    parameter: client_id" page that gives the user nothing to act on.
    """
    settings = get_settings()
    if (
        not settings.GOOGLE_CLIENT_ID
        or not settings.GOOGLE_CLIENT_SECRET.get_secret_value()
    ):
        raise HTTPException(
            status_code=status.HTTP_503_SERVICE_UNAVAILABLE,
            detail=(
                "Google sign-in isn't available for this account yet. "
                "Contact Fleetmule support."
            ),
        )


def _oauth_redirect(return_to: ReturnTo, query: str) -> RedirectResponse:
    """302 back to the web app with a status query string.

    ``return_to == "onboarding"`` sends the browser back to the "Meet Molly"
    setup wizard (``/welcome``); otherwise (default) back to Settings — the
    existing behaviour, unchanged for every caller that never opts in.
    """
    base = get_settings().FRONTEND_BASE_URL
    path = "/welcome" if return_to == "onboarding" else "/settings/connectors"
    return RedirectResponse(
        url=f"{base}{path}?{query}",
        status_code=status.HTTP_302_FOUND,
    )


@router.get("", response_model=list[UserConnectionRead])
async def list_my_connections(
    db: AsyncSessionDep,
    current_user: CurrentUser,
) -> list[UserConnectionRead]:
    """All external tool connections for the authenticated user."""
    connections = await user_connection_service.list_connections(db, current_user.id)
    # Catalog connectors (Notion, ...) share the table but not this legacy,
    # Google-only response shape; they are listed by /connectors/catalog.
    google = {p.value for p in ConnectorProvider}
    connections = [
        c for c in connections if getattr(c.provider, "value", c.provider) in google
    ]
    return [
        UserConnectionRead(
            provider=c.provider,
            status=c.status,
            external_account_email=c.external_account_email,
            connected_at=c.created_at,
            last_used_at=c.last_used_at,
            last_error=c.last_error,
        )
        for c in connections
    ]


@router.post(
    "/{provider_slug}/authorize",
    response_model=ConnectionAuthorizeResponse,
)
async def authorize_connection(
    provider_slug: str,
    current_user: CurrentUser,
    body: ConnectionAuthorizeRequest | None = None,
) -> ConnectionAuthorizeResponse:
    """Start the consent flow for one Google product.

    Returns the Google consent URL for the frontend to open. The signed
    ``state`` token inside it is what the callback later uses to know which
    user granted consent, and where to send them back to afterwards
    (``return_to``: Settings by default, or the onboarding wizard).
    """
    provider = _resolve_provider(provider_slug)
    _require_google_oauth_configured()
    return_to = body.return_to if body is not None else "settings"
    return ConnectionAuthorizeResponse(
        authorize_url=connector_token_service.build_authorize_url(
            current_user.id, provider, return_to=return_to
        )
    )


@router.get("/{provider_slug}/token", response_model=ConnectorTokenRead)
async def get_connection_token(
    provider_slug: str,
    db: AsyncSessionDep,
    current_user: CurrentUser,
) -> ConnectorTokenRead:
    """Short-lived provider access token for the authenticated user.

    This is how the Telegram bot's Google delegations obtain a token without
    the Google client secret ever entering the bot container — the bot
    authenticates with its shared key + user headers and receives only a
    scoped, expiring access token for that user's own account.
    """
    provider = _resolve_provider(provider_slug)
    token = await connector_token_service.get_access_token(
        db, current_user.id, provider
    )
    await db.commit()  # persist last_used_at / error flags from the mint
    if token is None:
        raise HTTPException(
            status_code=status.HTTP_404_NOT_FOUND,
            detail=f"No working {provider.value} connection for this user",
        )
    return ConnectorTokenRead(access_token=token)


@router.delete("/{provider_slug}", status_code=status.HTTP_204_NO_CONTENT)
async def disconnect_connection(
    provider_slug: str,
    db: AsyncSessionDep,
    current_user: CurrentUser,
) -> None:
    """Disconnect one product: revoke at Google, then delete the row.

    Revocation is best-effort — Google being down must not trap the user in
    a connection they asked to sever.
    """
    provider = _resolve_provider(provider_slug)
    connection = await user_connection_service.get_connection(
        db, current_user.id, provider
    )
    if connection is None:
        raise HTTPException(
            status_code=status.HTTP_404_NOT_FOUND,
            detail=f"{provider.value} is not connected",
        )
    refresh_token = connection.refresh_token_decrypted
    if refresh_token:
        await connector_token_service.revoke_refresh_token(refresh_token)
    connector_token_service.drop_cached_token(current_user.id, provider)
    await user_connection_service.delete_connection(db, current_user.id, provider)
    await db.commit()
    logger.info(
        "connection_disconnected", user_id=current_user.id, provider=provider.value
    )


@callback_router.get("/{provider_slug}/callback", include_in_schema=False)
async def connection_callback(
    provider_slug: str,
    db: AsyncSessionDep,
    state: str | None = None,
    code: str | None = None,
    error: str | None = None,
) -> RedirectResponse:
    """Land Google's consent redirect and store the connection.

    Every failure path redirects back to settings with ``connect_error`` —
    an OAuth callback that renders a bare JSON error strands the user on an
    API URL with no way forward.
    """
    provider = _resolve_provider(provider_slug)

    def _return_to_from_state() -> ReturnTo:
        """Best-effort return_to for error paths reached before/without a
        successfully-decoded state token — Google echoes ``state`` back even
        on a denied/cancelled consent, so this recovers ``return_to`` for
        those paths too. Falls back to Settings when it can't be read."""
        if not state:
            return "settings"
        try:
            return connector_token_service.decode_state_token(state).return_to
        except jwt.InvalidTokenError:
            return "settings"

    if error:
        # User clicked "cancel" on Google's consent screen (or policy block).
        return _oauth_redirect(_return_to_from_state(), "connect_error=consent_denied")

    if not state or not code:
        return _oauth_redirect(
            _return_to_from_state(), "connect_error=invalid_callback"
        )

    try:
        user_id, return_to = connector_token_service.decode_state_token(state)
    except jwt.InvalidTokenError:
        logger.warning("connector_callback_bad_state", provider=provider.value)
        return _oauth_redirect("settings", "connect_error=expired_state")

    try:
        payload = await connector_token_service.exchange_code(code, provider)
    except connector_token_service.ConnectorOAuthError:
        return _oauth_redirect(return_to, "connect_error=exchange_failed")

    try:
        await user_connection_service.upsert_connection(
            db,
            user_id,
            provider,
            refresh_token=payload["refresh_token"],
            granted_scopes=payload.get("scope", ""),
            external_account_email=connector_token_service.email_from_id_token(
                payload.get("id_token")
            ),
        )
        connector_token_service.drop_cached_token(user_id, provider)
        await db.commit()
    except Exception:
        # The module contract: every failure path redirects back to
        # settings (or onboarding). An unexpected failure while storing the
        # connection (DB hiccup, encryption misconfiguration) must not
        # strand the user on a bare error page at an API URL.
        logger.exception("connector_callback_store_failed", provider=provider.value)
        await db.rollback()
        return _oauth_redirect(return_to, "connect_error=server_error")
    logger.info("connection_connected", user_id=user_id, provider=provider.value)
    return _oauth_redirect(return_to, f"connected={provider.value}")
