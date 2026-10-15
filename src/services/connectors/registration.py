"""RFC 7591 dynamic client registration for MCP-OAuth connectors.

One registration per connector slug, global (not per user), persisted in
``mcp_oauth_clients``. A stored registration is reused until the redirect URI
we would send no longer matches it (API base URL changed), in which case it is
discarded and registered again.
"""

from __future__ import annotations

import time
from typing import Any

import structlog
from fleetmule_core.connectors.types import ConnectorDefinition
from fleetmule_core.services import mcp_oauth_client_service
from sqlalchemy.exc import IntegrityError
from sqlalchemy.ext.asyncio import AsyncSession

from src.services.connectors import discovery, http
from src.services.connectors.env import generic_redirect_uri
from src.services.connectors.errors import DiscoveryError, RegistrationError
from src.settings import get_settings

logger = structlog.get_logger(__name__)

CLIENT_NAME = "Fleetmule"
_SECRET_RESPONSE_FIELDS = frozenset({"client_secret", "registration_access_token"})
_LOGO_PATH = "/favicon_fleetmule_max.png"


def _secret_expired(row: Any) -> bool:
    """RFC 7591 ``client_secret_expires_at`` (0 = never) in the past?"""
    meta = getattr(row, "metadata_", None) or {}
    registration = meta.get("registration") if isinstance(meta, dict) else None
    expires = registration.get("client_secret_expires_at") if registration else None
    if isinstance(expires, int | float) and expires > 0:
        return expires <= time.time()
    return False


def _client_metadata(
    redirect_uri: str, auth_methods: tuple[str, ...]
) -> tuple[dict[str, Any], str]:
    """Registration request body and the token auth method it asks for."""
    # Public client (PKCE) preferred; fall back to a secret when the server
    # lists methods and "none" is not among them.
    method = (
        "none" if not auth_methods or "none" in auth_methods else "client_secret_post"
    )
    frontend = get_settings().FRONTEND_BASE_URL.rstrip("/")
    body: dict[str, Any] = {
        "client_name": CLIENT_NAME,
        "client_uri": frontend,
        "logo_uri": f"{frontend}{_LOGO_PATH}",
        "redirect_uris": [redirect_uri],
        "grant_types": ["authorization_code", "refresh_token"],
        "response_types": ["code"],
        "token_endpoint_auth_method": method,
    }
    return body, method


async def ensure_registration(db: AsyncSession, defn: ConnectorDefinition) -> Any:
    """Return the connector's ``McpOAuthClient`` row, registering if needed."""
    if not defn.mcp_url:
        raise RegistrationError("connector has no MCP url", code="no_mcp_url")
    redirect_uri = generic_redirect_uri(defn.slug)

    existing = await mcp_oauth_client_service.get_by_slug(db, defn.slug)
    if existing is not None:
        if existing.redirect_uri == redirect_uri and not _secret_expired(existing):
            return existing
        # Re-register over it (the save is an upsert). The old client is not
        # deleted: existing connections carry their own client id/secret in
        # ``credential_metadata`` and keep refreshing with it.
        logger.info("mcp_oauth_client_reregister", slug=defn.slug)

    result = await discovery.discover(
        defn.mcp_url, pkce_assumed=bool(getattr(defn, "pkce_assumed", False))
    )
    server = result.auth_server
    if not server.registration_endpoint:
        raise RegistrationError(
            f"{defn.slug} authorization server offers no dynamic registration",
            code="registration_unsupported",
        )
    body, method = _client_metadata(
        redirect_uri, server.token_endpoint_auth_methods_supported
    )

    try:
        response = await http.request(
            "POST",
            server.registration_endpoint,
            json=body,
            headers={"Accept": "application/json"},
        )
    except DiscoveryError as e:
        raise RegistrationError(str(e)) from e
    if response.status_code not in (200, 201):
        logger.warning(
            "mcp_oauth_registration_rejected",
            slug=defn.slug,
            status_code=response.status_code,
            body=response.text[:300],
        )
        raise RegistrationError(
            f"registration rejected with HTTP {response.status_code}"
        )
    try:
        registered = response.json()
    except ValueError as e:
        raise RegistrationError("registration response is not JSON") from e
    client_id = registered.get("client_id") if isinstance(registered, dict) else None
    if not client_id:
        raise RegistrationError("registration response has no client_id")

    client_secret = registered.get("client_secret") or None
    granted_method = registered.get("token_endpoint_auth_method") or (
        method if client_secret is None else "client_secret_post"
    )

    try:
        saved = await mcp_oauth_client_service.save_registration(
            db,
            connector_slug=defn.slug,
            issuer=server.issuer,
            authorization_endpoint=server.authorization_endpoint,
            token_endpoint=server.token_endpoint,
            revocation_endpoint=server.revocation_endpoint,
            registration_endpoint=server.registration_endpoint,
            client_id=client_id,
            client_secret=client_secret,
            token_endpoint_auth_method=granted_method,
            redirect_uri=redirect_uri,
            resource=result.resource,
            scopes_supported=list(
                server.scopes_supported or result.resource_scopes_supported
            ),
            metadata={
                "challenge_scope": result.challenge_scope,
                "iss_parameter_supported": server.iss_parameter_supported,
                # Never persist credentials the registration response carries.
                "registration": {
                    k: v
                    for k, v in registered.items()
                    if k not in _SECRET_RESPONSE_FIELDS
                },
            },
        )
    except IntegrityError:
        # Another worker registered the same connector first; use theirs.
        await db.rollback()
        saved = await mcp_oauth_client_service.get_by_slug(db, defn.slug)
        if saved is None:
            raise
    logger.info("mcp_oauth_client_registered", slug=defn.slug, issuer=server.issuer)
    return saved
