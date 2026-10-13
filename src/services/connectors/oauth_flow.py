"""OAuth 2.1 authorization-code flow for ``mcp_oauth`` and ``oauth_preregistered``.

Stateless across workers: the ``state`` JWT carries the user, connector slug,
return target, a nonce, and the PKCE verifier **Fernet-encrypted** (the JWT is
signed, not encrypted, so the verifier must not travel in the clear).

- ``mcp_oauth``: endpoints and client come from discovery + dynamic
  registration (``registration.ensure_registration``); RFC 8707 ``resource``
  is sent on authorize, exchange and refresh.
- ``oauth_preregistered``: endpoints from the catalog's ``OAuthVendorConfig``,
  client id/secret from env; no ``resource`` parameter.

Google keeps its own module (``connector_token_service``).
"""

from __future__ import annotations

import base64
import hashlib
import secrets
from dataclasses import dataclass, field
from datetime import UTC, datetime, timedelta
from typing import Any, Literal, NamedTuple
from urllib.parse import urlencode

import httpx
import jwt
import structlog
from fleetmule_core.connectors.types import ConnectorAuthKind, ConnectorDefinition
from fleetmule_core.db.encryption import get_encryption_service
from fleetmule_core.services import mcp_oauth_client_service, user_connection_service
from sqlalchemy.ext.asyncio import AsyncSession

from src.services import connector_token_service
from src.services.connectors import http, registration
from src.services.connectors.env import env_value, generic_redirect_uri
from src.services.connectors.errors import (
    ConnectorError,
    ConnectorUnavailable,
    DiscoveryError,
    OAuthExchangeError,
    ReconnectRequired,
)
from src.settings import get_settings

logger = structlog.get_logger(__name__)

ReturnTo = Literal["settings", "onboarding", "chat"]
VALID_RETURN_TO: frozenset[str] = frozenset({"settings", "onboarding", "chat"})
DEFAULT_RETURN_TO: ReturnTo = "settings"

STATE_EXPIRE_SECONDS = 600
STATE_TOKEN_TYPE = "connector_generic_oauth_state"


class InvalidGrant(ConnectorError):
    """Token endpoint answered ``invalid_grant`` (dead refresh token / code)."""

    code = "invalid_grant"


# ── PKCE + state ─────────────────────────────────────────────────────────────


def new_pkce() -> tuple[str, str]:
    """``(verifier, S256 challenge)`` per RFC 7636."""
    verifier = secrets.token_urlsafe(64)
    digest = hashlib.sha256(verifier.encode("ascii")).digest()
    return verifier, base64.urlsafe_b64encode(digest).rstrip(b"=").decode("ascii")


class StatePayload(NamedTuple):
    user_id: int
    slug: str
    return_to: ReturnTo
    nonce: str
    code_verifier: str | None


def create_state(
    user_id: int,
    slug: str,
    return_to: ReturnTo,
    code_verifier: str | None,
) -> str:
    settings = get_settings()
    payload: dict[str, Any] = {
        "exp": datetime.now(UTC) + timedelta(seconds=STATE_EXPIRE_SECONDS),
        "type": STATE_TOKEN_TYPE,
        "sub": str(user_id),
        "slug": slug,
        "return_to": return_to,
        "nonce": secrets.token_urlsafe(16),
    }
    if code_verifier:
        payload["pv"] = get_encryption_service().encrypt(code_verifier)
    return jwt.encode(
        payload, connector_token_service._jwt_secret(), algorithm=settings.ALGORITHM
    )


def decode_state(token: str) -> StatePayload:
    """Validate a state token. Raises ``jwt.InvalidTokenError`` on any problem."""
    settings = get_settings()
    payload = jwt.decode(
        token,
        connector_token_service._jwt_secret(),
        algorithms=[settings.ALGORITHM],
    )
    if payload.get("type") != STATE_TOKEN_TYPE:
        raise jwt.InvalidTokenError("Not a generic connector state token")
    return_to = payload.get("return_to")
    if return_to not in VALID_RETURN_TO:
        return_to = DEFAULT_RETURN_TO
    verifier: str | None = None
    if payload.get("pv"):
        try:
            verifier = get_encryption_service().decrypt(payload["pv"])
        except Exception as e:
            raise jwt.InvalidTokenError("Unreadable PKCE verifier") from e
    return StatePayload(
        user_id=int(payload["sub"]),
        slug=str(payload["slug"]),
        return_to=return_to,
        nonce=str(payload.get("nonce", "")),
        code_verifier=verifier,
    )


# ── client resolution ────────────────────────────────────────────────────────


@dataclass(frozen=True, slots=True)
class OAuthClient:
    client_id: str
    client_secret: str | None
    auth_method: str  # none | client_secret_post | client_secret_basic
    authorize_url: str
    token_url: str
    revoke_url: str | None
    issuer: str | None = None
    resource: str | None = None  # RFC 8707; MCP-spec servers only
    scopes: tuple[str, ...] = ()
    extra_authorize_params: tuple[tuple[str, str], ...] = ()
    use_pkce: bool = True
    scopes_supported: tuple[str, ...] = field(default_factory=tuple)


def _secret_of(row: Any) -> str | None:
    getter = getattr(row, "client_secret_decrypted", None)
    return getter if isinstance(getter, str) and getter else None


def _client_from_registration(row: Any, defn: ConnectorDefinition) -> OAuthClient:
    metadata = getattr(row, "metadata_", None) or getattr(row, "metadata", None) or {}
    challenge_scope = (
        metadata.get("challenge_scope") if isinstance(metadata, dict) else None
    )
    scopes = defn.scopes or (tuple(challenge_scope.split()) if challenge_scope else ())
    return OAuthClient(
        client_id=row.client_id,
        client_secret=_secret_of(row),
        auth_method=row.token_endpoint_auth_method or "none",
        authorize_url=row.authorization_endpoint,
        token_url=row.token_endpoint,
        revoke_url=row.revocation_endpoint,
        issuer=row.issuer,
        resource=row.resource,
        scopes=scopes,
        scopes_supported=tuple(row.scopes_supported or ()),
    )


def _preregistered_client(defn: ConnectorDefinition) -> OAuthClient:
    cfg = defn.oauth
    if cfg is None:
        raise ConnectorUnavailable(f"{defn.slug} has no OAuth vendor config")
    client_id = env_value(cfg.client_id_env)
    client_secret = env_value(cfg.client_secret_env)
    if not client_id or not client_secret:
        raise ConnectorUnavailable(f"{defn.slug} OAuth app credentials are not set")
    return OAuthClient(
        client_id=client_id,
        client_secret=client_secret,
        auth_method="client_secret_post",
        authorize_url=cfg.authorize_url,
        token_url=cfg.token_url,
        revoke_url=cfg.revoke_url,
        scopes=cfg.scopes,
        extra_authorize_params=cfg.extra_authorize_params,
        use_pkce=cfg.use_pkce,
    )


async def resolve_client(
    db: AsyncSession, defn: ConnectorDefinition, *, register: bool
) -> OAuthClient:
    """The OAuth client to use for *defn*.

    ``register=True`` (authorize path) may discover + register; ``False``
    (refresh/revoke) only reads what is stored so a refresh can never swap in a
    different client id than the one the grant was issued to.
    """
    if defn.auth_kind == ConnectorAuthKind.OAUTH_PREREGISTERED:
        return _preregistered_client(defn)
    if defn.auth_kind != ConnectorAuthKind.MCP_OAUTH:
        raise ConnectorUnavailable(f"{defn.slug} does not use OAuth")
    if register:
        row = await registration.ensure_registration(db, defn)
    else:
        row = await mcp_oauth_client_service.get_by_slug(db, defn.slug)
        if row is None:
            raise ReconnectRequired(f"{defn.slug} has no client registration")
    return _client_from_registration(row, defn)


# ── authorize ────────────────────────────────────────────────────────────────


def _scope_param(client: OAuthClient) -> str | None:
    scopes = list(client.scopes)
    # Only ask for explicit scopes (catalog / server challenge). Requesting all
    # ``scopes_supported`` would include write and admin scopes, which this
    # read-only product must never request.
    if scopes and "offline_access" in client.scopes_supported:
        if "offline_access" not in scopes:
            scopes.append("offline_access")
    return " ".join(scopes) or None


async def build_authorize_url(
    db: AsyncSession,
    user_id: int,
    defn: ConnectorDefinition,
    return_to: ReturnTo = DEFAULT_RETURN_TO,
) -> str:
    client = await resolve_client(db, defn, register=True)
    verifier: str | None = None
    params: dict[str, str] = {
        "response_type": "code",
        "client_id": client.client_id,
        "redirect_uri": generic_redirect_uri(defn.slug),
    }
    if client.use_pkce:
        verifier, challenge = new_pkce()
        params["code_challenge"] = challenge
        params["code_challenge_method"] = "S256"
    if client.resource:
        params["resource"] = client.resource
    scope = _scope_param(client)
    if scope:
        params["scope"] = scope
    params.update(dict(client.extra_authorize_params))
    params["state"] = create_state(user_id, defn.slug, return_to, verifier)
    separator = "&" if "?" in client.authorize_url else "?"
    return f"{client.authorize_url}{separator}{urlencode(params)}"


# ── token endpoint ───────────────────────────────────────────────────────────


@dataclass(frozen=True, slots=True)
class TokenSet:
    access_token: str
    refresh_token: str | None
    expires_at: datetime | None
    scope: str
    id_token: str | None = None


def _client_auth(client: OAuthClient, data: dict[str, str]) -> httpx.Auth | None:
    if client.auth_method == "client_secret_basic" and client.client_secret:
        return httpx.BasicAuth(client.client_id, client.client_secret)
    data["client_id"] = client.client_id
    if client.auth_method == "client_secret_post" and client.client_secret:
        data["client_secret"] = client.client_secret
    return None


def _parse_token_response(
    response: httpx.Response, *, previous_refresh: str | None
) -> TokenSet:
    try:
        body = response.json()
    except ValueError:
        body = {}
    if not isinstance(body, dict):
        body = {}
    error = body.get("error")
    if response.status_code != 200 or error or body.get("ok") is False:
        code = str(error or "token_error")
        logger.warning(
            "connector_token_endpoint_rejected",
            status_code=response.status_code,
            error=code,
        )
        if code == "invalid_grant":
            raise InvalidGrant("token endpoint answered invalid_grant")
        if code == "invalid_client":
            raise OAuthExchangeError("invalid_client", code="invalid_client")
        raise OAuthExchangeError(f"token endpoint rejected request: {code}")
    access_token = body.get("access_token")
    if not access_token and isinstance(body.get("authed_user"), dict):
        # Slack-style user token nesting.
        access_token = body["authed_user"].get("access_token")
    if not access_token:
        raise OAuthExchangeError("token response has no access_token")
    expires_in = body.get("expires_in")
    expires_at = None
    if isinstance(expires_in, (int, float, str)) and str(expires_in).isdigit():
        expires_at = datetime.now(UTC) + timedelta(seconds=int(expires_in))
    return TokenSet(
        access_token=access_token,
        # Rotation: a new refresh token replaces the old; omitted = keep it.
        refresh_token=body.get("refresh_token") or previous_refresh,
        expires_at=expires_at,
        scope=str(body.get("scope") or ""),
        id_token=body.get("id_token"),
    )


async def _post_token(client: OAuthClient, data: dict[str, str]) -> httpx.Response:
    auth = _client_auth(client, data)
    kwargs: dict[str, Any] = {"data": data, "headers": {"Accept": "application/json"}}
    if auth is not None:
        kwargs["auth"] = auth
    try:
        return await http.request("POST", client.token_url, **kwargs)
    except DiscoveryError as e:
        raise OAuthExchangeError(str(e)) from e


async def exchange_code(
    client: OAuthClient, defn: ConnectorDefinition, code: str, code_verifier: str | None
) -> TokenSet:
    data = {
        "grant_type": "authorization_code",
        "code": code,
        "redirect_uri": generic_redirect_uri(defn.slug),
    }
    if code_verifier:
        data["code_verifier"] = code_verifier
    if client.resource:
        data["resource"] = client.resource
    response = await _post_token(client, data)
    return _parse_token_response(response, previous_refresh=None)


async def refresh_access_token(client: OAuthClient, refresh_token: str) -> TokenSet:
    data = {"grant_type": "refresh_token", "refresh_token": refresh_token}
    if client.resource:
        data["resource"] = client.resource
    response = await _post_token(client, data)
    return _parse_token_response(response, previous_refresh=refresh_token)


def _metadata_for(client: OAuthClient) -> dict[str, Any]:
    return {
        "client_id": client.client_id,
        "issuer": client.issuer,
        "token_endpoint": client.token_url,
        "revocation_endpoint": client.revoke_url,
        "resource": client.resource,
        "token_endpoint_auth_method": client.auth_method,
    }


async def complete_authorization(
    db: AsyncSession,
    defn: ConnectorDefinition,
    state: StatePayload,
    code: str,
) -> Any:
    """Exchange *code* and persist the connection. Caller commits."""
    client = await resolve_client(db, defn, register=False)
    try:
        tokens = await exchange_code(client, defn, code, state.code_verifier)
    except OAuthExchangeError as e:
        if e.code == "invalid_client" and defn.auth_kind == ConnectorAuthKind.MCP_OAUTH:
            # The server forgot our registration: drop it so the next
            # attempt registers afresh.
            await mcp_oauth_client_service.delete(db, defn.slug)
            await db.commit()
        raise
    except InvalidGrant as e:
        raise OAuthExchangeError(str(e)) from e
    metadata = _metadata_for(client)
    metadata["scope"] = tokens.scope
    connection = await user_connection_service.upsert_oauth_connection(
        db,
        state.user_id,
        defn.slug,
        auth_kind=defn.auth_kind.value,
        access_token=tokens.access_token,
        refresh_token=tokens.refresh_token,
        access_token_expires_at=tokens.expires_at,
        granted_scopes=tokens.scope or " ".join(client.scopes),
        external_account_email=connector_token_service.email_from_id_token(
            tokens.id_token
        ),
        credential_metadata=metadata,
    )
    return connection


# ── revoke ───────────────────────────────────────────────────────────────────


async def revoke(
    db: AsyncSession,
    defn: ConnectorDefinition,
    *,
    token: str,
    is_refresh_token: bool,
) -> bool:
    """RFC 7009 revocation, best-effort. ``True`` when the server confirmed."""
    try:
        client = await resolve_client(db, defn, register=False)
    except ConnectorError:
        return False
    if not client.revoke_url:
        return False
    data = {
        "token": token,
        "token_type_hint": "refresh_token" if is_refresh_token else "access_token",
    }
    auth = _client_auth(client, data)
    kwargs: dict[str, Any] = {"data": data}
    if auth is not None:
        kwargs["auth"] = auth
    try:
        response = await http.request("POST", client.revoke_url, **kwargs)
    except DiscoveryError:
        logger.warning("connector_revoke_failed", slug=defn.slug, exc_info=True)
        return False
    return response.status_code == 200
