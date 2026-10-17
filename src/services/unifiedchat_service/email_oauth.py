"""One-click mailbox connection (OAuth 2.0) for UnifiedChat custom inboxes.

Carriers used to reach their mailbox by typing a username, an app password
and — for anything but Gmail/Outlook — IMAP and SMTP host/port pairs. That
asks a non-technical dispatcher to first turn on 2FA, mint an app password
in a provider console, and know what IMAP is. This module replaces that with
a consent button: the operator authorises Fleetmule against Google or
Microsoft and we derive everything else.

The flow, all on one fixed redirect URI so a single OAuth client covers every
carrier:

1. ``POST .../inboxes/{id}/channels/email/oauth/authorize`` mints a signed,
   short-lived ``state`` that binds the consent to (inbox, user, provider) and
   returns the provider's authorization URL.
2. The browser consents; the provider redirects to
   ``GET .../inboxes/email-oauth/callback``, which is unauthenticated by
   necessity (it is a provider-driven redirect, carrying no bearer token) and
   is therefore trusted only as far as the signed ``state`` goes — the
   callback re-checks that the state's user still holds ``inboxes.manage`` on
   the inbox before storing anything.
3. Tokens land encrypted on ``UcInbox.additional_attributes.channels.email``
   next to the manual fields, with ``auth_method="oauth"`` plus
   ``oauth_provider`` as the pair ``inbox_channels.get_mailbox_transport``
   reads to decide how the mailbox is reached.

Only the *refresh* token matters long-term; access tokens are minted on
demand by :func:`ensure_access_token` and cached until shortly before expiry.
Because every consumer (the poll worker and both send paths) runs its network
I/O in threads, the refresh path is deliberately synchronous.

Neither provider's grant drives IMAP/SMTP, and for different reasons.  Google's
only mail-protocol scope is ``https://mail.google.com/``, which also authorises
deleting mail and rewriting account settings — far beyond reading an inbox and
sending replies, and rejected under least-privilege review for that reason.
Microsoft does offer IMAP/SMTP scopes, but they run into Exchange policy: a
tenant can disable SMTP AUTH mailbox-wide, and Microsoft keeps narrowing basic
mail-protocol access.  Both therefore request that provider's mail-API scopes
and are driven through ``providers/gmail_provider`` and
``providers/graph_provider`` respectively.

Manual username/password configuration keeps working unchanged — an inbox
with no OAuth grant simply stays on ``auth_method="password"`` and speaks
IMAP/SMTP.  That is the path for self-hosted servers, and it remains available
for Gmail or Outlook accounts an operator prefers to set up with an app
password.
"""

from __future__ import annotations

import time
import uuid
from dataclasses import dataclass, field
from datetime import UTC, datetime
from typing import Any
from urllib.parse import urlencode, urlsplit

import httpx
import jwt
import structlog
from fleetmule_core.models.uc_inbox import UcInbox

from src.core.security import TokenPurpose, signing_key
from src.services.unifiedchat_service.inbox_channels import (
    CHANNEL_EMAIL,
    EMAIL_AUTH_OAUTH,
    EMAIL_OAUTH_PROVIDER_GOOGLE,
    EMAIL_OAUTH_PROVIDER_MICROSOFT,
    decrypt_secret,
    get_channel_config,
    set_channel_config,
)
from src.settings import get_settings

logger = structlog.get_logger(__name__)

PROVIDER_GOOGLE = EMAIL_OAUTH_PROVIDER_GOOGLE
PROVIDER_MICROSOFT = EMAIL_OAUTH_PROVIDER_MICROSOFT

# Path (under the API root) the providers redirect back to. Registered once
# per OAuth app; every carrier and inbox shares it, with ``state`` carrying
# the routing information instead of the URL.
CALLBACK_PATH = "/api/v1/unifiedchat/inboxes/email-oauth/callback"

# ``state`` is a short-lived JWT rather than an opaque id so the callback
# needs no server-side session store — it is signed with a key of its own
# derived from SECRET_KEY (``TokenPurpose.EMAIL_OAUTH_STATE``) and expires
# quickly enough that replay isn't useful.
_STATE_TOKEN_TYPE = "uc_email_oauth"
_STATE_TTL_SECONDS = 600
_STATE_ALGORITHM = "HS256"

# Refresh a little before the provider's stated expiry so a token can't lapse
# mid-poll (a long IMAP fetch can outlive a token minted seconds earlier).
_REFRESH_SKEW_SECONDS = 120

_HTTP_TIMEOUT_SECONDS = 20.0


class EmailOAuthError(Exception):
    """Raised when a provider is unconfigured, or a grant/refresh fails."""


class EmailOAuthReconnectRequired(EmailOAuthError):
    """The mailbox's grant is gone; only a fresh consent brings it back.

    Raised when the provider refuses the stored refresh token (revoked at the
    account, expired, password changed, consent withdrawn) or none is stored.
    Retrying can't help, so senders report it as "reconnect the mailbox"
    rather than as a generic delivery failure.
    """


# OAuth ``error`` codes that mean the stored grant itself is dead, as opposed
# to a misconfigured OAuth app (``invalid_client``) or a provider outage.
_RECONNECT_ERROR_CODES = frozenset({"invalid_grant", "consent_required"})


@dataclass(frozen=True)
class EmailOAuthProvider:
    """Static description of a supported mail provider's OAuth endpoints.

    ``server_type`` ties the grant back to the IMAP/SMTP preset table in
    ``inbox_channels.EMAIL_SERVER_PRESETS``. Neither OAuth transport dials
    those endpoints, so it is not load-bearing for a connected mailbox — it
    survives only to name the provider in ``describe_email_transport`` logs.
    Disconnecting drops it along with the rest of the mailbox configuration
    (:func:`inbox_channels.clear_email_mailbox`) rather than carrying it into a
    manual form.
    """

    key: str
    label: str
    server_type: str
    authorize_url: str
    token_url: str
    # Requested verbatim, and every entry must match a scope registered on the
    # provider's console character for character — Google's OAuth verification
    # compares the authorization URI against the configured list as strings, so
    # a convenience alias like ``email`` for
    # ``https://www.googleapis.com/auth/userinfo.email`` reads as a mismatch.
    scopes: tuple[str, ...]
    # What a *renewal* asks for, when that is narrower than the consent. Only
    # Microsoft re-states its scopes on refresh (see ``_refresh_tokens_sync``),
    # and a renewal only ever needs the mail permissions the transport uses —
    # asking for the identity scopes again would tie every future refresh to
    # the exact consent the mailbox was connected under, so adding a scope here
    # would break already-connected mailboxes at their next token renewal.
    refresh_scopes: tuple[str, ...] = ()
    # Extra query params the provider needs to return a refresh token.
    extra_authorize_params: dict[str, str] = field(default_factory=dict)
    revoke_url: str = ""


_GOOGLE = EmailOAuthProvider(
    key=PROVIDER_GOOGLE,
    label="Gmail",
    # Resolves IMAP/SMTP endpoints the REST transport never opens; see the
    # class docstring for why the mapping is still worth carrying.
    server_type="gmail",
    authorize_url="https://accounts.google.com/o/oauth2/v2/auth",
    token_url="https://oauth2.googleapis.com/token",
    # Exactly the two operations UnifiedChat performs on a connected mailbox:
    # poll for new mail, and send replies.  ``gmail.readonly`` also covers the
    # ``users.getProfile`` call that resolves the account address, so no
    # identity scope is needed and the grant carries no ``id_token``.
    scopes=(
        "https://www.googleapis.com/auth/gmail.readonly",
        "https://www.googleapis.com/auth/gmail.send",
    ),
    extra_authorize_params={
        # Google returns a refresh token only for an offline grant, and only
        # on the *first* consent unless we force the prompt — without this a
        # re-connect would silently yield an access token we can't renew.
        "access_type": "offline",
        "prompt": "consent",
    },
    revoke_url="https://oauth2.googleapis.com/revoke",
)

_MICROSOFT = EmailOAuthProvider(
    key=PROVIDER_MICROSOFT,
    label="Outlook",
    # As with Gmail: never dialled by the Graph transport, kept for the same
    # reasons.
    server_type="outlook",
    # ``{tenant}`` is substituted from settings at build time.
    authorize_url="https://login.microsoftonline.com/{tenant}/oauth2/v2.0/authorize",
    token_url="https://login.microsoftonline.com/{tenant}/oauth2/v2.0/token",
    # Graph, not the Exchange IMAP/SMTP permissions this used to request. A
    # tenant can switch SMTP AUTH off mailbox-wide, which broke sending while
    # leaving consent and inbound mail working; Graph has no such switch.
    #
    # A token is issued for one resource, so these cannot be mixed with
    # ``outlook.office.com`` scopes — the OIDC ones below are resource-neutral
    # and supply the ``id_token`` the connected address is read from.
    #
    # ``profile`` and ``User.Read`` are both there for that address. The
    # ``email`` scope alone does not produce an ``email`` claim for a managed
    # work account — Entra emits that one by default only for guests, which is
    # why a Microsoft 365 mailbox used to connect with no address at all.
    # ``profile`` adds ``preferred_username``, and ``User.Read`` lets the
    # connect flow read the mailbox's primary SMTP address from Graph, which is
    # what mail actually leaves from when the UPN and the address differ.
    scopes=(
        "openid",
        "email",
        "profile",
        "offline_access",
        "https://graph.microsoft.com/User.Read",
        "https://graph.microsoft.com/Mail.Read",
        "https://graph.microsoft.com/Mail.Send",
    ),
    # The transport itself only reads and sends mail; the address is resolved
    # once at consent time and stored.
    refresh_scopes=(
        "offline_access",
        "https://graph.microsoft.com/Mail.Read",
        "https://graph.microsoft.com/Mail.Send",
    ),
    extra_authorize_params={"prompt": "consent"},
)

_PROVIDERS: dict[str, EmailOAuthProvider] = {
    PROVIDER_GOOGLE: _GOOGLE,
    PROVIDER_MICROSOFT: _MICROSOFT,
}


# ---------------------------------------------------------------------------
# Provider / app configuration
# ---------------------------------------------------------------------------


def get_provider(key: str) -> EmailOAuthProvider:
    """Return the provider descriptor for ``key`` or raise."""
    provider = _PROVIDERS.get((key or "").lower())
    if provider is None:
        raise EmailOAuthError(f"Unknown email OAuth provider '{key}'")
    return provider


def _client_credentials(provider: EmailOAuthProvider) -> tuple[str, str]:
    """Return ``(client_id, client_secret)`` for ``provider``'s platform app."""
    cfg = get_settings().unifiedchat.email_oauth
    if provider.key == PROVIDER_GOOGLE:
        return cfg.google_client_id, cfg.google_client_secret.get_secret_value()
    return cfg.microsoft_client_id, cfg.microsoft_client_secret.get_secret_value()


def _tenant() -> str:
    return get_settings().unifiedchat.email_oauth.microsoft_tenant or "common"


def _resolve_url(provider: EmailOAuthProvider, url: str) -> str:
    """Fill the Microsoft ``{tenant}`` placeholder; other providers pass through."""
    return url.format(tenant=_tenant()) if "{tenant}" in url else url


def provider_configured(key: str) -> bool:
    """True when the platform has an OAuth app registered for ``key``."""
    try:
        provider = get_provider(key)
    except EmailOAuthError:
        return False
    client_id, client_secret = _client_credentials(provider)
    return bool(client_id and client_secret and redirect_uri())


def available_providers() -> list[dict[str, str]]:
    """Return the providers the UI may offer a Connect button for.

    Empty when no OAuth app is configured (or ``API_BASE_URL`` is unset, so we
    have no redirect URI to hand the provider) — the settings modal then shows
    only the manual form, which is exactly the pre-OAuth behaviour.
    """
    return [
        {"provider": p.key, "label": p.label}
        for p in _PROVIDERS.values()
        if provider_configured(p.key)
    ]


def redirect_uri() -> str:
    """Return the single redirect URI registered with both OAuth apps."""
    base = (get_settings().API_BASE_URL or "").rstrip("/")
    return f"{base}{CALLBACK_PATH}" if base else ""


def callback_origin() -> str:
    """Return the origin the callback page will ``postMessage`` from.

    Published to the settings modal so it can pin its listener to this exact
    origin. Deriving it client-side would mean assuming the SPA's configured
    API base matches ``APP_API_BASE_URL`` — which it needn't (a tunnel in
    local dev, a different public hostname in production), and a mismatch
    would silently drop the connection result.
    """
    parts = urlsplit(redirect_uri())
    return f"{parts.scheme}://{parts.netloc}" if parts.netloc else ""


# ---------------------------------------------------------------------------
# state signing
# ---------------------------------------------------------------------------


def _state_secret() -> str:
    return signing_key(TokenPurpose.EMAIL_OAUTH_STATE)


def build_state(*, inbox_id: int, user_id: int, provider: str) -> str:
    """Mint the signed ``state`` that ties a consent back to one inbox."""
    now = int(time.time())
    payload = {
        "typ": _STATE_TOKEN_TYPE,
        "inbox_id": int(inbox_id),
        "user_id": int(user_id),
        "provider": provider,
        "jti": uuid.uuid4().hex,
        "iat": now,
        "exp": now + _STATE_TTL_SECONDS,
    }
    return jwt.encode(payload, _state_secret(), algorithm=_STATE_ALGORITHM)


def decode_state(state: str) -> dict[str, Any]:
    """Verify and decode a ``state`` produced by :func:`build_state`."""
    try:
        payload = jwt.decode(state, _state_secret(), algorithms=[_STATE_ALGORITHM])
    except jwt.PyJWTError as exc:
        raise EmailOAuthError("Invalid or expired authorization state") from exc
    if payload.get("typ") != _STATE_TOKEN_TYPE:
        raise EmailOAuthError("Invalid or expired authorization state")
    return payload


def build_authorization_url(*, provider_key: str, state: str) -> str:
    """Return the provider consent URL to send the operator's browser to."""
    provider = get_provider(provider_key)
    client_id, client_secret = _client_credentials(provider)
    uri = redirect_uri()
    if not (client_id and client_secret):
        raise EmailOAuthError(
            f"{provider.label} sign-in is not configured on this environment"
        )
    if not uri:
        raise EmailOAuthError(
            "APP_API_BASE_URL must be set before mailboxes can be connected"
        )
    params = {
        "client_id": client_id,
        "redirect_uri": uri,
        "response_type": "code",
        "scope": " ".join(provider.scopes),
        "state": state,
        **provider.extra_authorize_params,
    }
    return f"{_resolve_url(provider, provider.authorize_url)}?{urlencode(params)}"


# ---------------------------------------------------------------------------
# Token exchange / refresh
# ---------------------------------------------------------------------------


def _token_request_data(
    provider: EmailOAuthProvider, extra: dict[str, str]
) -> dict[str, str]:
    client_id, client_secret = _client_credentials(provider)
    return {
        "client_id": client_id,
        "client_secret": client_secret,
        **extra,
    }


def _parse_token_response(response: httpx.Response) -> dict[str, Any]:
    if response.status_code >= 400:
        # Provider error bodies can echo request details, but the OAuth
        # ``error`` field itself is a bounded code — carry that through and
        # drop the free-text description.  It is the whole diagnosis:
        # ``invalid_grant`` means the mailbox must be reconnected, while
        # ``invalid_client`` points at this environment's OAuth app.
        try:
            code = str(response.json().get("error") or "")
        except ValueError:
            code = ""
        detail = f" — {code}" if code else ""
        error_cls = (
            EmailOAuthReconnectRequired
            if code in _RECONNECT_ERROR_CODES
            else EmailOAuthError
        )
        raise error_cls(
            f"Mail provider rejected the token request ({response.status_code}){detail}"
        )
    payload = response.json()
    if not payload.get("access_token"):
        raise EmailOAuthError("Mail provider returned no access token")
    return payload


async def exchange_code(*, provider_key: str, code: str) -> dict[str, Any]:
    """Trade an authorization ``code`` for tokens (consent-time, async path)."""
    provider = get_provider(provider_key)
    data = _token_request_data(
        provider,
        {
            "grant_type": "authorization_code",
            "code": code,
            "redirect_uri": redirect_uri(),
        },
    )
    async with httpx.AsyncClient(timeout=_HTTP_TIMEOUT_SECONDS) as client:
        response = await client.post(
            _resolve_url(provider, provider.token_url), data=data
        )
    return _parse_token_response(response)


def _refresh_tokens_sync(
    provider: EmailOAuthProvider, refresh_token: str
) -> dict[str, Any]:
    """Renew an access token. Synchronous — both callers run in threads."""
    data = _token_request_data(
        provider,
        {
            "grant_type": "refresh_token",
            "refresh_token": refresh_token,
        },
    )
    if provider.key == PROVIDER_MICROSOFT:
        # Azure re-issues the grant against the scopes asked for here; omit
        # them and the new token comes back without Graph access.
        #
        # This is also where a mailbox connected under the old Exchange
        # IMAP/SMTP scopes fails: an access token is bound to one resource, and
        # Azure will not hand out a Graph token against a consent that never
        # covered Graph. It refuses with ``invalid_grant``/``consent_required``
        # and the operator has to reconnect that mailbox.
        #
        # Only the scopes a renewal needs — see ``refresh_scopes``.
        data["scope"] = " ".join(provider.refresh_scopes or provider.scopes)
    with httpx.Client(timeout=_HTTP_TIMEOUT_SECONDS) as client:
        response = client.post(_resolve_url(provider, provider.token_url), data=data)
    return _parse_token_response(response)


def account_email_from_tokens(tokens: dict[str, Any]) -> str:
    """Pull the connected mailbox address out of the grant's ``id_token``.

    Microsoft returns an OIDC ``id_token`` alongside the access token.
    Signature verification is skipped deliberately: the token came straight
    from the provider's token endpoint over TLS in a request we initiated, so
    it is already authenticated by the channel (the OIDC spec allows skipping
    validation for exactly this case). It is only used to pre-fill the
    mailbox address, never to authenticate anyone.

    Google grants carry no identity scope and so no ``id_token``; this returns
    ``""`` for them and the caller falls back to the Gmail profile lookup —
    see ``providers.resolve_oauth_account_email``.
    """
    id_token = tokens.get("id_token")
    if not id_token:
        return ""
    try:
        claims = jwt.decode(id_token, options={"verify_signature": False})
    except jwt.PyJWTError:
        return ""
    for claim in ("email", "preferred_username", "upn"):
        value = claims.get(claim)
        if isinstance(value, str) and "@" in value:
            return value
    return ""


def _expires_at(tokens: dict[str, Any]) -> int:
    try:
        expires_in = int(tokens.get("expires_in") or 0)
    except (TypeError, ValueError):
        expires_in = 0
    # Providers that omit expires_in are treated as "already stale" so the
    # next use refreshes rather than trusting a token of unknown age.
    return int(time.time()) + expires_in if expires_in > 0 else 0


def store_tokens(
    inbox: UcInbox,
    *,
    provider_key: str,
    tokens: dict[str, Any],
    account_email: str | None = None,
) -> None:
    """Persist a grant on the inbox's email channel (encrypted at rest).

    Omitting ``oauth_refresh_token`` when the provider didn't return one is
    load-bearing: ``set_channel_config`` leaves absent secrets untouched, and
    Google only sends a refresh token on the initial consent — passing an
    empty string here would wipe it on the first renewal.
    """
    provider = get_provider(provider_key)
    cfg: dict[str, Any] = {
        "auth_method": EMAIL_AUTH_OAUTH,
        "oauth_provider": provider.key,
        "server_type": provider.server_type,
        "oauth_access_token": tokens.get("access_token") or "",
        "oauth_expires_at": _expires_at(tokens),
        "oauth_scopes": tokens.get("scope") or " ".join(provider.scopes),
    }
    refresh_token = tokens.get("refresh_token")
    if refresh_token:
        cfg["oauth_refresh_token"] = refresh_token
    if account_email:
        # Mirrors into ``inbox.email`` via set_channel_config — the same
        # column the manual path writes, so send/contact matching is unchanged.
        cfg["username"] = account_email
        cfg["oauth_account_email"] = account_email
        cfg["oauth_connected_at"] = datetime.now(UTC).isoformat()
    set_channel_config(inbox, CHANNEL_EMAIL, cfg)


def ensure_access_token(inbox: UcInbox) -> tuple[str, bool]:
    """Return ``(access_token, refreshed)`` for an OAuth-connected inbox.

    Reuses the stored access token until it is within
    :data:`_REFRESH_SKEW_SECONDS` of expiry, then renews it and writes the new
    token back onto ``inbox`` **in memory**. ``refreshed`` tells the caller it
    now holds unsaved state — the IMAP poll persists the inbox after every
    fetch, and the send path saves when this flag comes back true — so a
    renewal survives the request instead of being re-minted every time.

    Blocking (HTTP): call from a worker thread, not the event loop.
    """
    cfg = get_channel_config(inbox, CHANNEL_EMAIL)
    provider = get_provider(cfg.get("oauth_provider") or "")

    access_token = decrypt_secret(cfg.get("oauth_access_token_encrypted"))
    try:
        expires_at = int(cfg.get("oauth_expires_at") or 0)
    except (TypeError, ValueError):
        expires_at = 0
    if access_token and expires_at - _REFRESH_SKEW_SECONDS > int(time.time()):
        return access_token, False

    refresh_token = decrypt_secret(cfg.get("oauth_refresh_token_encrypted"))
    if not refresh_token:
        raise EmailOAuthReconnectRequired(
            "Mailbox connection has no refresh token — reconnect the mailbox"
        )

    tokens = _refresh_tokens_sync(provider, refresh_token)
    store_tokens(inbox, provider_key=provider.key, tokens=tokens)
    logger.info("email_oauth_token_refreshed", inbox_id=inbox.id, provider=provider.key)
    return tokens["access_token"], True


def revoke_tokens(inbox: UcInbox) -> None:
    """Best-effort revocation at the provider when a mailbox is disconnected.

    Only Google exposes a simple revocation endpoint; Microsoft grants are
    withdrawn from the account's app-permissions page. Failures are logged and
    swallowed — the local grant is dropped either way, and leaving a stale
    token alive upstream must not block the operator from disconnecting.
    """
    cfg = get_channel_config(inbox, CHANNEL_EMAIL)
    try:
        provider = get_provider(cfg.get("oauth_provider") or "")
    except EmailOAuthError:
        return
    if not provider.revoke_url:
        return
    token = decrypt_secret(cfg.get("oauth_refresh_token_encrypted")) or decrypt_secret(
        cfg.get("oauth_access_token_encrypted")
    )
    if not token:
        return
    try:
        with httpx.Client(timeout=_HTTP_TIMEOUT_SECONDS) as client:
            client.post(provider.revoke_url, data={"token": token})
    except Exception:
        logger.warning(
            "email_oauth_revoke_failed", inbox_id=inbox.id, provider=provider.key
        )


__all__ = [
    "CALLBACK_PATH",
    "PROVIDER_GOOGLE",
    "PROVIDER_MICROSOFT",
    "EmailOAuthError",
    "EmailOAuthProvider",
    "EmailOAuthReconnectRequired",
    "account_email_from_tokens",
    "available_providers",
    "build_authorization_url",
    "build_state",
    "callback_origin",
    "decode_state",
    "ensure_access_token",
    "exchange_code",
    "get_provider",
    "provider_configured",
    "redirect_uri",
    "revoke_tokens",
    "store_tokens",
]
