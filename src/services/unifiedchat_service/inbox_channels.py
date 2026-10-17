"""Channel configuration helpers for UcInbox.additional_attributes.

The ``additional_attributes`` JSON column on ``UcInbox`` stores per-channel
configuration under the ``channels`` namespace, e.g.::

    {
      "channels": {
        "email":    {"carrier_uid": "...", "forwarding_address": "...", "smtp": {...}},
        "telegram": {...},
        "phone":    {...}
      }
    }

Sensitive values (passwords, bot tokens, API secrets) are encrypted at rest
with the platform's Fernet key (``APP_ENCRYPTION_KEYS``, or
``APP_ENCRYPTION_KEY``) and stored as
``<field>_encrypted`` strings.  Plaintext is never persisted; on read the
modal receives a masked placeholder so secrets are not echoed back to the
browser.
"""

from __future__ import annotations

import hashlib
import hmac
from copy import deepcopy
from typing import Any

from fleetmule_core.db.encryption import (
    EncryptionError,
    EncryptionService,
    get_encryption_service,
)
from fleetmule_core.models.uc_inbox import UcInbox

from src.settings import get_settings

# Fixed namespace mixed into the HMAC so a leaked carrier UID can't be
# replayed against a different derivation that uses the same SECRET_KEY.
_CARRIER_UID_NAMESPACE = b"fleetmule:inbox:carrier_uid"

CHANNELS_KEY = "channels"
CHANNEL_EMAIL = "email"
CHANNEL_TELEGRAM = "telegram"
CHANNEL_PHONE = "phone"

# Stable placeholder returned to the client in place of a stored secret.
# When the client sends this value back unchanged, we keep the existing
# encrypted value rather than overwriting it with the mask.
SECRET_MASK = "********"

# Phone provider discriminator stored on the phone channel config.
# ``"twilio"`` (default) preserves all pre-existing behaviour; ``"ringcentral"``
# switches send/incoming/voice-token routing to the RingCentral adapter.
PHONE_PROVIDER_TWILIO = "twilio"
PHONE_PROVIDER_RINGCENTRAL = "ringcentral"
PHONE_PROVIDERS: tuple[str, ...] = (PHONE_PROVIDER_TWILIO, PHONE_PROVIDER_RINGCENTRAL)

# How the email channel authenticates to the carrier's mailbox.
#   ``password`` — operator-entered username + (app) password, used over
#     IMAP/SMTP.  The original manual path, and still the only one for
#     self-hosted servers and providers with no OAuth app.
#   ``oauth``    — tokens from the one-click Gmail/Outlook consent flow (see
#     ``email_oauth.py``), used as bearer tokens against that provider's mail
#     API.  See the transport constants below for why it is never IMAP/SMTP.
EMAIL_AUTH_PASSWORD = "password"
EMAIL_AUTH_OAUTH = "oauth"

# Email-channel keys that survive removing a mailbox (see
# :func:`clear_email_mailbox`).  Both describe where mail forwarded *to* the
# platform lands, are derived from ``carrier_id``, and say nothing about which
# mailbox — if any — the carrier connected.
_EMAIL_ROUTING_KEYS = ("carrier_uid", "forwarding_address")

# Which OAuth app a connected mailbox belongs to.  Defined here rather than in
# ``email_oauth`` because the transport dispatch below reads it and that module
# already depends on this one.
EMAIL_OAUTH_PROVIDER_GOOGLE = "google"
EMAIL_OAUTH_PROVIDER_MICROSOFT = "microsoft"

# How UnifiedChat actually moves mail for an inbox.
#
# Both consumer providers are reached through their own HTTP API rather than
# IMAP/SMTP, and in both cases the reason is the OAuth scope: Gmail's mail
# protocols need ``https://mail.google.com/`` (which also grants deleting mail
# and rewriting settings), and Microsoft's need Exchange-specific permissions
# that a tenant can disable wholesale via its SMTP AUTH switch.  The API scopes
# — read a message, send a message — say exactly what the product does, so they
# survive least-privilege review and don't depend on tenant mail-protocol
# policy.
#
# IMAP/SMTP remains the transport for self-hosted and other providers, which
# authenticate with a username and password.
MAILBOX_TRANSPORT_IMAP_SMTP = "imap_smtp"
MAILBOX_TRANSPORT_GMAIL_API = "gmail_api"
MAILBOX_TRANSPORT_GRAPH_API = "graph_api"

# How many Graph message ids the sync watermark carries alongside its
# timestamp (see :func:`get_email_graph_seen_ids`).  A single poll can ingest
# at most ``graph_provider._MAX_MESSAGES_PER_POLL`` messages, so matching that
# ceiling means the guard can never lose an id it is still responsible for,
# even in the pathological case where every message in a batch shares one
# second.
_GRAPH_SEEN_IDS_LIMIT = 50

# The transport each OAuth provider implies.  A mailbox with no grant has no
# entry and falls through to IMAP/SMTP.
_OAUTH_PROVIDER_TRANSPORTS = {
    EMAIL_OAUTH_PROVIDER_GOOGLE: MAILBOX_TRANSPORT_GMAIL_API,
    EMAIL_OAUTH_PROVIDER_MICROSOFT: MAILBOX_TRANSPORT_GRAPH_API,
}

# Sensitive sub-keys per channel (without the ``_encrypted`` suffix).
# Phone holds both Twilio and RingCentral secrets so a single mask/encrypt
# pass covers either provider — only the fields the operator filled in are
# ever non-empty for a given inbox.
_SECRET_FIELDS: dict[str, tuple[str, ...]] = {
    CHANNEL_EMAIL: (
        "smtp_password",
        "oauth_access_token",
        "oauth_refresh_token",
    ),
    CHANNEL_TELEGRAM: ("bot_token", "secret_key"),
    CHANNEL_PHONE: (
        "twilio_auth_token",
        "twilio_api_key_secret",
        "ringcentral_client_secret",
        "ringcentral_jwt",
        "ringcentral_webhook_verification_token",
    ),
}

# Known IMAP/SMTP endpoints keyed by the email channel's ``server_type``.
# When the operator picks Gmail or Outlook we resolve the hosts/ports from
# here so they never have to type them; ``custom`` falls back to the
# explicit ``imap_host``/``imap_port``/``host``/``port`` they entered.
EMAIL_SERVER_PRESETS: dict[str, dict[str, Any]] = {
    "gmail": {
        "imap_host": "imap.gmail.com",
        "imap_port": 993,
        "smtp_host": "smtp.gmail.com",
        "smtp_port": 465,
    },
    "outlook": {
        "imap_host": "outlook.office365.com",
        "imap_port": 993,
        "smtp_host": "smtp.office365.com",
        "smtp_port": 587,
    },
}


def resolve_email_endpoints(cfg: dict[str, Any]) -> dict[str, Any]:
    """Resolve effective IMAP/SMTP host+port for an email channel config.

    Returns ``{"imap_host", "imap_port", "smtp_host", "smtp_port"}``.  For a
    known ``server_type`` (gmail/outlook) the values come from
    :data:`EMAIL_SERVER_PRESETS`; otherwise they come from the operator's
    custom fields (SMTP is stored under the legacy ``host``/``port`` keys).
    """
    server_type = (cfg.get("server_type") or "custom").lower()
    preset = EMAIL_SERVER_PRESETS.get(server_type)
    if preset:
        return dict(preset)
    return {
        "imap_host": cfg.get("imap_host"),
        "imap_port": cfg.get("imap_port"),
        "smtp_host": cfg.get("host") or cfg.get("smtp_host"),
        "smtp_port": cfg.get("port") or cfg.get("smtp_port"),
    }


def _encryption_service() -> EncryptionService:
    """The platform's encryption service, holding every configured key.

    fleetmule-core's singleton rather than one built here from this app's own
    ``APP_ENCRYPTION_KEY``: that one would hold a single key, so after a
    rotation added a new one (``APP_ENCRYPTION_KEYS``) an inbox secret saved
    elsewhere under it would read as empty here, and the old key could never
    be retired while this path still encrypted with it.
    """
    return get_encryption_service()


def encrypt_secret(plaintext: str | None) -> str:
    """Encrypt a secret with the platform Fernet key.  Empty → empty."""
    if not plaintext:
        return ""
    return _encryption_service().encrypt(plaintext)


def decrypt_secret(ciphertext: str | None) -> str:
    """Decrypt a stored secret.  Returns empty string on missing/invalid."""
    if not ciphertext:
        return ""
    try:
        return _encryption_service().decrypt(ciphertext)
    except EncryptionError:
        # Don't propagate corruption errors to the request — the operator
        # will need to re-enter the secret via the UI.
        return ""


# ---------------------------------------------------------------------------
# Forwarding email derivation
# ---------------------------------------------------------------------------


def _split_email(addr: str) -> tuple[str, str]:
    """Split ``local@domain`` → (``local``, ``domain``)."""
    if "@" not in addr:
        return addr, ""
    local, domain = addr.split("@", 1)
    return local, domain


def _base_agentmail_address() -> str:
    """Return the base AgentMail address from settings.

    Reads ``APP_UNIFIEDCHAT__AGENTMAIL__INBOXES``.  The value is treated as a
    single base address (e.g. ``fleetmule.support@agentmail.to``) — the
    domain is the only part that may legitimately change between
    environments; the local part anchors the identity used for forwarding.
    """
    raw = (get_settings().unifiedchat.agentmail.inboxes or "").strip()
    return raw


def generate_carrier_uid(carrier_id: int) -> str:
    """Derive a stable, URL-safe carrier UID from ``carrier_id``.

    The same carrier always resolves to the same UID, so a forwarding
    address derived from it survives inbox-row rebuilds without breaking
    inbound email routing.  The UID is an HMAC-SHA256 of the carrier id
    keyed with ``SECRET_KEY`` and namespaced — that keeps the raw id out
    of the public local-part while staying deterministic.

    10 hex chars (~40 bits of entropy) is plenty for collision avoidance
    across a single inbox namespace and short enough to comfortably embed
    in an email plus-tag.
    """
    if carrier_id is None:
        raise ValueError("carrier_id is required to derive a carrier UID")
    secret = get_settings().SECRET_KEY.get_secret_value().encode("utf-8")
    msg = _CARRIER_UID_NAMESPACE + b":" + str(int(carrier_id)).encode("utf-8")
    digest = hmac.new(secret, msg, hashlib.sha256).hexdigest()
    return digest[:10]


def build_forwarding_address(carrier_uid: str) -> str:
    """Build ``<local>+<carrier_uid>@<domain>`` from the configured base."""
    base = _base_agentmail_address()
    if not base or not carrier_uid:
        return ""
    local, domain = _split_email(base)
    if not domain:
        return ""
    return f"{local}+{carrier_uid}@{domain}"


def parse_carrier_uid_from_address(addr: str) -> str | None:
    """Extract the ``+<uid>`` plus-tag from a forwarding address, if any."""
    if not addr or "@" not in addr:
        return None
    local, _ = _split_email(addr)
    if "+" not in local:
        return None
    _, uid = local.split("+", 1)
    return uid or None


# ---------------------------------------------------------------------------
# Read / write helpers
# ---------------------------------------------------------------------------


def _channels(inbox: UcInbox) -> dict[str, Any]:
    attrs = inbox.additional_attributes or {}
    return dict(attrs.get(CHANNELS_KEY) or {})


def _set_channels(inbox: UcInbox, channels: dict[str, Any]) -> None:
    attrs = dict(inbox.additional_attributes or {})
    attrs[CHANNELS_KEY] = channels
    inbox.additional_attributes = attrs


def get_channel_config(inbox: UcInbox, channel: str) -> dict[str, Any]:
    """Return the stored config for ``channel`` (raw, includes ciphertexts)."""
    return dict(_channels(inbox).get(channel) or {})


def _mask_secrets(channel: str, cfg: dict[str, Any]) -> dict[str, Any]:
    """Return a copy of ``cfg`` with secrets replaced by ``SECRET_MASK``.

    Strips the ``_encrypted`` ciphertext fields and reports a masked
    placeholder for the plain field name so the UI can render an input
    without exposing the actual secret.
    """
    out = deepcopy(cfg)
    for field in _SECRET_FIELDS.get(channel, ()):
        encrypted_key = f"{field}_encrypted"
        has_secret = bool(out.get(encrypted_key))
        out.pop(encrypted_key, None)
        out[field] = SECRET_MASK if has_secret else ""
    return out


def get_channels_view(inbox: UcInbox) -> dict[str, Any]:
    """Return all channel configs with secrets masked, suitable for API responses."""
    channels = _channels(inbox)
    return {ch: _mask_secrets(ch, cfg) for ch, cfg in channels.items()}


def _apply_secrets(
    channel: str, existing: dict[str, Any], incoming: dict[str, Any]
) -> dict[str, Any]:
    """Return a new dict that merges ``incoming`` into ``existing``,
    encrypting sensitive fields and preserving prior ciphertexts when the
    client echoed back the mask placeholder.
    """
    merged = deepcopy(existing)
    sensitive = set(_SECRET_FIELDS.get(channel, ()))

    for k, v in incoming.items():
        if k in sensitive:
            # Keep existing ciphertext when the client returned the mask
            # unchanged (i.e. operator did not edit the secret).
            if v == SECRET_MASK or v is None:
                continue
            if v == "":
                # Operator explicitly cleared the secret.
                merged.pop(f"{k}_encrypted", None)
                continue
            merged[f"{k}_encrypted"] = encrypt_secret(v)
        else:
            merged[k] = v

    # Drop any plaintext sensitive keys that may have leaked into existing
    # storage from earlier writes.
    for field in sensitive:
        merged.pop(field, None)

    return merged


def set_channel_config(
    inbox: UcInbox, channel: str, incoming: dict[str, Any]
) -> dict[str, Any]:
    """Write ``incoming`` for ``channel`` onto the inbox row.

    For the ``email`` channel the IMAP (incoming) and SMTP (outgoing)
    servers share one username/password.  ``UcInbox.email`` mirrors that
    username — the carrier's own mailbox address — so outbound send and
    contact resolution can identify the sender.

    Returns the masked view of the channel that was written.
    """
    channels = _channels(inbox)
    existing = dict(channels.get(channel) or {})
    new_cfg = _apply_secrets(channel, existing, incoming)

    if channel == CHANNEL_EMAIL:
        # The configured username is the carrier's mailbox address; mirror it
        # onto the canonical column so outbound send / contact matching work.
        carrier_email = (new_cfg.get("username") or "").strip() or None
        if carrier_email:
            inbox.email = carrier_email

    channels[channel] = new_cfg
    _set_channels(inbox, channels)
    return _mask_secrets(channel, new_cfg)


def get_phone_credentials(inbox: UcInbox) -> dict[str, str]:
    """Return the inbox's decrypted Twilio credentials.

    Reads the phone channel config off ``additional_attributes`` and
    decrypts the two sensitive fields (``twilio_api_key_secret``,
    ``twilio_auth_token``) so a Twilio REST client can be built against
    the carrier's own sub-account.

    Returns a dict with these keys (each may be empty if not configured):
      - ``twilio_account_sid``
      - ``twilio_phone_number``
      - ``twilio_api_key_sid``
      - ``twilio_api_key_secret``  (decrypted)
      - ``twilio_auth_token``      (decrypted)
    """
    cfg = get_channel_config(inbox, CHANNEL_PHONE)
    return {
        "twilio_account_sid": cfg.get("twilio_account_sid") or "",
        "twilio_phone_number": cfg.get("twilio_phone_number") or "",
        "twilio_api_key_sid": cfg.get("twilio_api_key_sid") or "",
        "twilio_api_key_secret": decrypt_secret(
            cfg.get("twilio_api_key_secret_encrypted")
        ),
        "twilio_auth_token": decrypt_secret(cfg.get("twilio_auth_token_encrypted")),
    }


def get_phone_provider(inbox: UcInbox) -> str:
    """Return the phone provider configured on this inbox.

    The discriminator lives at ``additional_attributes.channels.phone.provider``.
    Defaults to ``"twilio"`` so existing inboxes with no explicit provider
    keep using the Twilio code paths.
    """
    cfg = get_channel_config(inbox, CHANNEL_PHONE)
    provider = (cfg.get("provider") or PHONE_PROVIDER_TWILIO).lower()
    if provider not in PHONE_PROVIDERS:
        return PHONE_PROVIDER_TWILIO
    return provider


def get_ringcentral_credentials(inbox: UcInbox) -> dict[str, str]:
    """Return the inbox's decrypted RingCentral credentials.

    The keys mirror :func:`get_phone_credentials` but cover the RC-side
    fields. Empty strings indicate the operator hasn't configured that
    value yet.

    Returns a dict with:
      - ``ringcentral_server_url``
      - ``ringcentral_client_id``
      - ``ringcentral_client_secret``  (decrypted)
      - ``ringcentral_jwt``             (decrypted)
      - ``ringcentral_phone_number``
      - ``ringcentral_extension``       — usually "~" for primary extension
      - ``ringcentral_webhook_verification_token`` (decrypted)
      - ``ringcentral_subscription_id`` — populated after first auto-subscribe
    """
    cfg = get_channel_config(inbox, CHANNEL_PHONE)
    return {
        "ringcentral_server_url": cfg.get("ringcentral_server_url") or "",
        "ringcentral_client_id": cfg.get("ringcentral_client_id") or "",
        "ringcentral_client_secret": decrypt_secret(
            cfg.get("ringcentral_client_secret_encrypted")
        ),
        "ringcentral_jwt": decrypt_secret(cfg.get("ringcentral_jwt_encrypted")),
        "ringcentral_phone_number": cfg.get("ringcentral_phone_number") or "",
        "ringcentral_extension": cfg.get("ringcentral_extension") or "~",
        "ringcentral_webhook_verification_token": decrypt_secret(
            cfg.get("ringcentral_webhook_verification_token_encrypted")
        ),
        "ringcentral_subscription_id": cfg.get("ringcentral_subscription_id") or "",
        "ringcentral_subscription_expires_at": (
            cfg.get("ringcentral_subscription_expires_at") or ""
        ),
    }


def update_ringcentral_subscription_id(
    inbox: UcInbox,
    subscription_id: str,
    expires_at: str | None = None,
) -> None:
    """Persist the RingCentral subscription id (and optional expiry) on the inbox.

    Called after auto-subscribe / renewal so the renewal job can find the
    same subscription later. ``expires_at`` is the ISO 8601 string RC
    returns in the ``expirationTime`` field; storing it lets the renewal
    job target only inboxes whose subscriptions are nearing the 7-day cap.
    Both values are non-sensitive plaintext.
    """
    channels = _channels(inbox)
    phone_cfg = dict(channels.get(CHANNEL_PHONE) or {})
    phone_cfg["ringcentral_subscription_id"] = subscription_id or ""
    if expires_at is not None:
        phone_cfg["ringcentral_subscription_expires_at"] = expires_at or ""
    channels[CHANNEL_PHONE] = phone_cfg
    _set_channels(inbox, channels)


def ensure_email_carrier_uid(inbox: UcInbox) -> str:
    """Ensure the inbox has an email carrier UID and return it.

    Used when initialising the email channel for the first time without a
    full payload (e.g. when the modal is opened and the operator has not
    yet typed anything but we still want to surface the forwarding
    address).  The UID is derived from ``inbox.carrier_id`` so it stays
    stable for the lifetime of the carrier.

    Does NOT touch ``inbox.email`` — that column holds the carrier's
    source mailbox once the operator enters one in the settings form.
    """
    channels = _channels(inbox)
    email_cfg = dict(channels.get(CHANNEL_EMAIL) or {})
    if inbox.carrier_id is None:
        # No carrier to derive from — keep whatever's stored (likely empty).
        return email_cfg.get("carrier_uid") or ""
    uid = generate_carrier_uid(inbox.carrier_id)
    # Always rewrite — derivation is deterministic, so this is a no-op when
    # the stored value already matches and is self-healing when it doesn't.
    email_cfg["carrier_uid"] = uid
    email_cfg["forwarding_address"] = build_forwarding_address(uid)
    channels[CHANNEL_EMAIL] = email_cfg
    _set_channels(inbox, channels)
    return uid


# ---------------------------------------------------------------------------
# IMAP incoming helpers
# ---------------------------------------------------------------------------


def get_email_password(inbox: UcInbox) -> str:
    """Decrypt the inbox's shared IMAP/SMTP password (empty when unset)."""
    cfg = get_channel_config(inbox, CHANNEL_EMAIL)
    return decrypt_secret(cfg.get("smtp_password_encrypted"))


# ---------------------------------------------------------------------------
# Email OAuth helpers
# ---------------------------------------------------------------------------


def get_email_auth_method(inbox: UcInbox) -> str:
    """Return how this inbox authenticates to IMAP/SMTP.

    ``oauth`` only when the connect flow actually persisted a refresh token —
    an ``auth_method`` left over from a half-finished consent would otherwise
    send the providers down the XOAUTH2 path with nothing to refresh.
    """
    cfg = get_channel_config(inbox, CHANNEL_EMAIL)
    if (cfg.get("auth_method") or EMAIL_AUTH_PASSWORD).lower() != EMAIL_AUTH_OAUTH:
        return EMAIL_AUTH_PASSWORD
    if not cfg.get("oauth_refresh_token_encrypted"):
        return EMAIL_AUTH_PASSWORD
    return EMAIL_AUTH_OAUTH


def has_email_oauth(inbox: UcInbox) -> bool:
    """True when the inbox holds a usable OAuth grant for its mailbox."""
    return get_email_auth_method(inbox) == EMAIL_AUTH_OAUTH


def get_email_oauth_provider(inbox: UcInbox) -> str:
    """Return the OAuth app behind this mailbox, or ``""`` for password auth."""
    if not has_email_oauth(inbox):
        return ""
    cfg = get_channel_config(inbox, CHANNEL_EMAIL)
    return (cfg.get("oauth_provider") or "").lower()


def get_mailbox_transport(inbox: UcInbox) -> str:
    """Return how mail is moved for ``inbox`` — one of ``MAILBOX_TRANSPORT_*``.

    Determined solely by which OAuth app holds the grant, because that is what
    decides which scopes the token carries and therefore what it can drive.  An
    inbox with no grant — a self-hosted server, or a Gmail/Outlook account set
    up by hand with a password — uses IMAP/SMTP.
    """
    provider = get_email_oauth_provider(inbox)
    return _OAUTH_PROVIDER_TRANSPORTS.get(provider, MAILBOX_TRANSPORT_IMAP_SMTP)


def uses_gmail_api(inbox: UcInbox) -> bool:
    """True when this mailbox is read and sent through the Gmail REST API."""
    return get_mailbox_transport(inbox) == MAILBOX_TRANSPORT_GMAIL_API


def uses_graph_api(inbox: UcInbox) -> bool:
    """True when this mailbox is read and sent through Microsoft Graph."""
    return get_mailbox_transport(inbox) == MAILBOX_TRANSPORT_GRAPH_API


def uses_vendor_mail_api(inbox: UcInbox) -> bool:
    """True when the mailbox is driven by a provider API instead of IMAP/SMTP.

    The distinction most callers actually care about: these inboxes have no
    usable IMAP/SMTP configuration and must never be judged by one.
    """
    return get_mailbox_transport(inbox) != MAILBOX_TRANSPORT_IMAP_SMTP


def describe_email_transport(inbox: UcInbox) -> dict[str, Any]:
    """Return log-safe fields naming how this inbox reaches its mailbox.

    A mail server's rejection text (``Invalid credentials``, ``AUTHENTICATE
    failed``) says nothing about *which* provider refused us, so an IMAP/SMTP
    failure logged with an inbox id alone can't be triaged without opening the
    database.  Splat this into a log call to record whether the inbox is
    Gmail, Outlook or a custom server, and whether it authenticates with
    XOAUTH2 or a password::

        logger.warning("imap_auth_failed", inbox_id=inbox.id,
                       **describe_email_transport(inbox))

    Every value is non-sensitive: hostnames, the ``server_type`` preset key
    and the auth discriminators — never the username or any credential.
    """
    cfg = get_channel_config(inbox, CHANNEL_EMAIL)
    server_type = (cfg.get("server_type") or "custom").lower()
    if server_type not in EMAIL_SERVER_PRESETS:
        # Anything we have no preset for is, by definition, a custom server.
        server_type = "custom"
    endpoints = resolve_email_endpoints(cfg)
    auth_method = get_email_auth_method(inbox)
    return {
        "email_server_type": server_type,
        "email_auth_method": auth_method,
        "email_oauth_provider": (
            (cfg.get("oauth_provider") or "") if auth_method == EMAIL_AUTH_OAUTH else ""
        ),
        "email_imap_host": endpoints.get("imap_host") or "",
        "email_smtp_host": endpoints.get("smtp_host") or "",
    }


def get_email_oauth_refresh_token(inbox: UcInbox) -> str:
    """Decrypt the stored OAuth refresh token (empty when not connected)."""
    cfg = get_channel_config(inbox, CHANNEL_EMAIL)
    return decrypt_secret(cfg.get("oauth_refresh_token_encrypted"))


def clear_email_mailbox(inbox: UcInbox) -> None:
    """Remove the inbox's mailbox configuration outright.

    Disconnecting means "this inbox no longer has a mailbox", not "fall back to
    the manual form pre-filled from the grant".  Leaving the address and the
    ``server_type`` behind presented the inbox as a configured custom mail
    server that could neither poll nor send — its preset endpoints resolved,
    but no credential existed for them — and left ``inbox.email`` naming an
    account we no longer hold, which is enough for outbound routing to keep
    choosing this inbox and then fail on the missing credentials.

    So everything the mailbox owned goes: the grant and its ciphertexts, the
    username and password, the endpoints, and every sync watermark (a
    reconnect may land on a different account, whose position is unrelated).
    Only the inbound routing identity survives, because it is derived from the
    carrier rather than the mailbox and its forwarding address stays valid.
    """
    channels = _channels(inbox)
    existing = dict(channels.get(CHANNEL_EMAIL) or {})
    channels[CHANNEL_EMAIL] = {
        key: existing[key] for key in _EMAIL_ROUTING_KEYS if key in existing
    }
    _set_channels(inbox, channels)
    # Mirrors the write in :func:`set_channel_config`: the column follows the
    # configured mailbox address, so it empties along with it.
    inbox.email = None


def get_email_imap_uid(inbox: UcInbox) -> int:
    """Return the highest IMAP UID already ingested for this inbox.

    ``0`` means the inbox has never been polled — the first poll uses this
    to set a watermark at the newest message rather than ingesting the
    carrier's entire mailbox history.
    """
    cfg = get_channel_config(inbox, CHANNEL_EMAIL)
    try:
        return int(cfg.get("imap_last_uid") or 0)
    except (TypeError, ValueError):
        return 0


def set_email_imap_uid(inbox: UcInbox, uid: int) -> None:
    """Persist the IMAP watermark (highest ingested UID) on the inbox.

    Non-secret plaintext stored alongside the rest of the email channel
    config; written directly so it doesn't disturb the encrypted password.
    """
    channels = _channels(inbox)
    email_cfg = dict(channels.get(CHANNEL_EMAIL) or {})
    try:
        email_cfg["imap_last_uid"] = int(uid)
    except (TypeError, ValueError):
        return
    channels[CHANNEL_EMAIL] = email_cfg
    _set_channels(inbox, channels)


def get_email_history_id(inbox: UcInbox) -> int:
    """Return the Gmail ``historyId`` this inbox has already ingested up to.

    The Gmail REST equivalent of :func:`get_email_imap_uid`; ``0`` means the
    mailbox has never been polled, so the first poll anchors a watermark at the
    newest message instead of ingesting the account's whole history.
    """
    cfg = get_channel_config(inbox, CHANNEL_EMAIL)
    try:
        return int(cfg.get("gmail_history_id") or 0)
    except (TypeError, ValueError):
        return 0


def set_email_history_id(inbox: UcInbox, history_id: int) -> None:
    """Persist the Gmail sync watermark on the inbox."""
    channels = _channels(inbox)
    email_cfg = dict(channels.get(CHANNEL_EMAIL) or {})
    try:
        email_cfg["gmail_history_id"] = int(history_id)
    except (TypeError, ValueError):
        return
    channels[CHANNEL_EMAIL] = email_cfg
    _set_channels(inbox, channels)


def get_email_graph_received(inbox: UcInbox) -> str:
    """Return the ``receivedDateTime`` this inbox has ingested Graph mail up to.

    Microsoft Graph offers no monotonic message counter, so position is the
    arrival timestamp of the last ingested message.  Empty means the mailbox
    has never been polled.

    Graph *does* expose delta queries, which would be the obvious analogue of
    Gmail's ``historyId`` — but a delta re-reports a message whenever it
    changes, including a read-state flip, and nothing downstream de-duplicates
    on ``source_id``.  A timestamp only ever moves forward.

    It does not move forward far enough to stand alone, though — see
    :func:`get_email_graph_seen_ids`.
    """
    cfg = get_channel_config(inbox, CHANNEL_EMAIL)
    value = cfg.get("graph_last_received")
    return value if isinstance(value, str) else ""


def get_email_graph_seen_ids(inbox: UcInbox) -> list[str]:
    """Return the Graph message ids already ingested *at* the watermark second.

    Graph reports ``receivedDateTime`` truncated to whole seconds but filters
    against the full-precision value Exchange stored, so a message reported as
    ``10:28:02Z`` still satisfies ``receivedDateTime gt 10:28:02Z`` — the
    timestamp alone can never advance past its own last message, and the poll
    re-ingests it forever.  (Observed: one reply duplicated into a carrier's
    conversation on every 2-minute poll.)

    Position is therefore the timestamp *plus* the ids taken at it: the poll
    asks for everything from that second onward and skips what this list names.
    The list resets whenever the watermark moves to a new second, so it holds
    one id in the ordinary case and only grows when several messages share a
    second.
    """
    cfg = get_channel_config(inbox, CHANNEL_EMAIL)
    value = cfg.get("graph_last_ids")
    if not isinstance(value, list):
        return []
    return [str(v) for v in value if v]


def set_email_graph_received(
    inbox: UcInbox, received_at: str, message_id: str = ""
) -> None:
    """Persist the Microsoft Graph sync watermark on the inbox.

    ``message_id`` joins the seen-id guard described in
    :func:`get_email_graph_seen_ids` — passed when a message has been ingested,
    and on the first poll for the message the watermark is anchored at, which is
    deliberately *not* ingested and must not become one later.
    """
    if not received_at:
        return
    channels = _channels(inbox)
    email_cfg = dict(channels.get(CHANNEL_EMAIL) or {})
    received_at = str(received_at)

    # Ids only guard the second they were taken at; a new second starts empty.
    if email_cfg.get("graph_last_received") == received_at:
        seen = [str(v) for v in (email_cfg.get("graph_last_ids") or []) if v]
    else:
        seen = []
    if message_id and str(message_id) not in seen:
        seen.append(str(message_id))

    email_cfg["graph_last_received"] = received_at
    email_cfg["graph_last_ids"] = seen[-_GRAPH_SEEN_IDS_LIMIT:]
    channels[CHANNEL_EMAIL] = email_cfg
    _set_channels(inbox, channels)


def advance_email_watermark(inbox: UcInbox, payload: dict[str, Any]) -> None:
    """Move the inbox's sync watermark past a processed inbound ``payload``.

    The three incoming transports count position differently — IMAP by UID,
    Gmail by ``historyId``, Graph by arrival timestamp — and the poll task
    advances after each message so a mid-batch failure resumes rather than
    re-ingesting.  Dispatching here keeps that detail out of the worker and out
    of every provider.
    """
    transport = get_mailbox_transport(inbox)
    if transport == MAILBOX_TRANSPORT_GMAIL_API:
        set_email_history_id(inbox, int(payload.get("gmail_history_id") or 0))
        return
    if transport == MAILBOX_TRANSPORT_GRAPH_API:
        set_email_graph_received(
            inbox,
            str(payload.get("graph_received_at") or ""),
            str(payload.get("graph_message_id") or ""),
        )
        return
    set_email_imap_uid(inbox, int(payload.get("imap_uid") or 0))


__all__ = [
    "CHANNEL_EMAIL",
    "CHANNEL_PHONE",
    "CHANNEL_TELEGRAM",
    "CHANNELS_KEY",
    "EMAIL_AUTH_OAUTH",
    "EMAIL_AUTH_PASSWORD",
    "EMAIL_OAUTH_PROVIDER_GOOGLE",
    "EMAIL_OAUTH_PROVIDER_MICROSOFT",
    "EMAIL_SERVER_PRESETS",
    "MAILBOX_TRANSPORT_GMAIL_API",
    "MAILBOX_TRANSPORT_GRAPH_API",
    "MAILBOX_TRANSPORT_IMAP_SMTP",
    "PHONE_PROVIDER_RINGCENTRAL",
    "PHONE_PROVIDER_TWILIO",
    "PHONE_PROVIDERS",
    "SECRET_MASK",
    "advance_email_watermark",
    "build_forwarding_address",
    "clear_email_mailbox",
    "decrypt_secret",
    "describe_email_transport",
    "encrypt_secret",
    "ensure_email_carrier_uid",
    "generate_carrier_uid",
    "get_channel_config",
    "get_channels_view",
    "get_email_auth_method",
    "get_email_graph_received",
    "get_email_graph_seen_ids",
    "get_email_history_id",
    "get_email_imap_uid",
    "get_email_oauth_provider",
    "get_email_oauth_refresh_token",
    "get_email_password",
    "get_mailbox_transport",
    "has_email_oauth",
    "get_phone_credentials",
    "get_phone_provider",
    "get_ringcentral_credentials",
    "parse_carrier_uid_from_address",
    "resolve_email_endpoints",
    "set_channel_config",
    "set_email_graph_received",
    "set_email_history_id",
    "set_email_imap_uid",
    "update_ringcentral_subscription_id",
    "uses_gmail_api",
    "uses_graph_api",
    "uses_vendor_mail_api",
]
