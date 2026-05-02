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
with the platform's Fernet key (``APP_ENCRYPTION_KEY``) and stored as
``<field>_encrypted`` strings.  Plaintext is never persisted; on read the
modal receives a masked placeholder so secrets are not echoed back to the
browser.
"""

from __future__ import annotations

import hashlib
import hmac
from copy import deepcopy
from typing import Any

from fleetmule_core.db.encryption import EncryptionError, EncryptionService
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

# Sensitive sub-keys per channel (without the ``_encrypted`` suffix).
_SECRET_FIELDS: dict[str, tuple[str, ...]] = {
    CHANNEL_EMAIL: ("smtp_password",),
    CHANNEL_TELEGRAM: ("bot_token", "secret_key"),
    CHANNEL_PHONE: ("twilio_auth_token", "twilio_api_key_secret"),
}


def _encryption_service() -> EncryptionService:
    """Return the singleton EncryptionService bound to APP_ENCRYPTION_KEY."""
    key = get_settings().ENCRYPTION_KEY.get_secret_value()
    return EncryptionService(key)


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

    For the ``email`` channel, ensures a stable ``carrier_uid`` exists,
    keeps ``forwarding_address`` derived from it in
    ``additional_attributes``, and mirrors the carrier's source mailbox
    (``forwarded_from_address``) into ``UcInbox.email`` — that's the
    column inbound-email matching uses to resolve which inbox a forwarded
    message belongs to.

    Returns the masked view of the channel that was written.
    """
    channels = _channels(inbox)
    existing = dict(channels.get(channel) or {})
    new_cfg = _apply_secrets(channel, existing, incoming)

    if channel == CHANNEL_EMAIL:
        # Carrier-derived UID — deterministic from inbox.carrier_id so the
        # forwarding address is reproducible.  Fall back to whatever was
        # previously stored when the row has no carrier_id (legacy primary
        # inbox); without a carrier_id we cannot derive a fresh UID.
        if inbox.carrier_id is not None:
            carrier_uid = generate_carrier_uid(inbox.carrier_id)
        else:
            carrier_uid = (
                existing.get("carrier_uid") or new_cfg.get("carrier_uid") or ""
            )
        if carrier_uid:
            new_cfg["carrier_uid"] = carrier_uid
            new_cfg["forwarding_address"] = build_forwarding_address(carrier_uid)

        # ``inbox.email`` is the carrier's source mailbox (the address the
        # carrier forwards FROM).  The +tagged forwarding address lives in
        # ``additional_attributes`` and is used as a fallback identifier.
        carrier_email = (new_cfg.get("forwarded_from_address") or "").strip() or None
        new_cfg["forwarded_from_address"] = carrier_email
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


__all__ = [
    "CHANNEL_EMAIL",
    "CHANNEL_PHONE",
    "CHANNEL_TELEGRAM",
    "CHANNELS_KEY",
    "SECRET_MASK",
    "build_forwarding_address",
    "decrypt_secret",
    "encrypt_secret",
    "ensure_email_carrier_uid",
    "generate_carrier_uid",
    "get_channel_config",
    "get_channels_view",
    "get_phone_credentials",
    "parse_carrier_uid_from_address",
    "set_channel_config",
]
