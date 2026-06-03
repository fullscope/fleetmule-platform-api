from typing import Any, Literal

from fleetmule_core.models.uc_inbox import UcInboxType
from pydantic import BaseModel, ConfigDict, Field, model_validator


class ChannelDefaults(BaseModel):
    """Per-channel preferences stored alongside the channel config.

    Currently only ``use_system_default`` — when ``True`` (the default for
    a freshly-created inbox) the carrier inherits the platform-wide channel
    settings; flipping to ``False`` is the operator's signal that the form
    fields under ``additional_attributes.channels[<channel>]`` should be
    treated as the source of truth.
    """

    model_config = ConfigDict(extra="ignore")

    use_system_default: bool = True


class ChannelDefaultsMap(BaseModel):
    """Aggregate of per-channel default preferences.  Each entry is optional;
    a missing key implies ``ChannelDefaults()`` (system default = True)."""

    model_config = ConfigDict(extra="ignore")

    email: ChannelDefaults | None = None
    telegram: ChannelDefaults | None = None
    phone: ChannelDefaults | None = None


class ChannelRolePermissions(BaseModel):
    """Per-channel, per-role send+view access for non-owner/admin roles.

    Each channel maps a carrier *role name* (built-in or custom) to a
    boolean: ``True`` grants that role send + view access on the channel.
    Roles absent from a channel's map — and every role on a channel with no
    map — are denied.  Channels are disabled by default for every role
    except carrier owner/admin, who always have full access via the
    ``inboxes.manage`` permission and are never listed here.
    """

    model_config = ConfigDict(extra="ignore")

    email: dict[str, bool] | None = None
    telegram: dict[str, bool] | None = None
    phone: dict[str, bool] | None = None


class InboxRead(BaseModel):
    model_config = ConfigDict(from_attributes=True)

    id: int
    name: str
    type: UcInboxType
    carrier_id: int | None = None
    greeting_enabled: bool
    enable_auto_assignment: bool
    lock_to_single_conversation: bool
    email: str | None = None
    phone_number: str | None = None
    telegram_id: str | None = None
    channel_defaults: ChannelDefaultsMap | None = None
    channel_role_permissions: ChannelRolePermissions | None = None

    @model_validator(mode="before")
    @classmethod
    def _extract_json_fields(cls, value: Any) -> Any:
        # When validating a SQLModel row (``from_attributes=True``), pull the
        # per-channel defaults and role permissions out of the JSON
        # ``additional_attributes`` blob so callers see a typed, narrow surface
        # instead of the raw bag (which also holds the encrypted channel config).
        if not hasattr(value, "additional_attributes"):
            return value
        attrs = getattr(value, "additional_attributes", None) or {}
        if not isinstance(attrs, dict):
            return value
        defaults = attrs.get("channel_defaults")
        role_perms = attrs.get("channel_role_permissions")
        if not defaults and not role_perms:
            return value
        # Return a dict so Pydantic continues populating the rest of the
        # fields from the model attributes; the synthesised entries override
        # the absent defaults.
        data = {
            field: getattr(value, field, None)
            for field in cls.model_fields
            if field not in ("channel_defaults", "channel_role_permissions")
        }
        if defaults:
            data["channel_defaults"] = defaults
        if role_perms:
            data["channel_role_permissions"] = role_perms
        return data


# ---------------------------------------------------------------------------
# Channel configuration schemas
# ---------------------------------------------------------------------------
#
# Channel configs live in ``UcInbox.additional_attributes["channels"][...]``.
# Sensitive fields are encrypted at rest with the platform Fernet key and
# masked on read; see ``services/unifiedchat_service/inbox_channels.py``.


class EmailSmtpConfig(BaseModel):
    """Outgoing SMTP settings used when sending mail from this inbox."""

    model_config = ConfigDict(extra="ignore")

    # Carrier's source mailbox that forwards into the unique forwarding
    # address.  Used as a fallback identifier when a forwarded message
    # doesn't preserve our ``+<carrier_uid>`` tag in its To: header.
    forwarded_from_address: str | None = None
    host: str | None = None
    port: int | None = None
    username: str | None = None
    # Plaintext on the wire; encrypted before persisting. The mask placeholder
    # ``"********"`` may be sent unchanged to indicate "keep current secret".
    smtp_password: str | None = None
    use_tls: bool = True
    from_address: str | None = None
    from_name: str | None = None


class EmailChannelRead(BaseModel):
    model_config = ConfigDict(extra="ignore")

    carrier_uid: str | None = None
    forwarding_address: str | None = None
    forwarded_from_address: str | None = None
    # SMTP block fields are flattened on the wire for editing convenience.
    host: str | None = None
    port: int | None = None
    username: str | None = None
    smtp_password: str | None = None  # always masked on read
    use_tls: bool = True
    from_address: str | None = None
    from_name: str | None = None


class EmailChannelUpdate(EmailSmtpConfig):
    """Inbound payload for ``PUT /inboxes/{id}/channels/email``.

    Only the SMTP-related (outgoing) fields can be set by the operator —
    ``carrier_uid`` and ``forwarding_address`` are derived server-side from
    ``APP_UNIFIEDCHAT__AGENTMAIL__INBOXES`` so the inbound webhook keeps
    routing to the correct UcInbox row.
    """


class TelegramChannelRead(BaseModel):
    model_config = ConfigDict(extra="ignore")

    bot_token: str | None = None  # masked
    secret_key: str | None = None  # masked


class TelegramChannelUpdate(BaseModel):
    model_config = ConfigDict(extra="ignore")

    bot_token: str | None = None
    secret_key: str | None = None


PhoneProvider = Literal["twilio", "ringcentral"]


class PhoneChannelRead(BaseModel):
    """Masked read view of the phone channel.

    ``provider`` is the discriminator the modal uses to pick which provider
    form to render. Both providers' fields are present on the type so the
    same response shape covers either configuration — only the ones for the
    active provider will be populated.
    """

    model_config = ConfigDict(extra="ignore")

    provider: PhoneProvider = "twilio"

    # Twilio
    twilio_account_sid: str | None = None
    twilio_phone_number: str | None = None
    twilio_api_key_sid: str | None = None
    twilio_api_key_secret: str | None = None  # masked
    twilio_auth_token: str | None = None  # masked

    # RingCentral
    ringcentral_server_url: str | None = None
    ringcentral_client_id: str | None = None
    ringcentral_client_secret: str | None = None  # masked
    ringcentral_jwt: str | None = None  # masked
    ringcentral_phone_number: str | None = None
    ringcentral_extension: str | None = None
    ringcentral_webhook_verification_token: str | None = None  # masked
    # Read-only: populated server-side after the first webhook auto-subscribe.
    ringcentral_subscription_id: str | None = None


class PhoneChannelUpdate(BaseModel):
    model_config = ConfigDict(extra="ignore")

    provider: PhoneProvider | None = None

    # Twilio
    twilio_account_sid: str | None = None
    twilio_phone_number: str | None = None
    twilio_api_key_sid: str | None = None
    twilio_api_key_secret: str | None = None
    twilio_auth_token: str | None = None

    # RingCentral
    ringcentral_server_url: str | None = None
    ringcentral_client_id: str | None = None
    ringcentral_client_secret: str | None = None
    ringcentral_jwt: str | None = None
    ringcentral_phone_number: str | None = None
    ringcentral_extension: str | None = None
    ringcentral_webhook_verification_token: str | None = None


ChannelName = Literal["email", "telegram", "phone"]


class InboxChannelsRead(BaseModel):
    """Aggregate read view used by the settings modal.

    Each block is optional; an absent block means the channel has not been
    configured yet.  Sensitive fields are masked.
    """

    model_config = ConfigDict(extra="ignore")

    email: EmailChannelRead | None = None
    telegram: TelegramChannelRead | None = None
    phone: PhoneChannelRead | None = None


class InboxChannelsUpdate(BaseModel):
    """Aggregate write payload used by the create/update inbox endpoints.

    Each block is optional.  When present, the matching channel config is
    applied; absent blocks leave the existing config untouched.
    """

    model_config = ConfigDict(extra="ignore")

    email: EmailChannelUpdate | None = None
    telegram: TelegramChannelUpdate | None = None
    phone: PhoneChannelUpdate | None = None


class InboxReadWithChannels(InboxRead):
    """Inbox row + masked channel configs returned by mutation endpoints."""

    channels: InboxChannelsRead = Field(default_factory=InboxChannelsRead)


# Generic update body used by the single ``PUT .../channels/{name}`` endpoint
# so the client can use one entry point per channel.
class ChannelUpdateBody(BaseModel):
    model_config = ConfigDict(extra="allow")

    config: dict[str, Any] = Field(default_factory=dict)
