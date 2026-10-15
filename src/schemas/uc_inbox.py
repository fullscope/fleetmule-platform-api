from datetime import datetime
from typing import Any, Literal

from fleetmule_core.models.uc_inbox import UcInboxType
from pydantic import BaseModel, ConfigDict, Field, model_validator


class ChannelDefaults(BaseModel):
    """Per-channel preferences stored alongside the channel config.

    Currently only ``use_system_default`` — when ``True`` the carrier routes
    this channel through the platform-wide (primary inbox) transport;
    ``False`` (the default) is the operator's signal that the form fields
    under ``additional_attributes.channels[<channel>]`` are the source of
    truth and the inbox sends through its own configured server.

    The default is ``False`` to match ``resolve_transport_inbox``, which
    treats an absent flag as "use this inbox's own transport" — every
    runtime routing decision reads the raw stored value, so the Pydantic
    default exists only to keep the API/serialised view honest about that
    behaviour.
    """

    model_config = ConfigDict(extra="ignore")

    use_system_default: bool = False


class ChannelDefaultsMap(BaseModel):
    """Aggregate of per-channel default preferences.  Each entry is optional;
    a missing key implies ``ChannelDefaults()`` (system default = False, i.e.
    the inbox sends through its own configured transport)."""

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
    # The carrier's default inbox — where platform-owned compliance mail (PEV /
    # new-hire insurance) is sent from, so those threads stay in the carrier's
    # own channel. Exactly one per carrier; always False on the primary inbox.
    is_default: bool = False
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


class EmailServerConfig(BaseModel):
    """Combined IMAP (incoming) + SMTP (outgoing) settings for an inbox.

    Reading mail uses IMAP and sending uses SMTP, but both share one
    username/password.  ``server_type`` selects a known provider
    (``gmail``/``outlook``) whose hosts+ports are resolved server-side, or
    ``custom`` in which case the operator supplies the IMAP and SMTP
    host/port explicitly.  The SMTP endpoint stays under the legacy
    ``host``/``port`` keys for backwards compatibility.
    """

    model_config = ConfigDict(extra="ignore")

    # "gmail" | "outlook" | "custom" — drives preset endpoint resolution.
    server_type: str | None = None
    # Incoming (IMAP) — only used when ``server_type == "custom"``.
    imap_host: str | None = None
    imap_port: int | None = None
    # Outgoing (SMTP) — only used when ``server_type == "custom"``.
    host: str | None = None
    port: int | None = None
    # Shared IMAP + SMTP credential.
    username: str | None = None
    # Plaintext on the wire; encrypted before persisting. The mask placeholder
    # ``"********"`` may be sent unchanged to indicate "keep current secret".
    smtp_password: str | None = None
    use_tls: bool = True


class EmailChannelRead(BaseModel):
    """Masked read view of the email channel.

    ``auth_method`` is the discriminator the settings modal renders on: an
    ``oauth`` inbox shows the connected account and a Disconnect button, a
    ``password`` inbox shows the manual IMAP/SMTP form. The OAuth token fields
    are deliberately absent — ``extra="ignore"`` drops even their masked
    placeholders, so nothing token-shaped reaches the browser.
    """

    model_config = ConfigDict(extra="ignore")

    server_type: str | None = None
    imap_host: str | None = None
    imap_port: int | None = None
    # SMTP block fields are flattened on the wire for editing convenience.
    host: str | None = None
    port: int | None = None
    username: str | None = None
    smtp_password: str | None = None  # always masked on read
    use_tls: bool = True
    # "password" (manual) | "oauth" (one-click Gmail/Outlook connection).
    auth_method: str = "password"
    # Populated only on an OAuth-connected inbox.
    oauth_provider: str | None = None
    oauth_account_email: str | None = None
    oauth_connected_at: str | None = None


class EmailChannelUpdate(EmailServerConfig):
    """Inbound payload for ``PUT /inboxes/{id}/channels/email``.

    OAuth fields are intentionally not writable here — a mailbox connection is
    only ever established by the consent callback and removed by the disconnect
    endpoint, so a client can't forge or clobber a grant through the generic
    channel-config route.
    """


class EmailOAuthProviderRead(BaseModel):
    """One provider the environment can offer a one-click Connect button for."""

    model_config = ConfigDict(extra="ignore")

    provider: str
    label: str


class EmailOAuthProvidersRead(BaseModel):
    """Which mailbox providers this environment has an OAuth app for.

    An empty ``providers`` list means no OAuth app is configured, and the
    settings modal falls back to the manual form alone.

    ``callback_origin`` is the origin the consent popup posts its result from
    (derived from ``APP_API_BASE_URL``). The modal pins its message listener
    to it rather than assuming the API is reachable at the base URL the SPA
    was built with.
    """

    model_config = ConfigDict(extra="ignore")

    providers: list[EmailOAuthProviderRead] = Field(default_factory=list)
    callback_origin: str = ""


class EmailOAuthAuthorizeRequest(BaseModel):
    model_config = ConfigDict(extra="ignore")

    provider: str


class EmailOAuthAuthorizeRead(BaseModel):
    """The consent URL to send the operator's browser to."""

    model_config = ConfigDict(extra="ignore")

    authorization_url: str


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


RingCentralConnectionStatus = Literal[
    # RC accepts the saved credentials and is delivering to the webhook.
    "connected",
    # RingCentral is not this inbox's phone provider, or credentials are missing.
    "not_configured",
    # RC refused the saved client id / secret / JWT.
    "auth_failed",
    # Signed in, but RC holds no webhook subscription for this inbox: none was
    # ever registered, or the one on file is gone or expired.
    "webhook_missing",
    # Signed in and the subscription exists, but RC has stopped delivering to
    # it (suspended, or blacklisted after failed deliveries).
    "webhook_inactive",
    # RC could not be asked, so the state is unknown rather than bad.
    "unreachable",
]


class RingCentralConnectionRead(BaseModel):
    """What RingCentral itself says about an inbox's saved connection.

    Only ``connected`` means texts and calls flow both ways. The webhook
    states still send: it is inbound that never arrives.
    """

    model_config = ConfigDict(extra="ignore")

    status: RingCentralConnectionStatus
    checked_at: datetime
    subscription_id: str | None = None
    # A subscription lives at most 7 days; the renewal task keeps extending it.
    subscription_expires_at: datetime | None = None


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
