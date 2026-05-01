from typing import Any, Literal

from fleetmule_core.models.uc_inbox import UcInboxType
from pydantic import BaseModel, ConfigDict, Field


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


class PhoneChannelRead(BaseModel):
    model_config = ConfigDict(extra="ignore")

    twilio_account_sid: str | None = None
    twilio_phone_number: str | None = None
    twilio_api_key_sid: str | None = None
    twilio_api_key_secret: str | None = None  # masked
    twilio_auth_token: str | None = None  # masked


class PhoneChannelUpdate(BaseModel):
    model_config = ConfigDict(extra="ignore")

    twilio_account_sid: str | None = None
    twilio_phone_number: str | None = None
    twilio_api_key_sid: str | None = None
    twilio_api_key_secret: str | None = None
    twilio_auth_token: str | None = None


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


# Generic update body used by the single ``PUT .../channels/{name}`` endpoint
# so the client can use one entry point per channel.
class ChannelUpdateBody(BaseModel):
    model_config = ConfigDict(extra="allow")

    config: dict[str, Any] = Field(default_factory=dict)
