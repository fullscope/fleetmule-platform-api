from datetime import datetime
from uuid import UUID

from fleetmule_core.models.user import UserBase
from fleetmule_core.utils.phone import normalize_e164
from pydantic import ConfigDict, Field, field_validator
from sqlmodel import SQLModel


class UserClientMembershipRead(SQLModel):
    client_id: int
    client_name: str
    access_scope: str


class DelinquencyStatus(SQLModel):
    """Delinquency enforcement status (of a carrier's billing owner's account)."""

    step: str = "Active"
    blocks_charges: bool = False
    blocks_platform: bool = False


class CarrierMembershipRead(SQLModel):
    """RBV2.6: carrier membership with carrier-tier roles."""

    carrier_id: int
    carrier_name: str
    roles: list[str] = []
    permissions: list[str] = Field(default_factory=list)
    # Delinquency status of THIS carrier's billing owner — scoped to the carrier,
    # so an owner's suspension locks only their carriers, never the member's
    # other carriers.  Drives per-carrier web charge-gating + suspended gate.
    delinquency: DelinquencyStatus | None = None


class FeatureFlags(SQLModel):
    """App-wide feature flags surfaced to the web client.

    Global (not user-specific) toggles that let the frontend hide whole feature
    surfaces so a disabled backend feature is never presented in the UI.  Mirror
    the ``*_ENABLED`` settings; extend as more features become togglable.
    """

    subscription_enabled: bool = False


class FreeUseStatus(SQLModel):
    """Per-owner free-use window (no subscription required while active).

    Unlike :class:`FeatureFlags` this IS user-specific — the super-admin grants a
    free-use period per client.  Drives the onboarding plan-step skip + the
    Usage & Billing "free until …" notice.  ``active`` is false for non-owners.
    """

    active: bool = False
    until: datetime | None = None


class UserPublic(UserBase):
    id: int
    uuid: UUID
    google_picture: str | None
    # DP.7c: role may be NULL once users.role column is dropped.
    # str to accept both legacy UserRole and SystemRoleEnum values.
    role: str | None = None
    system_role: str | None = None
    permissions: list[str] = []
    system_permissions: list[str] = []
    telegram_chat_id: str | None = None
    # The pending connect link is a bearer secret — whoever opens it is linked
    # to this account — and the client gets the link itself from
    # ``POST /users/me/telegram/link-token``, so it is never echoed here.
    telegram_link_token: str | None = Field(default=None, exclude=True)
    # Set when Telegram refused a send permanently — the account is gone, the
    # bot is blocked, the chat does not exist. ``telegram_chat_id`` is still
    # populated, so a screen keyed on it alone shows "Connected" over a channel
    # that has been silent for weeks; this is what says otherwise.
    telegram_disconnected_at: datetime | None = None
    telegram_disconnected_reason: str | None = None
    client_memberships: list[UserClientMembershipRead] = []
    carriers: list[CarrierMembershipRead] = []
    # DP.7b: junction-computed fields — authoritative source for role checks.
    is_admin: bool = False
    roles: list[str] = []
    # Account 2FA status (the secret itself is never exposed).
    totp_enabled: bool = False
    totp_configured: bool = False
    # The user's OWN billing account status (owners only; members are Active).
    # Display-only (owner stage badge) — enforcement is per-carrier via
    # ``carriers[].delinquency``.  Never derived from another owner's balance.
    delinquency: DelinquencyStatus | None = None
    # App-wide feature flags (drives web feature gating; see settings *_ENABLED).
    feature_flags: FeatureFlags = Field(default_factory=FeatureFlags)
    # Per-owner free-use window (drives onboarding plan-step skip + billing notice).
    free_use: FreeUseStatus = Field(default_factory=FreeUseStatus)


class UserPublicUpdated(UserPublic):
    """The profile after an update, with a new session when the update ended
    every one the account had."""

    access_token: str | None = Field(
        default=None,
        description=(
            "Set when the password or email changed: the change ended every "
            "session the account had, this one included, and this is this "
            "device's new access token. Null when nothing ended; the current "
            "token still works."
        ),
    )


class UserUpdate(SQLModel):
    model_config = ConfigDict(extra="ignore")

    email: str | None = None
    first_name: str | None = None
    last_name: str | None = None
    password: str | None = None
    current_password: str | None = None
    telegram_chat_id: str | None = None
    whatsapp_phone: str | None = None

    @field_validator("whatsapp_phone", mode="before")
    @classmethod
    def normalize_whatsapp_phone(cls, v: str | None) -> str | None:
        if v is None:
            return None
        try:
            return normalize_e164(v)
        except ValueError as exc:
            raise ValueError(str(exc)) from exc
