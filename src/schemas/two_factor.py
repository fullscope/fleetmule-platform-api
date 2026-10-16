from sqlmodel import Field, SQLModel


class TwoFactorStatus(SQLModel):
    """Current 2FA state for the logged-in user."""

    enabled: bool
    configured: bool
    backup_codes_remaining: int


class TwoFactorSetupResponse(SQLModel):
    """Returned when starting setup — the pending secret to add to an app."""

    secret: str
    otpauth_uri: str


class TwoFactorCodeRequest(SQLModel):
    """A TOTP code submitted to enable/disable/regenerate or remove 2FA."""

    code: str


class TwoFactorBackupCodesResponse(SQLModel):
    """Freshly generated backup codes — shown to the user exactly once."""

    backup_codes: list[str]


_NEW_SESSION = (
    "This device's new access token. The change ended every session the "
    "account had, the one that made it included: use this token from now on."
)


class TwoFactorEnabled(TwoFactorBackupCodesResponse):
    """2FA turned on: backup codes (first activation only) and a new session."""

    access_token: str = Field(description=_NEW_SESSION)


class TwoFactorStatusChanged(TwoFactorStatus):
    """2FA turned off or removed: the new state and a new session."""

    access_token: str = Field(description=_NEW_SESSION)


# --- Login flow -------------------------------------------------------------


class LoginVerifyRequest(SQLModel):
    """Second step of password login: the short-lived MFA token plus a code
    (either a TOTP code or a backup code)."""

    mfa_token: str
    code: str
