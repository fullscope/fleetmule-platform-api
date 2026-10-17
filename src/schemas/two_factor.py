from sqlmodel import SQLModel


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


# --- Login flow -------------------------------------------------------------


class LoginVerifyRequest(SQLModel):
    """Second step of password login: the short-lived MFA token plus a code
    (either a TOTP code or a backup code)."""

    mfa_token: str
    code: str


class LoginEnrollSetupRequest(SQLModel):
    """An admin without 2FA asks for a secret to add to an authenticator app,
    with the enrolment token their sign-in returned."""

    enrollment_token: str


class LoginEnrollRequest(SQLModel):
    """An admin confirms the new secret with a code from the app."""

    enrollment_token: str
    code: str


class LoginEnrollResponse(SQLModel):
    """2FA is on: the backup codes, shown once, and the session it opens."""

    access_token: str
    token_type: str
    backup_codes: list[str]
