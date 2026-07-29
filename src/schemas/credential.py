from datetime import datetime

from fleetmule_core.models.credential import CredentialStatus
from pydantic import ConfigDict, field_validator
from sqlmodel import SQLModel


class ClientCredentialCreate(SQLModel):
    portal_name: str
    portal_url: str | None = None
    username: str
    secondary_identifier: str | None = None
    password: str
    totp_secret: str | None = None
    mfa_backup_codes: str | None = None
    notes: str | None = None
    # Registry slug; None means the generic/legacy branch. Keys in extra_fields
    # are whitelisted against this service's schema by the endpoint.
    service_id: str | None = None
    extra_fields: dict[str, str] | None = None
    status: CredentialStatus = CredentialStatus.missing
    submitted_by: int | None = None
    submitted_at: datetime | None = None
    verified_by: int | None = None
    verified_at: datetime | None = None
    last_rotated_at: datetime | None = None


class ClientCredentialUpdate(SQLModel):
    model_config = ConfigDict(extra="ignore")

    portal_name: str | None = None
    portal_url: str | None = None
    username: str | None = None
    secondary_identifier: str | None = None
    password: str | None = None
    totp_secret: str | None = None
    mfa_backup_codes: str | None = None
    notes: str | None = None
    service_id: str | None = None
    extra_fields: dict[str, str] | None = None
    status: CredentialStatus | None = None
    submitted_by: int | None = None
    submitted_at: datetime | None = None
    verified_by: int | None = None
    verified_at: datetime | None = None
    last_rotated_at: datetime | None = None


class ClientCredentialRead(SQLModel):
    """List response — sensitive fields (password, mfa_backup_codes) excluded."""

    id: int
    client_id: int
    portal_name: str
    portal_url: str | None = None
    username: str
    secondary_identifier: str | None = None
    notes: str | None = None
    service_id: str | None = None
    status: CredentialStatus = CredentialStatus.missing
    is_system: bool = False
    submitted_by: int | None = None
    submitted_at: datetime | None = None
    verified_by: int | None = None
    verified_at: datetime | None = None
    last_rotated_at: datetime | None = None
    created_at: datetime | None = None
    updated_at: datetime | None = None

    @field_validator("status", mode="before")
    @classmethod
    def _coerce_status(cls, v: CredentialStatus | str | None) -> CredentialStatus:
        # DB column default is "missing"; coerce NULL legacy rows.
        return CredentialStatus.missing if v is None else v


class ClientCredentialDetailRead(ClientCredentialRead):
    """Detail response — includes sensitive fields."""

    password: str
    has_totp_secret: bool = False
    mfa_backup_codes: str | None = None

    # Per-service values, non-secret keys only. Fields marked ``secret`` in the
    # registry are write-only and are reported by name in
    # ``extra_field_secrets_set`` instead — the same shape as has_totp_secret,
    # so the form can show "already set" without the value leaving the server.
    extra_fields: dict[str, str] = {}
    extra_field_secrets_set: list[str] = []


class CredentialTotpRead(SQLModel):
    """Current TOTP code for a credential, generated server-side."""

    code: str
    period: int
    seconds_remaining: int


class MedStopCredentialsStatusResponse(SQLModel):
    """Whether the carrier has usable MedStop vault credentials."""

    configured: bool


class AccuSourceCredentialsStatusResponse(SQLModel):
    """AccuSource OAuth status plus resolved company catalog fields.

    Service ids and accounting code are loaded live from AccuSource
    ``company/details`` / ``company/accountingCodes`` when OAuth is configured.
    """

    configured: bool
    mvr_service_id: int | None = None
    drug_service_id: int | None = None
    accounting_code: str | None = None
    accounting_code_id: int | None = None


class QuestEspCredentialsStatusResponse(SQLModel):
    """Whether the carrier has usable Quest ESP SOAP credentials (vault or env)."""

    configured: bool
    source: str | None = None  # carrier_credential | env
    lab_account: str | None = None
    environment: str | None = None
