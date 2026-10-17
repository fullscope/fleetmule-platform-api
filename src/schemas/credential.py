from datetime import datetime

from fleetmule_core.models.credential import CredentialStatus
from fleetmule_core.models.permit import PermitType
from fleetmule_core.services.portal_login_service import MAX_SECRET_LENGTH
from pydantic import ConfigDict, field_validator
from sqlmodel import Field, SQLModel


class ClientCredentialCreate(SQLModel):
    portal_name: str
    # Explicit state-permit-portal binding. Set it whenever the login is for a
    # permit portal: it decides which login fields the UI collects and which
    # credential the permit automation uses, independent of ``portal_name``.
    permit_type: PermitType | None = None
    portal_url: str | None = None
    username: str
    secondary_identifier: str | None = None
    # The column is encrypted and unbounded, so the plaintext is bounded here.
    password: str = Field(max_length=MAX_SECRET_LENGTH)
    totp_secret: str | None = None
    mfa_backup_codes: str | None = None
    notes: str | None = None
    status: CredentialStatus = CredentialStatus.missing
    submitted_by: int | None = None
    submitted_at: datetime | None = None
    verified_by: int | None = None
    verified_at: datetime | None = None
    last_rotated_at: datetime | None = None


class ClientCredentialUpdate(SQLModel):
    model_config = ConfigDict(extra="ignore")

    portal_name: str | None = None
    permit_type: PermitType | None = None
    portal_url: str | None = None
    username: str | None = None
    secondary_identifier: str | None = None
    password: str | None = Field(default=None, max_length=MAX_SECRET_LENGTH)
    totp_secret: str | None = None
    mfa_backup_codes: str | None = None
    notes: str | None = None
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
    permit_type: PermitType | None = None
    portal_url: str | None = None
    username: str
    secondary_identifier: str | None = None
    notes: str | None = None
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


class CredentialTotpRead(SQLModel):
    """Current TOTP code for a credential, generated server-side."""

    code: str
    period: int
    seconds_remaining: int


class MedStopCredentialsStatusResponse(SQLModel):
    """Whether the carrier has usable MedStop vault credentials."""

    configured: bool


class AccuSourceCredentialsStatusResponse(SQLModel):
    """This carrier's AccuSource vault status plus company catalog fields.

    Service ids and accounting code are loaded live from AccuSource
    ``company/details`` / ``company/accountingCodes`` when vault OAuth is set.
    """

    configured: bool
    mvr_service_id: int | None = None
    drug_service_id: int | None = None
    accounting_code: str | None = None
    accounting_code_id: int | None = None


class QuestEspCredentialsStatusResponse(SQLModel):
    """Whether Quest ESP TPA + carrier LabAccount/unit codes are configured."""

    configured: bool
    source: str | None = None  # env+carrier_credential
    lab_account: str | None = None
    unit_codes: list[str] | None = None
    environment: str | None = None
    suggested_action: str | None = None
