from datetime import date, datetime

from pydantic import ConfigDict, EmailStr
from sqlmodel import SQLModel


class PevAttemptRead(SQLModel):
    id: int
    email_sent_to: str
    method: str  # "auto" | "manual"
    triggered_by_user_id: int | None = None
    sent_at: datetime
    success: bool
    error_message: str | None = None
    created_at: datetime


class PevRequestRead(SQLModel):
    id: int
    employment_history_id: int | None = None
    driver_id: int
    employer_name: str | None = None
    employer_email: str | None = None
    employer_phone: str | None = None  # enriched from linked EmploymentHistory
    status: str  # "pending" | "sent" | "completed" | "voided"
    auto_attempts_sent: int
    max_auto_attempts: int
    retry_interval_days: int | None = None
    next_retry_at: datetime | None = None
    completed_at: datetime | None = None
    esign_agreement_id: int | None = None
    esign_agreement_status: str | None = None  # enriched from linked agreement
    esign_signer_status: str | None = None  # "pending" | "viewed" | "signed"
    esign_signing_url: str | None = None  # for admin visibility
    created_at: datetime
    updated_at: datetime | None = None
    attempts: list[PevAttemptRead] = []


class PevRequestDetailRead(PevRequestRead):
    """Extended with employment context."""

    employer_address: str | None = None
    employer_city: str | None = None
    employer_state: str | None = None
    position_held: str | None = None
    start_date: date | None = None
    end_date: date | None = None
    employer_responses: dict | None = None


class PevBulkSendResponse(SQLModel):
    """Response for bulk PEV send operation."""

    sent: int
    skipped: int
    errors: list[str] = []


class PevSendRequest(SQLModel):
    """Optional body for manual send — can override email."""

    model_config = ConfigDict(extra="ignore")

    employer_email: EmailStr | None = None


class PevUpdateRequest(SQLModel):
    """Update employer email and/or retry interval on a PEV request."""

    model_config = ConfigDict(extra="ignore")

    employer_email: EmailStr | None = None
    retry_interval_days: int | None = None
