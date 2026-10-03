from datetime import date, datetime

from pydantic import ConfigDict, EmailStr, Field
from sqlmodel import SQLModel

from src.schemas.common import DownloadUrlResponse


class PevCreateRequest(SQLModel):
    """Create a standalone PEV request not linked to an employment history entry."""

    model_config = ConfigDict(extra="ignore")

    employer_name: str = Field(min_length=1, max_length=255)
    employer_email: EmailStr | None = None


class PevAttemptRead(SQLModel):
    id: int
    email_sent_to: str | None = None
    phone_number: str | None = None
    method: str  # "auto" | "manual" | "scheduled" | "phone_call"
    triggered_by_user_id: int | None = None
    sent_at: datetime
    success: bool
    error_message: str | None = None
    note: str | None = None
    created_at: datetime


class PevScheduledSendRead(SQLModel):
    id: int
    pev_request_id: int
    scheduled_at: datetime
    status: str  # "pending" | "sent" | "cancelled" | "failed"
    created_by_user_id: int | None = None
    sent_attempt_id: int | None = None
    error_message: str | None = None
    created_at: datetime
    updated_at: datetime | None = None


class PevResponseRead(SQLModel):
    id: int
    pev_request_id: int
    from_email: str | None = None
    from_name: str | None = None
    subject: str | None = None
    body_text: str | None = None
    body_html: str | None = None
    received_at: datetime
    task_id: int | None = None
    # "Molly AI" analysis of the reply.
    ai_verdict: str | None = None  # "confirmed" | "not_confirmed" | "unclear"
    ai_recommend_complete: bool | None = None
    ai_summary: str | None = None
    created_at: datetime


class PevTimelineEventRead(SQLModel):
    id: str
    type: str  # "email_attempt" | "scheduled_send" | "call_log" | "email_reply"
    occurred_at: datetime
    status: str | None = None
    title: str
    description: str | None = None
    # Populated for "email_reply" events so the UI can surface + complete the
    # linked follow-up task inline.
    task_id: int | None = None
    task_status: str | None = None  # "todo" | "in_progress" | "done" | "removed"
    # Molly AI verdict on an "email_reply" event.
    ai_verdict: str | None = None  # "confirmed" | "not_confirmed" | "unclear"
    ai_recommend_complete: bool | None = None
    ai_summary: str | None = None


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
    scheduled_sends: list[PevScheduledSendRead] = []
    responses: list[PevResponseRead] = []
    timeline_events: list[PevTimelineEventRead] = []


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


class PevReportRead(DownloadUrlResponse):
    """A generated PEV report: where to download it and where it was filed."""

    document_id: int
    document_type: str


class PevSendRequest(SQLModel):
    """Optional body for manual send — can override email."""

    model_config = ConfigDict(extra="ignore")

    employer_email: EmailStr | None = None


class PevUpdateRequest(SQLModel):
    """Update employer email and/or retry interval on a PEV request."""

    model_config = ConfigDict(extra="ignore")

    employer_email: EmailStr | None = None
    retry_interval_days: int | None = None


class PevScheduleCreateRequest(SQLModel):
    scheduled_at: datetime


class PevCallLogCreateRequest(SQLModel):
    occurred_at: datetime | None = None
    phone_number: str | None = Field(default=None, max_length=50)
    note: str = Field(min_length=1, max_length=1000)
