from datetime import date, datetime

from pydantic import ConfigDict, EmailStr, Field
from sqlmodel import SQLModel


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
    # "email" | "call" — which way the employer answered. A call row's evidence
    # is the transcript in ``body_text``; its ``uc_message_id`` names the Inbox
    # call it came from.
    channel: str = "email"
    uc_message_id: int | None = None
    from_email: str | None = None
    from_phone: str | None = None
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


class PevSmsMessageRead(SQLModel):
    message_id: int
    occurred_at: datetime
    direction: str  # "outbound" | "inbound"
    body: str


class PevCallHistoryRead(SQLModel):
    """A call to (or from) the employer, read live off its UnifiedChat message.

    Not a stored PEV row: the Inbox message is the record, so a summary that
    is generated after the page first loaded shows up on the next read without
    anything here needing to be rewritten. ``call_sid`` is what the transcript
    and summary endpoints are keyed on, and ``conversation_id`` is what the
    "Open in Inbox" link needs.
    """

    message_id: int
    conversation_id: int
    inbox_id: int | None = None
    call_sid: str | None = None
    occurred_at: datetime
    direction: str  # "outbound" | "inbound"
    status: str | None = None  # Twilio/RC call status: completed, no-answer, …
    duration_seconds: int | None = None
    is_voicemail: bool = False
    contact_name: str | None = None
    phone_number: str | None = None
    has_recording: bool = False
    transcript_status: str | None = None  # "processing" | "ready" | "failed"
    summary_status: str | None = None  # "processing" | "ready" | "failed"
    summary: str | None = None
    key_points: list[str] = []
    # Set once the call's transcript has been recorded as an employer response
    # — the same verification bookkeeping an emailed reply gets.
    response_id: int | None = None


class PevSmsThreadRead(SQLModel):
    """A text exchange with the employer, read live off its conversation.

    One entry per conversation rather than per message: an employer's answer
    arrives in pieces, and an entry for each would read as separate replies.
    """

    conversation_id: int
    inbox_id: int | None = None
    contact_name: str | None = None
    phone_number: str | None = None
    started_at: datetime
    occurred_at: datetime  # the latest message in the exchange
    message_count: int
    inbound_count: int
    last_direction: str  # "outbound" | "inbound"
    last_preview: str
    messages: list[PevSmsMessageRead] = []
    # Set once the exchange has been recorded as an employer response.
    response_id: int | None = None


class PevTimelineEventRead(SQLModel):
    id: str
    # "email_attempt" | "scheduled_send" | "call_log" | "email_reply"
    # | "call_history" | "sms_thread"
    type: str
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
    # Populated for "call_history" events — the Inbox's record of the call,
    # which the UI renders (and can ask for a summary of) inline.
    call: PevCallHistoryRead | None = None
    # Populated for "sms_thread" events — the exchange, which the UI renders
    # inline and expands in the contact history dialog.
    sms: PevSmsThreadRead | None = None


class PevContactSummaryRead(SQLModel):
    """Where this PEV stands, read across every channel — the Summary tab.

    One summary and one task for the whole verification: an employer reachable
    by email and phone is one party answering one question, so a verdict per
    message would be several answers to it.
    """

    summary: str | None = None
    # "no_response" | "unclear" | "not_confirmed" | "confirmed"
    verdict: str | None = None
    recommend_complete: bool | None = None
    suggested_actions: list[str] = []
    generated_at: datetime | None = None
    # The PEV's single follow-up task. Completing it marks the PEV verified.
    task_id: int | None = None
    task_status: str | None = None  # "todo" | "in_progress" | "done" | "removed"
    # What the summary was formed from, for the tab's "N contacts" line.
    contact_count: int = 0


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
    calls: list[PevCallHistoryRead] = []
    sms_threads: list[PevSmsThreadRead] = []
    timeline_events: list[PevTimelineEventRead] = []
    # Named for what it summarises rather than "contact_summary": that is the
    # name of the *text column* on PevRequest, and ``model_validate`` with
    # ``from_attributes`` would read the string into this nested field.
    verification_summary: PevContactSummaryRead = PevContactSummaryRead()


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
    """Update employer contact details and/or retry interval on a PEV request.

    ``employer_phone`` is the PEV's own copy — saving one here does not rewrite
    the number the candidate gave on their application, the same rule
    ``employer_email`` follows. An empty string clears it, which restores the
    fallback to the application's number.
    """

    model_config = ConfigDict(extra="ignore")

    employer_email: EmailStr | None = None
    employer_phone: str | None = Field(default=None, max_length=50)
    retry_interval_days: int | None = None


class PevScheduleCreateRequest(SQLModel):
    scheduled_at: datetime


class PevLinkConversationRequest(SQLModel):
    """Tie a UnifiedChat conversation to this PEV.

    Sent by the PEV screen the moment it opens a call or a text, so the thread
    is attributed by statement rather than deduced from the employer's phone
    number and the carrier on the message — neither of which is available on the
    shared platform inbox.
    """

    model_config = ConfigDict(extra="ignore")

    conversation_id: int


class PevConversationLinkRead(SQLModel):
    id: int
    pev_request_id: int
    uc_conversation_id: int


class PevCallLogCreateRequest(SQLModel):
    occurred_at: datetime | None = None
    phone_number: str | None = Field(default=None, max_length=50)
    note: str = Field(min_length=1, max_length=1000)
