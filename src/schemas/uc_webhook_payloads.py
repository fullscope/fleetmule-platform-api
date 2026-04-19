from pydantic import BaseModel


class TelegramWebhookPayload(BaseModel):
    """Raw Telegram update payload — passed through to Celery task."""

    update_id: int
    message: dict | None = None
    edited_message: dict | None = None
    channel_post: dict | None = None


class AgentMailMessage(BaseModel):
    """Nested message object inside AgentMail webhook payload."""

    message_id: str | None = None
    inbox_id: str | None = None
    thread_id: str | None = None
    from_: str | None = None
    to: list[str] | None = None
    cc: list[str] | None = None
    subject: str | None = None
    text: str | None = None
    html: str | None = None
    extracted_text: str | None = None
    extracted_html: str | None = None
    preview: str | None = None
    in_reply_to: str | None = None
    attachments: list[dict] | None = None
    labels: list[str] | None = None
    headers: dict | None = None
    timestamp: str | None = None
    created_at: str | None = None
    updated_at: str | None = None
    size: int | None = None
    smtp_id: str | None = None
    organization_id: str | None = None
    pod_id: str | None = None


class AgentMailThread(BaseModel):
    """Nested thread object inside AgentMail webhook payload."""

    thread_id: str | None = None
    inbox_id: str | None = None
    subject: str | None = None
    preview: str | None = None
    message_count: int | None = None
    last_message_id: str | None = None
    senders: list[str] | None = None
    recipients: list[str] | None = None
    labels: list[str] | None = None
    timestamp: str | None = None
    received_timestamp: str | None = None
    created_at: str | None = None
    updated_at: str | None = None
    size: int | None = None
    organization_id: str | None = None
    pod_id: str | None = None


class AgentMailWebhookPayload(BaseModel):
    """AgentMail inbound email webhook payload."""

    event_id: str | None = None
    event_type: str | None = None
    type: str | None = None
    message: AgentMailMessage | None = None
    thread: AgentMailThread | None = None
