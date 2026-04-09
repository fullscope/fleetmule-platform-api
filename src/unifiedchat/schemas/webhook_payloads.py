from sqlmodel import SQLModel


class TelegramWebhookPayload(SQLModel):
    """Raw Telegram update payload — passed through to Celery task."""

    update_id: int
    message: dict | None = None
    edited_message: dict | None = None
    channel_post: dict | None = None


class AgentMailWebhookPayload(SQLModel):
    """AgentMail inbound email webhook payload."""

    event: str | None = None
    message_id: str | None = None
    mailbox_id: str | None = None
    thread_id: str | None = None
    from_address: str | None = None
    to_addresses: list[str] | None = None
    cc_addresses: list[str] | None = None
    subject: str | None = None
    body_text: str | None = None
    body_html: str | None = None
    in_reply_to: str | None = None
    attachments: list[dict] | None = None


class TwilioSmsWebhookPayload(SQLModel):
    """Twilio SMS inbound webhook fields."""

    MessageSid: str
    From: str
    To: str
    Body: str | None = None
    NumMedia: int = 0
    MediaUrl0: str | None = None
    MediaContentType0: str | None = None


class TwilioVoiceWebhookPayload(SQLModel):
    """Twilio Voice webhook fields."""

    CallSid: str
    From: str
    To: str
    CallStatus: str | None = None
    Direction: str | None = None
    ConferenceSid: str | None = None
