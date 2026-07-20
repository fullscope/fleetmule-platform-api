from datetime import datetime

from fleetmule_core.models.uc_message import ContentType, MessageType
from pydantic import BaseModel, ConfigDict, field_validator, model_validator

# Upper bound for the free-text signature fields appended to outbound messages.
# Values longer than this are silently truncated rather than rejected so a long
# job title never fails an otherwise-valid send.
_SIGNATURE_FIELD_MAX_LEN = 100


class MessageCreate(BaseModel):
    content: str | None = None
    content_type: str = ContentType.text
    message_type: str = MessageType.outgoing
    private: bool = False
    content_attributes: dict | None = None
    channel_type: str | None = None
    sender_name: str | None = None
    sender_email: str | None = None
    # Top-level convenience field that the email send path merges into
    # ``content_attributes["subject"]``. Ignored on non-email channels.
    subject: str | None = None
    # When True, the sender's name (and ``sender_role`` below) is appended as a
    # signature to the text transmitted to the external channel only — the
    # plain ``content`` is still what gets persisted and shown in the platform.
    include_sender_name: bool = False
    # Sender's role label, used as the second line of the appended signature.
    sender_role: str | None = None

    @field_validator("sender_name", "sender_role")
    @classmethod
    def _cap_signature_fields(cls, value: str | None) -> str | None:
        """Trim and length-cap the attacker-influenced signature fields.

        These get appended to outbound messages, so bound them here rather than
        trusting the client. Truncate instead of reject so a long value just
        gets clipped rather than failing the whole send.
        """
        if value is None:
            return None
        return value.strip()[:_SIGNATURE_FIELD_MAX_LEN]


class MessageRead(BaseModel):
    model_config = ConfigDict(from_attributes=True)

    id: int
    carrier_id: int | None
    conversation_id: int
    inbox_id: int
    sender_id: int | None
    contact_id: int | None
    message_type: str
    content: str | None
    content_type: str
    channel_type: str | None
    content_attributes: dict
    status: str
    source_id: str | None
    private: bool
    created_at: datetime
    updated_at: datetime | None

    # Unified fields across all channels
    subject: str | None = None
    body: str | None = None
    sender_name: str | None = None
    sender_email: str | None = None

    @model_validator(mode="after")
    def _populate_unified_fields(self) -> "MessageRead":
        attrs = self.content_attributes or {}
        # Subject: from content_attributes (email stores it there)
        if not self.subject:
            self.subject = attrs.get("subject")
        # Body: prefer HTML body for email, fall back to content
        if not self.body:
            self.body = attrs.get("body_html") or self.content
        return self
