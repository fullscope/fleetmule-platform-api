from datetime import datetime

from fleetmule_core.models.uc_message import ContentType, MessageType
from pydantic import BaseModel, ConfigDict, Field, field_validator, model_validator

# Upper bound for the free-text signature fields appended to outbound messages.
# Values longer than this are silently truncated rather than rejected so a long
# job title never fails an otherwise-valid send.
_SIGNATURE_FIELD_MAX_LEN = 100

#: The ``content_attributes`` a sender may supply, and the type of each. Every
#: other key on a message's attributes is the platform's own — provider ids,
#: attachment locations and cached download URLs, call recordings — and is read
#: back as the platform's word: the attachment and recording proxies fetch what
#: those name, some with provider credentials, and return the bytes. The send
#: services store what they are given, so a key allowed here is a key a sender
#: can plant.
SENDER_CONTENT_ATTRIBUTES: dict[str, type] = {
    # The message being answered: a Telegram reply, and the quote the inbox shows.
    "reply_to_message": dict,
    # Email threading header.
    "in_reply_to": str,
    "subject": str,
    # A rich email body; persisted and rendered through the inbox's sanitiser.
    "body_html": str,
}


class MessageCreate(BaseModel):
    content: str | None = None
    content_type: str = ContentType.text
    message_type: str = MessageType.outgoing
    private: bool = Field(
        default=False,
        description=(
            "True stores the message as an internal note for the team: it is "
            "not sent to the contact."
        ),
    )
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

    @field_validator("content_attributes")
    @classmethod
    def _only_sender_attributes(cls, value: dict | None) -> dict | None:
        """Refuse any attribute a sender does not supply (``SENDER_CONTENT_ATTRIBUTES``).

        Refused rather than dropped: the agent can call this route, and a key
        quietly discarded reads to it as a key that was set.
        """
        if not value:
            return value
        unknown = sorted(set(value) - SENDER_CONTENT_ATTRIBUTES.keys())
        if unknown:
            raise ValueError(
                "content_attributes accepts only "
                f"{', '.join(sorted(SENDER_CONTENT_ATTRIBUTES))}; "
                f"not {', '.join(unknown)}"
            )
        for key, expected in SENDER_CONTENT_ATTRIBUTES.items():
            if key in value and not isinstance(value[key], expected):
                raise ValueError(
                    f"content_attributes.{key} must be "
                    f"{'an object' if expected is dict else 'a string'}"
                )
        return value

    @field_validator("message_type")
    @classmethod
    def _outgoing_only(cls, value: str) -> str:
        # A message somebody sends is outgoing. Taking the caller's word would
        # let them file an inbound message the contact never sent — which the
        # autopilot and the inbox analysis then act on as the contact's.
        if value != MessageType.outgoing:
            raise ValueError("This route sends messages; message_type is outgoing")
        return value

    @field_validator("content_type")
    @classmethod
    def _text_only(cls, value: str) -> str:
        # Files go through ``/file``, which stores what it uploaded; a text
        # message labelled a call or a recording is a forged one.
        if value != ContentType.text:
            raise ValueError("This route sends text; send files through /file")
        return value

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
