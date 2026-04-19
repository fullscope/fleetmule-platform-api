from typing import TYPE_CHECKING, Optional

import sqlalchemy as sa
from fleetmule_core.db.mixins import CRUDMixin, TimestampMixin
from sqlalchemy import Column
from sqlalchemy.dialects.postgresql import JSONB
from sqlmodel import Field, Relationship, SQLModel

if TYPE_CHECKING:
    from .uc_conversation import UcConversation


class MessageType(str):
    incoming = "incoming"
    outgoing = "outgoing"
    activity = "activity"


class MessageStatus(str):
    sent = "sent"
    delivered = "delivered"
    read = "read"
    failed = "failed"
    pending = "pending"


class ChannelType(str):
    email = "email"
    sms = "sms"
    phone_call = "phone_call"
    telegram = "telegram"


class ContentType(str):
    text = "text"
    image = "image"
    audio = "audio"
    video = "video"
    file = "file"
    location = "location"
    contact = "contact"
    sticker = "sticker"
    voice_call = "voice_call"


class UcMessage(TimestampMixin, CRUDMixin, SQLModel, table=True):
    __tablename__ = "uc_messages"

    id: int | None = Field(default=None, primary_key=True)
    account_id: int | None = Field(
        default=None,
        sa_column=Column(
            sa.Integer,
            sa.ForeignKey("carriers.id", ondelete="SET NULL"),
            nullable=True,
            index=True,
        ),
    )
    conversation_id: int = Field(
        sa_column=Column(
            sa.Integer,
            sa.ForeignKey("uc_conversations.id", ondelete="CASCADE"),
            nullable=False,
            index=True,
        )
    )
    inbox_id: int = Field(
        sa_column=Column(
            sa.Integer,
            sa.ForeignKey("uc_inboxes.id", ondelete="CASCADE"),
            nullable=False,
            index=True,
        )
    )
    sender_id: int | None = Field(
        default=None,
        sa_column=Column(
            sa.Integer,
            sa.ForeignKey("users.id", ondelete="SET NULL"),
            nullable=True,
            index=True,
        ),
    )
    contact_id: int | None = Field(
        default=None,
        sa_column=Column(
            sa.Integer,
            sa.ForeignKey("uc_contacts.id", ondelete="SET NULL"),
            nullable=True,
            index=True,
        ),
    )
    message_type: str = Field(default=MessageType.incoming, max_length=50)
    content: str | None = Field(default=None, sa_type=sa.Text)
    content_type: str = Field(default=ContentType.text, max_length=50)
    channel_type: str | None = Field(default=None, max_length=50)
    content_attributes: dict = Field(
        default_factory=dict,
        sa_column=Column(JSONB, nullable=False, server_default="{}"),
    )
    status: str = Field(default=MessageStatus.sent, max_length=50)
    source_id: str | None = Field(default=None, max_length=255, index=True)
    sender_name: str | None = Field(default=None, max_length=255)
    sender_email: str | None = Field(default=None, max_length=255)
    private: bool = Field(default=False)
    external_source_ids: dict = Field(
        default_factory=dict,
        sa_column=Column(JSONB, nullable=False, server_default="{}"),
    )

    conversation: Optional["UcConversation"] = Relationship(back_populates="messages")
