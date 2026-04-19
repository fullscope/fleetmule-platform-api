from typing import TYPE_CHECKING, Optional

import sqlalchemy as sa
from fleetmule_core.db.mixins import CRUDMixin, TimestampMixin
from sqlalchemy import Column
from sqlalchemy.dialects.postgresql import JSONB
from sqlmodel import Field, Relationship, SQLModel

if TYPE_CHECKING:
    from .uc_contact import UcContact
    from .uc_conversation_participant import UcConversationParticipant
    from .uc_inbox import UcInbox
    from .uc_message import UcMessage


class ConversationStatus(str):
    open = "open"
    pending = "pending"
    resolved = "resolved"
    snoozed = "snoozed"
    archived = "archived"


class UcConversation(TimestampMixin, CRUDMixin, SQLModel, table=True):
    __tablename__ = "uc_conversations"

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
    inbox_id: int = Field(
        sa_column=Column(
            sa.Integer,
            sa.ForeignKey("uc_inboxes.id", ondelete="CASCADE"),
            nullable=False,
            index=True,
        )
    )
    contact_id: int = Field(
        sa_column=Column(
            sa.Integer,
            sa.ForeignKey("uc_contacts.id", ondelete="CASCADE"),
            nullable=False,
            index=True,
        )
    )
    assignee_id: int | None = Field(
        default=None,
        sa_column=Column(
            sa.Integer,
            sa.ForeignKey("users.id", ondelete="SET NULL"),
            nullable=True,
            index=True,
        ),
    )
    team_id: int | None = Field(default=None)
    display_id: int = Field(index=True)
    status: str = Field(default=ConversationStatus.pending, max_length=50)
    identifier: str | None = Field(default=None, max_length=255)
    additional_attributes: dict = Field(
        default_factory=dict,
        sa_column=Column(JSONB, nullable=False, server_default="{}"),
    )
    priority: int | None = Field(default=None)
    snoozed_until: str | None = Field(default=None, max_length=50)
    telegram_chat_type: str | None = Field(default=None, max_length=50)
    telegram_chat_title: str | None = Field(default=None, max_length=255)

    messages: list["UcMessage"] = Relationship(
        back_populates="conversation",
        sa_relationship_kwargs={"cascade": "all, delete-orphan"},
    )
    contact: Optional["UcContact"] = Relationship(back_populates="conversations")
    inbox: Optional["UcInbox"] = Relationship(back_populates="conversations")
    participants: list["UcConversationParticipant"] = Relationship(
        back_populates="conversation",
        sa_relationship_kwargs={"cascade": "all, delete-orphan"},
    )
