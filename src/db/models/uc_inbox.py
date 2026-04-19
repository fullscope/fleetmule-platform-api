from typing import TYPE_CHECKING, Optional

import sqlalchemy as sa
from fleetmule_core.db.mixins import CRUDMixin, TimestampMixin
from sqlalchemy import Column
from sqlalchemy.dialects.postgresql import JSONB
from sqlmodel import Field, Relationship, SQLModel

if TYPE_CHECKING:
    from .uc_conversation import UcConversation


class UcInbox(TimestampMixin, CRUDMixin, SQLModel, table=True):
    __tablename__ = "uc_inboxes"

    id: int | None = Field(default=None, primary_key=True)
    name: str = Field(max_length=255)
    email: str | None = Field(default=None, max_length=255)
    agentmail_mailbox_id: str | None = Field(default=None, max_length=255)
    phone_number: str | None = Field(default=None, max_length=50)
    telegram_id: str | None = Field(default=None, max_length=255)
    greeting_enabled: bool = Field(default=False)
    greeting_message: str | None = Field(default=None, sa_type=sa.Text)
    enable_auto_assignment: bool = Field(default=True)
    lock_to_single_conversation: bool = Field(default=False)
    out_of_office_message: str | None = Field(default=None, sa_type=sa.Text)
    business_name: str | None = Field(default=None, max_length=255)
    additional_attributes: dict = Field(
        default_factory=dict,
        sa_column=Column(JSONB, nullable=False, server_default="{}"),
    )

    conversations: list["UcConversation"] = Relationship(back_populates="inbox")
    members: list["UcInboxMember"] = Relationship(back_populates="inbox")


class UcInboxMember(TimestampMixin, CRUDMixin, SQLModel, table=True):
    __tablename__ = "uc_inbox_members"

    id: int | None = Field(default=None, primary_key=True)
    inbox_id: int = Field(
        sa_column=Column(
            sa.Integer,
            sa.ForeignKey("uc_inboxes.id", ondelete="CASCADE"),
            nullable=False,
            index=True,
        )
    )
    user_id: int = Field(
        sa_column=Column(
            sa.Integer,
            sa.ForeignKey("users.id", ondelete="CASCADE"),
            nullable=False,
            index=True,
        )
    )

    inbox: Optional["UcInbox"] = Relationship(back_populates="members")
