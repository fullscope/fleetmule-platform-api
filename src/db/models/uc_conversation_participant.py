from datetime import UTC, datetime
from typing import TYPE_CHECKING, Optional

import sqlalchemy as sa
from fleetmule_core.db.mixins import CRUDMixin, TimestampMixin
from sqlalchemy import Column, UniqueConstraint
from sqlmodel import Field, Relationship, SQLModel

if TYPE_CHECKING:
    from .uc_conversation import UcConversation


class UcConversationParticipant(TimestampMixin, CRUDMixin, SQLModel, table=True):
    """Tracks per-user read state for each conversation."""

    __tablename__ = "uc_conversation_participants"
    __table_args__ = (
        UniqueConstraint(
            "user_id", "conversation_id", name="uq_uc_participant_user_conversation"
        ),
    )

    id: int | None = Field(default=None, primary_key=True)
    user_id: int = Field(
        sa_column=Column(
            sa.Integer,
            sa.ForeignKey("users.id", ondelete="CASCADE"),
            nullable=False,
            index=True,
        )
    )
    conversation_id: int = Field(
        sa_column=Column(
            sa.Integer,
            sa.ForeignKey("uc_conversations.id", ondelete="CASCADE"),
            nullable=False,
            index=True,
        )
    )
    last_seen_at: datetime = Field(
        default_factory=lambda: datetime.now(UTC),
        sa_column=Column(sa.DateTime(timezone=True), nullable=False),
    )

    conversation: Optional["UcConversation"] = Relationship(
        back_populates="participants"
    )
