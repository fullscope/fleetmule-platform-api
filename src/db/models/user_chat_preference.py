"""User chat preference model — stores the user's preferred AI model."""

from __future__ import annotations

import sqlalchemy as sa
from sqlmodel import Column, Field, SQLModel

from .base import CRUDMixin, TimestampMixin


class UserChatPreference(TimestampMixin, CRUDMixin, SQLModel, table=True):
    """One-to-one with User; stores the user's preferred model for web chat."""

    __tablename__ = "user_chat_preferences"

    # One-to-one FK as PK — references users.id (int)
    # The PK already auto-creates a unique index; no explicit `index=True`.
    user_id: int = Field(
        sa_column=Column(
            sa.Integer,
            sa.ForeignKey("users.id", ondelete="CASCADE"),
            primary_key=True,
            nullable=False,
        )
    )

    preferred_model: str | None = Field(default=None, max_length=100)
