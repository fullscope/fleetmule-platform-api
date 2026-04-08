"""Chat conversation and message models for the web AI chat feature."""

from __future__ import annotations

from datetime import datetime
from typing import Any
from uuid import UUID, uuid4

import sqlalchemy as sa
from sqlmodel import Column, Field, SQLModel

from .base import CRUDMixin, TimestampMixin


class ChatConversation(TimestampMixin, CRUDMixin, SQLModel, table=True):
    """A chat conversation thread belonging to a user within a client tenant."""

    __tablename__ = "chat_conversations"

    id: UUID = Field(
        default_factory=uuid4,
        sa_column=Column(sa.Uuid, primary_key=True, default=uuid4),
    )

    # Tenant FK — integer, references clients.id.
    # NULL indicates a global/admin conversation (no client scope).
    client_id: int | None = Field(
        default=None,
        sa_column=Column(
            sa.Integer,
            sa.ForeignKey("clients.id", ondelete="CASCADE"),
            nullable=True,
            index=True,
        ),
    )

    # User FK — integer, references users.id (users.id is int PK)
    user_id: int = Field(
        sa_column=Column(
            sa.Integer,
            sa.ForeignKey("users.id", ondelete="CASCADE"),
            nullable=False,
            index=True,
        )
    )

    # Conversation metadata
    title: str | None = Field(default=None, max_length=255)
    model_spec: str | None = Field(default=None, max_length=100)

    # Soft-delete / archive
    archived_at: datetime | None = Field(
        default=None,
        sa_type=sa.DateTime(timezone=True),
    )


class ChatMessage(TimestampMixin, CRUDMixin, SQLModel, table=True):
    """A single message in a chat conversation."""

    __tablename__ = "chat_messages"

    id: UUID = Field(
        default_factory=uuid4,
        sa_column=Column(sa.Uuid, primary_key=True, default=uuid4),
    )

    conversation_id: UUID = Field(
        sa_column=Column(
            sa.Uuid,
            sa.ForeignKey("chat_conversations.id", ondelete="CASCADE"),
            nullable=False,
            index=True,
        )
    )

    # "user" | "assistant" | "tool"
    role: str = Field(max_length=20, nullable=False)

    # Markdown content of the message
    content: str = Field(sa_type=sa.Text, nullable=False)

    # Tool call fields (only on tool-call / tool-result messages)
    tool_name: str | None = Field(default=None, max_length=100)
    tool_args: dict[str, Any] | None = Field(
        default=None, sa_column=Column(sa.JSON, nullable=True)
    )
    tool_result: str | None = Field(default=None, sa_type=sa.Text, nullable=True)

    # Assistant-message metadata
    model_spec: str | None = Field(default=None, max_length=100)
    input_tokens: int | None = Field(default=None)
    output_tokens: int | None = Field(default=None)
