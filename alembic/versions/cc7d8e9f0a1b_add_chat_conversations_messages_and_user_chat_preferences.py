"""add chat conversations messages and user chat preferences

Revision ID: cc7d8e9f0a1b
Revises: b4d5e51de0ec
Create Date: 2026-04-08 00:00:00.000000

Re-pointed from a9f2e1b3c4d5 to b4d5e51de0ec to resolve a multi-head fork
that appeared after the esign_template_packages migration (b4d5e51de0ec)
landed on main. The two migrations are independent (chat tables vs. esign
template package tables), so chaining is safe.

"""

from collections.abc import Sequence

import sqlalchemy as sa
import sqlmodel  # noqa: F401

from alembic import op

# revision identifiers, used by Alembic.
revision: str = "cc7d8e9f0a1b"
down_revision: str | None = "b4d5e51de0ec"
branch_labels: str | Sequence[str] | None = None
depends_on: str | Sequence[str] | None = None


def upgrade() -> None:
    # ── chat_conversations ──────────────────────────────────────────────────
    op.create_table(
        "chat_conversations",
        sa.Column("id", sa.Uuid(), nullable=False),
        sa.Column(
            "client_id",
            sa.Integer(),
            sa.ForeignKey("clients.id", ondelete="CASCADE"),
            nullable=False,
            index=True,
        ),
        sa.Column(
            "user_id",
            sa.Integer(),
            sa.ForeignKey("users.id", ondelete="CASCADE"),
            nullable=False,
            index=True,
        ),
        sa.Column("title", sa.String(length=255), nullable=True),
        sa.Column("model_spec", sa.String(length=100), nullable=True),
        sa.Column("archived_at", sa.DateTime(timezone=True), nullable=True),
        sa.Column(
            "created_at",
            sa.DateTime(timezone=True),
            nullable=False,
            server_default=sa.func.now(),
        ),
        sa.Column("updated_at", sa.DateTime(timezone=True), nullable=True),
        sa.PrimaryKeyConstraint("id"),
    )
    # Note: ix_chat_conversations_client_id and ix_chat_conversations_user_id
    # are auto-created by the `index=True` flag on the columns above. Do not
    # call op.create_index for them — duplicates will fail with
    # DuplicateTableError on PostgreSQL.

    # ── chat_messages ───────────────────────────────────────────────────────
    op.create_table(
        "chat_messages",
        sa.Column("id", sa.Uuid(), nullable=False),
        sa.Column(
            "conversation_id",
            sa.Uuid(),
            sa.ForeignKey("chat_conversations.id", ondelete="CASCADE"),
            nullable=False,
            index=True,
        ),
        sa.Column("role", sa.String(length=20), nullable=False),
        sa.Column("content", sa.Text(), nullable=False),
        sa.Column("tool_name", sa.String(length=100), nullable=True),
        sa.Column("tool_args", sa.JSON(), nullable=True),
        sa.Column("tool_result", sa.Text(), nullable=True),
        sa.Column("model_spec", sa.String(length=100), nullable=True),
        sa.Column("input_tokens", sa.Integer(), nullable=True),
        sa.Column("output_tokens", sa.Integer(), nullable=True),
        sa.Column(
            "created_at",
            sa.DateTime(timezone=True),
            nullable=False,
            server_default=sa.func.now(),
        ),
        sa.Column("updated_at", sa.DateTime(timezone=True), nullable=True),
        sa.PrimaryKeyConstraint("id"),
    )
    # Note: ix_chat_messages_conversation_id is auto-created by the
    # `index=True` flag on the conversation_id column above.

    # ── user_chat_preferences ───────────────────────────────────────────────
    # No explicit user_id index — the PK constraint already creates a unique
    # index on the column.
    op.create_table(
        "user_chat_preferences",
        sa.Column(
            "user_id",
            sa.Integer(),
            sa.ForeignKey("users.id", ondelete="CASCADE"),
            nullable=False,
        ),
        sa.Column("preferred_model", sa.String(length=100), nullable=True),
        sa.Column(
            "created_at",
            sa.DateTime(timezone=True),
            nullable=False,
            server_default=sa.func.now(),
        ),
        sa.Column("updated_at", sa.DateTime(timezone=True), nullable=True),
        sa.PrimaryKeyConstraint("user_id"),
    )


def downgrade() -> None:
    # Indexes that were auto-created by `index=True` on the columns are
    # dropped automatically when the parent tables are dropped, so no
    # explicit op.drop_index calls are needed.
    op.drop_table("user_chat_preferences")
    op.drop_table("chat_messages")
    op.drop_table("chat_conversations")
