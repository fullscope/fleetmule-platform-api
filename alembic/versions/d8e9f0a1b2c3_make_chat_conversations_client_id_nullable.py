"""make chat_conversations.client_id nullable for global conversations

Revision ID: d8e9f0a1b2c3
Revises: cc7d8e9f0a1b
Create Date: 2026-04-09 00:00:00.000000

Global/admin chat conversations have no client tenant scope.
Setting client_id nullable allows ChatConversation rows with client_id IS NULL
to represent these global conversations.

The FK constraint and index on client_id are preserved; only the NOT NULL
constraint is relaxed.

"""

from collections.abc import Sequence

import sqlalchemy as sa

from alembic import op

# revision identifiers, used by Alembic.
revision: str = "d8e9f0a1b2c3"
down_revision: str | None = "cc7d8e9f0a1b"
branch_labels: str | Sequence[str] | None = None
depends_on: str | Sequence[str] | None = None


def upgrade() -> None:
    # Make client_id nullable.
    # PostgreSQL: ALTER COLUMN ... DROP NOT NULL
    # SQLite (tests): recreate table via batch_alter_table.
    with op.batch_alter_table("chat_conversations") as batch_op:
        batch_op.alter_column(
            "client_id",
            existing_type=sa.Integer(),
            nullable=True,
        )


def downgrade() -> None:
    # Restore NOT NULL constraint.
    # Any existing rows with client_id IS NULL must be deleted first on a real
    # database before running downgrade, otherwise the constraint will be
    # rejected by PostgreSQL.
    with op.batch_alter_table("chat_conversations") as batch_op:
        batch_op.alter_column(
            "client_id",
            existing_type=sa.Integer(),
            nullable=False,
        )
