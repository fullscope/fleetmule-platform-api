"""change driver_applications.telegram_chat_id to bigint

Revision ID: e1f2a3b4c5d6
Revises: d8e9f0a1b2c3
Create Date: 2026-04-09 00:00:00.000000

Telegram has been issuing chat IDs above INT32 max (2,147,483,647) since 2023.
Widening to BIGINT (64-bit) prevents asyncpg.DataError when saving large chat IDs.

"""

from collections.abc import Sequence

import sqlalchemy as sa

from alembic import op

# revision identifiers, used by Alembic.
revision: str = "e1f2a3b4c5d6"
down_revision: str | None = "d8e9f0a1b2c3"
branch_labels: str | Sequence[str] | None = None
depends_on: str | Sequence[str] | None = None


def upgrade() -> None:
    with op.batch_alter_table("driver_applications") as batch_op:
        batch_op.alter_column(
            "telegram_chat_id",
            existing_type=sa.Integer(),
            type_=sa.BigInteger(),
            existing_nullable=True,
        )


def downgrade() -> None:
    with op.batch_alter_table("driver_applications") as batch_op:
        batch_op.alter_column(
            "telegram_chat_id",
            existing_type=sa.BigInteger(),
            type_=sa.Integer(),
            existing_nullable=True,
        )
