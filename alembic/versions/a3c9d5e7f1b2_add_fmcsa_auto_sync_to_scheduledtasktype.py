"""add fmcsa_auto_sync to scheduledtasktype enum

Revision ID: a3c9d5e7f1b2
Revises: 51b42a7f6ad9
Create Date: 2026-04-13 18:40:00.000000

"""
from typing import Sequence, Union

from alembic import op


# revision identifiers, used by Alembic.
revision: str = 'a3c9d5e7f1b2'
down_revision: Union[str, None] = '51b42a7f6ad9'
branch_labels: Union[str, Sequence[str], None] = None
depends_on: Union[str, Sequence[str], None] = None


def upgrade() -> None:
    op.execute("ALTER TYPE scheduledtasktype ADD VALUE IF NOT EXISTS 'fmcsa_auto_sync'")


def downgrade() -> None:
    # PostgreSQL does not support removing values from an enum type.
    # The value will remain but be unused after downgrade.
    pass
