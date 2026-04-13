"""add inspection to entitytype enum

Revision ID: b4d5e6f7a8c9
Revises: a3c9d5e7f1b2
Create Date: 2026-04-13 19:00:00.000000

"""
from typing import Sequence, Union

from alembic import op


# revision identifiers, used by Alembic.
revision: str = 'b4d5e6f7a8c9'
down_revision: Union[str, None] = 'a3c9d5e7f1b2'
branch_labels: Union[str, Sequence[str], None] = None
depends_on: Union[str, Sequence[str], None] = None


def upgrade() -> None:
    op.execute("ALTER TYPE entitytype ADD VALUE IF NOT EXISTS 'inspection'")


def downgrade() -> None:
    # PostgreSQL does not support removing values from an enum type
    pass
