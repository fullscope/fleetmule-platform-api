"""merge_heads

Revision ID: ed198b785df8
Revises: 682a917e2938, f7a8b9c0d1e2
Create Date: 2026-04-10 16:35:35.523046

"""
from typing import Sequence, Union

from alembic import op
import sqlalchemy as sa
import sqlmodel # Added manually


# revision identifiers, used by Alembic.
revision: str = 'ed198b785df8'
down_revision: Union[str, None] = ('682a917e2938', 'f7a8b9c0d1e2')
branch_labels: Union[str, Sequence[str], None] = None
depends_on: Union[str, Sequence[str], None] = None


def upgrade() -> None:
    pass


def downgrade() -> None:
    pass
