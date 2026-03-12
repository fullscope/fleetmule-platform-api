"""merge mvr fields and esign renderer branches

Revision ID: 3fb5b316896f
Revises: 615cc8396e9b, a3f1d9e2c8b5
Create Date: 2026-03-12 20:20:24.257223

"""
from typing import Sequence, Union

from alembic import op
import sqlalchemy as sa
import sqlmodel # Added manually


# revision identifiers, used by Alembic.
revision: str = '3fb5b316896f'
down_revision: Union[str, None] = ('615cc8396e9b', 'a3f1d9e2c8b5')
branch_labels: Union[str, Sequence[str], None] = None
depends_on: Union[str, Sequence[str], None] = None


def upgrade() -> None:
    pass


def downgrade() -> None:
    pass
