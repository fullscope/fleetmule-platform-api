"""add telegram_username to uc_contacts

Revision ID: bc5e51ddfa74
Revises: 0792f71a5da2
Create Date: 2026-04-13 03:08:36.868049

"""
from typing import Sequence, Union

from alembic import op
import sqlalchemy as sa
import sqlmodel

# revision identifiers, used by Alembic.
revision: str = 'bc5e51ddfa74'
down_revision: Union[str, None] = '0792f71a5da2'
branch_labels: Union[str, Sequence[str], None] = None
depends_on: Union[str, Sequence[str], None] = None


def upgrade() -> None:
    with op.batch_alter_table('uc_contacts', schema=None) as batch_op:
        batch_op.add_column(sa.Column('telegram_username', sqlmodel.sql.sqltypes.AutoString(length=255), nullable=True))


def downgrade() -> None:
    with op.batch_alter_table('uc_contacts', schema=None) as batch_op:
        batch_op.drop_column('telegram_username')
