"""add sender_email to uc_messages

Revision ID: 6efb193fb87e
Revises: b2720416d7e5
Create Date: 2026-04-15 14:11:02.036159

"""
from typing import Sequence, Union

from alembic import op
import sqlalchemy as sa
import sqlmodel # Added manually


# revision identifiers, used by Alembic.
revision: str = '6efb193fb87e'
down_revision: Union[str, None] = 'b2720416d7e5'
branch_labels: Union[str, Sequence[str], None] = None
depends_on: Union[str, Sequence[str], None] = None


def upgrade() -> None:
    with op.batch_alter_table('uc_messages', schema=None) as batch_op:
        batch_op.add_column(sa.Column('sender_email', sqlmodel.sql.sqltypes.AutoString(length=255), nullable=True))


def downgrade() -> None:
    with op.batch_alter_table('uc_messages', schema=None) as batch_op:
        batch_op.drop_column('sender_email')
