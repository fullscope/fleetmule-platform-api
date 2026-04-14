"""add telegram group support columns to conversations and messages

Revision ID: b2720416d7e5
Revises: 8d406604fa79
Create Date: 2026-04-14 07:02:06.014214

"""
from typing import Sequence, Union

from alembic import op
import sqlalchemy as sa
import sqlmodel # Added manually


# revision identifiers, used by Alembic.
revision: str = 'b2720416d7e5'
down_revision: Union[str, None] = '8d406604fa79'
branch_labels: Union[str, Sequence[str], None] = None
depends_on: Union[str, Sequence[str], None] = None


def upgrade() -> None:
    with op.batch_alter_table('uc_conversations', schema=None) as batch_op:
        batch_op.add_column(sa.Column('telegram_chat_type', sqlmodel.sql.sqltypes.AutoString(length=50), nullable=True))
        batch_op.add_column(sa.Column('telegram_chat_title', sqlmodel.sql.sqltypes.AutoString(length=255), nullable=True))

    with op.batch_alter_table('uc_messages', schema=None) as batch_op:
        batch_op.add_column(sa.Column('sender_name', sqlmodel.sql.sqltypes.AutoString(length=255), nullable=True))


def downgrade() -> None:
    with op.batch_alter_table('uc_messages', schema=None) as batch_op:
        batch_op.drop_column('sender_name')

    with op.batch_alter_table('uc_conversations', schema=None) as batch_op:
        batch_op.drop_column('telegram_chat_title')
        batch_op.drop_column('telegram_chat_type')
