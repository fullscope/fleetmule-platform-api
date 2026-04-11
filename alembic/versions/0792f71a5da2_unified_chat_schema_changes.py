"""unified chat schema changes: add email/phone/telegram to inboxes, drop uc_channel_email, add agentmail_mailbox_id, add channel_type to messages

Revision ID: 0792f71a5da2
Revises: b4f87b13ce98
Create Date: 2026-04-11 13:53:42.762316

"""
from typing import Sequence, Union

from alembic import op
import sqlalchemy as sa
import sqlmodel

# revision identifiers, used by Alembic.
revision: str = '0792f71a5da2'
down_revision: Union[str, None] = 'b4f87b13ce98'
branch_labels: Union[str, Sequence[str], None] = None
depends_on: Union[str, Sequence[str], None] = None


def upgrade() -> None:
    with op.batch_alter_table('uc_channel_email', schema=None) as batch_op:
        batch_op.drop_index(batch_op.f('ix_uc_channel_email_inbox_id'))

    op.drop_table('uc_channel_email')

    with op.batch_alter_table('uc_inboxes', schema=None) as batch_op:
        batch_op.add_column(sa.Column('email', sqlmodel.sql.sqltypes.AutoString(length=255), nullable=True))
        batch_op.add_column(sa.Column('phone_number', sqlmodel.sql.sqltypes.AutoString(length=50), nullable=True))
        batch_op.add_column(sa.Column('telegram_id', sqlmodel.sql.sqltypes.AutoString(length=255), nullable=True))
        batch_op.add_column(sa.Column('agentmail_mailbox_id', sqlmodel.sql.sqltypes.AutoString(length=255), nullable=True))
        batch_op.drop_column('channel_type')
        batch_op.drop_column('channel_id')

    with op.batch_alter_table('uc_messages', schema=None) as batch_op:
        batch_op.add_column(sa.Column('channel_type', sqlmodel.sql.sqltypes.AutoString(length=50), nullable=True))


def downgrade() -> None:
    with op.batch_alter_table('uc_messages', schema=None) as batch_op:
        batch_op.drop_column('channel_type')

    with op.batch_alter_table('uc_inboxes', schema=None) as batch_op:
        batch_op.add_column(sa.Column('channel_id', sa.INTEGER(), autoincrement=False, nullable=False))
        batch_op.add_column(sa.Column('channel_type', sa.VARCHAR(length=50), autoincrement=False, nullable=False))
        batch_op.drop_column('agentmail_mailbox_id')
        batch_op.drop_column('telegram_id')
        batch_op.drop_column('phone_number')
        batch_op.drop_column('email')

    op.create_table('uc_channel_email',
    sa.Column('created_at', sa.DateTime(timezone=True), autoincrement=False, nullable=False),
    sa.Column('updated_at', sa.DateTime(timezone=True), autoincrement=False, nullable=True),
    sa.Column('id', sa.INTEGER(), autoincrement=True, nullable=False),
    sa.Column('email', sa.VARCHAR(length=255), autoincrement=False, nullable=False),
    sa.Column('agentmail_mailbox_id', sa.VARCHAR(length=255), autoincrement=False, nullable=True),
    sa.Column('inbox_id', sa.INTEGER(), autoincrement=False, nullable=False),
    sa.ForeignKeyConstraint(['inbox_id'], ['uc_inboxes.id'], name=op.f('uc_channel_email_inbox_id_fkey'), ondelete='CASCADE'),
    sa.PrimaryKeyConstraint('id', name=op.f('uc_channel_email_pkey'))
    )
    with op.batch_alter_table('uc_channel_email', schema=None) as batch_op:
        batch_op.create_index(batch_op.f('ix_uc_channel_email_inbox_id'), ['inbox_id'], unique=False)
