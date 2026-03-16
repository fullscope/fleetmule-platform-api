"""add bot_allowed_groups and bot_allowed_dms tables

Revision ID: 1f93da7cec73
Revises: df62e53a7833
Create Date: 2026-03-16 20:26:21.409056

"""
from typing import Sequence, Union

from alembic import op
from sqlalchemy import inspect
import sqlalchemy as sa
import sqlmodel


# revision identifiers, used by Alembic.
revision: str = '1f93da7cec73'
down_revision: Union[str, None] = 'df62e53a7833'
branch_labels: Union[str, Sequence[str], None] = None
depends_on: Union[str, Sequence[str], None] = None


def upgrade() -> None:
    # bot_allowed_dms — always new
    op.create_table('bot_allowed_dms',
    sa.Column('created_at', sa.DateTime(timezone=True), nullable=False),
    sa.Column('updated_at', sa.DateTime(timezone=True), nullable=True),
    sa.Column('id', sa.Integer(), nullable=False),
    sa.Column('telegram_user_id', sqlmodel.sql.sqltypes.AutoString(length=50), nullable=False),
    sa.Column('display_name', sqlmodel.sql.sqltypes.AutoString(length=255), nullable=True),
    sa.Column('client_id', sa.Integer(), nullable=False),
    sa.Column('added_by_user_id', sa.Integer(), nullable=True),
    sa.Column('is_active', sa.Boolean(), nullable=False),
    sa.ForeignKeyConstraint(['added_by_user_id'], ['users.id'], ondelete='SET NULL'),
    sa.ForeignKeyConstraint(['client_id'], ['clients.id'], ondelete='CASCADE'),
    sa.PrimaryKeyConstraint('id'),
    sa.UniqueConstraint('telegram_user_id', 'client_id', name='uq_bot_dm_client')
    )
    with op.batch_alter_table('bot_allowed_dms', schema=None) as batch_op:
        batch_op.create_index(batch_op.f('ix_bot_allowed_dms_client_id'), ['client_id'], unique=False)
        batch_op.create_index(batch_op.f('ix_bot_allowed_dms_telegram_user_id'), ['telegram_user_id'], unique=False)

    # bot_allowed_groups — may already exist if created outside Alembic
    bind = op.get_bind()
    inspector = inspect(bind)
    if 'bot_allowed_groups' not in inspector.get_table_names():
        op.create_table('bot_allowed_groups',
        sa.Column('created_at', sa.DateTime(timezone=True), nullable=False),
        sa.Column('updated_at', sa.DateTime(timezone=True), nullable=True),
        sa.Column('id', sa.Integer(), nullable=False),
        sa.Column('telegram_group_id', sqlmodel.sql.sqltypes.AutoString(length=50), nullable=False),
        sa.Column('telegram_group_title', sqlmodel.sql.sqltypes.AutoString(length=255), nullable=True),
        sa.Column('client_id', sa.Integer(), nullable=False),
        sa.Column('added_by_user_id', sa.Integer(), nullable=True),
        sa.Column('is_active', sa.Boolean(), nullable=False),
        sa.ForeignKeyConstraint(['added_by_user_id'], ['users.id'], ondelete='SET NULL'),
        sa.ForeignKeyConstraint(['client_id'], ['clients.id'], ondelete='CASCADE'),
        sa.PrimaryKeyConstraint('id'),
        sa.UniqueConstraint('telegram_group_id', 'client_id', name='uq_bot_group_client')
        )
        with op.batch_alter_table('bot_allowed_groups', schema=None) as batch_op:
            batch_op.create_index(batch_op.f('ix_bot_allowed_groups_client_id'), ['client_id'], unique=False)
            batch_op.create_index(batch_op.f('ix_bot_allowed_groups_telegram_group_id'), ['telegram_group_id'], unique=False)


def downgrade() -> None:
    op.drop_table('bot_allowed_groups')
    with op.batch_alter_table('bot_allowed_dms', schema=None) as batch_op:
        batch_op.drop_index(batch_op.f('ix_bot_allowed_dms_telegram_user_id'))
        batch_op.drop_index(batch_op.f('ix_bot_allowed_dms_client_id'))

    op.drop_table('bot_allowed_dms')
