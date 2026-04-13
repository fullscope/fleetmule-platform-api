"""add_driver_id_telegram_id_is_blocked_to_uc_contacts

Revision ID: 18d420966153
Revises: ed198b785df8
Create Date: 2026-04-10 16:35:56.556526

"""
from typing import Sequence, Union

from alembic import op
import sqlalchemy as sa
import sqlmodel # Added manually

# revision identifiers, used by Alembic.
revision: str = '18d420966153'
down_revision: Union[str, None] = 'ed198b785df8'
branch_labels: Union[str, Sequence[str], None] = None
depends_on: Union[str, Sequence[str], None] = None


def upgrade() -> None:
    with op.batch_alter_table('uc_contacts', schema=None) as batch_op:
        batch_op.add_column(sa.Column('driver_id', sa.Integer(), nullable=True))
        batch_op.add_column(sa.Column('telegram_id', sqlmodel.sql.sqltypes.AutoString(length=255), nullable=True))
        batch_op.add_column(sa.Column('is_blocked', sa.Boolean(), nullable=False, server_default=sa.text('false')))
        batch_op.create_index(batch_op.f('ix_uc_contacts_driver_id'), ['driver_id'], unique=False)
        batch_op.create_index(batch_op.f('ix_uc_contacts_telegram_id'), ['telegram_id'], unique=False)
        batch_op.create_foreign_key('fk_uc_contacts_driver_id', 'drivers', ['driver_id'], ['id'], ondelete='SET NULL')


def downgrade() -> None:
    with op.batch_alter_table('uc_contacts', schema=None) as batch_op:
        batch_op.drop_constraint('fk_uc_contacts_driver_id', type_='foreignkey')
        batch_op.drop_index(batch_op.f('ix_uc_contacts_telegram_id'))
        batch_op.drop_index(batch_op.f('ix_uc_contacts_driver_id'))
        batch_op.drop_column('is_blocked')
        batch_op.drop_column('telegram_id')
        batch_op.drop_column('driver_id')
