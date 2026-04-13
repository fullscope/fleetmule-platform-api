"""add_is_guest_to_uc_contacts

Revision ID: b4f87b13ce98
Revises: 18d420966153
Create Date: 2026-04-11 04:17:23.235663

"""
from typing import Sequence, Union

from alembic import op
import sqlalchemy as sa

# revision identifiers, used by Alembic.
revision: str = 'b4f87b13ce98'
down_revision: Union[str, None] = '18d420966153'
branch_labels: Union[str, Sequence[str], None] = None
depends_on: Union[str, Sequence[str], None] = None


def upgrade() -> None:
    with op.batch_alter_table('uc_contacts', schema=None) as batch_op:
        batch_op.add_column(sa.Column('is_guest', sa.Boolean(), server_default='true', nullable=False))

    # Existing contacts that already have account_id or driver_id are not guests
    op.execute(
        "UPDATE uc_contacts SET is_guest = false WHERE account_id IS NOT NULL OR driver_id IS NOT NULL"
    )


def downgrade() -> None:
    with op.batch_alter_table('uc_contacts', schema=None) as batch_op:
        batch_op.drop_column('is_guest')
