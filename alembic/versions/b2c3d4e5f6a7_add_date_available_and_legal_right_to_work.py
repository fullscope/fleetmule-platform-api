"""add date_available and legal_right_to_work to driver_applications

Revision ID: b2c3d4e5f6a7
Revises: 821f33e0a483
Create Date: 2026-03-06 00:00:00.000000

"""

from typing import Sequence, Union

import sqlalchemy as sa
from alembic import op

# revision identifiers, used by Alembic.
revision: str = "b2c3d4e5f6a7"
down_revision: Union[str, None] = "821f33e0a483"
branch_labels: Union[str, Sequence[str], None] = None
depends_on: Union[str, Sequence[str], None] = None


def upgrade() -> None:
    with op.batch_alter_table("driver_applications", schema=None) as batch_op:
        batch_op.add_column(sa.Column("date_available", sa.Date(), nullable=True))
        batch_op.add_column(
            sa.Column("legal_right_to_work", sa.Boolean(), nullable=True)
        )


def downgrade() -> None:
    with op.batch_alter_table("driver_applications", schema=None) as batch_op:
        batch_op.drop_column("legal_right_to_work")
        batch_op.drop_column("date_available")
