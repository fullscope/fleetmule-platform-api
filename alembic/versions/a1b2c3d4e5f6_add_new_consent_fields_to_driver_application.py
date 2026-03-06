"""add new consent fields to driver application

Revision ID: a1b2c3d4e5f6
Revises: 3dd1a0f84e05
Create Date: 2026-03-06 00:00:00.000000

"""

from typing import Sequence, Union

import sqlalchemy as sa
from alembic import op

# revision identifiers, used by Alembic.
revision: str = "a1b2c3d4e5f6"
down_revision: Union[str, None] = "3dd1a0f84e05"
branch_labels: Union[str, Sequence[str], None] = None
depends_on: Union[str, Sequence[str], None] = None


def upgrade() -> None:
    with op.batch_alter_table("driver_applications", schema=None) as batch_op:
        batch_op.add_column(
            sa.Column("mvr_release_consent", sa.Boolean(), nullable=True)
        )
        batch_op.add_column(
            sa.Column("license_compliance_consent", sa.Boolean(), nullable=True)
        )
        batch_op.add_column(
            sa.Column("other_compensated_work_consent", sa.Boolean(), nullable=True)
        )
        batch_op.add_column(
            sa.Column("investigation_release_consent", sa.Boolean(), nullable=True)
        )
        batch_op.add_column(
            sa.Column("drug_alcohol_policy_receipt", sa.Boolean(), nullable=True)
        )


def downgrade() -> None:
    with op.batch_alter_table("driver_applications", schema=None) as batch_op:
        batch_op.drop_column("drug_alcohol_policy_receipt")
        batch_op.drop_column("investigation_release_consent")
        batch_op.drop_column("other_compensated_work_consent")
        batch_op.drop_column("license_compliance_consent")
        batch_op.drop_column("mvr_release_consent")
