"""add provider-agnostic mvr fields to drivers

Revision ID: a3f1d9e2c8b5
Revises: fbf54909ad67
Create Date: 2026-03-12 00:00:00.000000

Adds generic MVR columns to the drivers table so the MVR provider
can be swapped (TazWorks, Checkr, SambaSafety, etc.) without schema changes.
The old checkr_mvr_status / checkr_mvr_result columns are kept for
historical data — they are no longer written to by new MVR orders.
"""
from typing import Sequence, Union

import sqlalchemy as sa
import sqlmodel  # noqa: F401 — required for SQLModel column type rendering

from alembic import op

# revision identifiers, used by Alembic.
revision: str = "a3f1d9e2c8b5"
down_revision: Union[str, None] = "fbf54909ad67"
branch_labels: Union[str, Sequence[str], None] = None
depends_on: Union[str, Sequence[str], None] = None


def upgrade() -> None:
    with op.batch_alter_table("drivers", schema=None) as batch_op:
        batch_op.add_column(sa.Column("mvr_provider", sa.String(), nullable=True))
        batch_op.add_column(sa.Column("mvr_order_id", sa.String(), nullable=True))
        batch_op.add_column(sa.Column("mvr_applicant_id", sa.String(), nullable=True))
        batch_op.add_column(sa.Column("mvr_status", sa.String(), nullable=True))
        batch_op.add_column(sa.Column("mvr_result", sa.String(), nullable=True))
        batch_op.add_column(
            sa.Column("mvr_ordered_at", sa.DateTime(timezone=True), nullable=True)
        )
        batch_op.add_column(
            sa.Column("mvr_completed_at", sa.DateTime(timezone=True), nullable=True)
        )
        batch_op.add_column(sa.Column("mvr_report_url", sa.String(), nullable=True))


def downgrade() -> None:
    with op.batch_alter_table("drivers", schema=None) as batch_op:
        batch_op.drop_column("mvr_report_url")
        batch_op.drop_column("mvr_completed_at")
        batch_op.drop_column("mvr_ordered_at")
        batch_op.drop_column("mvr_result")
        batch_op.drop_column("mvr_status")
        batch_op.drop_column("mvr_applicant_id")
        batch_op.drop_column("mvr_order_id")
        batch_op.drop_column("mvr_provider")
