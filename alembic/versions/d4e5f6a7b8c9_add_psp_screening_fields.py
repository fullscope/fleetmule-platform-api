"""add PSP screening fields

Revision ID: d4e5f6a7b8c9
Revises: ccc4d472404b
Create Date: 2026-03-13 00:00:00.000000

Expands PSP fields on the drivers table from 2 columns
(psp_status, psp_requested_at) to a full provider-agnostic set matching
the MVR pattern. Also renames psp_requested_at -> psp_ordered_at.

New columns:
    psp_provider, psp_order_id, psp_result, psp_ordered_at,
    psp_completed_at, psp_report_url, psp_inspection_count,
    psp_violation_count, psp_crash_count, psp_oos_rate

Renamed:
    psp_requested_at -> psp_ordered_at (data preserved via copy + drop)
"""

from typing import Sequence, Union

import sqlalchemy as sa
import sqlmodel  # noqa: F401 — required for SQLModel column type rendering

from alembic import op

# revision identifiers, used by Alembic.
revision: str = "d4e5f6a7b8c9"
down_revision: Union[str, None] = "ccc4d472404b"
branch_labels: Union[str, Sequence[str], None] = None
depends_on: Union[str, Sequence[str], None] = None


def upgrade() -> None:
    with op.batch_alter_table("drivers", schema=None) as batch_op:
        # Add new PSP columns
        batch_op.add_column(sa.Column("psp_provider", sa.String(), nullable=True))
        batch_op.add_column(sa.Column("psp_order_id", sa.String(), nullable=True))
        batch_op.add_column(sa.Column("psp_result", sa.String(), nullable=True))
        batch_op.add_column(
            sa.Column("psp_ordered_at", sa.DateTime(timezone=True), nullable=True)
        )
        batch_op.add_column(
            sa.Column("psp_completed_at", sa.DateTime(timezone=True), nullable=True)
        )
        batch_op.add_column(sa.Column("psp_report_url", sa.String(), nullable=True))
        batch_op.add_column(
            sa.Column("psp_inspection_count", sa.Integer(), nullable=True)
        )
        batch_op.add_column(
            sa.Column("psp_violation_count", sa.Integer(), nullable=True)
        )
        batch_op.add_column(
            sa.Column("psp_crash_count", sa.Integer(), nullable=True)
        )
        batch_op.add_column(
            sa.Column("psp_oos_rate", sa.Float(), nullable=True)
        )

    # Copy existing psp_requested_at data into psp_ordered_at before dropping
    op.execute(
        "UPDATE drivers SET psp_ordered_at = psp_requested_at "
        "WHERE psp_requested_at IS NOT NULL"
    )

    with op.batch_alter_table("drivers", schema=None) as batch_op:
        # Drop the renamed column
        batch_op.drop_column("psp_requested_at")


def downgrade() -> None:
    with op.batch_alter_table("drivers", schema=None) as batch_op:
        # Restore the old column name
        batch_op.add_column(
            sa.Column("psp_requested_at", sa.DateTime(timezone=True), nullable=True)
        )

    # Restore data from psp_ordered_at back to psp_requested_at
    op.execute(
        "UPDATE drivers SET psp_requested_at = psp_ordered_at "
        "WHERE psp_ordered_at IS NOT NULL"
    )

    with op.batch_alter_table("drivers", schema=None) as batch_op:
        batch_op.drop_column("psp_oos_rate")
        batch_op.drop_column("psp_crash_count")
        batch_op.drop_column("psp_violation_count")
        batch_op.drop_column("psp_inspection_count")
        batch_op.drop_column("psp_report_url")
        batch_op.drop_column("psp_ordered_at")
        batch_op.drop_column("psp_completed_at")
        batch_op.drop_column("psp_result")
        batch_op.drop_column("psp_order_id")
        batch_op.drop_column("psp_provider")
