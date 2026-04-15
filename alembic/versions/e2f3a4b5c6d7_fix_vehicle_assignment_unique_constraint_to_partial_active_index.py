"""fix vehicle assignment unique constraint to partial active index

Revision ID: e2f3a4b5c6d7
Revises: b4d5e6f7a8c9
Create Date: 2026-04-15 17:00:00.000000

The original uq_active_driver_vehicle constraint was defined as UNIQUE on
(driver_id, vehicle_id, status). This incorrectly prevented a driver from
ever being assigned to the same vehicle a second time after a prior assignment
had ended, because updating a row to status='ended' would collide with an
existing historical 'ended' row for the same (driver, vehicle) pair.

The correct semantics: only one ACTIVE assignment per (driver, vehicle) pair
is allowed. Historical ended rows must be unrestricted.

Fix: drop the table-level UniqueConstraint and replace it with a partial unique
index scoped to WHERE status = 'active'.
"""

from collections.abc import Sequence

import sqlalchemy as sa

from alembic import op

revision: str = "e2f3a4b5c6d7"
down_revision: str | None = "b4d5e6f7a8c9"
branch_labels: str | Sequence[str] | None = None
depends_on: str | Sequence[str] | None = None


def upgrade() -> None:
    # Drop the old constraint that incorrectly spanned all statuses
    op.drop_constraint(
        "uq_active_driver_vehicle",
        "vehicle_assignments",
        type_="unique",
    )

    # Replace with a partial unique index — only one active assignment per
    # (driver_id, vehicle_id) pair is enforced; ended rows are unrestricted.
    op.create_index(
        "uq_active_driver_vehicle",
        "vehicle_assignments",
        ["driver_id", "vehicle_id"],
        unique=True,
        postgresql_where=sa.text("status = 'active'"),
    )


def downgrade() -> None:
    # Remove the partial index
    op.drop_index("uq_active_driver_vehicle", table_name="vehicle_assignments")

    # Restore the original full unique constraint
    op.create_unique_constraint(
        "uq_active_driver_vehicle",
        "vehicle_assignments",
        ["driver_id", "vehicle_id", "status"],
    )
