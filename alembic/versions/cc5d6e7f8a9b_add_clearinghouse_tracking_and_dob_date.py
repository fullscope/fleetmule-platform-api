"""add clearinghouse tracking fields and store dob as date

Revision ID: cc5d6e7f8a9b
Revises: 8eb32a52e958
Create Date: 2026-04-01 12:00:00.000000

"""

from collections.abc import Sequence

import sqlalchemy as sa

from alembic import op

# revision identifiers, used by Alembic.
revision: str = "cc5d6e7f8a9b"
down_revision: str | None = "8eb32a52e958"
branch_labels: str | Sequence[str] | None = None
depends_on: str | Sequence[str] | None = None


def upgrade() -> None:
    # Convert date_of_birth from TIMESTAMPTZ to DATE on drivers table
    op.execute(
        """
        ALTER TABLE drivers
        ALTER COLUMN date_of_birth TYPE DATE
        USING date_of_birth::date
        """
    )

    # Clearinghouse full query tracking fields
    op.add_column("drivers", sa.Column("clearinghouse_submission_status", sa.String(), nullable=True))
    op.add_column("drivers", sa.Column("clearinghouse_result", sa.String(), nullable=True))
    op.add_column("drivers", sa.Column("clearinghouse_query_type", sa.String(), nullable=True))
    op.add_column("drivers", sa.Column("clearinghouse_requested_at", sa.DateTime(timezone=True), nullable=True))
    op.add_column("drivers", sa.Column("clearinghouse_completed_at", sa.DateTime(timezone=True), nullable=True))
    op.add_column("drivers", sa.Column("clearinghouse_query_id", sa.String(), nullable=True))

    # Clearinghouse limited query tracking fields
    op.add_column("drivers", sa.Column("clearinghouse_limited_status", sa.String(), nullable=True))
    op.add_column("drivers", sa.Column("clearinghouse_limited_result", sa.String(), nullable=True))
    op.add_column("drivers", sa.Column("clearinghouse_limited_submission_status", sa.String(), nullable=True))
    op.add_column("drivers", sa.Column("clearinghouse_limited_completed_at", sa.DateTime(timezone=True), nullable=True))
    op.add_column("drivers", sa.Column("clearinghouse_limited_query_id", sa.String(), nullable=True))

    # Screenshot S3 keys
    op.add_column("drivers", sa.Column("clearinghouse_screenshot_s3_key", sa.String(), nullable=True))
    op.add_column("drivers", sa.Column("clearinghouse_limited_screenshot_s3_key", sa.String(), nullable=True))

    # Index for consent polling query (runs every 5 minutes)
    op.create_index(
        "ix_drivers_clearinghouse_submission_status",
        "drivers",
        ["clearinghouse_submission_status"],
    )


def downgrade() -> None:
    op.drop_index("ix_drivers_clearinghouse_submission_status", table_name="drivers")
    op.drop_column("drivers", "clearinghouse_limited_screenshot_s3_key")
    op.drop_column("drivers", "clearinghouse_screenshot_s3_key")
    op.drop_column("drivers", "clearinghouse_limited_query_id")
    op.drop_column("drivers", "clearinghouse_limited_completed_at")
    op.drop_column("drivers", "clearinghouse_limited_submission_status")
    op.drop_column("drivers", "clearinghouse_limited_result")
    op.drop_column("drivers", "clearinghouse_limited_status")
    op.drop_column("drivers", "clearinghouse_query_id")
    op.drop_column("drivers", "clearinghouse_completed_at")
    op.drop_column("drivers", "clearinghouse_requested_at")
    op.drop_column("drivers", "clearinghouse_query_type")
    op.drop_column("drivers", "clearinghouse_result")
    op.drop_column("drivers", "clearinghouse_submission_status")

    op.execute(
        """
        ALTER TABLE drivers
        ALTER COLUMN date_of_birth TYPE TIMESTAMP WITH TIME ZONE
        USING date_of_birth::timestamp with time zone
        """
    )
