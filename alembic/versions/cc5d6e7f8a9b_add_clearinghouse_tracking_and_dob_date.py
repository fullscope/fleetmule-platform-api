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


def _column_exists(table: str, column: str) -> bool:
    """Check if a column already exists (idempotent migration guard)."""
    conn = op.get_bind()
    result = conn.execute(
        sa.text(
            "SELECT 1 FROM information_schema.columns "
            "WHERE table_name = :table AND column_name = :column"
        ),
        {"table": table, "column": column},
    )
    return result.scalar() is not None


def _add_column_if_not_exists(table: str, column: sa.Column) -> None:
    """Add a column only if it doesn't already exist."""
    if not _column_exists(table, column.name):
        op.add_column(table, column)


def upgrade() -> None:
    # Convert date_of_birth from TIMESTAMPTZ to DATE on drivers table
    # (idempotent — safe to run if already DATE)
    op.execute(
        """
        DO $$
        BEGIN
            IF EXISTS (
                SELECT 1 FROM information_schema.columns
                WHERE table_name = 'drivers'
                  AND column_name = 'date_of_birth'
                  AND data_type != 'date'
            ) THEN
                ALTER TABLE drivers
                ALTER COLUMN date_of_birth TYPE DATE
                USING date_of_birth::date;
            END IF;
        END $$;
        """
    )

    # Clearinghouse full query tracking fields
    _add_column_if_not_exists("drivers", sa.Column("clearinghouse_submission_status", sa.String(), nullable=True))
    _add_column_if_not_exists("drivers", sa.Column("clearinghouse_result", sa.String(), nullable=True))
    _add_column_if_not_exists("drivers", sa.Column("clearinghouse_query_type", sa.String(), nullable=True))
    _add_column_if_not_exists("drivers", sa.Column("clearinghouse_requested_at", sa.DateTime(timezone=True), nullable=True))
    _add_column_if_not_exists("drivers", sa.Column("clearinghouse_completed_at", sa.DateTime(timezone=True), nullable=True))
    _add_column_if_not_exists("drivers", sa.Column("clearinghouse_query_id", sa.String(), nullable=True))

    # Clearinghouse limited query tracking fields
    _add_column_if_not_exists("drivers", sa.Column("clearinghouse_limited_status", sa.String(), nullable=True))
    _add_column_if_not_exists("drivers", sa.Column("clearinghouse_limited_result", sa.String(), nullable=True))
    _add_column_if_not_exists("drivers", sa.Column("clearinghouse_limited_submission_status", sa.String(), nullable=True))
    _add_column_if_not_exists("drivers", sa.Column("clearinghouse_limited_completed_at", sa.DateTime(timezone=True), nullable=True))
    _add_column_if_not_exists("drivers", sa.Column("clearinghouse_limited_query_id", sa.String(), nullable=True))

    # Screenshot S3 keys
    _add_column_if_not_exists("drivers", sa.Column("clearinghouse_screenshot_s3_key", sa.String(), nullable=True))
    _add_column_if_not_exists("drivers", sa.Column("clearinghouse_limited_screenshot_s3_key", sa.String(), nullable=True))

    # Index for consent polling query (runs every 5 minutes)
    # Use op.execute to make it idempotent
    op.execute(
        """
        CREATE INDEX IF NOT EXISTS ix_drivers_clearinghouse_submission_status
        ON drivers (clearinghouse_submission_status)
        """
    )

    # Convert legacy dash-format values to underscore-format for ClearinghouseStatus enum
    # e.g. "not-prohibited" → "not_prohibited", "not-found" → "not_found"
    op.execute(
        """
        UPDATE drivers SET clearinghouse_status = REPLACE(clearinghouse_status, '-', '_')
        WHERE clearinghouse_status LIKE '%-%'
        """
    )
    op.execute(
        """
        UPDATE drivers SET clearinghouse_limited_status = REPLACE(clearinghouse_limited_status, '-', '_')
        WHERE clearinghouse_limited_status LIKE '%-%'
        """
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
