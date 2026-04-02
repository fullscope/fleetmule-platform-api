"""fix clearinghouse_status dash-format to underscore-format

Legacy data stored "not-prohibited" / "not-found" but the new
ClearinghouseStatus enum expects "not_prohibited" / "not_found".

Revision ID: 50a7b918169e
Revises: cc5d6e7f8a9b
Create Date: 2026-04-03 00:00:00.000000

"""

from collections.abc import Sequence

from alembic import op

# revision identifiers, used by Alembic.
revision: str = "50a7b918169e"
down_revision: str | None = "cc5d6e7f8a9b"
branch_labels: str | Sequence[str] | None = None
depends_on: str | Sequence[str] | None = None


def upgrade() -> None:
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
    op.execute(
        """
        UPDATE drivers SET clearinghouse_status = REPLACE(clearinghouse_status, '_', '-')
        WHERE clearinghouse_status IN ('not_prohibited', 'not_found')
        """
    )
    op.execute(
        """
        UPDATE drivers SET clearinghouse_limited_status = REPLACE(clearinghouse_limited_status, '_', '-')
        WHERE clearinghouse_limited_status IN ('not_prohibited', 'not_found')
        """
    )
