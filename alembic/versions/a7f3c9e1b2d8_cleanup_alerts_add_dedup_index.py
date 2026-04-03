"""cleanup alerts add dedup index

Revision ID: a7f3c9e1b2d8
Revises: fdf39fcdf152
Create Date: 2026-03-31 00:00:00.000000

"""
from typing import Sequence, Union

import sqlalchemy as sa
from alembic import op

# revision identifiers, used by Alembic.
revision: str = 'a7f3c9e1b2d8'
down_revision: Union[str, None] = 'fdf39fcdf152'
branch_labels: Union[str, Sequence[str], None] = None
depends_on: Union[str, Sequence[str], None] = None


def upgrade() -> None:
    # 1. Delete orphan seed alerts (entity_type set but no entity_id)
    op.execute(
        sa.text("DELETE FROM alerts WHERE entity_id IS NULL AND entity_type IS NOT NULL")
    )

    # 2. Deduplicate: for active alerts sharing the same dedup key,
    #    keep the newest (highest id) and delete older duplicates
    op.execute(
        sa.text("""
            DELETE FROM alerts WHERE id IN (
                SELECT a.id FROM alerts a
                INNER JOIN alerts b
                    ON a.client_id = b.client_id
                    AND a.category = b.category
                    AND a.entity_type IS NOT DISTINCT FROM b.entity_type
                    AND a.entity_id IS NOT DISTINCT FROM b.entity_id
                    AND a.status = b.status
                    AND a.id < b.id
                WHERE a.status = 'active'
            )
        """)
    )

    # 3. Create partial unique index (PostgreSQL only — SQLite ignores postgresql_where)
    op.create_index(
        "ix_alerts_dedup",
        "alerts",
        ["client_id", "category", "entity_type", "entity_id"],
        unique=True,
        postgresql_where=sa.text("status = 'active'"),
    )


def downgrade() -> None:
    op.drop_index("ix_alerts_dedup", table_name="alerts")
