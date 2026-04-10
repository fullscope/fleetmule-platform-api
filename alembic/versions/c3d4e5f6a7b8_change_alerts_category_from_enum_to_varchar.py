"""change alerts category from enum to varchar

Revision ID: c3d4e5f6a7b8
Revises: e1f2a3b4c5d6
Create Date: 2026-04-10

"""

from collections.abc import Sequence

import sqlalchemy as sa

from alembic import op

revision: str = "c3d4e5f6a7b8"
down_revision: str | None = "e1f2a3b4c5d6"
branch_labels: str | Sequence[str] | None = None
depends_on: str | Sequence[str] | None = None


def upgrade() -> None:
    # 1. Drop the partial dedup index (references the category column)
    op.drop_index("ix_alerts_dedup", table_name="alerts")

    # 2. Change category column from ENUM to VARCHAR
    with op.batch_alter_table("alerts") as batch_op:
        batch_op.alter_column(
            "category",
            existing_type=sa.Enum(
                "cdl",
                "medical",
                "insurance",
                "mcs150",
                "ucr",
                "boc3",
                "drug_test",
                "general",
                name="alertcategory",
            ),
            type_=sa.String(length=100),
            existing_nullable=False,
            postgresql_using="category::text",
        )

    # 3. Migrate old category values to new doc: prefixed format
    op.execute(
        sa.text(
            "UPDATE alerts SET category = 'doc:Medical Card' WHERE category = 'medical'"
        )
    )
    op.execute(
        sa.text(
            "UPDATE alerts SET category = 'doc:Insurance Certificate' WHERE category = 'insurance'"
        )
    )
    op.execute(
        sa.text("UPDATE alerts SET category = 'doc:MCS-150' WHERE category = 'mcs150'")
    )
    op.execute(
        sa.text(
            "UPDATE alerts SET category = 'doc:UCR Registration' WHERE category = 'ucr'"
        )
    )
    op.execute(
        sa.text("UPDATE alerts SET category = 'doc:BOC-3' WHERE category = 'boc3'")
    )

    # 4. Normalise entity_type for carrier alerts (was "client", should be "carrier")
    op.execute(
        sa.text(
            "UPDATE alerts SET entity_type = 'carrier' WHERE entity_type = 'client'"
        )
    )

    # 5. Resolve (not delete) removed alert types to preserve history
    op.execute(
        sa.text(
            "UPDATE alerts SET status = 'resolved', "
            "resolved_by = 'migration:alerts_category_rewrite', "
            "resolved_at = NOW() "
            "WHERE category IN ('drug_test', 'general') AND status = 'active'"
        )
    )

    # 6. Drop the old PostgreSQL enum type
    op.execute(sa.text("DROP TYPE IF EXISTS alertcategory"))

    # 7. Re-create the dedup index on the varchar column
    op.create_index(
        "ix_alerts_dedup",
        "alerts",
        ["client_id", "category", "entity_type", "entity_id"],
        unique=True,
        postgresql_where=sa.text("status = 'active'"),
    )


def downgrade() -> None:
    op.drop_index("ix_alerts_dedup", table_name="alerts")

    # Reverse data migrations
    op.execute(
        sa.text(
            "UPDATE alerts SET entity_type = 'client' WHERE entity_type = 'carrier'"
        )
    )
    op.execute(
        sa.text(
            "UPDATE alerts SET category = 'medical' WHERE category = 'doc:Medical Card'"
        )
    )
    op.execute(
        sa.text(
            "UPDATE alerts SET category = 'insurance' "
            "WHERE category = 'doc:Insurance Certificate'"
        )
    )
    op.execute(
        sa.text("UPDATE alerts SET category = 'mcs150' WHERE category = 'doc:MCS-150'")
    )
    op.execute(
        sa.text(
            "UPDATE alerts SET category = 'ucr' WHERE category = 'doc:UCR Registration'"
        )
    )
    op.execute(
        sa.text("UPDATE alerts SET category = 'boc3' WHERE category = 'doc:BOC-3'")
    )
    # Any remaining doc:* values get mapped to general
    op.execute(
        sa.text("UPDATE alerts SET category = 'general' WHERE category LIKE 'doc:%'")
    )

    # Re-create enum type
    op.execute(
        sa.text(
            "CREATE TYPE alertcategory AS ENUM "
            "('cdl','medical','insurance','mcs150','ucr','boc3','drug_test','general')"
        )
    )

    with op.batch_alter_table("alerts") as batch_op:
        batch_op.alter_column(
            "category",
            existing_type=sa.String(length=100),
            type_=sa.Enum(
                "cdl",
                "medical",
                "insurance",
                "mcs150",
                "ucr",
                "boc3",
                "drug_test",
                "general",
                name="alertcategory",
            ),
            existing_nullable=False,
            postgresql_using="category::alertcategory",
        )

    op.create_index(
        "ix_alerts_dedup",
        "alerts",
        ["client_id", "category", "entity_type", "entity_id"],
        unique=True,
        postgresql_where=sa.text("status = 'active'"),
    )
