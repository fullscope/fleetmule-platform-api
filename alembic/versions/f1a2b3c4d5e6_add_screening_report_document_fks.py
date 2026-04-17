"""add screening report document fks

Revision ID: f1a2b3c4d5e6
Revises: e2f3a4b5c6d7
Create Date: 2026-04-17 00:00:00.000000

Adds nullable FK columns to `drivers` that point to generated screening PDFs
stored in `entity_documents`:

  - psp_report_document_id  → entity_documents.id (SET NULL on delete)
  - mvr_report_document_id  → entity_documents.id (SET NULL on delete)
"""

from collections.abc import Sequence

import sqlalchemy as sa
import sqlmodel  # noqa: F401 — required for SQLModel column type rendering

from alembic import op

# revision identifiers, used by Alembic.
revision: str = "f1a2b3c4d5e6"
down_revision: str | None = "e2f3a4b5c6d7"
branch_labels: str | Sequence[str] | None = None
depends_on: str | Sequence[str] | None = None


def upgrade() -> None:
    with op.batch_alter_table("drivers", schema=None) as batch_op:
        batch_op.add_column(
            sa.Column("psp_report_document_id", sa.Integer(), nullable=True)
        )
        batch_op.add_column(
            sa.Column("mvr_report_document_id", sa.Integer(), nullable=True)
        )
        batch_op.create_index(
            "ix_drivers_psp_report_document_id",
            ["psp_report_document_id"],
        )
        batch_op.create_index(
            "ix_drivers_mvr_report_document_id",
            ["mvr_report_document_id"],
        )
        batch_op.create_foreign_key(
            "fk_drivers_psp_report_document_id",
            "entity_documents",
            ["psp_report_document_id"],
            ["id"],
            ondelete="SET NULL",
        )
        batch_op.create_foreign_key(
            "fk_drivers_mvr_report_document_id",
            "entity_documents",
            ["mvr_report_document_id"],
            ["id"],
            ondelete="SET NULL",
        )


def downgrade() -> None:
    with op.batch_alter_table("drivers", schema=None) as batch_op:
        batch_op.drop_constraint(
            "fk_drivers_mvr_report_document_id", type_="foreignkey"
        )
        batch_op.drop_constraint(
            "fk_drivers_psp_report_document_id", type_="foreignkey"
        )
        batch_op.drop_index("ix_drivers_mvr_report_document_id")
        batch_op.drop_index("ix_drivers_psp_report_document_id")
        batch_op.drop_column("mvr_report_document_id")
        batch_op.drop_column("psp_report_document_id")
