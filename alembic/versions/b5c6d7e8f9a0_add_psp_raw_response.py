"""add psp_raw_response to drivers

Revision ID: b5c6d7e8f9a0
Revises: f1a2b3c4d5e6
Create Date: 2026-04-17 00:00:00.000000

Adds a nullable JSON column to `drivers` to persist the raw FMCSA PSP response
so that PSP PDFs can be cost-free regenerated without re-querying the FMCSA API.
"""

from collections.abc import Sequence

import sqlalchemy as sa
import sqlmodel  # noqa: F401 — required for SQLModel column type rendering

from alembic import op

# revision identifiers, used by Alembic.
revision: str = "b5c6d7e8f9a0"
down_revision: str | None = "f1a2b3c4d5e6"
branch_labels: str | Sequence[str] | None = None
depends_on: str | Sequence[str] | None = None


def upgrade() -> None:
    with op.batch_alter_table("drivers", schema=None) as batch_op:
        batch_op.add_column(
            sa.Column("psp_raw_response", sa.JSON(), nullable=True)
        )


def downgrade() -> None:
    with op.batch_alter_table("drivers", schema=None) as batch_op:
        batch_op.drop_column("psp_raw_response")
