"""migrate candidate docs to driver entity type for active drivers

Revision ID: d1e2f3a4b5c6
Revises: c5e2f9a1b6d0
Create Date: 2026-03-10 00:00:00.000000

"""
from typing import Sequence, Union

from alembic import op


# revision identifiers, used by Alembic.
revision: str = "d1e2f3a4b5c6"
down_revision: Union[str, None] = "c5e2f9a1b6d0"
branch_labels: Union[str, Sequence[str], None] = None
depends_on: Union[str, Sequence[str], None] = None


def upgrade() -> None:
    # For every driver already in 'active' lifecycle_stage, update any documents
    # that were uploaded during the hiring pipeline (entity_type='candidate') to
    # entity_type='driver' so they remain visible on the driver detail page.
    op.execute(
        """
        UPDATE entity_documents
        SET entity_type = 'driver'
        WHERE entity_type = 'candidate'
          AND entity_id IN (
              SELECT id
              FROM drivers
              WHERE lifecycle_stage = 'active'
          )
        """
    )


def downgrade() -> None:
    # Reversing this data migration is intentionally a no-op: we cannot
    # reliably distinguish documents that were migrated by this script from
    # those that were uploaded directly as entity_type='driver'.
    pass
