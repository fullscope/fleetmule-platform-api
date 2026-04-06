"""add carrier_profile and insurance to fmcsadatatype enum

Revision ID: a9f2e1b3c4d5
Revises: f0378b8ef167
Create Date: 2026-04-07 00:00:00.000000

Migration 15cb00b5ee38 added the fmcsa_carrier_profiles and fmcsa_insurance
tables but did not extend the fmcsadatatype PostgreSQL enum. Any request to
POST /api/v1/clients/{id}/compliance/sync failed with:

  asyncpg.exceptions.InvalidTextRepresentationError:
    invalid input value for enum fmcsadatatype: "carrier_profile"

IF NOT EXISTS makes this idempotent. Downgrade is a no-op — PostgreSQL has
no DROP VALUE; the extra enum labels are harmless if the feature is rolled
back via image redeploy.
"""
from typing import Sequence, Union

from alembic import op
import sqlalchemy as sa


# revision identifiers, used by Alembic.
revision: str = 'a9f2e1b3c4d5'
down_revision: Union[str, None] = 'f0378b8ef167'
branch_labels: Union[str, Sequence[str], None] = None
depends_on: Union[str, Sequence[str], None] = None


def upgrade() -> None:
    # ALTER TYPE ADD VALUE with IF NOT EXISTS is safe inside a transaction on
    # PostgreSQL 12+ (which production RDS runs). The new values won't be
    # visible within the same transaction, but that's fine — we only need
    # them available for subsequent application queries, not within this DDL
    # transaction itself.
    op.execute(sa.text("ALTER TYPE fmcsadatatype ADD VALUE IF NOT EXISTS 'carrier_profile'"))
    op.execute(sa.text("ALTER TYPE fmcsadatatype ADD VALUE IF NOT EXISTS 'insurance'"))


def downgrade() -> None:
    # PostgreSQL does not support DROP VALUE on an enum type.
    # Reversing this would require recreating the enum, casting all columns,
    # and dropping the old type — too destructive for a downgrade path.
    # If a rollback is needed, redeploy the prior image; the enum values
    # are harmless when unused.
    pass
