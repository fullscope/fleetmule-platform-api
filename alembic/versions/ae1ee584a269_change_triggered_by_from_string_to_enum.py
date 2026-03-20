"""change triggered_by from string to enum

Revision ID: ae1ee584a269
Revises: d77fc31d7a5c
Create Date: 2026-03-20 13:52:05.499823

"""
from typing import Sequence, Union

from alembic import op
import sqlalchemy as sa
import sqlmodel # Added manually


# revision identifiers, used by Alembic.
revision: str = 'ae1ee584a269'
down_revision: Union[str, None] = 'd77fc31d7a5c'
branch_labels: Union[str, Sequence[str], None] = None
depends_on: Union[str, Sequence[str], None] = None


def upgrade() -> None:
    # Create the PostgreSQL enum type
    triggeredby_enum = sa.Enum('scheduler', 'manual', name='triggeredby')
    triggeredby_enum.create(op.get_bind(), checkfirst=True)

    # Convert the VARCHAR column to the new enum type
    with op.batch_alter_table('scheduled_task_runs', schema=None) as batch_op:
        batch_op.alter_column(
            'triggered_by',
            existing_type=sa.String(length=50),
            type_=sa.Enum('scheduler', 'manual', name='triggeredby'),
            existing_nullable=False,
            postgresql_using='triggered_by::triggeredby',
        )


def downgrade() -> None:
    with op.batch_alter_table('scheduled_task_runs', schema=None) as batch_op:
        batch_op.alter_column(
            'triggered_by',
            existing_type=sa.Enum('scheduler', 'manual', name='triggeredby'),
            type_=sa.String(length=50),
            existing_nullable=False,
        )

    # Drop the enum type
    sa.Enum(name='triggeredby').drop(op.get_bind(), checkfirst=True)
