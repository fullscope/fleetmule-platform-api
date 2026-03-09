"""esign_feature

Squash of:
  - d371800c3e6e esign_form_based_fields
  - 6ebe1fcdd71a esign_global_templates
  - 47a15229e642 esign_agreement_name
  - 69ac65f84a48 add_is_importable_to_esign_templates

Revision ID: c5e2f9a1b6d0
Revises: 81e8c5f09576
Create Date: 2026-03-09 18:50:00.000000

"""
from typing import Sequence, Union

from alembic import op
import sqlalchemy as sa
import sqlmodel  # Added manually


# revision identifiers, used by Alembic.
revision: str = 'c5e2f9a1b6d0'
down_revision: Union[str, None] = '81e8c5f09576'
branch_labels: Union[str, Sequence[str], None] = None
depends_on: Union[str, Sequence[str], None] = None


def upgrade() -> None:
    # --- esign_agreements: field_values + name ---
    with op.batch_alter_table('esign_agreements', schema=None) as batch_op:
        batch_op.add_column(sa.Column('field_values', sa.JSON(), nullable=True))
        batch_op.add_column(sa.Column('name', sqlmodel.sql.sqltypes.AutoString(length=255), nullable=True))

    # --- esign_signers: filled_fields ---
    with op.batch_alter_table('esign_signers', schema=None) as batch_op:
        batch_op.add_column(sa.Column('filled_fields', sa.JSON(), nullable=True))

    # --- esign_templates: content_html, s3_key nullable, is_global,
    #     client_id nullable + FK SET NULL, is_importable ---
    with op.batch_alter_table('esign_templates', schema=None) as batch_op:
        batch_op.add_column(sa.Column('content_html', sa.Text(), nullable=True))
        batch_op.alter_column('s3_key',
               existing_type=sa.VARCHAR(length=1024),
               nullable=True)
        batch_op.add_column(sa.Column('is_global', sa.Boolean(), nullable=False, server_default=sa.false()))
        batch_op.alter_column('client_id',
               existing_type=sa.INTEGER(),
               nullable=True)
        batch_op.add_column(sa.Column('is_importable', sa.Boolean(), nullable=False, server_default=sa.true()))

    # FK swap must happen outside batch_alter_table to control ordering:
    # 1. Drop old FK (auto-named by PostgreSQL in initial migration)
    # 2. NULL out orphaned client_id values that would violate the new FK
    # 3. Create new FK with SET NULL
    op.drop_constraint('esign_templates_client_id_fkey', 'esign_templates', type_='foreignkey')
    op.execute(
        "UPDATE esign_templates SET client_id = NULL "
        "WHERE client_id IS NOT NULL "
        "AND client_id NOT IN (SELECT id FROM clients)"
    )
    op.create_foreign_key(
        'fk_esign_templates_client_id_clients',
        'esign_templates', 'clients', ['client_id'], ['id'], ondelete='SET NULL',
    )


def downgrade() -> None:
    # --- esign_templates ---
    with op.batch_alter_table('esign_templates', schema=None) as batch_op:
        batch_op.drop_column('is_importable')
        batch_op.drop_constraint('fk_esign_templates_client_id_clients', type_='foreignkey')
        batch_op.create_foreign_key(
            'esign_templates_client_id_fkey',
            'clients', ['client_id'], ['id'], ondelete='CASCADE',
        )
        batch_op.alter_column('client_id',
               existing_type=sa.INTEGER(),
               nullable=False)
        batch_op.drop_column('is_global')
        batch_op.alter_column('s3_key',
               existing_type=sa.VARCHAR(length=1024),
               nullable=False)
        batch_op.drop_column('content_html')

    # --- esign_signers ---
    with op.batch_alter_table('esign_signers', schema=None) as batch_op:
        batch_op.drop_column('filled_fields')

    # --- esign_agreements ---
    with op.batch_alter_table('esign_agreements', schema=None) as batch_op:
        batch_op.drop_column('name')
        batch_op.drop_column('field_values')
