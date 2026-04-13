"""purge_uc_inboxes_and_uc_contacts_data

Revision ID: 8d406604fa79
Revises: bc5e51ddfa74
Create Date: 2026-04-13 11:44:13.238513

"""
from typing import Sequence, Union

from alembic import op


# revision identifiers, used by Alembic.
revision: str = '8d406604fa79'
down_revision: Union[str, None] = 'bc5e51ddfa74'
branch_labels: Union[str, Sequence[str], None] = None
depends_on: Union[str, Sequence[str], None] = None


def upgrade() -> None:
    # One-off data purge: delete all records from uc_inboxes and uc_contacts.
    # CASCADE FKs will clean up related rows (conversations, messages, contact_inboxes, channels).
    op.execute("DELETE FROM uc_inboxes")
    op.execute("DELETE FROM uc_contacts")


def downgrade() -> None:
    # Data deletion is irreversible — nothing to undo.
    pass
