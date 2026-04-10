from typing import TYPE_CHECKING, Optional

import sqlalchemy as sa
from sqlalchemy import Column
from sqlmodel import Field, Relationship, SQLModel

from src.db.models.base import CRUDMixin, TimestampMixin

if TYPE_CHECKING:
    from .contact import UcContact
    from .inbox import UcInbox


class UcContactInbox(TimestampMixin, CRUDMixin, SQLModel, table=True):
    __tablename__ = "uc_contact_inboxes"

    id: int | None = Field(default=None, primary_key=True)
    contact_id: int = Field(
        sa_column=Column(
            sa.Integer,
            sa.ForeignKey("uc_contacts.id", ondelete="CASCADE"),
            nullable=False,
            index=True,
        )
    )
    inbox_id: int = Field(
        sa_column=Column(
            sa.Integer,
            sa.ForeignKey("uc_inboxes.id", ondelete="CASCADE"),
            nullable=False,
            index=True,
        )
    )
    source_id: str = Field(max_length=255, index=True)

    contact: Optional["UcContact"] = Relationship(back_populates="contact_inboxes")
    inbox: Optional["UcInbox"] = Relationship()
