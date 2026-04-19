from typing import TYPE_CHECKING

import sqlalchemy as sa
from fleetmule_core.db.mixins import CRUDMixin, TimestampMixin
from sqlalchemy import Column
from sqlalchemy.dialects.postgresql import JSONB
from sqlmodel import Field, Relationship, SQLModel

if TYPE_CHECKING:
    from .uc_contact_inbox import UcContactInbox
    from .uc_conversation import UcConversation


class UcContact(TimestampMixin, CRUDMixin, SQLModel, table=True):
    __tablename__ = "uc_contacts"

    id: int | None = Field(default=None, primary_key=True)
    account_id: int | None = Field(
        default=None,
        sa_column=Column(
            sa.Integer,
            sa.ForeignKey("carriers.id", ondelete="SET NULL"),
            nullable=True,
            index=True,
        ),
    )
    driver_id: int | None = Field(
        default=None,
        sa_column=Column(
            sa.Integer,
            sa.ForeignKey("drivers.id", ondelete="SET NULL"),
            nullable=True,
            index=True,
        ),
    )
    name: str | None = Field(default=None, max_length=255)
    email: str | None = Field(default=None, max_length=255, index=True)
    phone_number: str | None = Field(default=None, max_length=50, index=True)
    telegram_id: str | None = Field(default=None, max_length=255, index=True)
    telegram_username: str | None = Field(default=None, max_length=255)
    avatar_url: str | None = Field(default=None, sa_type=sa.Text)
    is_blocked: bool = Field(default=False)
    is_guest: bool = Field(
        default=True,
        sa_column=Column(sa.Boolean, nullable=False, server_default="true"),
    )
    additional_attributes: dict = Field(
        default_factory=dict,
        sa_column=Column(JSONB, nullable=False, server_default="{}"),
    )
    custom_attributes: dict = Field(
        default_factory=dict,
        sa_column=Column(JSONB, nullable=False, server_default="{}"),
    )

    contact_inboxes: list["UcContactInbox"] = Relationship(back_populates="contact")
    conversations: list["UcConversation"] = Relationship(back_populates="contact")
