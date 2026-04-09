import sqlalchemy as sa
from sqlalchemy import Column
from sqlmodel import Field, SQLModel

from src.db.models.base import CRUDMixin, TimestampMixin


class ChannelEmail(TimestampMixin, CRUDMixin, SQLModel, table=True):
    __tablename__ = "uc_channel_email"

    id: int | None = Field(default=None, primary_key=True)
    email: str = Field(max_length=255)
    agentmail_mailbox_id: str | None = Field(default=None, max_length=255)
    inbox_id: int = Field(
        sa_column=Column(
            sa.Integer,
            sa.ForeignKey("uc_inboxes.id", ondelete="CASCADE"),
            nullable=False,
            index=True,
        )
    )
