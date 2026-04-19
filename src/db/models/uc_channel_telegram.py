import sqlalchemy as sa
from fleetmule_core.db.mixins import CRUDMixin, TimestampMixin
from sqlalchemy import Column
from sqlmodel import Field, SQLModel


class ChannelTelegram(TimestampMixin, CRUDMixin, SQLModel, table=True):
    __tablename__ = "uc_channel_telegram"

    id: int | None = Field(default=None, primary_key=True)
    chat_id: str = Field(max_length=255, sa_column_kwargs={"unique": True})
    chat_title: str | None = Field(default=None, max_length=255)
    chat_type: str | None = Field(default=None, max_length=50)
    inbox_id: int = Field(
        sa_column=Column(
            sa.Integer,
            sa.ForeignKey("uc_inboxes.id", ondelete="CASCADE"),
            nullable=False,
            index=True,
        )
    )
