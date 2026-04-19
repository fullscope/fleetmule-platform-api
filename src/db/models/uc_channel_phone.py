import sqlalchemy as sa
from fleetmule_core.db.mixins import CRUDMixin, TimestampMixin
from sqlalchemy import Column
from sqlmodel import Field, SQLModel


class ChannelPhone(TimestampMixin, CRUDMixin, SQLModel, table=True):
    __tablename__ = "uc_channel_phone"

    id: int | None = Field(default=None, primary_key=True)
    phone_number: str = Field(max_length=50)
    inbox_id: int = Field(
        sa_column=Column(
            sa.Integer,
            sa.ForeignKey("uc_inboxes.id", ondelete="CASCADE"),
            nullable=False,
            index=True,
        )
    )
