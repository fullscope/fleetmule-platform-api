import sqlalchemy as sa
from sqlalchemy import Column
from sqlmodel import Field, SQLModel

from src.db.models.base import CRUDMixin, TimestampMixin


class ChannelTwilioSms(TimestampMixin, CRUDMixin, SQLModel, table=True):
    __tablename__ = "uc_channel_twilio_sms"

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
