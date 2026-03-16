import sqlalchemy as sa
from sqlmodel import Column, Field, SQLModel

from .base import CRUDMixin, TimestampMixin


class BotAllowedGroup(TimestampMixin, CRUDMixin, SQLModel, table=True):
    __tablename__ = "bot_allowed_groups"
    __table_args__ = (
        sa.UniqueConstraint(
            "telegram_group_id", "client_id", name="uq_bot_group_client"
        ),
    )

    id: int | None = Field(default=None, primary_key=True)
    telegram_group_id: str = Field(max_length=50, index=True, nullable=False)
    telegram_group_title: str | None = Field(default=None, max_length=255)
    client_id: int = Field(
        sa_column=Column(
            sa.Integer,
            sa.ForeignKey("clients.id", ondelete="CASCADE"),
            nullable=False,
            index=True,
        )
    )
    added_by_user_id: int | None = Field(
        default=None,
        sa_column=Column(
            sa.Integer,
            sa.ForeignKey("users.id", ondelete="SET NULL"),
            nullable=True,
        ),
    )
    is_active: bool = Field(default=True)
