from datetime import datetime

import sqlalchemy as sa
from sqlmodel import Column, Field, SQLModel

from .base import CRUDMixin, TimestampMixin
from .enums import CIEnum


class NotificationType(CIEnum):
    application_completed = "application_completed"
    screening_complete = "screening_complete"
    candidate_flagged = "candidate_flagged"
    document_uploaded = "document_uploaded"
    contract_signed = "contract_signed"
    system = "system"


class NotificationPriority(CIEnum):
    low = "low"
    normal = "normal"
    high = "high"
    urgent = "urgent"


class UserNotificationBase(SQLModel):
    user_id: int = Field(
        sa_column=Column(
            sa.Integer,
            sa.ForeignKey("users.id", ondelete="CASCADE"),
            nullable=False,
            index=True,
        ),
    )
    client_id: int | None = Field(
        default=None,
        sa_column=Column(
            sa.Integer,
            sa.ForeignKey("clients.id", ondelete="CASCADE"),
            nullable=True,
            index=True,
        ),
    )
    type: NotificationType = Field(nullable=False)
    title: str = Field(nullable=False, max_length=255)
    message: str = Field(nullable=False)
    priority: NotificationPriority = Field(default=NotificationPriority.normal)
    is_read: bool = Field(default=False, index=True)
    action_url: str | None = Field(default=None, max_length=500)
    entity_type: str | None = Field(default=None, max_length=50)
    entity_id: int | None = Field(default=None)
    entity_name: str | None = Field(default=None, max_length=255)
    read_at: datetime | None = Field(default=None, sa_type=sa.DateTime(timezone=True))


class UserNotification(
    UserNotificationBase, TimestampMixin, CRUDMixin, SQLModel, table=True
):
    __tablename__ = "user_notifications"

    id: int | None = Field(default=None, primary_key=True)
