from datetime import datetime

from sqlmodel import SQLModel

from src.db.models.notification import NotificationPriority, NotificationType


class NotificationRead(SQLModel):
    id: int
    user_id: int
    client_id: int | None = None
    type: NotificationType
    title: str
    message: str
    priority: NotificationPriority
    is_read: bool
    action_url: str | None = None
    entity_type: str | None = None
    entity_id: int | None = None
    entity_name: str | None = None
    read_at: datetime | None = None
    created_at: datetime | None = None


class UnreadCountResponse(SQLModel):
    count: int


class BulkReadResponse(SQLModel):
    """Response for bulk mark-as-read operation."""

    updated: int
