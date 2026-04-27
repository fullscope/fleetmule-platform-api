from datetime import datetime

from fleetmule_core.models.notification import NotificationPriority, NotificationType
from pydantic import ConfigDict
from sqlmodel import SQLModel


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


class NotificationEventCatalogItem(SQLModel):
    """A single event type in the notification catalog."""

    event_type: str
    label: str
    description: str
    category: str
    default_channels: list[str]


class NotificationPreferencesUpdate(SQLModel):
    """Bulk-update notification preferences."""

    model_config = ConfigDict(extra="ignore")

    preferences: dict[str, dict[str, bool]]
