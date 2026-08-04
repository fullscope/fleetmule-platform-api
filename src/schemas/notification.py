from datetime import datetime

from fleetmule_core.models.notification import NotificationPriority, NotificationType
from pydantic import ConfigDict, Field, field_validator
from sqlmodel import SQLModel


class NotificationRead(SQLModel):
    id: int
    user_id: int
    client_id: int | None = None
    type: NotificationType = NotificationType.system
    title: str
    message: str
    priority: NotificationPriority = NotificationPriority.normal
    is_read: bool = False
    action_url: str | None = None
    entity_type: str | None = None
    entity_id: int | None = None
    entity_name: str | None = None
    read_at: datetime | None = None
    created_at: datetime | None = None
    carrier_name: str | None = None

    @field_validator("type", mode="before")
    @classmethod
    def _coerce_type(cls, v: NotificationType | str | None) -> NotificationType:
        # DB column is NOT NULL; coerce NULL on legacy rows to neutral "system" type.
        return NotificationType.system if v is None else v

    @field_validator("priority", mode="before")
    @classmethod
    def _coerce_priority(
        cls, v: NotificationPriority | str | None
    ) -> NotificationPriority:
        # DB column has server default "normal"; coerce NULL legacy rows.
        return NotificationPriority.normal if v is None else v

    @field_validator("is_read", mode="before")
    @classmethod
    def _coerce_is_read(cls, v: bool | None) -> bool:
        # DB column has server default False; coerce NULL legacy rows.
        return False if v is None else v


class UnreadCountResponse(SQLModel):
    count: int


class BulkReadResponse(SQLModel):
    """Response for bulk mark-as-read operation."""

    updated: int


class NotificationCalendarDay(SQLModel):
    """Aggregated notification data for a single calendar day.

    ``categories`` maps each category name to the number of notifications on
    that day belonging to that category.  Only categories with at least one
    notification are included (sparse representation).
    """

    date: str  # ISO date string, e.g. "2026-06-01"
    count: int
    has_unread: bool
    categories: dict[str, int] = Field(default_factory=dict)


class NotificationCategoryCount(SQLModel):
    """Notification counts for a single category."""

    category: str
    total: int
    unread: int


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


class InboxChannelNotifications(SQLModel):
    """Per-channel mute toggles for the UnifiedInbox.

    ``phone`` covers both SMS message toasts and incoming voice calls.
    """

    email: bool = True
    telegram: bool = True
    phone: bool = True


class InboxChannelNotificationsUpdate(SQLModel):
    """Partial update of the UnifiedInbox per-channel mute toggles.

    Omitted channels keep their current value.
    """

    model_config = ConfigDict(extra="ignore")

    email: bool | None = None
    telegram: bool | None = None
    phone: bool | None = None
