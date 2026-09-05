from datetime import datetime
from difflib import get_close_matches

from fleetmule_core.models.notification import NotificationPriority, NotificationType
from fleetmule_core.models.notification_preferences import (
    NotificationChannel,
    NotificationEventType,
)
from pydantic import ConfigDict, Field, field_validator
from sqlmodel import SQLModel

_MAX_REPORTED_KEY_PROBLEMS = 5


def _did_you_mean(key: str, valid: set[str]) -> str:
    """Return a "; did you mean ..." suffix for *key*, or "" when nothing is close.

    The event catalog runs to a few dozen keys, so listing all of them in a
    validation error is worse than useless to the model that has to read it.
    A near-miss is the case worth spending words on.
    """
    matches = get_close_matches(key, sorted(valid), n=3, cutoff=0.6)
    return f" (did you mean {', '.join(repr(m) for m in matches)}?)" if matches else ""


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
    """Bulk-update notification preferences.

    Unknown event types and channels are rejected here rather than passed on.
    ``bulk_set_preferences`` (fleetmule-core v0.54.1) checks each key against
    ``NotificationEventType`` / ``NotificationChannel``, logs a warning and
    ``continue``s, then returns ``None`` — so an unrecognised key produces a
    200 carrying the *unchanged* preferences. The settings UI only ever sends
    keys it read back from the catalog and never sees that; Molly reaches this
    route as an agent tool with no such guarantee, and a near-miss key would
    read to her as a change successfully applied.

    The accepted set mirrors that function's own check exactly — the literal
    ``.value`` of each enum member, not the case-insensitive form ``CIEnum``
    would accept — because a key this schema lets through and core then skips
    is the same silent no-op wearing a 200.
    """

    model_config = ConfigDict(extra="ignore")

    preferences: dict[str, dict[str, bool]]

    @field_validator("preferences")
    @classmethod
    def _reject_keys_core_would_skip(
        cls, value: dict[str, dict[str, bool]]
    ) -> dict[str, dict[str, bool]]:
        valid_events = {event.value for event in NotificationEventType}
        valid_channels = {channel.value for channel in NotificationChannel}

        problems: list[str] = []
        for event_key, channel_map in value.items():
            if event_key not in valid_events:
                problems.append(
                    f"unknown event type {event_key!r}"
                    + _did_you_mean(event_key, valid_events)
                )
                continue
            problems.extend(
                f"unknown channel {channel_key!r} for event {event_key!r}"
                for channel_key in channel_map
                if channel_key not in valid_channels
            )

        if problems:
            # Capped: the payload is a map the caller controls, so a body of
            # nothing but bad keys would otherwise put one line per key into
            # the response and the request log. The first few are enough to
            # fix the call.
            shown = problems[:_MAX_REPORTED_KEY_PROBLEMS]
            overflow = len(problems) - len(shown)
            raise ValueError(
                "; ".join(shown)
                + (f" (and {overflow} more)" if overflow else "")
                + f". Valid channels: {sorted(valid_channels)}. "
                "GET /api/v1/notification-events lists every event type."
            )
        return value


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
