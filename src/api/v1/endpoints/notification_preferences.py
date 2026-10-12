from typing import Any

import structlog
from fastapi import APIRouter
from fleetmule_core.services.inbox_channel_preferences_service import (
    get_inbox_channel_preferences,
    set_inbox_channel_preferences,
)
from fleetmule_core.services.notification_preferences_service import (
    bulk_set_preferences,
    get_event_catalog,
    get_user_preferences,
)

from src.api.agent_action import agent_action, agent_brief
from src.api.deps import AsyncSessionDep, CurrentUser
from src.schemas.notification import (
    InboxChannelNotifications,
    InboxChannelNotificationsUpdate,
    NotificationEventCatalogItem,
    NotificationPreferencesUpdate,
)

logger = structlog.get_logger(__name__)

catalog_router = APIRouter()
preferences_router = APIRouter()
inbox_channels_router = APIRouter()


@catalog_router.get(
    "",
    response_model=list[NotificationEventCatalogItem],
    operation_id="list_notification_events",
    openapi_extra=agent_brief(
        "Lists every notification event type with label, category, default channels and relevant roles. Your own settings per event: get_notification_preferences."
    ),
)
async def list_notification_events(
    current_user: CurrentUser,
) -> Any:
    """Return the static notification event catalog."""
    logger.debug("notification_events.list", user_id=current_user.id)
    return get_event_catalog()


@preferences_router.get(
    "",
    response_model=dict[str, dict[str, bool]],
    operation_id="get_notification_preferences",
    openapi_extra=agent_brief(
        "Returns your own notification preference: per event, which channels (in_app, email, telegram) are on. Not carrier-wide. Events: list_notification_events."
    ),
)
async def get_notification_preferences(
    db: AsyncSessionDep,
    current_user: CurrentUser,
) -> Any:
    """Return the current user's notification preferences."""
    logger.debug("notification_preferences.get", user_id=current_user.id)
    return await get_user_preferences(db, current_user.id)


@preferences_router.put(
    "",
    response_model=dict[str, dict[str, bool]],
    operation_id="update_notification_preferences",
    openapi_extra=agent_action(
        "update_settings",
        brief="Changes your own notification preference only (not carrier-wide): channels on or off per event. Unknown keys are rejected. Send the opposite to undo.",
        params={
            "preferences": 'Map of event type to channel switches, e.g. {"task_assigned": {"email": false, "telegram": true}}. Event keys come from list_notification_events; channels are in_app, email and telegram; true = notify me.'
        },
    ),
)
async def update_notification_preferences(
    *,
    db: AsyncSessionDep,
    current_user: CurrentUser,
    body: NotificationPreferencesUpdate,
) -> Any:
    """Bulk-update notification preferences for the current user. Event and
    channel keys must be ones list_notification_events or
    get_notification_preferences returned; an unrecognised key is rejected
    with a 422 naming it, and nothing in the request is written.

    The lead paragraph above is what the generated manifest publishes as this
    tool's summary, so the key constraint is stated there rather than here —
    a caller reading only the summary is the caller that would guess a key.
    See ``NotificationPreferencesUpdate`` for why guessing has to be an error.
    """
    logger.debug("notification_preferences.update", user_id=current_user.id)
    await bulk_set_preferences(db, current_user.id, body.preferences)
    await db.commit()
    return await get_user_preferences(db, current_user.id)


@inbox_channels_router.get(
    "",
    response_model=InboxChannelNotifications,
    operation_id="get_inbox_channel_notifications",
    openapi_extra=agent_brief(
        "Returns your own Inbox alert switches for email, telegram and phone (SMS and calls): true = you are notified, false = muted. Your preference only."
    ),
)
async def get_inbox_channel_notifications(
    db: AsyncSessionDep,
    current_user: CurrentUser,
) -> Any:
    """Return the current user's UnifiedInbox per-channel mute settings."""
    logger.debug("inbox_channel_notifications.get", user_id=current_user.id)
    return await get_inbox_channel_preferences(db, current_user.id)


@inbox_channels_router.put(
    "",
    response_model=InboxChannelNotifications,
    operation_id="update_inbox_channel_notifications",
    openapi_extra=agent_action(
        "update_settings",
        brief="Mutes or unmutes your own Inbox alerts per channel (email, telegram, phone); unsent channels keep their value. Your preference only; send the opposite to undo.",
        params={
            "email": "true = notify me of new inbox email messages, false = mute them.",
            "telegram": "true = notify me of new inbox Telegram messages, false = mute them.",
            "phone": "true = notify me of inbox SMS messages and incoming calls, false = mute both.",
        },
    ),
)
async def update_inbox_channel_notifications(
    *,
    db: AsyncSessionDep,
    current_user: CurrentUser,
    body: InboxChannelNotificationsUpdate,
) -> Any:
    """Update the current user's UnifiedInbox per-channel mute settings."""
    logger.debug("inbox_channel_notifications.update", user_id=current_user.id)
    prefs = await set_inbox_channel_preferences(
        db,
        current_user.id,
        body.model_dump(exclude_unset=True),
    )
    await db.commit()
    return prefs
