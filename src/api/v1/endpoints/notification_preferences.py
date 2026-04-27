from typing import Any

import structlog
from fastapi import APIRouter
from fleetmule_core.services.notification_preferences_service import (
    bulk_set_preferences,
    get_event_catalog,
    get_user_preferences,
)

from src.api.deps import AsyncSessionDep, CurrentUser
from src.schemas.notification import (
    NotificationEventCatalogItem,
    NotificationPreferencesUpdate,
)

logger = structlog.get_logger(__name__)

catalog_router = APIRouter()
preferences_router = APIRouter()


@catalog_router.get("", response_model=list[NotificationEventCatalogItem])
async def list_notification_events(
    current_user: CurrentUser,
) -> Any:
    """Return the static notification event catalog."""
    logger.debug("notification_events.list", user_id=current_user.id)
    return get_event_catalog()


@preferences_router.get("", response_model=dict[str, dict[str, bool]])
async def get_notification_preferences(
    db: AsyncSessionDep,
    current_user: CurrentUser,
) -> Any:
    """Return the current user's notification preferences."""
    logger.debug("notification_preferences.get", user_id=current_user.id)
    return await get_user_preferences(db, current_user.id)


@preferences_router.put("", response_model=dict[str, dict[str, bool]])
async def update_notification_preferences(
    *,
    db: AsyncSessionDep,
    current_user: CurrentUser,
    body: NotificationPreferencesUpdate,
) -> Any:
    """Bulk-update notification preferences for the current user."""
    logger.debug("notification_preferences.update", user_id=current_user.id)
    await bulk_set_preferences(db, current_user.id, body.preferences)
    await db.commit()
    return await get_user_preferences(db, current_user.id)
