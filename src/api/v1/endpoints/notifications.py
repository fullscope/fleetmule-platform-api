from datetime import UTC, datetime
from typing import Any

from fastapi import APIRouter, HTTPException, Query, status
from sqlmodel import func, select

from src.api.deps import AsyncSessionDep, CurrentUser
from src.db.models.notification import UserNotification
from src.schemas.notification import (
    BulkReadResponse,
    NotificationRead,
    UnreadCountResponse,
)

router = APIRouter()


@router.get("/", response_model=list[NotificationRead])
async def list_notifications(
    db: AsyncSessionDep,
    current_user: CurrentUser,
    is_read: bool | None = Query(default=None),
    limit: int = Query(default=50, le=100),
    offset: int = Query(default=0, ge=0),
) -> Any:
    """List notifications for the current user."""
    stmt = (
        select(UserNotification)
        .where(UserNotification.user_id == current_user.id)
        .order_by(UserNotification.created_at.desc())
        .offset(offset)
        .limit(limit)
    )

    if is_read is not None:
        stmt = stmt.where(UserNotification.is_read == is_read)

    result = await db.execute(stmt)
    return result.scalars().all()


@router.get("/unread-count", response_model=UnreadCountResponse)
async def get_unread_count(
    db: AsyncSessionDep,
    current_user: CurrentUser,
) -> Any:
    """Get unread notification count for the current user."""
    result = await db.execute(
        select(func.count(UserNotification.id)).where(
            UserNotification.user_id == current_user.id,
            UserNotification.is_read == False,  # noqa: E712
        )
    )
    count = result.scalar_one()
    return {"count": count}


@router.post("/{notification_id}/read", response_model=NotificationRead)
async def mark_as_read(
    db: AsyncSessionDep,
    current_user: CurrentUser,
    notification_id: int,
) -> Any:
    """Mark a single notification as read."""
    notification = await _get_user_notification(db, current_user.id, notification_id)
    if not notification.is_read:
        notification.is_read = True
        notification.read_at = datetime.now(UTC)
        await notification.save(db)
    return notification


@router.post(
    "/read-all", response_model=BulkReadResponse, status_code=status.HTTP_200_OK
)
async def mark_all_as_read(
    db: AsyncSessionDep,
    current_user: CurrentUser,
) -> Any:
    """Mark all notifications as read for the current user."""
    now = datetime.now(UTC)
    result = await db.execute(
        select(UserNotification).where(
            UserNotification.user_id == current_user.id,
            UserNotification.is_read == False,  # noqa: E712
        )
    )
    notifications = result.scalars().all()
    for n in notifications:
        n.is_read = True
        n.read_at = now
        db.add(n)

    await db.commit()
    return {"updated": len(notifications)}


@router.delete("/{notification_id}", status_code=status.HTTP_204_NO_CONTENT)
async def delete_notification(
    db: AsyncSessionDep,
    current_user: CurrentUser,
    notification_id: int,
) -> None:
    """Delete a notification."""
    notification = await _get_user_notification(db, current_user.id, notification_id)
    await notification.delete(db)


async def _get_user_notification(
    db: AsyncSessionDep,
    user_id: int,
    notification_id: int,
) -> UserNotification:
    """Fetch a notification ensuring it belongs to the given user."""
    notification = await UserNotification.find(db, notification_id)
    if notification is None or notification.user_id != user_id:
        raise HTTPException(
            status_code=status.HTTP_404_NOT_FOUND,
            detail="Notification not found",
        )
    return notification
