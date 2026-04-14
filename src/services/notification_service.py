"""
Notification service — creates in-app notifications for client users.

Notifications are delivered to all users who are members of the relevant client
(via UserClientMembership), plus any admin/super_admin users.
"""

import structlog
from fleetmule_core.models.client import UserClientMembership
from fleetmule_core.models.notification import (
    NotificationPriority,
    NotificationType,
    UserNotification,
)
from fleetmule_core.models.user import User, UserRole
from sqlalchemy.ext.asyncio import AsyncSession
from sqlmodel import select

logger = structlog.get_logger()

ADMIN_ROLES = {UserRole.admin.value, UserRole.super_admin.value}


async def notify_client_users(
    client_id: int,
    type: NotificationType,
    title: str,
    message: str,
    db: AsyncSession,
    priority: NotificationPriority = NotificationPriority.normal,
    action_url: str | None = None,
    entity_type: str | None = None,
    entity_id: int | None = None,
    entity_name: str | None = None,
    exclude_user_id: int | None = None,
) -> list[UserNotification]:
    """Create a notification for every user who has access to the given client.

    This includes:
      - Users with a UserClientMembership row for the client
      - Admin / super_admin users (they have implicit access to all clients)
    """
    # 1. Gather user IDs from memberships
    result = await db.execute(
        select(UserClientMembership.user_id).where(
            UserClientMembership.client_id == client_id
        )
    )
    member_user_ids = set(result.scalars().all())

    # 2. Gather admin user IDs
    result = await db.execute(
        select(User.id).where(
            User.role.in_([UserRole.admin, UserRole.super_admin]),
            User.is_active == True,  # noqa: E712
        )
    )
    admin_user_ids = set(result.scalars().all())

    # 3. Union and exclude
    all_user_ids = member_user_ids | admin_user_ids
    if exclude_user_id is not None:
        all_user_ids.discard(exclude_user_id)

    if not all_user_ids:
        return []

    # 4. Bulk-create notifications
    notifications = []
    for user_id in all_user_ids:
        notification = UserNotification(
            user_id=user_id,
            client_id=client_id,
            type=type,
            title=title,
            message=message,
            priority=priority,
            action_url=action_url,
            entity_type=entity_type,
            entity_id=entity_id,
            entity_name=entity_name,
        )
        db.add(notification)
        notifications.append(notification)

    await db.commit()
    for n in notifications:
        await db.refresh(n)

    logger.info(
        "notifications_created",
        client_id=client_id,
        type=type.value,
        count=len(notifications),
    )
    return notifications


async def notify_application_completed(
    client_id: int,
    candidate_id: int,
    candidate_name: str,
    db: AsyncSession,
) -> list[UserNotification]:
    """Notify client users that a driver application was submitted."""
    return await notify_client_users(
        client_id=client_id,
        type=NotificationType.application_completed,
        title="Application Submitted",
        message=f"{candidate_name} has submitted their driver application.",
        db=db,
        priority=NotificationPriority.normal,
        action_url=f"/clients/{client_id}/hiring/candidates/{candidate_id}",
        entity_type="driver",
        entity_id=candidate_id,
        entity_name=candidate_name,
    )


async def notify_screening_complete(
    client_id: int,
    candidate_id: int,
    candidate_name: str,
    screening_type: str,
    passed: bool,
    db: AsyncSession,
) -> list[UserNotification]:
    """Notify client users that a screening (background/MVR) has completed."""
    status_text = "passed" if passed else "flagged"
    return await notify_client_users(
        client_id=client_id,
        type=NotificationType.screening_complete,
        title=f"{screening_type} Complete",
        message=f"{candidate_name} {screening_type} result: {status_text}.",
        db=db,
        priority=NotificationPriority.high
        if not passed
        else NotificationPriority.normal,
        action_url=f"/clients/{client_id}/hiring/candidates/{candidate_id}",
        entity_type="driver",
        entity_id=candidate_id,
        entity_name=candidate_name,
    )


async def notify_candidate_flagged(
    client_id: int,
    candidate_id: int,
    candidate_name: str,
    reason: str,
    db: AsyncSession,
) -> list[UserNotification]:
    """Notify client users that a candidate was flagged."""
    return await notify_client_users(
        client_id=client_id,
        type=NotificationType.candidate_flagged,
        title="Candidate Flagged",
        message=f"{candidate_name} has been flagged: {reason}",
        db=db,
        priority=NotificationPriority.high,
        action_url=f"/clients/{client_id}/hiring/candidates/{candidate_id}",
        entity_type="driver",
        entity_id=candidate_id,
        entity_name=candidate_name,
    )


async def notify_document_uploaded(
    client_id: int,
    entity_type: str,
    entity_id: int,
    entity_name: str,
    doc_name: str,
    db: AsyncSession,
) -> list[UserNotification]:
    """Notify client users that a document was uploaded."""
    return await notify_client_users(
        client_id=client_id,
        type=NotificationType.document_uploaded,
        title="Document Uploaded",
        message=f'"{doc_name}" uploaded for {entity_type} {entity_name}.',
        db=db,
        priority=NotificationPriority.low,
        action_url=f"/clients/{client_id}/documents",
        entity_type=entity_type,
        entity_id=entity_id,
        entity_name=entity_name,
    )
