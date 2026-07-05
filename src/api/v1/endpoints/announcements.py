"""Announcements endpoints — What's New feature.

Provides CRUD for platform announcements (admin-only for mutations) and
per-user view-tracking so the frontend can display an unread badge.
"""

from datetime import UTC, datetime
from typing import Any

import structlog
from fastapi import APIRouter, Depends, HTTPException, Query, status
from fleetmule_core.models.announcement import Announcement
from fleetmule_core.models.announcement_view import AnnouncementView
from fleetmule_core.models.user import SystemRoleEnum
from fleetmule_core.services import audit_service
from sqlalchemy import func, literal
from sqlalchemy.exc import IntegrityError
from sqlmodel import select

from src.api.deps import AsyncSessionDep, CurrentUser
from src.api.v1.pagination import FleetPage, paginate
from src.deps.rbac import require_system_permission
from src.schemas.announcement import (
    AnnouncementCreate,
    AnnouncementRead,
    AnnouncementUnreadCountResponse,
    AnnouncementUpdate,
)

log = structlog.get_logger()

router = APIRouter()

# ---------------------------------------------------------------------------
# Helpers
# ---------------------------------------------------------------------------


def _is_viewed_subquery(user_id: int) -> Any:
    """Return a correlated EXISTS subquery for whether the current user viewed an announcement."""
    return (
        select(literal(True))
        .where(
            AnnouncementView.announcement_id == Announcement.id,
            AnnouncementView.user_id == user_id,
        )
        .correlate(Announcement)
        .exists()
    )


async def _get_announcement_or_404(
    db: AsyncSessionDep,
    announcement_id: int,
) -> Announcement:
    announcement = await Announcement.find(db, announcement_id)
    if announcement is None:
        raise HTTPException(
            status_code=status.HTTP_404_NOT_FOUND,
            detail="Announcement not found",
        )
    return announcement


async def _build_announcement_read(
    db: AsyncSessionDep,
    announcement: Announcement,
    user_id: int,
) -> AnnouncementRead:
    """Construct an AnnouncementRead with the is_viewed flag resolved.

    NOTE: This fires a separate COUNT query per call — use only for
    single-item endpoints (get, update). For list endpoints, use the
    correlated EXISTS subquery in list_announcements instead.
    """
    view_result = await db.execute(
        select(func.count(AnnouncementView.id)).where(
            AnnouncementView.announcement_id == announcement.id,
            AnnouncementView.user_id == user_id,
        )
    )
    is_viewed = view_result.scalar_one() > 0
    return AnnouncementRead(
        id=announcement.id,
        title=announcement.title,
        content=announcement.content,
        is_published=announcement.is_published,
        published_at=announcement.published_at,
        created_by_id=announcement.created_by_id,
        created_at=announcement.created_at,
        updated_at=announcement.updated_at,
        is_viewed=is_viewed,
    )


# ---------------------------------------------------------------------------
# Endpoints
# ---------------------------------------------------------------------------


@router.get("/", response_model=FleetPage[AnnouncementRead])
async def list_announcements(
    db: AsyncSessionDep,
    current_user: CurrentUser,
    include_drafts: bool = Query(default=False),
) -> Any:
    """List announcements.

    All authenticated users see published announcements ordered by
    ``published_at`` DESC.  Users with admin roles may additionally pass
    ``?include_drafts=true`` to include unpublished announcements.
    """
    can_manage = current_user.role in (
        SystemRoleEnum.super_admin,
        SystemRoleEnum.admin,
    )

    viewed_subq = _is_viewed_subquery(current_user.id)
    stmt = select(Announcement, viewed_subq.label("is_viewed"))

    if not (can_manage and include_drafts):
        stmt = stmt.where(Announcement.is_published == True)  # noqa: E712

    stmt = stmt.order_by(
        Announcement.published_at.desc().nulls_last(),
        Announcement.created_at.desc(),
    )

    async def transform(rows: list) -> list:
        return [
            AnnouncementRead(
                id=row[0].id,
                title=row[0].title,
                content=row[0].content,
                is_published=row[0].is_published,
                published_at=row[0].published_at,
                created_by_id=row[0].created_by_id,
                created_at=row[0].created_at,
                updated_at=row[0].updated_at,
                is_viewed=bool(row[1]),
            )
            for row in rows
        ]

    return await paginate(db, stmt, transformer=transform)


@router.get("/unread-count", response_model=AnnouncementUnreadCountResponse)
async def get_unread_count(
    db: AsyncSessionDep,
    current_user: CurrentUser,
) -> Any:
    """Return the number of published announcements the user has not viewed."""
    viewed_ids_subq = select(AnnouncementView.announcement_id).where(
        AnnouncementView.user_id == current_user.id
    )

    result = await db.execute(
        select(func.count(Announcement.id)).where(
            Announcement.is_published == True,  # noqa: E712
            Announcement.id.not_in(viewed_ids_subq),
        )
    )
    count = result.scalar_one()
    return {"count": count}


@router.get("/{announcement_id}", response_model=AnnouncementRead)
async def get_announcement(
    db: AsyncSessionDep,
    current_user: CurrentUser,
    announcement_id: int,
) -> Any:
    """Get a single announcement by ID."""
    announcement = await _get_announcement_or_404(db, announcement_id)

    # Non-admins cannot view drafts
    if not announcement.is_published and current_user.role not in (
        SystemRoleEnum.super_admin,
        SystemRoleEnum.admin,
    ):
        raise HTTPException(
            status_code=status.HTTP_404_NOT_FOUND,
            detail="Announcement not found",
        )

    return await _build_announcement_read(db, announcement, current_user.id)


@router.post(
    "/",
    response_model=AnnouncementRead,
    status_code=status.HTTP_201_CREATED,
    dependencies=[Depends(require_system_permission("system.announcements.create"))],
)
async def create_announcement(
    db: AsyncSessionDep,
    current_user: CurrentUser,
    body: AnnouncementCreate,
) -> Any:
    """Create a new announcement. Requires ``system.announcements.create``."""
    published_at = datetime.now(UTC) if body.is_published else None
    announcement = Announcement(
        title=body.title,
        content=body.content,
        is_published=body.is_published,
        published_at=published_at,
        created_by_id=current_user.id,
    )
    await announcement.save(db)

    await audit_service.record(
        db,
        actor=current_user,
        action="announcement.created",
        target_type="announcement",
        target_id=announcement.id,
        metadata={
            "title": announcement.title,
            "is_published": announcement.is_published,
        },
    )

    return AnnouncementRead(
        id=announcement.id,
        title=announcement.title,
        content=announcement.content,
        is_published=announcement.is_published,
        published_at=announcement.published_at,
        created_by_id=announcement.created_by_id,
        created_at=announcement.created_at,
        updated_at=announcement.updated_at,
        is_viewed=False,
    )


@router.patch(
    "/{announcement_id}",
    response_model=AnnouncementRead,
    dependencies=[Depends(require_system_permission("system.announcements.edit"))],
)
async def update_announcement(
    db: AsyncSessionDep,
    current_user: CurrentUser,
    announcement_id: int,
    body: AnnouncementUpdate,
) -> Any:
    """Partially update an announcement. Requires ``system.announcements.edit``."""
    announcement = await _get_announcement_or_404(db, announcement_id)

    updates = body.model_dump(exclude_unset=True)

    # Auto-set published_at when transitioning from unpublished to published
    if updates.get("is_published") is True and not announcement.is_published:
        updates["published_at"] = datetime.now(UTC)

    for field, value in updates.items():
        setattr(announcement, field, value)

    await announcement.save(db)

    await audit_service.record(
        db,
        actor=current_user,
        action="announcement.updated",
        target_type="announcement",
        target_id=announcement.id,
        metadata={
            "title": announcement.title,
            "updated_fields": sorted(updates.keys()),
        },
    )

    return await _build_announcement_read(db, announcement, current_user.id)


@router.delete(
    "/{announcement_id}",
    status_code=status.HTTP_204_NO_CONTENT,
    dependencies=[Depends(require_system_permission("system.announcements.delete"))],
)
async def delete_announcement(
    db: AsyncSessionDep,
    current_user: CurrentUser,
    announcement_id: int,
) -> None:
    """Hard-delete an announcement. Requires ``system.announcements.delete``."""
    announcement = await _get_announcement_or_404(db, announcement_id)
    title = announcement.title
    was_published = announcement.is_published
    await announcement.delete(db)

    await audit_service.record(
        db,
        actor=current_user,
        action="announcement.deleted",
        target_type="announcement",
        target_id=announcement_id,
        metadata={"title": title, "was_published": was_published},
    )


@router.post("/{announcement_id}/view", status_code=status.HTTP_204_NO_CONTENT)
async def mark_as_viewed(
    db: AsyncSessionDep,
    current_user: CurrentUser,
    announcement_id: int,
) -> None:
    """Mark a single announcement as viewed by the current user (idempotent).

    Tolerant of publish state: recording a view is harmless and never exposes
    content, so we accept it even if the announcement was just unpublished
    (e.g. an admin retracts it while a user still has the popup open and then
    dismisses it). We only 404 when the announcement does not exist at all.
    Draft *content* remains protected by the get/list endpoints.
    """
    await _get_announcement_or_404(db, announcement_id)

    # Check-then-insert to handle the unique constraint idempotently.
    # The try/except on IntegrityError guards against a TOCTOU race where two
    # concurrent requests both pass the existence check and then both attempt
    # the INSERT — the second one will hit the unique constraint.
    existing = await db.execute(
        select(AnnouncementView.id).where(
            AnnouncementView.announcement_id == announcement_id,
            AnnouncementView.user_id == current_user.id,
        )
    )
    if existing.scalar_one_or_none() is None:
        try:
            db.add(
                AnnouncementView(
                    announcement_id=announcement_id,
                    user_id=current_user.id,
                    viewed_at=datetime.now(UTC),
                )
            )
            await db.commit()
        except IntegrityError:
            await db.rollback()


@router.post("/view-all", status_code=status.HTTP_204_NO_CONTENT)
async def mark_all_as_viewed(
    db: AsyncSessionDep,
    current_user: CurrentUser,
) -> None:
    """Mark all published announcements as viewed by the current user."""
    already_viewed_ids = select(AnnouncementView.announcement_id).where(
        AnnouncementView.user_id == current_user.id
    )

    result = await db.execute(
        select(Announcement.id).where(
            Announcement.is_published == True,  # noqa: E712
            Announcement.id.not_in(already_viewed_ids),
        )
    )
    unviewed_ids = result.scalars().all()

    now = datetime.now(UTC)
    for ann_id in unviewed_ids:
        view = AnnouncementView(
            announcement_id=ann_id,
            user_id=current_user.id,
            viewed_at=now,
        )
        db.add(view)

    try:
        await db.commit()
    except IntegrityError:
        await db.rollback()
