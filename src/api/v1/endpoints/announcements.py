"""Announcements endpoints — What's New feature.

Provides CRUD for platform announcements (admin-only for mutations) and
per-user view-tracking so the frontend can display an unread badge.
"""

import re
import uuid
from collections.abc import Sequence
from datetime import UTC, datetime
from typing import Any

import structlog
from fastapi import (
    APIRouter,
    Depends,
    File,
    HTTPException,
    Query,
    Request,
    UploadFile,
    status,
)
from fastapi.responses import RedirectResponse
from fleetmule_core.integrations.s3 import get_s3_service
from fleetmule_core.models.announcement import Announcement
from fleetmule_core.models.announcement_view import AnnouncementView
from fleetmule_core.models.user import SystemRoleEnum, User
from fleetmule_core.services import audit_service
from sqlalchemy import func, literal, or_
from sqlalchemy.dialects.postgresql import insert as pg_insert
from sqlalchemy.dialects.sqlite import insert as sqlite_insert
from sqlmodel import select

from src.api.deps import AsyncSessionDep, CurrentUser
from src.api.v1.pagination import FleetPage, paginate
from src.deps.rbac import require_system_permission
from src.schemas.announcement import (
    AnnouncementCreate,
    AnnouncementImageUploadResponse,
    AnnouncementRead,
    AnnouncementUnreadCountResponse,
    AnnouncementUpdate,
)
from src.settings import get_settings

log = structlog.get_logger()

router = APIRouter()

# ---------------------------------------------------------------------------
# Announcement image upload/serve constants
# ---------------------------------------------------------------------------

# Content-Type → file extension. image/jpeg and image/jpg both map to "jpg"
# for a single canonical extension in the generated S3 key/filename.
_ANNOUNCEMENT_IMAGE_CONTENT_TYPES: dict[str, str] = {
    "image/png": "png",
    "image/jpeg": "jpg",
    "image/jpg": "jpg",
    "image/gif": "gif",
    "image/webp": "webp",
}
_MAX_ANNOUNCEMENT_IMAGE_SIZE = 10 * 1024 * 1024  # 10 MB
# Boundaries and part headers around the file in the request body; a few
# hundred bytes in practice.
_MULTIPART_ALLOWANCE = 64 * 1024
_ANNOUNCEMENT_IMAGE_S3_PREFIX = "announcements/images"
# Strict UUID4-shaped filename — prevents path traversal / access to
# arbitrary S3 keys via the public serve endpoint below.
_ANNOUNCEMENT_IMAGE_FILENAME_RE = re.compile(
    r"^[0-9a-f]{8}-[0-9a-f]{4}-[0-9a-f]{4}-[0-9a-f]{4}-[0-9a-f]{12}"
    r"\.(png|jpg|jpeg|gif|webp)\Z"  # \Z (not $) — $ also matches before a trailing \n
)

# ---------------------------------------------------------------------------
# Helpers
# ---------------------------------------------------------------------------


def _published_before_account(user: User) -> Any:
    """SQL expression: announcement predates the user's account.

    Announcements published (or, if never published, created) before the
    user's account existed are treated as already viewed — a brand-new user
    must not be greeted with the entire historical back catalog in the
    "What's new" auto-popup / unread badge. They stay browsable in the list.
    """
    return (
        func.coalesce(Announcement.published_at, Announcement.created_at)
        < user.created_at
    )


def _is_viewed_expr(user: User) -> Any:
    """Boolean SQL expression: the user has viewed the announcement.

    True when an ``announcement_views`` row exists OR the announcement
    predates the user's account (see ``_published_before_account``).
    """
    has_view_row = (
        select(literal(True))
        .where(
            AnnouncementView.announcement_id == Announcement.id,
            AnnouncementView.user_id == user.id,
        )
        .correlate(Announcement)
        .exists()
    )
    return or_(has_view_row, _published_before_account(user))


async def _record_views(
    db: AsyncSessionDep,
    user_id: int,
    announcement_ids: Sequence[int],
) -> None:
    """Record a view of each announcement, skipping any the user already has.

    ``ON CONFLICT DO NOTHING`` on ``uq_announcement_views_announcement_user``
    turns a view recorded concurrently (another tab, a single view racing
    "view all") into a skipped row rather than a failure of the whole batch.
    """
    if not announcement_ids:
        return
    now = datetime.now(UTC)
    insert = pg_insert if db.get_bind().dialect.name == "postgresql" else sqlite_insert
    stmt = (
        insert(AnnouncementView)
        .values(
            [
                {
                    "announcement_id": announcement_id,
                    "user_id": user_id,
                    "viewed_at": now,
                    "created_at": now,
                }
                for announcement_id in announcement_ids
            ]
        )
        .on_conflict_do_nothing(index_elements=["announcement_id", "user_id"])
    )
    await db.execute(stmt)
    await db.commit()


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
    user: User,
) -> AnnouncementRead:
    """Construct an AnnouncementRead with the is_viewed flag resolved.

    NOTE: This fires a separate COUNT query per call — use only for
    single-item endpoints (get, update). For list endpoints, use the
    correlated EXISTS subquery in list_announcements instead.
    """
    view_result = await db.execute(
        select(func.count(AnnouncementView.id)).where(
            AnnouncementView.announcement_id == announcement.id,
            AnnouncementView.user_id == user.id,
        )
    )
    published_ts = announcement.published_at or announcement.created_at
    predates_account = (
        published_ts is not None
        and user.created_at is not None
        and published_ts < user.created_at
    )
    is_viewed = view_result.scalar_one() > 0 or predates_account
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

    viewed_expr = _is_viewed_expr(current_user)
    stmt = select(Announcement, viewed_expr.label("is_viewed"))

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
            # Announcements that predate the account are never "unread".
            ~_published_before_account(current_user),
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

    return await _build_announcement_read(db, announcement, current_user)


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

    # published_at is the first publish, never moved by an unpublish and
    # republish: the new-account cutoff and the list order key on it, so
    # resetting it would re-surface old news as unread and float it to the top.
    if updates.get("is_published") is True and announcement.published_at is None:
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

    return await _build_announcement_read(db, announcement, current_user)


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


@router.post(
    "/image",
    response_model=AnnouncementImageUploadResponse,
    status_code=status.HTTP_201_CREATED,
    dependencies=[Depends(require_system_permission("system.announcements.create"))],
)
async def upload_announcement_image(
    request: Request,
    current_user: CurrentUser,
    file: UploadFile = File(...),
) -> Any:
    """Upload an image to embed in announcement markdown content.

    Requires ``system.announcements.create``. The image is stored in the
    private S3 bucket under ``announcements/images/{uuid}.{ext}``; the
    ``url`` returned here does NOT point at S3 directly (the underlying
    presigned GET URLs are short-lived) but at the stable, public ``GET
    /api/v1/announcements/image/{filename}`` redirect endpoint below, which
    regenerates a fresh presigned URL on every request. Embed the returned
    ``url`` directly in announcement content — it will keep working
    indefinitely.
    """
    content_type = (file.content_type or "").lower()
    ext = _ANNOUNCEMENT_IMAGE_CONTENT_TYPES.get(content_type)
    if ext is None:
        raise HTTPException(
            status_code=status.HTTP_400_BAD_REQUEST,
            detail=(
                "Unsupported image type "
                f"'{file.content_type}'. Allowed types: "
                + ", ".join(sorted(set(_ANNOUNCEMENT_IMAGE_CONTENT_TYPES)))
            ),
        )

    # Content-Length measures the whole multipart body, so the early refusal
    # allows for the envelope around a file at the cap; the file bytes are
    # the authoritative check, read no further than one byte past the cap.
    declared_size = request.headers.get("content-length")
    if declared_size and declared_size.isdigit():
        if int(declared_size) > _MAX_ANNOUNCEMENT_IMAGE_SIZE + _MULTIPART_ALLOWANCE:
            raise HTTPException(
                status_code=status.HTTP_400_BAD_REQUEST,
                detail=(
                    "Image exceeds maximum allowed size of "
                    f"{_MAX_ANNOUNCEMENT_IMAGE_SIZE // (1024 * 1024)}MB"
                ),
            )

    file_content = await file.read(_MAX_ANNOUNCEMENT_IMAGE_SIZE + 1)
    if len(file_content) > _MAX_ANNOUNCEMENT_IMAGE_SIZE:
        raise HTTPException(
            status_code=status.HTTP_400_BAD_REQUEST,
            detail=(
                "Image exceeds maximum allowed size of "
                f"{_MAX_ANNOUNCEMENT_IMAGE_SIZE // (1024 * 1024)}MB"
            ),
        )

    filename = f"{uuid.uuid4()}.{ext}"
    s3_key = f"{_ANNOUNCEMENT_IMAGE_S3_PREFIX}/{filename}"

    s3_service = get_s3_service()
    success = s3_service.upload_file(
        file_content=file_content,
        object_name=s3_key,
        content_type=content_type,
    )
    if not success:
        raise HTTPException(
            status_code=status.HTTP_500_INTERNAL_SERVER_ERROR,
            detail="Failed to upload image to storage",
        )

    # Prefer the configured public API base URL (used elsewhere for
    # webhook registration) so the returned link is correct behind
    # load balancers/tunnels even when Host-header forwarding is imperfect.
    # Fall back to the request's own base_url — ProxyHeadersMiddleware is in
    # the stack, so this reflects the public-facing scheme/host in
    # production even though the app itself sits behind a proxy.
    settings = get_settings()
    public_base = (settings.API_BASE_URL or "").rstrip("/") or str(
        request.base_url
    ).rstrip("/")
    url = f"{public_base}/api/v1/announcements/image/{filename}"

    log.info(
        "announcement_image_uploaded",
        user_id=current_user.id,
        s3_key=s3_key,
    )

    return {"url": url, "filename": filename}


@router.get("/image/{filename}")
async def serve_announcement_image(filename: str) -> RedirectResponse:
    """Serve an announcement image by redirecting to a freshly-generated
    presigned S3 URL.

    NO AUTH by design: announcement images are non-sensitive platform-wide
    content — announcements are shown to every authenticated user, and this
    endpoint must be reachable from a plain ``<img src="...">`` tag, which
    cannot attach an Authorization header. The bucket itself stays fully
    private; only this server-side redirect ever mints a (short-lived)
    presigned URL for a given key, and the ``filename`` is validated against
    the UUID-based naming scheme from the upload endpoint above, so no
    arbitrary S3 key can be requested through this route.
    """
    if not _ANNOUNCEMENT_IMAGE_FILENAME_RE.match(filename):
        raise HTTPException(
            status_code=status.HTTP_404_NOT_FOUND, detail="Image not found"
        )

    s3_key = f"{_ANNOUNCEMENT_IMAGE_S3_PREFIX}/{filename}"
    s3_service = get_s3_service()

    if not s3_service.object_exists(s3_key):
        raise HTTPException(
            status_code=status.HTTP_404_NOT_FOUND, detail="Image not found"
        )

    presigned_url = s3_service.get_presigned_download_url(
        s3_key,
        expiration=3600,
        disposition="inline",
    )
    if not presigned_url:
        raise HTTPException(
            status_code=status.HTTP_404_NOT_FOUND, detail="Image not found"
        )

    response = RedirectResponse(url=presigned_url, status_code=status.HTTP_302_FOUND)
    response.headers["Cache-Control"] = "public, max-age=300"
    return response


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
    await _record_views(db, current_user.id, [announcement_id])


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
    await _record_views(db, current_user.id, result.scalars().all())
