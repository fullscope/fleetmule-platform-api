import calendar
from datetime import UTC, datetime, timedelta
from typing import Any
from zoneinfo import ZoneInfo, ZoneInfoNotFoundError

import sqlalchemy as sa
from fastapi import APIRouter, Depends, HTTPException, Query, status
from fleetmule_core.models.carrier import Carrier as Client
from fleetmule_core.models.notification import (
    NotificationType,
    UserNotification,
    in_app_visible,
)
from fleetmule_core.models.notification_preferences import EVENT_CATALOG
from sqlmodel import func, select

from src.api.agent_action import agent_action, agent_brief
from src.api.deps import AsyncSessionDep, CarrierScope, CurrentUser
from src.api.v1.pagination import FleetPage, SortParams, apply_sorting, paginate
from src.schemas.notification import (
    BulkReadResponse,
    NotificationCalendarDay,
    NotificationCategoryCount,
    NotificationRead,
    UnreadCountResponse,
)

router = APIRouter()

# ---------------------------------------------------------------------------
# Category → NotificationType mapping
# ---------------------------------------------------------------------------

# The page's category names predate the preference catalog's; the web's tabs
# and the agent briefs use them, so the catalog names that differ are
# translated rather than adopted.
_PAGE_CATEGORY_FOR_CATALOG: dict[str, str] = {
    "fleet": "monitoring",
    "esign": "documents",
}

# Types the catalog does not list (it holds only the events a user can set
# preferences for), and the one event filed differently on this page: an
# expiring document is what the Compliance tab exists to show.
_PAGE_CATEGORY_OVERRIDES: dict[NotificationType, str] = {
    NotificationType.document_expiring_soon: "compliance",
    NotificationType.application_completed: "hiring",
    NotificationType.screening_complete: "hiring",
    NotificationType.contract_signed: "documents",
    NotificationType.permit_fetch_completed: "monitoring",
    NotificationType.system: "system",
}


def _build_category_map() -> dict[str, list[NotificationType]]:
    """Group every notification type under the page category it is counted in.

    Derived from fleetmule-core's ``EVENT_CATALOG`` so an event added there is
    counted without an edit here. A type left out of every category drops out
    of the per-category counts and tabs while the bell still counts it.
    """
    mapping: dict[str, list[NotificationType]] = {}
    for event, config in EVENT_CATALOG.items():
        try:
            notif_type = NotificationType(event.value)
        except ValueError:
            continue  # never stored as a notification, so nothing to count
        if notif_type in _PAGE_CATEGORY_OVERRIDES:
            continue
        category = _PAGE_CATEGORY_FOR_CATALOG.get(config.category, config.category)
        mapping.setdefault(category, []).append(notif_type)
    for notif_type, category in _PAGE_CATEGORY_OVERRIDES.items():
        mapping.setdefault(category, []).append(notif_type)
    return mapping


NOTIFICATION_CATEGORY_MAP: dict[str, list[NotificationType]] = _build_category_map()

# Allowed category values (for query param validation)
_VALID_CATEGORIES = set(NOTIFICATION_CATEGORY_MAP.keys())
_CATEGORY_PARAM_DESCRIPTION = "Filter by category, one of: " + ", ".join(
    sorted(_VALID_CATEGORIES)
)


def _category_filter(category: str) -> "sa.ColumnElement[bool]":
    """Restrict to one page category, or 400 when there is no such category."""
    if category not in _VALID_CATEGORIES:
        raise HTTPException(
            status_code=status.HTTP_400_BAD_REQUEST,
            detail=f"Invalid category '{category}'. Valid values: {sorted(_VALID_CATEGORIES)}",
        )
    return UserNotification.type.in_(NOTIFICATION_CATEGORY_MAP[category])


def _visible_notifications_filter(carrier_ids: list[int]) -> "sa.ColumnElement[bool]":
    """Build the visibility predicate shared by all notification endpoints.

    Two independent reasons a row is not the caller's to see.

    **Carrier access.** A row qualifies only when either ``client_id IS NULL``
    (platform/global notifications) or ``client_id`` is in the caller's current
    accessible carrier-id set, resolved from explicit ``user_carrier_roles``
    membership (``get_carrier_ids`` / ``CarrierScope`` — the same canonical
    membership query used by every other carrier-scoped dependency). There is
    no admin bypass here: a notification for a carrier the caller no longer
    belongs to must never be returned, since its ``action_url`` would route to
    a carrier page the caller cannot open.

    **In-app suppression.** A keyed send writes a row for every recipient it
    reached, including one who turned in-app off for that type — that row is
    the ledger the dedup key matches on next run, and skipping it is what would
    let a rerun re-send the email. ``in_app_visible`` is fleetmule-core's own
    clause for excluding them, used here rather than spelled out so there is
    one definition. Without it, switching a notification type off does the
    opposite of what it says: the email stops and the bell entry appears
    anyway.
    """
    suppression = in_app_visible()
    if carrier_ids:
        return sa.and_(
            suppression,
            sa.or_(
                UserNotification.client_id.is_(None),
                UserNotification.client_id.in_(carrier_ids),
            ),
        )
    return sa.and_(suppression, UserNotification.client_id.is_(None))


async def _carrier_name_map(
    db: AsyncSessionDep, carrier_ids: set[int]
) -> dict[int, str]:
    """Resolve carrier_id -> name for the given ids, for display purposes.

    Callers only ever pass ids already confirmed visible via
    ``_visible_notifications_filter`` — i.e. non-deleted carriers the caller
    currently belongs to (``get_carrier_ids`` now excludes soft-deleted
    carriers) — so no additional ``deleted_at`` filter is needed here.
    """
    if not carrier_ids:
        return {}
    result = await db.execute(
        select(Client.id, Client.name).where(Client.id.in_(carrier_ids))
    )
    return dict(result.all())


def _to_notification_read(
    notification: UserNotification, name_map: dict[int, str]
) -> NotificationRead:
    data = notification.model_dump()
    data["carrier_name"] = (
        name_map.get(notification.client_id)
        if notification.client_id is not None
        else None
    )
    return NotificationRead(**data)


@router.get(
    "/",
    response_model=FleetPage[NotificationRead],
    operation_id="list_notifications",
    openapi_extra=agent_brief(
        "Lists the signed-in user's own in-app notifications (bell), newest first, across their carriers. Counts only: get_unread_count, get_category_counts.",
        params={
            "is_read": "true returns only read notifications, false only unread; omit for both.",
            "size": "Page size, 1-100 (default 50).",
        },
    ),
)
async def list_notifications(
    db: AsyncSessionDep,
    current_user: CurrentUser,
    carrier_ids: CarrierScope,
    sort: SortParams = Depends(),
    is_read: bool | None = Query(default=None),
    category: str | None = Query(default=None, description=_CATEGORY_PARAM_DESCRIPTION),
    date_from: datetime | None = Query(
        default=None, description="Filter notifications from this datetime (ISO 8601)"
    ),
    date_to: datetime | None = Query(
        default=None, description="Filter notifications up to this datetime (ISO 8601)"
    ),
) -> Any:
    """List notifications for the current user.

    Optional filters:
    - ``is_read``: filter by read/unread status
    - ``category``: a key of ``NOTIFICATION_CATEGORY_MAP``
    - ``date_from`` / ``date_to``: ISO 8601 datetime range

    Only notifications the caller can currently access are returned: global
    (``client_id IS NULL``) notifications plus notifications scoped to a
    carrier the caller currently holds ``user_carrier_roles`` membership in.
    """
    stmt = (
        select(UserNotification)
        .where(UserNotification.user_id == current_user.id)
        .where(_visible_notifications_filter(carrier_ids))
    )

    if is_read is not None:
        stmt = stmt.where(UserNotification.is_read == is_read)

    if category is not None:
        stmt = stmt.where(_category_filter(category))

    if date_from is not None:
        stmt = stmt.where(UserNotification.created_at >= date_from)

    if date_to is not None:
        stmt = stmt.where(UserNotification.created_at <= date_to)

    stmt = apply_sorting(
        stmt,
        sort,
        allowed_columns={"created_at": UserNotification.created_at},
        default_column=UserNotification.created_at,
    )

    page = await paginate(db, stmt)
    carrier_ids_present = {n.client_id for n in page.items if n.client_id is not None}
    name_map = await _carrier_name_map(db, carrier_ids_present)
    page.items = [_to_notification_read(n, name_map) for n in page.items]
    return page


@router.get(
    "/unread-count",
    response_model=UnreadCountResponse,
    operation_id="get_unread_count",
    openapi_extra=agent_brief(
        "Returns how many unread in-app notifications the signed-in user has across their carriers. For the notifications themselves use list_notifications."
    ),
)
async def get_unread_count(
    db: AsyncSessionDep,
    current_user: CurrentUser,
    carrier_ids: CarrierScope,
) -> Any:
    """Get unread notification count for the current user.

    Scoped to accessible notifications only (see ``_visible_notifications_filter``)
    so the badge count matches the list the user can actually see.
    """
    result = await db.execute(
        select(func.count(UserNotification.id)).where(
            UserNotification.user_id == current_user.id,
            UserNotification.is_read == False,  # noqa: E712
            _visible_notifications_filter(carrier_ids),
        )
    )
    count = result.scalar_one()
    return {"count": count}


@router.get(
    "/calendar",
    response_model=list[NotificationCalendarDay],
    operation_id="get_notification_calendar",
    openapi_extra=agent_brief(
        "Returns, for one month, which days had notifications for the signed-in user: count, any unread, and per-category counts. Not the items: list_notifications.",
        params={
            "tz": "IANA timezone the days are counted in; default UTC.",
            "is_read": "true counts only read notifications, false only unread; omit for both.",
        },
    ),
)
async def get_notification_calendar(
    db: AsyncSessionDep,
    current_user: CurrentUser,
    carrier_ids: CarrierScope,
    month: str = Query(
        ...,
        description="Month to aggregate in YYYY-MM format, e.g. 2026-06",
        pattern=r"^\d{4}-\d{2}$",
    ),
    tz: str = Query(
        default="UTC",
        max_length=64,
        description="IANA timezone the month and its days are taken in, e.g. America/Chicago",
    ),
    is_read: bool | None = Query(default=None),
    category: str | None = Query(default=None, description=_CATEGORY_PARAM_DESCRIPTION),
) -> Any:
    """Aggregate notifications by day for a given month.

    Returns one entry per day that has at least one notification, with a count
    and whether any are unread. Scoped to accessible notifications only (see
    ``_visible_notifications_filter``).

    Days are the caller's local days in ``tz``: the web draws them on a local
    grid, so a 23:30 notification in Chicago on Oct 31 belongs to Oct 31, not
    to the UTC Nov 1 it was stored on.

    ``is_read`` and ``category`` filter as they do on the list, so a day's
    count is the number of items the same filters list for that day.
    """
    try:
        zone = ZoneInfo(tz)
    except (ZoneInfoNotFoundError, ValueError) as exc:
        raise HTTPException(
            status_code=status.HTTP_422_UNPROCESSABLE_CONTENT,
            detail="tz must be an IANA timezone name, e.g. America/Chicago or UTC",
        ) from exc

    # The pattern admits 2026-13 and 0000-01, which only fail once a datetime is
    # built from them, so everything that builds one sits inside this try.
    try:
        year, month_num = int(month[:4]), int(month[5:7])
        _, days_in_month = calendar.monthrange(year, month_num)
        # [local midnight on the 1st, local midnight after the last day), in UTC.
        # Each end converts with the offset in force at that midnight, so a
        # month with a DST change keeps whole local days at both ends.
        range_start = datetime(year, month_num, 1, tzinfo=zone).astimezone(UTC)
        range_end = (
            datetime(year, month_num, days_in_month, tzinfo=zone) + timedelta(days=1)
        ).astimezone(UTC)
    except (ValueError, IndexError, OverflowError) as exc:
        raise HTTPException(
            status_code=status.HTTP_422_UNPROCESSABLE_CONTENT,
            detail="month must be a real month in YYYY-MM format, e.g. 2026-06",
        ) from exc

    stmt = select(
        UserNotification.created_at,
        UserNotification.type,
        UserNotification.is_read,
    ).where(
        UserNotification.user_id == current_user.id,
        UserNotification.created_at >= range_start,
        UserNotification.created_at < range_end,
        _visible_notifications_filter(carrier_ids),
    )
    if is_read is not None:
        stmt = stmt.where(UserNotification.is_read == is_read)
    if category is not None:
        stmt = stmt.where(_category_filter(category))
    result = await db.execute(stmt)
    rows = result.all()

    # Build a reverse map: NotificationType → category name (for per-day breakdown)
    _type_to_category: dict[NotificationType, str] = {
        t: cat for cat, types in NOTIFICATION_CATEGORY_MAP.items() for t in types
    }

    # Group by date using only the lightweight column projection
    day_map: dict[str, dict] = {}
    for created_at, notif_type, is_read in rows:
        if created_at is None:
            continue
        # Normalise timezone — created_at may be tz-aware or naive depending on
        # the DB driver, but is always stored in UTC.
        ts = created_at
        if ts.tzinfo is None:
            ts = ts.replace(tzinfo=UTC)
        day_str = ts.astimezone(zone).date().isoformat()
        if day_str not in day_map:
            day_map[day_str] = {"count": 0, "has_unread": False, "categories": {}}
        day_map[day_str]["count"] += 1
        if not is_read:
            day_map[day_str]["has_unread"] = True
        cat = _type_to_category.get(notif_type)
        if cat is not None:
            day_map[day_str]["categories"][cat] = (
                day_map[day_str]["categories"].get(cat, 0) + 1
            )

    return [
        NotificationCalendarDay(
            date=day,
            count=data["count"],
            has_unread=data["has_unread"],
            categories=data["categories"],
        )
        for day, data in sorted(day_map.items())
    ]


@router.get(
    "/category-counts",
    response_model=list[NotificationCategoryCount],
    operation_id="get_category_counts",
    openapi_extra=agent_brief(
        "Returns total and unread notification counts per category for the signed-in user. Not the items (list_notifications) or one total (get_unread_count)."
    ),
)
async def get_category_counts(
    db: AsyncSessionDep,
    current_user: CurrentUser,
    carrier_ids: CarrierScope,
) -> Any:
    """Return total and unread notification counts per category.

    Uses a SQL GROUP BY aggregate over (type, is_read) to avoid loading all
    notification rows into Python memory. Scoped to accessible notifications
    only (see ``_visible_notifications_filter``).
    """
    # Build a reverse map: NotificationType → category name
    type_to_category: dict[NotificationType, str] = {
        t: cat for cat, types in NOTIFICATION_CATEGORY_MAP.items() for t in types
    }

    # Aggregate at the DB level: one row per (type, is_read) combination
    agg_result = await db.execute(
        select(
            UserNotification.type,
            UserNotification.is_read,
            func.count(UserNotification.id),
        )
        .where(
            UserNotification.user_id == current_user.id,
            _visible_notifications_filter(carrier_ids),
        )
        .group_by(UserNotification.type, UserNotification.is_read)
    )
    agg_rows = agg_result.all()

    # Accumulate into per-category buckets
    counts: dict[str, dict] = {
        cat: {"total": 0, "unread": 0} for cat in NOTIFICATION_CATEGORY_MAP
    }
    for notif_type, is_read, row_count in agg_rows:
        cat = type_to_category.get(notif_type)
        if cat is None:
            continue
        counts[cat]["total"] += row_count
        if not is_read:
            counts[cat]["unread"] += row_count

    return [
        NotificationCategoryCount(
            category=cat, total=data["total"], unread=data["unread"]
        )
        for cat, data in counts.items()
    ]


@router.post(
    "/{notification_id}/read",
    response_model=NotificationRead,
    operation_id="mark_as_read",
    openapi_extra=agent_action(
        "other",
        brief="Marks one of the signed-in user's own notifications as read; nothing else changes and nobody is told. No undo. Many at once: mark_all_as_read.",
        params={
            "notification_id": "Id of the notification; find it with list_notifications."
        },
    ),
)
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
    name_map = await _carrier_name_map(
        db, {notification.client_id} if notification.client_id is not None else set()
    )
    return _to_notification_read(notification, name_map)


@router.post(
    "/read-all",
    response_model=BulkReadResponse,
    status_code=status.HTTP_200_OK,
    operation_id="mark_all_as_read",
    openapi_extra=agent_action(
        "other",
        brief="Marks every unread notification of the signed-in user as read, in all their carriers. Confirm first; unread flags cannot be restored. One only: mark_as_read.",
    ),
)
async def mark_all_as_read(
    db: AsyncSessionDep,
    current_user: CurrentUser,
) -> Any:
    """Mark all notifications as read for the current user."""
    now = datetime.now(UTC)
    result = await db.exec(
        select(UserNotification).where(
            UserNotification.user_id == current_user.id,
            UserNotification.is_read == False,  # noqa: E712
            # Marking one read is what records that the recipient saw it. A
            # ledger row was never shown to them, so it must not acquire that
            # claim — and it is invisible to every read above, so nothing here
            # would ever clear it again.
            in_app_visible(),
        )
    )
    notifications = result.all()
    for n in notifications:
        n.is_read = True
        n.read_at = now
        db.add(n)

    await db.commit()
    return {"updated": len(notifications)}


@router.delete(
    "/{notification_id}",
    status_code=status.HTTP_204_NO_CONTENT,
    operation_id="delete_notification",
    openapi_extra=agent_action(
        "delete_record",
        brief="Deletes one notification from the user's own list; it is gone for good. Other people's copies are unaffected.",
        params={"notification_id": "Id of the notification; list_notifications."},
    ),
)
async def delete_notification(
    db: AsyncSessionDep,
    current_user: CurrentUser,
    notification_id: int,
) -> None:
    """Delete a notification.

    A keyed row is the dedup ledger its sender matches on next run, so deleting
    it would let the next sweep re-send it on every channel and re-fire the
    carrier's automation rules. It is hidden as a ledger-only row instead,
    which every in-app read already leaves out.
    """
    notification = await _get_user_notification(db, current_user.id, notification_id)
    if notification.dedup_key is None:
        await notification.delete(db)
        return
    notification.in_app_suppressed = True
    await notification.save(db)


async def _get_user_notification(
    db: AsyncSessionDep,
    user_id: int,
    notification_id: int,
) -> UserNotification:
    """Fetch a notification ensuring it is the given user's to act on.

    A suppressed ledger row belongs to the user in the ``user_id`` sense and is
    not theirs to read or delete: it is not on any surface they can see, and
    deleting one would drop the dedup state that stops the next run mailing
    them again.
    """
    notification = await UserNotification.find(db, notification_id)
    if (
        notification is None
        or notification.user_id != user_id
        or notification.in_app_suppressed
    ):
        raise HTTPException(
            status_code=status.HTTP_404_NOT_FOUND,
            detail="Notification not found",
        )
    return notification
