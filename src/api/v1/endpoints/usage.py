"""Usage API endpoints — per-carrier AI credit & count usage reporting.

Routes:
  GET /api/v1/carriers/{client_id}/usage/summary
  GET /api/v1/carriers/{client_id}/usage/daily
  GET /api/v1/carriers/{client_id}/usage/members
  GET /api/v1/carriers/{client_id}/usage/counts-mom
"""

from datetime import UTC, date, datetime
from typing import Any

import structlog
from fastapi import APIRouter, Depends, HTTPException, Query, status
from sqlalchemy import distinct, func
from sqlmodel import select

from src.api.deps import AsyncSessionDep, ClientDep, CurrentUser
from src.deps.rbac import not_service_account, require_carrier_permission
from src.schemas.usage import (
    CategoryUsage,
    CountsMoMResponse,
    DailyUsageItem,
    DailyUsageResponse,
    EntityCountsUsage,
    MemberUsageItem,
    MemberUsageResponse,
    MetricMoM,
    StorageUsage,
    TeamMembersUsage,
    UsageSummaryResponse,
)

logger = structlog.get_logger(__name__)

router = APIRouter(
    dependencies=[Depends(require_carrier_permission("usage.view"))],
)

_CATEGORY_MOLLY_AGENT = "molly_agent"
_CATEGORY_DOCUMENT_AI = "document_ai"
_PSEUDO_CATEGORY_BULK_INTAKE = "bulk_intake"

_VALID_BREAKDOWN_CATEGORIES = (
    _CATEGORY_MOLLY_AGENT,
    _CATEGORY_DOCUMENT_AI,
    _PSEUDO_CATEGORY_BULK_INTAKE,
)

_CATEGORY_DISPLAY_NAMES: dict[str, str] = {
    _CATEGORY_MOLLY_AGENT: "Molly AI Assistant",
    _CATEGORY_DOCUMENT_AI: "Document AI",
    _PSEUDO_CATEGORY_BULK_INTAKE: "Bulk Intake",
    "mvr_checks": "MVR Checks",
    "clearinghouse_queries": "Clearinghouse Queries",
    "psp_checks": "PSP Checks",
    "agreements_signed": "Agreements Signed",
    "uc_email_incoming": "Email Received",
    "uc_email_outgoing": "Email Sent",
    "uc_sms_incoming": "SMS Received",
    "uc_sms_outgoing": "SMS Sent",
    "uc_call_incoming": "Call Minutes (Incoming)",
    "uc_call_outgoing": "Call Minutes (Outgoing)",
    "uc_call_transcription": "Transcription Minutes",
    "uc_call_summary": "AI Call Summary",
    "uc_conversation_analysis": "AI Conversation Analysis",
}

# Categories that report row-count usage (one row per event).
_UC_COUNT_CATEGORIES: tuple[str, ...] = (
    "uc_email_incoming",
    "uc_email_outgoing",
    "uc_sms_incoming",
    "uc_sms_outgoing",
)

# Categories that record duration in seconds via the ``credits`` column —
# the summary surfaces them as minutes by dividing by 60.
_UC_MINUTE_CATEGORIES: tuple[str, ...] = (
    "uc_call_incoming",
    "uc_call_outgoing",
    "uc_call_transcription",
)

# Categories whose credits are token-weighted, mapped to their limit column.
_UC_CREDIT_LIMIT_KEYS: dict[str, str] = {
    "uc_call_summary": "uc_call_summary_credits_limit",
    "uc_conversation_analysis": "uc_conversation_analysis_credits_limit",
}


def _resolve_category_source(category: str) -> tuple[str, str | None]:
    """Translate a client-facing category to (db_category, source_filter).

    ``bulk_intake`` is a pseudo-category: records are stored as
    ``category=document_ai, source=bulk_intake``.  This helper lets the
    daily/members endpoints accept it transparently.
    """
    if category == _PSEUDO_CATEGORY_BULK_INTAKE:
        return _CATEGORY_DOCUMENT_AI, "bulk_intake"
    return category, None


def _parse_month(month_str: str | None) -> date:
    """Parse a 'YYYY-MM' string into a date (first day of that month).

    Falls back to the current UTC month when month_str is None or invalid.
    """
    if month_str:
        try:
            return datetime.strptime(month_str, "%Y-%m").date()
        except ValueError as exc:
            raise HTTPException(
                status_code=status.HTTP_400_BAD_REQUEST,
                detail="Invalid month format. Use YYYY-MM (e.g. '2026-05').",
            ) from exc
    today = datetime.now(UTC).date()
    return today.replace(day=1)


@router.get(
    "/summary", response_model=UsageSummaryResponse, operation_id="get_usage_summary"
)
async def get_usage_summary(
    db: AsyncSessionDep,
    client: ClientDep,
    current_user: CurrentUser,
    month: str | None = Query(
        default=None,
        description="Billing month in YYYY-MM format. Defaults to current month.",
    ),
) -> Any:
    """Return a per-category usage summary for the carrier's current billing month.

    Includes credit and count usage for Molly AI and Document AI categories,
    plus the carrier's team member count vs. the configured limit.
    """
    from fleetmule_core.models.user import User  # noqa: PLC0415
    from fleetmule_core.models.user_carrier_role import UserCarrierRole  # noqa: PLC0415
    from fleetmule_core.services.usage.carrier_statistics_service import (  # noqa: PLC0415
        get_entity_counts,
        get_monthly_statistics,
        get_storage_statistics,
    )
    from fleetmule_core.services.usage.usage_service import (  # noqa: PLC0415
        get_monthly_summary,
    )

    month_start = _parse_month(month)

    summary = await get_monthly_summary(db, client.id, month_start)
    categories_raw = summary["categories"]
    source_counts = summary.get("source_counts", {})
    limits = summary["limits"]

    # Build the end of the billing period (exclusive start of next month)
    if month_start.month == 12:
        period_end = date(month_start.year + 1, 1, 1)
    else:
        period_end = date(month_start.year, month_start.month + 1, 1)

    categories: list[CategoryUsage] = []
    for cat_key in [_CATEGORY_MOLLY_AGENT, _CATEGORY_DOCUMENT_AI]:
        cat_data = categories_raw.get(cat_key, {"credits": 0, "count": 0})
        used_credits = cat_data["credits"]
        used_count = cat_data["count"]

        if cat_key == _CATEGORY_MOLLY_AGENT:
            credit_limit = limits["molly_credits_limit"]
            count_limit = None
        else:
            credit_limit = limits["document_ai_credits_limit"]
            count_limit = None

        usage_percent = (
            round((used_credits / credit_limit) * 100, 2)
            if credit_limit and credit_limit > 0
            else 0.0
        )

        categories.append(
            CategoryUsage(
                category=cat_key,
                display_name=_CATEGORY_DISPLAY_NAMES.get(cat_key, cat_key),
                used_credits=used_credits,
                credit_limit=credit_limit,
                used_count=used_count,
                count_limit=count_limit,
                usage_percent=usage_percent,
            )
        )

    # Bulk Intake — count-based pseudo-category derived from source-level counts.
    bulk_intake_used = source_counts.get("bulk_intake", 0)
    bulk_intake_limit = limits["bulk_intake_count_limit"]
    bulk_intake_pct = (
        round((bulk_intake_used / bulk_intake_limit) * 100, 2)
        if bulk_intake_limit and bulk_intake_limit > 0
        else 0.0
    )
    categories.append(
        CategoryUsage(
            category="bulk_intake",
            display_name="Bulk Intake",
            used_credits=0,
            credit_limit=None,
            used_count=bulk_intake_used,
            count_limit=bulk_intake_limit,
            usage_percent=bulk_intake_pct,
        )
    )

    # UnifiedChat usage categories — count-based rows, duration rows
    # (seconds in ``credits``), and token-weighted credits. ``categories_raw``
    # already holds row counts and credit sums grouped by category.
    _UC_COUNT_LIMIT_KEYS: dict[str, str] = {
        "uc_email_incoming": "uc_email_incoming_limit",
        "uc_email_outgoing": "uc_email_outgoing_limit",
        "uc_sms_incoming": "uc_sms_incoming_limit",
        "uc_sms_outgoing": "uc_sms_outgoing_limit",
    }
    _UC_MINUTE_LIMIT_KEYS: dict[str, str] = {
        "uc_call_incoming": "uc_call_incoming_minutes_limit",
        "uc_call_outgoing": "uc_call_outgoing_minutes_limit",
        "uc_call_transcription": "uc_call_transcription_minutes_limit",
    }

    for cat_key in _UC_COUNT_CATEGORIES:
        cat_data = categories_raw.get(cat_key, {"credits": 0, "count": 0})
        used_count = cat_data["count"]
        count_limit = limits.get(_UC_COUNT_LIMIT_KEYS[cat_key])
        pct = (
            round((used_count / count_limit) * 100, 2)
            if count_limit and count_limit > 0
            else 0.0
        )
        categories.append(
            CategoryUsage(
                category=cat_key,
                display_name=_CATEGORY_DISPLAY_NAMES.get(cat_key, cat_key),
                used_credits=0,
                credit_limit=None,
                used_count=used_count,
                count_limit=count_limit,
                usage_percent=pct,
            )
        )

    for cat_key in _UC_MINUTE_CATEGORIES:
        cat_data = categories_raw.get(cat_key, {"credits": 0, "count": 0})
        # ``credits`` holds total seconds — round up so a 30-second call
        # surfaces as 1 minute rather than 0.
        total_seconds = cat_data["credits"]
        used_minutes = (total_seconds + 59) // 60 if total_seconds > 0 else 0
        count_limit = limits.get(_UC_MINUTE_LIMIT_KEYS[cat_key])
        pct = (
            round((used_minutes / count_limit) * 100, 2)
            if count_limit and count_limit > 0
            else 0.0
        )
        categories.append(
            CategoryUsage(
                category=cat_key,
                display_name=_CATEGORY_DISPLAY_NAMES.get(cat_key, cat_key),
                used_credits=0,
                credit_limit=None,
                used_count=used_minutes,
                count_limit=count_limit,
                usage_percent=pct,
            )
        )

    for cat_key, limit_key in _UC_CREDIT_LIMIT_KEYS.items():
        cat_data = categories_raw.get(cat_key, {"credits": 0, "count": 0})
        used_credits = cat_data["credits"]
        credit_limit = limits.get(limit_key)
        pct = (
            round((used_credits / credit_limit) * 100, 2)
            if credit_limit and credit_limit > 0
            else 0.0
        )
        categories.append(
            CategoryUsage(
                category=cat_key,
                display_name=_CATEGORY_DISPLAY_NAMES.get(cat_key, cat_key),
                used_credits=used_credits,
                credit_limit=credit_limit,
                used_count=cat_data["count"],
                count_limit=None,
                usage_percent=pct,
            )
        )

    # Monthly statistics from domain tables (MVR, PSP, Clearinghouse, etc.)
    stats = await get_monthly_statistics(db, client.id, month_start)
    for stat_key, stat_data in stats.items():
        count = stat_data["count"]
        limit = stat_data["limit"]
        pct = round((count / limit) * 100, 2) if limit and limit > 0 else 0.0
        categories.append(
            CategoryUsage(
                category=stat_key,
                display_name=_CATEGORY_DISPLAY_NAMES.get(stat_key, stat_key),
                used_credits=0,
                credit_limit=None,
                used_count=count,
                count_limit=limit,
                usage_percent=pct,
            )
        )

    # Team members, storage, and entity counts are only meaningful for the
    # current billing month — we don't store historical snapshots.
    today = datetime.now(UTC).date()
    current_month_start = today.replace(day=1)

    team_members: TeamMembersUsage | None = None
    storage: StorageUsage | None = None
    entity_counts: EntityCountsUsage | None = None

    if month_start == current_month_start:
        # Team members are people. A service account holds a carrier role but is
        # not a seat, and counting it would spend one of the carrier's seats for
        # enabling Molly.
        result = await db.exec(
            select(func.count(distinct(UserCarrierRole.user_id)))
            .join(User, User.id == UserCarrierRole.user_id)
            .where(UserCarrierRole.carrier_id == client.id, not_service_account())
        )
        member_count = result.one() or 0
        team_members_limit = limits["team_members_limit"]
        team_members = TeamMembersUsage(used=member_count, limit=team_members_limit)

        # Storage statistics (cumulative, not month-scoped)
        storage_raw = await get_storage_statistics(db, client.id)
        storage_data = storage_raw["document_storage"]
        storage = StorageUsage(
            total_bytes=storage_data["total_bytes"],
            total_count=storage_data["total_count"],
            storage_limit_bytes=storage_data["storage_limit_bytes"],
            count_limit=storage_data["count_limit"],
            storage_percent=round(
                (storage_data["total_bytes"] / storage_data["storage_limit_bytes"])
                * 100,
                2,
            )
            if storage_data["storage_limit_bytes"]
            and storage_data["storage_limit_bytes"] > 0
            else 0.0,
            count_percent=round(
                (storage_data["total_count"] / storage_data["count_limit"]) * 100,
                2,
            )
            if storage_data["count_limit"] and storage_data["count_limit"] > 0
            else 0.0,
        )

        # Entity counts (live point-in-time snapshot)
        entity_raw = await get_entity_counts(db, client.id)
        entity_counts = EntityCountsUsage(
            active_drivers=TeamMembersUsage(
                used=entity_raw["active_drivers"]["count"],
                limit=entity_raw["active_drivers"]["limit"],
            ),
            active_vehicles=TeamMembersUsage(
                used=entity_raw["active_vehicles"]["count"],
                limit=entity_raw["active_vehicles"]["limit"],
            ),
            driver_applications=TeamMembersUsage(
                used=entity_raw["driver_applications"]["count"],
                limit=entity_raw["driver_applications"]["limit"],
            ),
        )

    logger.info(
        "usage_summary_fetched",
        carrier_id=client.id,
        user_id=current_user.id,
        month=month_start.strftime("%Y-%m"),
    )

    return UsageSummaryResponse(
        carrier_id=client.id,
        billing_period_start=month_start.isoformat(),
        billing_period_end=period_end.isoformat(),
        categories=categories,
        team_members=team_members,
        storage=storage,
        entity_counts=entity_counts,
    )


@router.get("/daily", response_model=DailyUsageResponse, operation_id="get_usage_daily")
async def get_usage_daily(
    db: AsyncSessionDep,
    client: ClientDep,
    current_user: CurrentUser,
    category: str = Query(
        default=_CATEGORY_MOLLY_AGENT,
        description="Usage category to report on.",
    ),
    month: str | None = Query(
        default=None,
        description="Month in YYYY-MM format. Defaults to current month.",
    ),
) -> Any:
    """Return day-by-day credit and count totals for a usage category.

    Useful for rendering usage charts in the admin settings UI.
    """
    from fleetmule_core.services.usage.usage_service import (  # noqa: PLC0415
        get_daily_breakdown,
    )

    if category not in _VALID_BREAKDOWN_CATEGORIES:
        raise HTTPException(
            status_code=status.HTTP_400_BAD_REQUEST,
            detail=f"Invalid category. Must be one of: {', '.join(_VALID_BREAKDOWN_CATEGORIES)}",
        )

    db_category, source_filter = _resolve_category_source(category)
    month_start = _parse_month(month)

    rows = await get_daily_breakdown(
        db, client.id, db_category, month_start, source=source_filter
    )

    logger.info(
        "usage_daily_fetched",
        carrier_id=client.id,
        user_id=current_user.id,
        category=category,
        month=month_start.strftime("%Y-%m"),
    )

    return DailyUsageResponse(
        category=category,
        month=month_start.strftime("%Y-%m"),
        daily=[
            DailyUsageItem(
                date=row["date"],
                credits=row["credits"],
                count=row["count"],
            )
            for row in rows
        ],
    )


@router.get(
    "/members", response_model=MemberUsageResponse, operation_id="get_usage_members"
)
async def get_usage_members(
    db: AsyncSessionDep,
    client: ClientDep,
    current_user: CurrentUser,
    category: str = Query(
        default=_CATEGORY_MOLLY_AGENT,
        description="Usage category to report on.",
    ),
    month: str | None = Query(
        default=None,
        description="Month in YYYY-MM format. Defaults to current month.",
    ),
) -> Any:
    """Return per-member usage breakdown for a usage category.

    Resolves user IDs to names and emails, and aggregates multiple per-source
    rows into a single member entry with a ``sources`` breakdown dict.
    """
    from fleetmule_core.models.user import User  # noqa: PLC0415
    from fleetmule_core.services.usage.usage_service import (  # noqa: PLC0415
        get_member_breakdown,
    )

    if category not in _VALID_BREAKDOWN_CATEGORIES:
        raise HTTPException(
            status_code=status.HTTP_400_BAD_REQUEST,
            detail=f"Invalid category. Must be one of: {', '.join(_VALID_BREAKDOWN_CATEGORIES)}",
        )

    db_category, source_filter = _resolve_category_source(category)
    month_start = _parse_month(month)

    rows = await get_member_breakdown(
        db, client.id, db_category, month_start, source=source_filter
    )

    # Collect unique user_ids (excluding NULL) for batch resolution.
    user_ids: set[int] = {r["user_id"] for r in rows if r["user_id"] is not None}

    user_map: dict[int, User] = {}
    if user_ids:
        result = await db.exec(
            select(User).where(User.id.in_(user_ids))  # type: ignore[attr-defined]
        )
        for u in result.all():
            if u.id is not None:
                user_map[u.id] = u

    # Aggregate (user_id, source) rows into per-user member entries.
    members_map: dict[int | None, MemberUsageItem] = {}
    for row in rows:
        uid = row["user_id"]
        src = row["source"]
        credits = row["credits"]
        count = row["count"]
        last_used = row["last_used"]

        if uid not in members_map:
            user_obj = user_map.get(uid) if uid is not None else None
            user_name: str | None = None
            user_email: str | None = None
            if user_obj is not None:
                full_name_parts = [
                    p
                    for p in [
                        getattr(user_obj, "first_name", None),
                        getattr(user_obj, "last_name", None),
                    ]
                    if p
                ]
                user_name = " ".join(full_name_parts) or getattr(
                    user_obj, "email", None
                )
                user_email = getattr(user_obj, "email", None)

            members_map[uid] = MemberUsageItem(
                user_id=uid,
                user_name=user_name,
                user_email=user_email,
                credits=0,
                count=0,
                sources={},
                last_used=None,
            )

        member = members_map[uid]
        member.credits += credits
        member.count += count
        member.sources[src] = member.sources.get(src, 0) + credits

        # Keep the most recent last_used across all source rows.
        if last_used is not None:
            if member.last_used is None or last_used > member.last_used:
                member.last_used = last_used

    logger.info(
        "usage_members_fetched",
        carrier_id=client.id,
        user_id=current_user.id,
        category=category,
        month=month_start.strftime("%Y-%m"),
    )

    return MemberUsageResponse(
        category=category,
        month=month_start.strftime("%Y-%m"),
        members=list(members_map.values()),
    )


def _prev_month(d: date) -> date:
    """Return the first day of the month preceding *d*."""
    if d.month == 1:
        return date(d.year - 1, 12, 1)
    return date(d.year, d.month - 1, 1)


def _month_boundary(d: date) -> date:
    """Return the first day of the month after *d* (exclusive upper bound)."""
    if d.month == 12:
        return date(d.year + 1, 1, 1)
    return date(d.year, d.month + 1, 1)


def _build_metric(current: int, previous: int) -> MetricMoM:
    delta = current - previous
    delta_pct: float | None = None
    if previous > 0:
        delta_pct = round((delta / previous) * 100, 2)
    return MetricMoM(
        current=current,
        previous=previous,
        delta=delta,
        delta_pct=delta_pct,
    )


@router.get(
    "/counts-mom", response_model=CountsMoMResponse, operation_id="get_counts_mom"
)
async def get_counts_mom(
    db: AsyncSessionDep,
    client: ClientDep,
    current_user: CurrentUser,
) -> Any:
    """Return active driver and active tractor-unit counts with MoM delta.

    **Current cycle** — live snapshot: drivers whose status and lifecycle stage
    are both active, so candidates are not counted, and active tractors; none
    archived. The driver figure is the Overview card's own count, which this
    delta is shown under.

    **Previous cycle** — point-in-time snapshot at the end of the previous
    calendar month: entities that had moved to active status before the start
    of the current month AND were either not yet archived OR were archived on
    or after the start of the current month.

    Response shape::

        {
          "carrier_id": 42,
          "current_billing_month": "2026-06",
          "previous_billing_month": "2026-05",
          "active_drivers": {
            "current": 18,
            "previous": 15,
            "delta": 3,
            "delta_pct": 20.0
          },
          "active_units": {
            "current": 12,
            "previous": 10,
            "delta": 2,
            "delta_pct": 20.0
          }
        }
    """
    from fleetmule_core.models.driver import (  # noqa: PLC0415
        Driver,
        DriverStatus,
        LifecycleStage,
        Vehicle,
        VehicleStatus,
        VehicleType,
    )

    today = datetime.now(UTC).date()
    current_month_start = today.replace(day=1)
    prev_month_start = _prev_month(current_month_start)
    # prev_month_end == current_month_start (exclusive upper bound)
    current_month_start_dt = datetime(
        current_month_start.year, current_month_start.month, 1, tzinfo=UTC
    )

    # ── Current cycle: live snapshot ─────────────────────────────────────────
    # The predicate ``carriers._build_carrier_read`` counts for the card. A
    # candidate is ``status == active`` from creation, so without the lifecycle
    # term every open application counted as a driver.
    cur_driver_stmt = select(func.count(Driver.id)).where(
        Driver.client_id == client.id,
        Driver.lifecycle_stage == LifecycleStage.active,
        Driver.status == DriverStatus.active,
        Driver.archived_at.is_(None),  # type: ignore[union-attr]
    )
    cur_driver_result = await db.exec(cur_driver_stmt)
    current_drivers = int(cur_driver_result.one() or 0)

    cur_unit_stmt = select(func.count(Vehicle.id)).where(
        Vehicle.client_id == client.id,
        Vehicle.type == VehicleType.tractor,
        Vehicle.status == VehicleStatus.active,
        Vehicle.archived_at.is_(None),  # type: ignore[union-attr]
    )
    cur_unit_result = await db.exec(cur_unit_stmt)
    current_units = int(cur_unit_result.one() or 0)

    # ── Previous cycle: active at end of previous month ──────────────────────
    # "Active at end of prev month" = moved_to_active_at before current month
    # AND (not yet archived OR archived on/after current month start).
    prev_driver_stmt = select(func.count(Driver.id)).where(
        Driver.client_id == client.id,
        Driver.status.in_(
            [DriverStatus.active, DriverStatus.inactive, DriverStatus.terminated]
        ),  # type: ignore[union-attr]
        Driver.moved_to_active_at.is_not(None),  # type: ignore[union-attr]
        Driver.moved_to_active_at < current_month_start_dt,  # type: ignore[union-attr]
        (
            Driver.archived_at.is_(None)  # type: ignore[union-attr]
            | (Driver.archived_at >= current_month_start_dt)  # type: ignore[union-attr]
        ),
    )
    prev_driver_result = await db.exec(prev_driver_stmt)
    previous_drivers = int(prev_driver_result.one() or 0)

    prev_unit_stmt = select(func.count(Vehicle.id)).where(
        Vehicle.client_id == client.id,
        Vehicle.type == VehicleType.tractor,
        Vehicle.moved_to_active_at.is_not(None),  # type: ignore[union-attr]
        Vehicle.moved_to_active_at < current_month_start_dt,  # type: ignore[union-attr]
        (
            Vehicle.archived_at.is_(None)  # type: ignore[union-attr]
            | (Vehicle.archived_at >= current_month_start_dt)  # type: ignore[union-attr]
        ),
    )
    prev_unit_result = await db.exec(prev_unit_stmt)
    previous_units = int(prev_unit_result.one() or 0)

    logger.info(
        "usage_counts_mom_fetched",
        carrier_id=client.id,
        user_id=current_user.id,
        current_month=current_month_start.strftime("%Y-%m"),
        current_drivers=current_drivers,
        current_units=current_units,
        previous_drivers=previous_drivers,
        previous_units=previous_units,
    )

    return CountsMoMResponse(
        carrier_id=client.id,
        current_billing_month=current_month_start.strftime("%Y-%m"),
        previous_billing_month=prev_month_start.strftime("%Y-%m"),
        active_drivers=_build_metric(current_drivers, previous_drivers),
        active_units=_build_metric(current_units, previous_units),
    )
