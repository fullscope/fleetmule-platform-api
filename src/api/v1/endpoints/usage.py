"""Usage API endpoints — per-carrier AI credit & count usage reporting.

Routes:
  GET /api/v1/carriers/{client_id}/usage/summary
  GET /api/v1/carriers/{client_id}/usage/daily
  GET /api/v1/carriers/{client_id}/usage/members
"""

from datetime import UTC, date, datetime
from typing import Any

import structlog
from fastapi import APIRouter, Depends, HTTPException, Query, status
from sqlalchemy import distinct, func
from sqlmodel import select

from src.api.deps import AsyncSessionDep, ClientDep, CurrentUser
from src.deps.rbac import require_carrier_permission
from src.schemas.usage import (
    CategoryUsage,
    DailyUsageItem,
    DailyUsageResponse,
    EntityCountsUsage,
    MemberUsageItem,
    MemberUsageResponse,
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


@router.get("/summary", response_model=UsageSummaryResponse)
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
        result = await db.exec(
            select(func.count(distinct(UserCarrierRole.user_id))).where(
                UserCarrierRole.carrier_id == client.id
            )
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


@router.get("/daily", response_model=DailyUsageResponse)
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


@router.get("/members", response_model=MemberUsageResponse)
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
