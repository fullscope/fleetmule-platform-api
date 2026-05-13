"""Admin analytics router — enhanced platform analytics for super-admin panel.

Mounted at:
- ``/api/v1/admin/analytics/overview``       — enhanced platform-wide metrics
- ``/api/v1/admin/analytics/driver-pipeline`` — driver counts by lifecycle stage
- ``/api/v1/admin/analytics/compliance-summary`` — FMCSA aggregate metrics
- ``/api/v1/admin/analytics/growth``          — monthly time-series growth data
- ``/api/v1/admin/analytics/recent-activity`` — last 20 audit log entries

All endpoints require ``super_admin`` system role and must NOT be exposed to
MCP sub-agents (tagged ``mcp_exclude`` at the router registration site).
"""

from datetime import UTC, datetime, timedelta
from typing import Any

import structlog
from fastapi import APIRouter, Query
from fleetmule_core.models.audit_log import AuditLog
from fleetmule_core.models.carrier import Carrier as Client
from fleetmule_core.models.driver import Driver, LifecycleStage, Vehicle, VehicleStatus
from fleetmule_core.models.fmcsa import FmcsaCrash, FmcsaInspection, FmcsaViolation
from fleetmule_core.models.user import User
from sqlalchemy import distinct, extract, func
from sqlmodel import col, select

from src.api.deps import AsyncSessionDep, SuperAdminUser
from src.schemas.admin import (
    AnalyticsOverview,
    AuditLogAdminRead,
    ComplianceSummary,
    DriverPipelineResponse,
    DriverPipelineStage,
    GrowthDataPoint,
    GrowthResponse,
)

log = structlog.get_logger()

router = APIRouter()

# Canonical ordering for lifecycle stages in the pipeline view
_STAGE_ORDER: list[str] = [
    LifecycleStage.lead,
    LifecycleStage.screening,
    LifecycleStage.background_check,
    LifecycleStage.offer,
    LifecycleStage.onboarding,
    LifecycleStage.active,
    LifecycleStage.inactive,
    LifecycleStage.terminated,
]


@router.get("/analytics/overview", response_model=AnalyticsOverview)
async def get_analytics_overview(
    db: AsyncSessionDep,
    current_user: SuperAdminUser,
) -> Any:
    """Return enhanced platform-wide metrics (super_admin only).

    Extends the basic ``/admin/statistics`` data with:
    - New carriers / users / drivers created this calendar month
    - Active users seen today (last_active_at within the current UTC day)
    """
    now = datetime.now(UTC)
    month_start = datetime(now.year, now.month, 1, tzinfo=UTC)
    today_start = now.replace(hour=0, minute=0, second=0, microsecond=0)

    # Base counts (same 4 queries as get_platform_statistics)
    carriers_stmt = select(func.count()).select_from(Client)
    users_stmt = select(func.count()).select_from(User)
    active_drivers_stmt = (
        select(func.count())
        .select_from(Driver)
        .where(
            Driver.lifecycle_stage == LifecycleStage.active,
            Driver.archived_at.is_(None),
        )
    )
    active_vehicles_stmt = (
        select(func.count())
        .select_from(Vehicle)
        .where(
            Vehicle.status == VehicleStatus.active,
            Vehicle.archived_at.is_(None),
        )
    )

    # Monthly new-entity counts
    new_carriers_stmt = (
        select(func.count())
        .select_from(Client)
        .where(col(Client.created_at) >= month_start)
    )
    new_users_stmt = (
        select(func.count())
        .select_from(User)
        .where(col(User.created_at) >= month_start)
    )
    new_drivers_stmt = (
        select(func.count())
        .select_from(Driver)
        .where(col(Driver.created_at) >= month_start)
    )

    # Active users today
    active_users_today_stmt = (
        select(func.count())
        .select_from(User)
        .where(
            col(User.last_active_at) >= today_start,
            User.is_active.is_(True),
        )
    )

    total_carriers = (await db.execute(carriers_stmt)).scalar_one()
    total_users = (await db.execute(users_stmt)).scalar_one()
    total_active_drivers = (await db.execute(active_drivers_stmt)).scalar_one()
    total_active_vehicles = (await db.execute(active_vehicles_stmt)).scalar_one()
    new_carriers_this_month = (await db.execute(new_carriers_stmt)).scalar_one()
    new_users_this_month = (await db.execute(new_users_stmt)).scalar_one()
    new_drivers_this_month = (await db.execute(new_drivers_stmt)).scalar_one()
    active_users_today = (await db.execute(active_users_today_stmt)).scalar_one()

    log.info("admin_analytics_overview", user_id=current_user.id)

    return AnalyticsOverview(
        total_carriers=total_carriers,
        total_users=total_users,
        total_active_drivers=total_active_drivers,
        total_active_vehicles=total_active_vehicles,
        new_carriers_this_month=new_carriers_this_month,
        new_users_this_month=new_users_this_month,
        new_drivers_this_month=new_drivers_this_month,
        active_users_today=active_users_today,
    )


@router.get("/analytics/driver-pipeline", response_model=DriverPipelineResponse)
async def get_driver_pipeline(
    db: AsyncSessionDep,
    current_user: SuperAdminUser,
) -> Any:
    """Return non-archived driver counts grouped by lifecycle stage (super_admin only).

    Stages are returned in canonical hiring-pipeline order:
    lead → screening → background_check → offer → onboarding →
    active → inactive → terminated
    """
    stmt = (
        select(Driver.lifecycle_stage, func.count().label("cnt"))
        .where(Driver.archived_at.is_(None))
        .group_by(Driver.lifecycle_stage)
    )
    rows = (await db.execute(stmt)).all()

    counts_by_stage: dict[str, int] = {str(row[0]): row[1] for row in rows}

    stages = [
        DriverPipelineStage(stage=stage, count=counts_by_stage.get(stage, 0))
        for stage in _STAGE_ORDER
    ]
    total = sum(s.count for s in stages)

    log.info("admin_analytics_driver_pipeline", user_id=current_user.id)

    return DriverPipelineResponse(stages=stages, total=total)


@router.get("/analytics/compliance-summary", response_model=ComplianceSummary)
async def get_compliance_summary(
    db: AsyncSessionDep,
    current_user: SuperAdminUser,
) -> Any:
    """Return aggregate FMCSA compliance metrics across all carriers (super_admin only)."""
    thirty_days_ago = datetime.now(UTC) - timedelta(days=30)

    total_inspections_stmt = select(func.count()).select_from(FmcsaInspection)
    total_violations_stmt = select(func.count()).select_from(FmcsaViolation)
    total_crashes_stmt = select(func.count()).select_from(FmcsaCrash)

    oos_violations_stmt = (
        select(func.count())
        .select_from(FmcsaViolation)
        .where(FmcsaViolation.oos_status.is_(True))
    )

    carriers_with_inspections_stmt = select(
        func.count(distinct(col(FmcsaInspection.client_id)))
    ).select_from(FmcsaInspection)

    # inspection_date is a ``date`` column; cast the cutoff to date for comparison
    recent_inspections_stmt = (
        select(func.count())
        .select_from(FmcsaInspection)
        .where(
            col(FmcsaInspection.inspection_date) >= thirty_days_ago.date()
        )
    )

    total_inspections = (await db.execute(total_inspections_stmt)).scalar_one()
    total_violations = (await db.execute(total_violations_stmt)).scalar_one()
    total_crashes = (await db.execute(total_crashes_stmt)).scalar_one()
    oos_violations = (await db.execute(oos_violations_stmt)).scalar_one()
    carriers_with_inspections = (
        await db.execute(carriers_with_inspections_stmt)
    ).scalar_one()
    recent_inspections_30d = (await db.execute(recent_inspections_stmt)).scalar_one()

    log.info("admin_analytics_compliance_summary", user_id=current_user.id)

    return ComplianceSummary(
        total_inspections=total_inspections,
        total_violations=total_violations,
        total_crashes=total_crashes,
        oos_violations=oos_violations,
        carriers_with_inspections=carriers_with_inspections,
        recent_inspections_30d=recent_inspections_30d,
    )


@router.get("/analytics/growth", response_model=GrowthResponse)
async def get_growth_data(
    db: AsyncSessionDep,
    current_user: SuperAdminUser,
    months: int = Query(12, ge=1, le=24),
) -> Any:
    """Return monthly creation counts for carriers, users, and drivers (super_admin only).

    ``months`` controls how far back the time-series reaches (1–24, default 12).
    Each data point is keyed by ``"YYYY-MM"`` and contains counts for all three
    entity types.
    """
    now_utc = datetime.now(UTC)
    # Walk back calendar months precisely
    year = now_utc.year
    month = now_utc.month - months
    while month <= 0:
        year -= 1
        month += 12
    start_date = datetime(year, month, 1, tzinfo=UTC)

    # Use extract(year/month) which works on both PostgreSQL and SQLite
    def _monthly_stmt(model: type) -> Any:
        yr = extract("year", col(model.created_at)).label("yr")
        mo = extract("month", col(model.created_at)).label("mo")
        return (
            select(yr, mo, func.count().label("count"))
            .where(col(model.created_at) >= start_date)
            .group_by(yr, mo)
            .order_by(yr, mo)
        )

    carrier_rows = (await db.execute(_monthly_stmt(Client))).all()
    user_rows = (await db.execute(_monthly_stmt(User))).all()
    driver_rows = (await db.execute(_monthly_stmt(Driver))).all()

    def _to_dict(rows: list) -> dict[str, int]:
        result: dict[str, int] = {}
        for row in rows:
            key = f"{int(row[0]):04d}-{int(row[1]):02d}"
            result[key] = row[2]
        return result

    carrier_by_month = _to_dict(carrier_rows)
    user_by_month = _to_dict(user_rows)
    driver_by_month = _to_dict(driver_rows)

    # Union of all month keys that appear in any of the three result sets
    all_months = sorted(
        set(carrier_by_month) | set(user_by_month) | set(driver_by_month)
    )

    data = [
        GrowthDataPoint(
            month=m,
            carriers=carrier_by_month.get(m, 0),
            users=user_by_month.get(m, 0),
            drivers=driver_by_month.get(m, 0),
        )
        for m in all_months
    ]

    log.info("admin_analytics_growth", user_id=current_user.id, months=months)

    return GrowthResponse(data=data)


@router.get("/analytics/recent-activity", response_model=list[AuditLogAdminRead])
async def get_recent_activity(
    db: AsyncSessionDep,
    current_user: SuperAdminUser,
) -> Any:
    """Return the 20 most recent audit log entries across all carriers (super_admin only)."""
    stmt = (
        select(AuditLog)
        .order_by(col(AuditLog.created_at).desc())
        .limit(20)
    )
    rows = (await db.execute(stmt)).scalars().all()

    log.info(
        "admin_analytics_recent_activity",
        user_id=current_user.id,
        count=len(rows),
    )

    return [AuditLogAdminRead.model_validate(entry) for entry in rows]
