"""Admin audit log router — system-wide audit log viewer.

Mounted at:
- ``/api/v1/admin/audit-logs``         — paginated, filterable audit log list
- ``/api/v1/admin/audit-logs/filters`` — distinct values for filter dropdowns

These endpoints bypass carrier membership checks and require ``super_admin``
system role.  They must NOT be exposed to MCP sub-agents.
"""

import math
from datetime import date
from typing import Any

import structlog
from fastapi import APIRouter, Query
from fleetmule_core.models.audit_log import AuditLog
from fleetmule_core.services import audit_service
from sqlmodel import select

from src.api.deps import AsyncSessionDep, SuperAdminUser
from src.schemas.admin import (
    AuditLogAdminPage,
    AuditLogAdminRead,
    AuditLogFilterOptions,
)

log = structlog.get_logger()

router = APIRouter()


@router.get("/audit-logs/filters", response_model=AuditLogFilterOptions)
async def get_audit_log_filter_options(
    db: AsyncSessionDep,
    current_user: SuperAdminUser,
) -> Any:
    """Return distinct action and target_type values for filter dropdowns.

    Queries the audit_logs table for all distinct values so the frontend can
    populate filter selects without hard-coding enum values.
    """
    actions_stmt = (
        select(AuditLog.action)
        .distinct()
        .order_by(AuditLog.action)
        .limit(500)
    )
    target_types_stmt = (
        select(AuditLog.target_type)
        .distinct()
        .order_by(AuditLog.target_type)
        .limit(500)
    )

    actions_result = await db.exec(actions_stmt)
    target_types_result = await db.exec(target_types_stmt)

    actions = list(actions_result.all())
    target_types = list(target_types_result.all())

    log.info("admin_audit_log_filter_options", user_id=current_user.id)

    return AuditLogFilterOptions(actions=actions, target_types=target_types)


@router.get("/audit-logs", response_model=AuditLogAdminPage)
async def list_audit_logs(
    db: AsyncSessionDep,
    current_user: SuperAdminUser,
    action: str | None = Query(None),
    target_type: str | None = Query(None),
    actor_user_id: int | None = Query(None),
    client_id: int | None = Query(None),
    date_from: date | None = Query(None),
    date_to: date | None = Query(None),
    search: str | None = Query(None, max_length=200),
    page: int = Query(1, ge=1),
    size: int = Query(50, ge=1, le=100),
) -> Any:
    """List audit log entries across all carriers (super_admin only).

    Supports filtering by action, target type, actor, carrier, date range,
    and actor name search.  Results are newest-first and paginated.
    """
    offset = (page - 1) * size

    items, total = await audit_service.list_all(
        db,
        action_filter=action,
        target_type_filter=target_type,
        actor_user_id_filter=actor_user_id,
        client_id_filter=client_id,
        date_from=date_from,
        date_to=date_to,
        search=search,
        limit=size,
        offset=offset,
    )

    pages = math.ceil(total / size) if total > 0 else 1

    log.info(
        "admin_list_audit_logs",
        user_id=current_user.id,
        action=action,
        target_type=target_type,
        actor_user_id=actor_user_id,
        client_id=client_id,
        date_from=date_from,
        date_to=date_to,
        search=search,
        page=page,
        size=size,
        total=total,
    )

    return AuditLogAdminPage(
        items=[AuditLogAdminRead.model_validate(item) for item in items],
        total=total,
        page=page,
        size=size,
        pages=pages,
    )
