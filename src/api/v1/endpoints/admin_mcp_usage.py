"""Admin MCP usage tracking read endpoints (issue #308).

Reads from ``mcp_tool_usage`` — append-only rows written by
``ToolCallLoggingMiddleware`` (in-band tool calls) and
``MCPUsageTrackingMiddleware`` (outer HTTP-layer failures).

Trust boundary: in-band rows use verified JWT identity; ``user_id`` (and
``metadata_["email"]`` for OAuth callers) is trustworthy.  Outer-layer rows
never populate ``user_id`` — an attacker could forge a JWT to skew a
specific user's failure count.  The peeked identity lives in
``metadata_["unverified_*"]`` and is only surfaced by ``recent``.
Consequence: ``by_user`` / ``by_email`` show only verified activity;
failure attribution is aggregate-only in ``summary`` / ``by_tool`` or
per-request-with-caveat in ``recent``.
"""

from __future__ import annotations

from datetime import UTC, datetime, timedelta
from typing import Any

import structlog
from fastapi import APIRouter, Depends, HTTPException, Query, status
from fleetmule_core.models.mcp_tool_usage import MCPToolUsage
from sqlalchemy import case, distinct, func
from sqlalchemy.exc import OperationalError, ProgrammingError
from sqlalchemy.ext.asyncio import AsyncSession
from sqlmodel import select

from src.api.deps import AsyncSessionDep
from src.deps.rbac import require_system_permission
from src.mcp.usage_persistence import CallerType, Outcome

logger = structlog.get_logger(__name__)

router = APIRouter(
    dependencies=[Depends(require_system_permission("system.mcp.usage.read"))]
)

_DEFAULT_LOOKBACK_DAYS = 7
_MAX_RANGE_DAYS = 365


def _supports_json_astext(db: AsyncSession) -> bool:
    """``metadata->>'email'`` compiles only on the Postgres JSON binding."""
    return db.bind is not None and db.bind.dialect.name == "postgresql"


def _outcome_counter(outcome: str) -> Any:
    """``SUM(CASE WHEN outcome = <val> THEN 1 ELSE 0 END) AS <val>``."""
    return func.sum(case((MCPToolUsage.outcome == outcome, 1), else_=0)).label(outcome)


def _ensure_utc(dt: datetime) -> datetime:
    return dt if dt.tzinfo is not None else dt.replace(tzinfo=UTC)


def _resolve_range(
    date_from: datetime | None, date_to: datetime | None
) -> tuple[datetime, datetime]:
    """Default to last 7 days; reject ranges > 365 days or from >= to."""
    now = datetime.now(UTC)
    to_ = _ensure_utc(date_to or now)
    from_ = _ensure_utc(date_from or (to_ - timedelta(days=_DEFAULT_LOOKBACK_DAYS)))
    if from_ >= to_:
        raise HTTPException(
            status_code=status.HTTP_400_BAD_REQUEST,
            detail="date_from must be earlier than date_to",
        )
    if (to_ - from_) > timedelta(days=_MAX_RANGE_DAYS):
        raise HTTPException(
            status_code=status.HTTP_400_BAD_REQUEST,
            detail=f"range exceeds {_MAX_RANGE_DAYS}-day cap",
        )
    return from_, to_


def _within_range(stmt: Any, from_: datetime, to_: datetime) -> Any:
    """Apply the ``[from_, to_)`` window shared by every aggregation query."""
    return stmt.where(MCPToolUsage.created_at >= from_).where(
        MCPToolUsage.created_at < to_
    )


def _period(from_: datetime, to_: datetime) -> dict[str, str]:
    return {"from": from_.isoformat(), "to": to_.isoformat()}


@router.get("/mcp/usage/summary")
async def get_mcp_usage_summary(
    db: AsyncSessionDep,
    date_from: datetime | None = Query(default=None),
    date_to: datetime | None = Query(default=None),
) -> dict[str, Any]:
    """Outcome totals, unique verified users, and OAuth-caller email count."""
    from_, to_ = _resolve_range(date_from, date_to)

    total = (
        await db.exec(_within_range(select(func.count(MCPToolUsage.id)), from_, to_))
    ).one()

    unique_users = (
        await db.exec(
            _within_range(
                select(func.count(distinct(MCPToolUsage.user_id))), from_, to_
            ).where(MCPToolUsage.user_id.is_not(None))
        )
    ).one()

    # OAuth callers land with ``user_id=NULL`` and their verified email in
    # ``metadata_["email"]``.  ``.astext`` is Postgres-JSON only; report
    # ``None`` on SQLite so callers can tell "not computed" from "no rows".
    unique_oauth_emails: int | None = None
    if _supports_json_astext(db):
        email_expr = MCPToolUsage.metadata_["email"].astext
        try:
            unique_oauth_emails = (
                await db.exec(
                    _within_range(select(func.count(distinct(email_expr))), from_, to_)
                    .where(MCPToolUsage.user_id.is_(None))
                    .where(email_expr.is_not(None))
                )
            ).one()
        except (OperationalError, ProgrammingError, AttributeError):
            logger.debug("mcp_usage_summary_email_unsupported", exc_info=True)

    outcomes_raw = (
        await db.exec(
            _within_range(
                select(MCPToolUsage.outcome, func.count(MCPToolUsage.id)), from_, to_
            ).group_by(MCPToolUsage.outcome)
        )
    ).all()

    callers_raw = (
        await db.exec(
            _within_range(
                select(MCPToolUsage.caller_type, func.count(MCPToolUsage.id)),
                from_,
                to_,
            ).group_by(MCPToolUsage.caller_type)
        )
    ).all()

    return {
        "period": _period(from_, to_),
        "total_events": int(total),
        "unique_users": int(unique_users),
        "unique_oauth_emails": (
            int(unique_oauth_emails) if unique_oauth_emails is not None else None
        ),
        "outcomes": {outcome: int(count) for outcome, count in outcomes_raw},
        "caller_types": {caller: int(count) for caller, count in callers_raw},
    }


@router.get("/mcp/usage/by_user")
async def get_mcp_usage_by_user(
    db: AsyncSessionDep,
    date_from: datetime | None = Query(default=None),
    date_to: datetime | None = Query(default=None),
    limit: int = Query(default=50, ge=1, le=500),
) -> dict[str, Any]:
    """Top ``limit`` verified callers by total event count.

    OAuth callers are in ``by_email``; unverified failure rows are excluded
    by design (see module docstring).
    """
    from_, to_ = _resolve_range(date_from, date_to)

    total_col = func.count(MCPToolUsage.id).label("total")
    stmt = (
        _within_range(
            select(
                MCPToolUsage.user_id,
                MCPToolUsage.caller_type,
                total_col,
                _outcome_counter("success"),
                _outcome_counter("tool_error"),
            ),
            from_,
            to_,
        )
        .where(MCPToolUsage.user_id.is_not(None))
        .group_by(MCPToolUsage.user_id, MCPToolUsage.caller_type)
        .order_by(total_col.desc(), MCPToolUsage.user_id.desc())
        .limit(limit)
    )
    rows = (await db.exec(stmt)).all()

    return {
        "period": _period(from_, to_),
        "items": [
            {
                "user_id": user_id,
                "caller_type": caller_type,
                "total": int(total or 0),
                "success": int(success or 0),
                "tool_error": int(tool_error or 0),
            }
            for user_id, caller_type, total, success, tool_error in rows
        ],
    }


@router.get("/mcp/usage/by_email")
async def get_mcp_usage_by_email(
    db: AsyncSessionDep,
    date_from: datetime | None = Query(default=None),
    date_to: datetime | None = Query(default=None),
    limit: int = Query(default=50, ge=1, le=500),
) -> dict[str, Any]:
    """Top ``limit`` verified OAuth callers grouped by ``metadata_["email"]``.

    Uses Postgres' ``metadata->>'email'``; on SQLite the endpoint responds
    with ``dialect_supported: false`` and an empty items list so callers
    can distinguish "not computed" from "no rows".
    """
    from_, to_ = _resolve_range(date_from, date_to)

    if not _supports_json_astext(db):
        return {
            "period": _period(from_, to_),
            "dialect_supported": False,
            "items": [],
        }

    email_expr = MCPToolUsage.metadata_["email"].astext.label("email")
    total_col = func.count(MCPToolUsage.id).label("total")
    stmt = (
        _within_range(
            select(
                email_expr,
                total_col,
                _outcome_counter("success"),
                _outcome_counter("tool_error"),
            ),
            from_,
            to_,
        )
        .where(MCPToolUsage.user_id.is_(None))
        .where(email_expr.is_not(None))
        .group_by(email_expr)
        .order_by(total_col.desc(), email_expr.desc())
        .limit(limit)
    )
    try:
        rows = (await db.exec(stmt)).all()
        dialect_supported = True
    except (OperationalError, ProgrammingError, AttributeError):
        logger.debug("mcp_usage_by_email_unsupported", exc_info=True)
        rows = []
        dialect_supported = False

    return {
        "period": _period(from_, to_),
        "dialect_supported": dialect_supported,
        "items": [
            {
                "email": email,
                "total": int(total or 0),
                "success": int(success or 0),
                "tool_error": int(tool_error or 0),
            }
            for email, total, success, tool_error in rows
        ],
    }


@router.get("/mcp/usage/by_tool")
async def get_mcp_usage_by_tool(
    db: AsyncSessionDep,
    date_from: datetime | None = Query(default=None),
    date_to: datetime | None = Query(default=None),
    limit: int = Query(default=50, ge=1, le=500),
) -> dict[str, Any]:
    """Per-tool call counts (success vs failure) for the range."""
    from_, to_ = _resolve_range(date_from, date_to)

    total_col = func.count(MCPToolUsage.id).label("total")
    stmt = (
        _within_range(
            select(
                MCPToolUsage.tool_name,
                total_col,
                _outcome_counter("success"),
                _outcome_counter("tool_error"),
            ),
            from_,
            to_,
        )
        .where(MCPToolUsage.tool_name.is_not(None))
        .group_by(MCPToolUsage.tool_name)
        .order_by(total_col.desc(), MCPToolUsage.tool_name.desc())
        .limit(limit)
    )
    rows = (await db.exec(stmt)).all()

    return {
        "period": _period(from_, to_),
        "items": [
            {
                "tool_name": tool_name,
                "total": int(total or 0),
                "success": int(success or 0),
                "tool_error": int(tool_error or 0),
            }
            for tool_name, total, success, tool_error in rows
        ],
    }


@router.get("/mcp/usage/recent")
async def get_mcp_usage_recent(
    db: AsyncSessionDep,
    limit: int = Query(default=100, ge=1, le=500),
    date_from: datetime | None = Query(default=None),
    date_to: datetime | None = Query(default=None),
    outcome: Outcome | None = Query(default=None),
    caller_type: CallerType | None = Query(default=None),
) -> dict[str, Any]:
    """Latest ``limit`` tracking rows, for operational debugging.

    The 365-day cap is not applied here — ``limit`` already bounds the row
    count, and the ``created_at`` DESC ordering plus the composite indexes
    on ``(user_id, created_at)`` / ``(tool_name, created_at)`` /
    ``(outcome, created_at)`` keep the scan bounded.
    """
    stmt = select(MCPToolUsage).order_by(MCPToolUsage.created_at.desc()).limit(limit)
    if outcome:
        stmt = stmt.where(MCPToolUsage.outcome == outcome)
    if caller_type:
        stmt = stmt.where(MCPToolUsage.caller_type == caller_type)
    if date_from is not None:
        stmt = stmt.where(MCPToolUsage.created_at >= _ensure_utc(date_from))
    if date_to is not None:
        stmt = stmt.where(MCPToolUsage.created_at < _ensure_utc(date_to))
    rows = (await db.exec(stmt)).all()

    return {
        "items": [
            {
                "id": r.id,
                "created_at": r.created_at.isoformat(),
                "user_id": r.user_id,
                "caller_type": r.caller_type,
                "surface": r.surface,
                "iss": r.iss,
                "tool_name": r.tool_name,
                "outcome": r.outcome,
                "http_status": r.http_status,
                "ip": r.ip,
                "origin": r.origin,
                "duration_ms": r.duration_ms,
                "metadata": r.metadata_,
            }
            for r in rows
        ],
    }
