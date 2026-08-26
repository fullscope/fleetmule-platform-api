"""Response schemas for the permit-portal health-check admin surface.

Read-only — the admin endpoints in
``src/api/v1/endpoints/admin_permit_health.py`` only ever query
``PermitPortalHealthCheck`` rows written by
``src/workers/tasks/permit_health.py``; there is no create/update schema.
"""

from __future__ import annotations

from datetime import datetime
from typing import Any

from pydantic import BaseModel


class PermitHealthCheckRead(BaseModel):
    """One ``PermitPortalHealthCheck`` row."""

    id: int
    portal: str
    status: str
    checks: dict[str, Any]
    failure_summary: dict[str, Any] | None
    duration_ms: int | None
    carrier_id: int | None
    checked_at: datetime


class PermitHealthLatestEntry(BaseModel):
    """The most recent health-check row for one portal, plus its last-ok time."""

    portal: str
    latest: PermitHealthCheckRead | None
    last_ok_at: datetime | None


class PermitHealthLatestResponse(BaseModel):
    """``GET /api/v1/admin/permit-health`` — one entry per portal."""

    items: list[PermitHealthLatestEntry]


class PermitHealthHistoryResponse(BaseModel):
    """``GET /api/v1/admin/permit-health/{portal}`` — recent history for one portal."""

    portal: str
    items: list[PermitHealthCheckRead]
