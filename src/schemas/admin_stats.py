"""Admin stats schemas — users<->carriers hierarchy + slim carrier-activity list.

Backs the super_admin-only ``GET /admin/stats/hierarchy`` and
``GET /admin/stats/carrier-activity`` endpoints (``src/api/v1/endpoints/
admin_stats.py``). Balance fields are billing-sensitive — these schemas must
only ever back routes that carry no ``agent:*`` tag (and therefore stay off
the MCP tool surface).
"""

from datetime import datetime

from fleetmule_core.models.carrier import AuthorityStatus, CarrierLifecycleStatus
from sqlmodel import SQLModel


class HierarchyUser(SQLModel):
    """A single user row in the admin hierarchy view."""

    id: int
    email: str
    first_name: str
    last_name: str | None = None
    role: str | None = None  # system role (users.role)
    is_active: bool
    last_active_at: datetime | None = None
    created_at: datetime
    has_google_login: bool
    balance_cents: int | None = None  # None = no billing account


class HierarchyCarrier(SQLModel):
    """A single carrier row in the admin hierarchy view."""

    id: int
    name: str
    usdot_number: str
    mc_number: str | None = None
    authority_status: AuthorityStatus
    owner_id: int | None = None
    active_driver_count: int = 0
    active_vehicle_count: int = 0
    member_count: int = 0
    owner_balance_cents: int | None = None  # None = owner has no billing account
    created_at: datetime
    status: CarrierLifecycleStatus = CarrierLifecycleStatus.active


class HierarchyMembership(SQLModel):
    """A user's carrier-role edge (a user may hold multiple roles per carrier)."""

    user_id: int
    carrier_id: int
    roles: list[str]


class AdminHierarchyResponse(SQLModel):
    """Response for GET /admin/stats/hierarchy."""

    users: list[HierarchyUser]
    carriers: list[HierarchyCarrier]
    memberships: list[HierarchyMembership]


class CarrierActivityItem(SQLModel):
    """A single carrier row in the slim carrier-activity list (no balances)."""

    id: int
    name: str
    usdot_number: str
    authority_status: AuthorityStatus
    active_driver_count: int = 0
    active_vehicle_count: int = 0
    member_count: int = 0


class CarrierActivityResponse(SQLModel):
    """Response for GET /admin/stats/carrier-activity."""

    carriers: list[CarrierActivityItem]
