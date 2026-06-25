from pydantic import BaseModel


class MetricMoM(BaseModel):
    """Month-over-month comparison for a single metric."""

    current: int
    """Count for the current billing cycle (month-to-date snapshot)."""
    previous: int
    """Count for the previous billing cycle."""
    delta: int
    """Absolute change: current - previous."""
    delta_pct: float | None
    """Percentage change relative to previous, or None when previous is 0."""


class CountsMoMResponse(BaseModel):
    """Active driver and tractor-unit counts for the current vs previous billing cycle."""

    carrier_id: int
    current_billing_month: str
    """ISO month string (YYYY-MM) of the current billing cycle."""
    previous_billing_month: str
    """ISO month string (YYYY-MM) of the previous billing cycle."""
    active_drivers: MetricMoM
    active_units: MetricMoM
    """Active vehicles of type 'tractor'."""


class CategoryUsage(BaseModel):
    category: str
    display_name: str
    used_credits: int
    credit_limit: int | None
    used_count: int
    count_limit: int | None
    usage_percent: float


class TeamMembersUsage(BaseModel):
    used: int
    limit: int | None


class StorageUsage(BaseModel):
    """Cumulative document storage metrics."""

    total_bytes: int
    total_count: int
    storage_limit_bytes: int | None
    count_limit: int | None
    storage_percent: float  # total_bytes / storage_limit_bytes * 100
    count_percent: float  # total_count / count_limit * 100


class EntityCountsUsage(BaseModel):
    """Live entity counts (active drivers, vehicles, and submitted applications)."""

    active_drivers: TeamMembersUsage | None
    active_vehicles: TeamMembersUsage | None
    driver_applications: TeamMembersUsage | None


class UsageSummaryResponse(BaseModel):
    carrier_id: int
    billing_period_start: str  # ISO date
    billing_period_end: str  # ISO date
    categories: list[CategoryUsage]
    team_members: (
        TeamMembersUsage | None
    )  # None for past months (no historical snapshot)
    storage: StorageUsage | None  # None for past months (cumulative, not historical)
    entity_counts: EntityCountsUsage | None  # None for past months (live snapshot)


class DailyUsageItem(BaseModel):
    date: str
    credits: int
    count: int


class DailyUsageResponse(BaseModel):
    category: str
    month: str
    daily: list[DailyUsageItem]


class MemberUsageItem(BaseModel):
    user_id: int | None
    user_name: str | None
    user_email: str | None
    credits: int
    count: int
    sources: dict[str, int]  # e.g. {"web_chat": 1234, "telegram": 567}
    last_used: str | None


class MemberUsageResponse(BaseModel):
    category: str
    month: str
    members: list[MemberUsageItem]
