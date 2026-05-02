from pydantic import BaseModel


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


class UsageSummaryResponse(BaseModel):
    carrier_id: int
    billing_period_start: str  # ISO date
    billing_period_end: str  # ISO date
    categories: list[CategoryUsage]
    team_members: (
        TeamMembersUsage | None
    )  # None for past months (no historical snapshot)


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
