"""Molly Query request and response shapes (the wire contract)."""

from __future__ import annotations

from typing import Annotated, Any, Literal

from pydantic import BaseModel, ConfigDict, Field

INLINE_ROW_CAP = 50  # the default page
INLINE_MAX_LIMIT = 200  # most rows one inline page may ask for
EXPORT_ROW_CAP = 10_000
CROSS_COMPANY_CAP = 50

Op = Literal[
    "eq",
    "ne",
    "lt",
    "lte",
    "gt",
    "gte",
    "in",
    "not_in",
    "between",
    "contains",
    "starts_with",
    "is_null",
    "not_null",
]
AggFn = Literal[
    "count",
    "count_distinct",
    "sum",
    "avg",
    "min",
    "max",
    "median",
    "percentile",
]
Bucket = Literal["day", "week", "month", "quarter", "year"]


class _Strict(BaseModel):
    model_config = ConfigDict(extra="forbid")


class Condition(_Strict):
    """``field op value``. ``value`` is a list for in/not_in/between, absent for
    is_null/not_null. Dates are ISO strings; ``"today"`` and ``"today+30d"`` /
    ``"today-90d"`` are accepted for date fields."""

    field: str
    op: Op
    value: Any = None


class Has(_Strict):
    """Rows that have (or, with ``negate``, lack) a related row matching ``where``."""

    has: str
    where: list[Filter] = Field(default_factory=list)
    negate: bool = False


class AnyOf(_Strict):
    """OR of the filters inside. Top-level ``where`` entries are ANDed."""

    any_of: list[Filter]


Filter = Annotated[Condition | Has | AnyOf, Field(union_mode="left_to_right")]


class TimeBucket(_Strict):
    field: str
    bucket: Bucket


class Aggregate(_Strict):
    fn: AggFn
    field: str | None = None  # None only for count
    p: float | None = Field(default=None, ge=0, le=1)  # percentile only
    alias: str | None = None  # defaults to "count", "avg_<field>", ...


class OrderBy(_Strict):
    field: str  # a selected field, group key or aggregate alias
    dir: Literal["asc", "desc"] = "asc"


class QueryRequest(_Strict):
    entity: str
    select: list[str] = Field(default_factory=list)  # empty = entity default_select
    where: list[Filter] = Field(default_factory=list)
    group_by: list[str | TimeBucket] = Field(default_factory=list)
    aggregates: list[Aggregate] = Field(default_factory=list)
    order_by: list[OrderBy] = Field(default_factory=list)
    limit: int = Field(default=INLINE_ROW_CAP, ge=1, le=INLINE_MAX_LIMIT)
    offset: int = Field(default=0, ge=0)
    export: bool = (
        False  # up to EXPORT_ROW_CAP rows for a spreadsheet; limit/offset ignored
    )


class ColumnOut(_Strict):
    name: str
    type: str


class ExportOut(_Strict):
    status: Literal["queued", "ready", "failed"]
    job_id: str | None = None
    file_name: str | None = None
    url: str | None = None


class QueryResponse(_Strict):
    entity: str
    columns: list[ColumnOut]
    rows: list[dict[str, Any]]
    total: int  # matching rows, or groups when grouped
    truncated: bool  # total > offset + len(rows)
    next_offset: int | None = None
    export: ExportOut | None = None
    notes: list[str] = Field(default_factory=list)


class CrossCompanyQuery(_Strict):
    """Run one query in several of the user's companies. ``companies`` None =
    every company the user belongs to (capped at CROSS_COMPANY_CAP)."""

    companies: list[int] | None = None
    query: QueryRequest


class CompanyResult(_Strict):
    client_id: int
    company_name: str
    status: Literal["ok", "forbidden", "error"]
    response: QueryResponse | None = None
    error: str | None = None


class CrossCompanyResponse(_Strict):
    results: list[CompanyResult]
    skipped: int = 0  # companies beyond CROSS_COMPANY_CAP


Has.model_rebuild()
AnyOf.model_rebuild()
