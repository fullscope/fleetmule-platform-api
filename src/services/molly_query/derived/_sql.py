"""Small SQL building blocks the derived fields share.

Everything here renders on PostgreSQL (production) and on SQLite (tests), because
the date arithmetic the app does in Python has no single portable SQL spelling.
Two day-count rules exist in the app and both are kept, field by field:

* ``days_between_dates`` - whole calendar days between two UTC dates, the rule the
  driver list uses for the medical-card status (``(expiry - today).days``).
* ``days_until_instant`` - ``(expiry - now).days`` on timezone-aware datetimes,
  floor of the elapsed time, the rule fleetmule-core's compliance scan uses for
  CDL and document expiry alerts (``compliance_service``).
"""

from __future__ import annotations

from typing import Any

import sqlalchemy as sa
from sqlalchemy.ext.compiler import compiles
from sqlalchemy.sql import ColumnElement
from sqlalchemy.sql.functions import FunctionElement


class _AsUtcDate(FunctionElement):
    """The UTC calendar date of a datetime (a plain date passes through)."""

    type = sa.Date()
    inherit_cache = True
    name = "as_utc_date"


class _UtcToday(FunctionElement):
    type = sa.Date()
    inherit_cache = True
    name = "utc_today"


class _DaysBetweenDates(FunctionElement):
    type = sa.Integer()
    inherit_cache = True
    name = "days_between_dates"


class _DaysUntilInstant(FunctionElement):
    type = sa.Integer()
    inherit_cache = True
    name = "days_until_instant"


def _arg(element: FunctionElement, index: int = 0) -> Any:
    return list(element.clauses)[index]


@compiles(_AsUtcDate)
def _as_utc_date_default(element: FunctionElement, compiler: Any, **kw: Any) -> str:
    return f"CAST({compiler.process(_arg(element), **kw)} AS DATE)"


@compiles(_AsUtcDate, "postgresql")
def _as_utc_date_pg(element: FunctionElement, compiler: Any, **kw: Any) -> str:
    arg = _arg(element)
    inner = compiler.process(arg, **kw)
    if getattr(arg.type, "timezone", False):
        return f"CAST(({inner} AT TIME ZONE 'UTC') AS DATE)"
    return f"CAST({inner} AS DATE)"


@compiles(_AsUtcDate, "sqlite")
def _as_utc_date_sqlite(element: FunctionElement, compiler: Any, **kw: Any) -> str:
    return f"date({compiler.process(_arg(element), **kw)})"


@compiles(_UtcToday)
def _utc_today_default(element: FunctionElement, compiler: Any, **kw: Any) -> str:
    return "CURRENT_DATE"


@compiles(_UtcToday, "postgresql")
def _utc_today_pg(element: FunctionElement, compiler: Any, **kw: Any) -> str:
    return "CAST((now() AT TIME ZONE 'UTC') AS DATE)"


@compiles(_UtcToday, "sqlite")
def _utc_today_sqlite(element: FunctionElement, compiler: Any, **kw: Any) -> str:
    return "date('now')"


@compiles(_DaysBetweenDates)
def _days_between_default(element: FunctionElement, compiler: Any, **kw: Any) -> str:
    a = compiler.process(_arg(element, 0), **kw)
    b = compiler.process(_arg(element, 1), **kw)
    return f"CAST(({a}) - ({b}) AS INTEGER)"


@compiles(_DaysBetweenDates, "postgresql")
def _days_between_pg(element: FunctionElement, compiler: Any, **kw: Any) -> str:
    a = compiler.process(_arg(element, 0), **kw)
    b = compiler.process(_arg(element, 1), **kw)
    return f"(({a}) - ({b}))"


@compiles(_DaysBetweenDates, "sqlite")
def _days_between_sqlite(element: FunctionElement, compiler: Any, **kw: Any) -> str:
    a = compiler.process(_arg(element, 0), **kw)
    b = compiler.process(_arg(element, 1), **kw)
    return f"CAST(julianday({a}) - julianday({b}) AS INTEGER)"


@compiles(_DaysUntilInstant)
def _days_instant_default(element: FunctionElement, compiler: Any, **kw: Any) -> str:
    a = compiler.process(_arg(element), **kw)
    return f"CAST(({a}) - CURRENT_TIMESTAMP AS INTEGER)"


@compiles(_DaysUntilInstant, "postgresql")
def _days_instant_pg(element: FunctionElement, compiler: Any, **kw: Any) -> str:
    a = compiler.process(_arg(element), **kw)
    return f"CAST(FLOOR(EXTRACT(EPOCH FROM (({a}) - now())) / 86400) AS INTEGER)"


@compiles(_DaysUntilInstant, "sqlite")
def _days_instant_sqlite(element: FunctionElement, compiler: Any, **kw: Any) -> str:
    a = compiler.process(_arg(element), **kw)
    x = f"(julianday({a}) - julianday('now'))"
    # floor(x): truncation, minus one when truncation rounded a negative up.
    return f"(CAST({x} AS INTEGER) - ({x} < CAST({x} AS INTEGER)))"


def as_utc_date(expr: ColumnElement[Any]) -> ColumnElement[Any]:
    """The UTC calendar date of ``expr`` (NULL stays NULL)."""
    return _AsUtcDate(expr)


def utc_today() -> ColumnElement[Any]:
    return _UtcToday()


def days_between_dates(
    later: ColumnElement[Any], earlier: ColumnElement[Any]
) -> ColumnElement[Any]:
    """``later - earlier`` in whole days, both already dates (NULL if either is)."""
    return _DaysBetweenDates(later, earlier)


def days_until_date(expr: ColumnElement[Any]) -> ColumnElement[Any]:
    """Whole calendar days from today (UTC) to the UTC date of ``expr``."""
    return days_between_dates(as_utc_date(expr), utc_today())


def days_until_instant(expr: ColumnElement[Any]) -> ColumnElement[Any]:
    """``(expr - now).days`` for a timezone-aware datetime column."""
    return _DaysUntilInstant(expr)


def full_name(
    first: ColumnElement[Any], last: ColumnElement[Any]
) -> ColumnElement[Any]:
    """``"First Last"`` the way the app displays a person; blank parts trimmed."""
    return sa.func.trim(first + sa.literal(" ") + sa.func.coalesce(last, ""))


def blank_to_null(expr: ColumnElement[Any]) -> ColumnElement[Any]:
    """``NULLIF(TRIM(expr), '')``: a blank name reads as no name."""
    return sa.func.nullif(sa.func.trim(expr), "")
