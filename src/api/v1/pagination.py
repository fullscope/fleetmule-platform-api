"""Shared pagination utilities for Fleetmule API.

Provides:
- FleetPage: project-default Page type (size=50, max=100)
- SortParams: dataclass for sort_by + sort_order query params
- apply_sorting(): helper to apply ORDER BY to a select statement
- Re-exports: paginate (fastapi_pagination.ext.sqlmodel)
"""

from __future__ import annotations

from dataclasses import dataclass
from typing import Any, Literal, TypeVar

from fastapi import Query
from fastapi_pagination import Page
from fastapi_pagination.customization import CustomizedPage, UseParamsFields
from fastapi_pagination.ext.sqlmodel import apaginate as paginate  # noqa: F401

DEFAULT_PAGE_SIZE = 50
MAX_PAGE_SIZE = 100

T = TypeVar("T")

FleetPage = CustomizedPage[
    Page[T],
    UseParamsFields(
        size=Query(DEFAULT_PAGE_SIZE, ge=1, le=MAX_PAGE_SIZE),
    ),
]


@dataclass
class SortParams:
    sort_by: str | None = Query(default=None, description="Column to sort by")
    sort_order: Literal["asc", "desc"] = Query(
        default="desc",
        description="Sort direction: asc or desc",
    )


def apply_sorting(
    stmt: Any,
    sort_params: SortParams,
    allowed_columns: dict[str, Any],
    default_column: Any = None,
) -> Any:
    """Apply ORDER BY to a select statement based on validated sort params.

    Args:
        stmt: SQLAlchemy select statement.
        sort_params: SortParams with sort_by and sort_order fields.
        allowed_columns: Mapping of param name -> SQLAlchemy column,
            e.g. {"created_at": Driver.created_at}. A tuple of columns
            orders by each in turn, all in the requested direction.
        default_column: Column to sort by if sort_by is None or not in
            allowed_columns.

    Returns:
        The select statement with ORDER BY applied (or unchanged if no
        column could be resolved).
    """
    column = None
    if sort_params.sort_by and sort_params.sort_by in allowed_columns:
        column = allowed_columns[sort_params.sort_by]
    elif default_column is not None:
        column = default_column

    if column is not None:
        columns = column if isinstance(column, tuple) else (column,)
        if sort_params.sort_order == "asc":
            stmt = stmt.order_by(*(c.asc() for c in columns))
        else:
            stmt = stmt.order_by(*(c.desc() for c in columns))

    return stmt
