"""Shared pagination utilities for Fleetmule API.

Provides:
- FleetPage: project-default Page type (size=50, max=100)
- SortParams: dataclass for sort_by + sort_order query params
- apply_sorting(): helper to apply ORDER BY to a select statement
- Re-exports: paginate (fastapi_pagination.ext.sqlmodel)
"""

from __future__ import annotations

from collections.abc import Iterable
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


def sort_params_for(
    columns: Iterable[str], default: str = "created_at"
) -> type[SortParams]:
    """``SortParams`` whose ``sort_by`` description names the columns it takes.

    That description is what OpenAPI, the MCP server and the agent tool
    manifest show a caller. "Column to sort by" leaves a model to guess, and a
    guess that misses sorts by ``default`` without saying so. Pass the same
    mapping the endpoint hands ``apply_sorting`` so the two cannot differ.
    """
    names = ", ".join(columns)

    @dataclass
    class _SortParams(SortParams):
        sort_by: str | None = Query(
            default=None,
            description=(
                f"Column to sort by: {names}. Any other value sorts by {default}."
            ),
        )

    return _SortParams


def apply_sorting(
    stmt: Any,
    sort_params: SortParams,
    allowed_columns: dict[str, Any],
    default_column: Any = None,
    nulls_last: frozenset[str] = frozenset(),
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
        nulls_last: Names in ``allowed_columns`` whose rows without a value
            sort after every row with one, in both directions. PostgreSQL
            otherwise puts NULLs first on a descending sort and SQLite first on
            an ascending one, so the two disagree and the first page of a
            sorted list is the rows that have no value at all.

    Returns:
        The select statement with ORDER BY applied (or unchanged if no
        column could be resolved).
    """
    column = None
    last = False
    if sort_params.sort_by and sort_params.sort_by in allowed_columns:
        column = allowed_columns[sort_params.sort_by]
        last = sort_params.sort_by in nulls_last
    elif default_column is not None:
        column = default_column

    if column is not None:
        columns = column if isinstance(column, tuple) else (column,)
        if sort_params.sort_order == "asc":
            ordered = [c.asc() for c in columns]
        else:
            ordered = [c.desc() for c in columns]
        if last:
            ordered = [o.nulls_last() for o in ordered]
        stmt = stmt.order_by(*ordered)

    return stmt
