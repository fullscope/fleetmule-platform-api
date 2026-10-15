"""Molly Query: one governed, read-only query over a company's (or every
company's) data, instead of paging list endpoints.

Three routes, all tagged ``agent:query`` (the agents repo hand-writes this tool;
the Tier-2 generator skips the tag):

* ``POST /carriers/{client_id}/query`` - one company.
* ``POST /query`` - the same query across the caller's companies.
* ``GET /query/catalog`` - what the caller may ask for.

Permission is the entity's own carrier permission, checked per request inside
the engine. ``client_id`` comes only from the path.
"""

from __future__ import annotations

from typing import Any

from fastapi import APIRouter, HTTPException, Query, status

from src.api.agent_action import NO_SIDE_EFFECT, agent_action, agent_brief
from src.api.deps import AsyncSessionDep, ClientDep, CurrentUser
from src.services.molly_query import engine
from src.services.molly_query.errors import EntityPermissionDenied, QueryError
from src.services.molly_query.schemas import (
    CrossCompanyQuery,
    CrossCompanyResponse,
    QueryRequest,
    QueryResponse,
)

#: Mounted at ``/carriers/{client_id}/query``.
carrier_router = APIRouter()
#: Mounted at ``/query``.
router = APIRouter()


def _unprocessable(exc: QueryError) -> HTTPException:
    return HTTPException(
        status_code=status.HTTP_422_UNPROCESSABLE_ENTITY, detail=exc.to_detail()
    )


@carrier_router.post(
    "",
    response_model=QueryResponse,
    operation_id="query_data",
    openapi_extra=agent_action(
        NO_SIDE_EFFECT,
        brief="Read-only query over one company's records: filter, group, aggregate, sort, page. Use for bulk questions; see query_catalog for fields.",
        params={
            "entity": "The kind of record to query, e.g. drivers. Names come from query_catalog.",
            "select": "Fields to return. Empty returns the entity's default fields. Not allowed together with group_by/aggregates except group keys.",
            "where": "Filters, ANDed. Each is {field, op, value}, {has: relation, where: [...], negate} or {any_of: [...]}.",
            "group_by": "Field names or {field, bucket: day|week|month|quarter|year}.",
            "aggregates": "List of {fn, field, alias}. fn: count, count_distinct, sum, avg, min, max, median, percentile (with p).",
            "order_by": "List of {field, dir}. When grouping, only group fields and aggregate aliases.",
            "limit": "Rows per page, 1-200 (default 50). `total` is the true count whatever the page. For more rows, page on with next_offset, or use export.",
            "offset": "Rows to skip, for the next page: use next_offset from the previous response.",
            "export": "true to get up to 10000 rows for a spreadsheet instead of a page (limit and offset are ignored). Hand the rows to the surface's file export; do not read them out.",
        },
    ),
)
async def query_data(
    body: QueryRequest,
    db: AsyncSessionDep,
    current_user: CurrentUser,
    client: ClientDep,
) -> QueryResponse:
    """Run a read-only query over this company's data.

    The company is the one in the path; the request cannot name another. The
    caller needs the carrier permission of the entity being queried. Columns
    Molly may not see are refused, not hidden: the 422 lists what is valid.
    """
    try:
        return await engine.run_query(db, client.id, current_user, body)
    except QueryError as exc:
        raise _unprocessable(exc) from None
    except EntityPermissionDenied:
        raise HTTPException(
            status_code=status.HTTP_403_FORBIDDEN, detail="Permission denied"
        ) from None


@router.post(
    "",
    response_model=CrossCompanyResponse,
    operation_id="query_data_across_companies",
    openapi_extra=agent_action(
        NO_SIDE_EFFECT,
        brief="Read-only query run in each of the user's companies at once, one result per company. For all-company questions; query_data is one company.",
        params={
            "companies": "Company ids to include. Omit for every company the user belongs to (up to 50 per call; `skipped` counts the rest).",
            "query": "The same query body as query_data.",
        },
    ),
)
async def query_data_across_companies(
    body: CrossCompanyQuery,
    db: AsyncSessionDep,
    current_user: CurrentUser,
) -> CrossCompanyResponse:
    """Run one query across the caller's companies.

    Per company the caller's membership and the entity permission are checked;
    a company that fails either answers ``forbidden`` and the rest still run.
    """
    return await engine.run_cross_company(db, current_user, body)


@router.get(
    "/catalog",
    operation_id="query_catalog",
    openapi_extra=agent_brief(
        "Lists what query_data can query, or with entity=<name> its fields, types, filters and relations for this user.",
        params={
            "entity": "Entity name, e.g. drivers. Omit for the compact list of entities.",
        },
    ),
)
async def query_catalog(
    db: AsyncSessionDep,
    current_user: CurrentUser,
    entity: str | None = Query(None, max_length=100),
) -> dict[str, Any]:
    """The entities and fields Molly may use for this user."""
    try:
        return await engine.describe_catalog(db, current_user, None, entity)
    except QueryError as exc:
        raise _unprocessable(exc) from None
