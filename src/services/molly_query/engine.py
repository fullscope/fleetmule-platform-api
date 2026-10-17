"""Run Molly Query requests: permissions, the guarded transaction, the audit row.

``run_query`` is one company; ``run_cross_company`` loops it over the caller's
memberships; ``describe_catalog`` tells a model what it may ask for.

Nothing here logs or stores result values. The audit row and the span carry the
query (its filters are the caller's own words), the entity, counts and timing.
"""

from __future__ import annotations

import time
from collections.abc import Iterator
from contextlib import contextmanager
from datetime import UTC, date, datetime
from decimal import Decimal
from enum import Enum
from typing import Any
from uuid import UUID

import sqlalchemy as sa
import structlog
from fleetmule_core.models.audit_log import AuditLog
from fleetmule_core.models.carrier import Carrier
from fleetmule_core.models.carrier_permission import CarrierPermission
from fleetmule_core.models.carrier_role_permission import CarrierRolePermission
from fleetmule_core.models.user import User
from fleetmule_core.models.user_carrier_role import UserCarrierRole
from fleetmule_core.rbac.carrier_role_service import get_carrier_permissions_for
from sqlalchemy.exc import DBAPIError
from sqlalchemy.ext.asyncio import AsyncEngine, AsyncSession

from src.services.molly_query import catalog as catalog_pkg
from src.services.molly_query.compiler import (
    POSTGRES,
    CompiledQuery,
    aggregates_for_type,
    allowed_fields,
    compile_query,
    ops_for_type,
)
from src.services.molly_query.errors import EntityPermissionDenied, QueryError
from src.services.molly_query.schemas import (
    CROSS_COMPANY_CAP,
    EXPORT_ROW_CAP,
    CompanyResult,
    CrossCompanyQuery,
    CrossCompanyResponse,
    ExportOut,
    QueryRequest,
    QueryResponse,
)
from src.services.molly_query.types import EntitySpec

log = structlog.get_logger()

STATEMENT_TIMEOUT = "3s"
#: An export reads up to EXPORT_ROW_CAP rows, so it gets a longer leash.
EXPORT_STATEMENT_TIMEOUT = "15s"
AUDIT_ACTION = "molly_query.run"
AUDIT_TARGET = "molly_query"
_PG_TIMEOUT_SQLSTATE = "57014"


def transaction_preamble(dialect: str, export: bool = False) -> list[str]:
    """Statements that open the guarded transaction. PostgreSQL only."""
    if dialect != POSTGRES:
        return []
    timeout = EXPORT_STATEMENT_TIMEOUT if export else STATEMENT_TIMEOUT
    return [
        "SET TRANSACTION READ ONLY",
        f"SET LOCAL statement_timeout = '{timeout}'",
    ]


# -- permissions ---------------------------------------------------------------


async def _carrier_permissions(
    session: AsyncSession, user: User, client_id: int
) -> set[str]:
    return await get_carrier_permissions_for(session, user, client_id)


async def _memberships(session: AsyncSession, user: User) -> list[tuple[int, str]]:
    """``(carrier id, name)`` of every live carrier the user holds a role in."""
    rows = await session.execute(
        sa.select(Carrier.id, Carrier.name)
        .join(UserCarrierRole, UserCarrierRole.carrier_id == Carrier.id)
        .where(UserCarrierRole.user_id == user.id, Carrier.deleted_at.is_(None))
        .distinct()
        .order_by(Carrier.name, Carrier.id)
    )
    return [(int(r[0]), str(r[1])) for r in rows.all()]


# -- telemetry -----------------------------------------------------------------


class _NullSpan:
    def set_attribute(self, key: str, value: Any) -> None:  # pragma: no cover
        return None


@contextmanager
def _span(**attrs: Any) -> Iterator[Any]:
    try:
        import logfire

        cm = logfire.span("molly_query {entity}", **attrs)
    except Exception:  # noqa: BLE001 - telemetry must never break a query
        yield _NullSpan()
        return
    with cm as span:
        yield span


async def _audit(
    session: AsyncSession,
    user: User,
    client_id: int,
    request: QueryRequest,
    *,
    outcome: str,
    rows: int | None,
    total: int | None,
    duration_ms: int,
    error: str | None = None,
) -> None:
    """One audit row per query. Never holds result values; never raises."""
    try:
        name = " ".join(p for p in (user.first_name, user.last_name) if p).strip()
        meta: dict[str, Any] = {
            "source": "molly_query",
            "entity": request.entity,
            "query": request.model_dump(mode="json", exclude_defaults=True),
            "outcome": outcome,
            "row_count": rows,
            "total": total,
            "duration_ms": duration_ms,
        }
        if error:
            meta["error"] = error
        session.add(
            AuditLog(
                client_id=client_id,
                actor_user_id=user.id,
                actor_name=name or user.email or "User",
                action=AUDIT_ACTION,
                target_type=AUDIT_TARGET,
                target_id=request.entity,
                metadata_=meta,
            )
        )
        await session.commit()
        # Stops AuditMiddleware adding a second, generic row for this request.
        structlog.contextvars.bind_contextvars(_audit_recorded=True)
    except Exception:  # noqa: BLE001
        log.warning("molly_query.audit_failed", entity=request.entity)
        try:
            await session.rollback()
        except Exception:  # noqa: BLE001
            pass


# -- execution -----------------------------------------------------------------


def _is_timeout(exc: DBAPIError) -> bool:
    orig = exc.orig
    if getattr(orig, "sqlstate", None) == _PG_TIMEOUT_SQLSTATE:
        return True
    return "statement timeout" in str(orig).lower()


async def _fetch(
    session: AsyncSession,
    dialect: str,
    compiled: CompiledQuery,
    export: bool = False,
) -> tuple[list[dict[str, Any]], int]:
    """Run the row and count statements; returns ``(rows, total)``."""
    if dialect == POSTGRES:
        bind = session.bind
        if not isinstance(bind, AsyncEngine):
            raise RuntimeError(
                "Molly Query needs an engine-bound session on PostgreSQL"
            )
        # Its own connection: read-only and time-boxed without touching the
        # request's transaction (which the audit row is written in afterwards).
        async with bind.connect() as conn:
            async with conn.begin():
                for stmt in transaction_preamble(dialect, export):
                    await conn.exec_driver_sql(stmt)
                rows = (await conn.execute(compiled.rows)).mappings().all()
                total = await _total(conn.execute, compiled, len(rows))
        return [dict(r) for r in rows], total

    rows = (await session.execute(compiled.rows)).mappings().all()
    total = await _total(session.execute, compiled, len(rows))
    return [dict(r) for r in rows], total


async def _total(execute: Any, compiled: CompiledQuery, fetched: int) -> int:
    if compiled.count is None:
        return 1
    return int((await execute(compiled.count)).scalar_one())


def _jsonable(value: Any, out_type: str) -> Any:
    if value is None or isinstance(value, (bool, int, float, str)):
        return value.value if isinstance(value, Enum) else value
    if isinstance(value, Enum):
        return value.value
    if isinstance(value, Decimal):
        return int(value) if value == value.to_integral_value() else float(value)
    if isinstance(value, datetime):
        return value.date().isoformat() if out_type == "date" else value.isoformat()
    if isinstance(value, date):
        return value.isoformat()
    if isinstance(value, UUID):
        return str(value)
    return str(value)


def _format_error(exc: QueryError) -> str:
    text = f"{exc.code}: {exc.message}"
    if exc.valid:
        text += " Valid: " + ", ".join(exc.valid)
    return text


async def run_query(
    session: AsyncSession,
    client_id: int,
    user: User,
    request: QueryRequest,
    *,
    row_cap: int | None = None,
) -> QueryResponse:
    """Run ``request`` in carrier ``client_id`` as ``user``.

    With ``request.export`` the page is ignored: up to ``row_cap`` (at most
    ``EXPORT_ROW_CAP``) rows come back and ``export`` names the spreadsheet.

    The caller has already established membership (``ClientDep``, or the
    membership list in :func:`run_cross_company`); ``client_id`` never comes
    from the request body. Raises :class:`QueryError` (422) and
    :class:`EntityPermissionDenied` (403).
    """
    started = time.monotonic()
    catalog = catalog_pkg.get_catalog()
    permissions = await _carrier_permissions(session, user, client_id)
    dialect = session.get_bind().dialect.name

    with _span(
        entity=request.entity,
        client_id=client_id,
        user_id=user.id,
        query=request.model_dump_json(exclude_defaults=True),
    ) as span:
        try:
            compiled = compile_query(
                request,
                catalog=catalog,
                client_id=client_id,
                permissions=permissions,
                dialect=dialect,
                row_cap=row_cap,
            )
            raw, total = await _fetch(session, dialect, compiled, request.export)
        except EntityPermissionDenied:
            raise
        except QueryError as exc:
            await _audit(
                session,
                user,
                client_id,
                request,
                outcome="rejected",
                rows=None,
                total=None,
                duration_ms=_ms(started),
                error=exc.code,
            )
            span.set_attribute("outcome", "rejected")
            raise
        except DBAPIError as exc:
            timed_out = _is_timeout(exc)
            await _audit(
                session,
                user,
                client_id,
                request,
                outcome="timeout" if timed_out else "error",
                rows=None,
                total=None,
                duration_ms=_ms(started),
            )
            span.set_attribute("outcome", "timeout" if timed_out else "error")
            if timed_out:
                raise QueryError(
                    "bad_value",
                    "The query took too long. Narrow the filters or group the data.",
                    entity=request.entity,
                ) from None
            log.error("molly_query.db_error", entity=request.entity)
            raise RuntimeError("Molly Query failed") from None

        types = {c.name: c.type for c in compiled.columns}
        rows = [
            {name: _jsonable(row.get(name), types[name]) for name in types}
            for row in raw
        ]
        offset = 0 if request.export else request.offset
        truncated = total > offset + len(rows)
        duration = _ms(started)
        span.set_attribute("row_count", len(rows))
        span.set_attribute("total", total)
        span.set_attribute("duration_ms", duration)
        log.info(
            "molly_query.run",
            entity=request.entity,
            client_id=client_id,
            user_id=user.id,
            rows=len(rows),
            total=total,
            duration_ms=duration,
        )
        await _audit(
            session,
            user,
            client_id,
            request,
            outcome="ok",
            rows=len(rows),
            total=total,
            duration_ms=duration,
        )
        return QueryResponse(
            entity=request.entity,
            columns=compiled.columns,
            rows=rows,
            total=total,
            truncated=truncated,
            next_offset=offset + len(rows)
            if truncated and not request.export
            else None,
            export=_export_out(request) if request.export else None,
            notes=compiled.notes,
        )


def _export_out(request: QueryRequest) -> ExportOut:
    """The spreadsheet the caller builds from ``rows``:
    ``<entity>-<date>-<HHMM>.xlsx`` (UTC). The caller adds the scope (which
    company, or all of them) when it knows it. The time is in the name so two
    exports on one day do not collide."""
    stamp = datetime.now(UTC).strftime("%Y-%m-%d-%H%M")
    return ExportOut(status="ready", file_name=f"{request.entity}-{stamp}.xlsx")


def _ms(started: float) -> int:
    return int((time.monotonic() - started) * 1000)


async def run_cross_company(
    session: AsyncSession, user: User, body: CrossCompanyQuery
) -> CrossCompanyResponse:
    """Run one query in each requested company the user belongs to.

    A company the user is not a member of (or that does not exist) answers
    ``forbidden`` without a name, so the id says nothing about the company.
    One company failing never stops the others.
    """
    members = dict(await _memberships(session, user))
    if body.companies is None:
        wanted = list(members)
    else:
        wanted = list(dict.fromkeys(body.companies))
    skipped = max(0, len(wanted) - CROSS_COMPANY_CAP)
    wanted = wanted[:CROSS_COMPANY_CAP]

    results: list[CompanyResult] = []
    # One export shares EXPORT_ROW_CAP across companies, in the order asked.
    budget = EXPORT_ROW_CAP
    for cid in wanted:
        if cid not in members:
            results.append(
                CompanyResult(
                    client_id=cid,
                    company_name="",
                    status="forbidden",
                    error="No access to this company.",
                )
            )
            continue
        name = members[cid]
        if body.query.export and budget <= 0:
            results.append(
                CompanyResult(
                    client_id=cid,
                    company_name=name,
                    status="error",
                    error=(
                        f"Export limit of {EXPORT_ROW_CAP} rows reached before "
                        "this company. Narrow the query or pick fewer companies."
                    ),
                )
            )
            continue
        try:
            response = await run_query(
                session,
                cid,
                user,
                body.query,
                row_cap=budget if body.query.export else None,
            )
            if body.query.export:
                budget -= len(response.rows)
            results.append(
                CompanyResult(
                    client_id=cid, company_name=name, status="ok", response=response
                )
            )
        except EntityPermissionDenied:
            results.append(
                CompanyResult(
                    client_id=cid,
                    company_name=name,
                    status="forbidden",
                    error=f"No permission to query {body.query.entity} here.",
                )
            )
        except QueryError as exc:
            results.append(
                CompanyResult(
                    client_id=cid,
                    company_name=name,
                    status="error",
                    error=_format_error(exc),
                )
            )
        except Exception as exc:  # noqa: BLE001 - isolate one company's failure
            log.error("molly_query.company_failed", error_type=type(exc).__name__)
            results.append(
                CompanyResult(
                    client_id=cid,
                    company_name=name,
                    status="error",
                    error="The query failed for this company.",
                )
            )
    return CrossCompanyResponse(results=results, skipped=skipped)


# -- catalog description -------------------------------------------------------


async def _union_permissions(session: AsyncSession, user: User) -> set[str]:
    rows = await session.execute(
        sa.select(CarrierPermission.key)
        .select_from(CarrierPermission)
        .join(
            CarrierRolePermission,
            CarrierRolePermission.carrier_permission_id == CarrierPermission.id,
        )
        .join(
            UserCarrierRole,
            UserCarrierRole.carrier_role_id == CarrierRolePermission.carrier_role_id,
        )
        .join(Carrier, Carrier.id == UserCarrierRole.carrier_id)
        .where(UserCarrierRole.user_id == user.id, Carrier.deleted_at.is_(None))
        .distinct()
    )
    return set(rows.scalars())


def _entity_summary(spec: EntitySpec) -> dict[str, Any]:
    return {
        "name": spec.name,
        "description": spec.description,
        "permission": spec.permission,
        "label_field": spec.label_field,
    }


def _entity_detail(
    spec: EntitySpec, catalog: dict[str, EntitySpec], perms: set[str]
) -> dict[str, Any]:
    fields = allowed_fields(spec, perms)
    return {
        **_entity_summary(spec),
        "default_select": [f for f in spec.default_select if f in fields],
        "fields": [
            {
                "name": f.name,
                "type": f.type,
                "description": f.description,
                "enum_values": list(f.enum_values) if f.enum_values else None,
                "derived": f.derived,
                "ops": ops_for_type(f.type),
                "aggregates": aggregates_for_type(f.type),
            }
            for f in fields.values()
        ],
        "relations": [
            {
                "name": r.name,
                "target": r.target,
                "many": r.many,
                "description": r.description,
            }
            for r in spec.relations.values()
            if (t := catalog.get(r.target)) is not None and t.permission in perms
        ],
    }


async def describe_catalog(
    session: AsyncSession,
    user: User,
    client_id: int | None = None,
    entity: str | None = None,
) -> dict[str, Any]:
    """What this user may ask for.

    With ``client_id`` the permissions are the user's in that carrier (the caller
    has checked membership); without it, the union over the user's carriers.
    Without ``entity`` only a compact entity list comes back.
    """
    catalog = catalog_pkg.get_catalog()
    if client_id is not None:
        perms = await _carrier_permissions(session, user, client_id)
    else:
        perms = await _union_permissions(session, user)
    visible = {n: e for n, e in catalog.items() if e.permission in perms}
    if entity is None:
        return {"entities": [_entity_summary(e) for e in visible.values()]}
    spec = visible.get(entity)
    if spec is None:
        raise QueryError(
            "unknown_entity",
            f"No entity '{entity}' available to you.",
            entity=entity,
            valid=list(visible),
        )
    return _entity_detail(spec, catalog, perms)
