"""Compile a :class:`QueryRequest` into SQLAlchemy Core statements.

Everything is built from the catalog: tables, columns and joins come from the
``EntitySpec`` objects, never from request text. Request strings only ever
become bound parameters or dictionary keys looked up in the catalog; there is
no ``text()`` and no f-string SQL anywhere in this module (the few
``literal_column`` uses take values from fixed whitelists).

Guards applied to every statement, in this order of importance:

1. The tenant filter, on the root table and on every table reached through
   ``has`` filters. It is ANDed outside the user's ``where`` so no ``any_of``
   can dissolve it. ``client_id`` is a parameter of :func:`compile_query`, which
   only the route supplies.
2. The entity ``base_filter`` (soft-deleted / archived rows out).
3. Column exposure: ``NEVER`` and ``DERIVED_ONLY`` columns are rejected in
   select, where, group_by, aggregates and order_by; ``REQUIRES`` columns and
   derived fields need their extra permission.
"""

from __future__ import annotations

import re
from collections.abc import Collection, Mapping
from dataclasses import dataclass, field
from datetime import timedelta
from decimal import Decimal, InvalidOperation
from typing import Any
from uuid import UUID

import sqlalchemy as sa
from sqlalchemy.sql import ColumnElement, FromClause, Select

from src.services.molly_query.dates import (
    DATE_HINT,
    is_date_only,
    parse_date_value,
    parse_datetime_value,
    start_of_day,
)
from src.services.molly_query.errors import EntityPermissionDenied, QueryError
from src.services.molly_query.schemas import (
    EXPORT_ROW_CAP,
    Aggregate,
    AnyOf,
    Bucket,
    ColumnOut,
    Condition,
    Has,
    QueryRequest,
    TimeBucket,
)
from src.services.molly_query.types import EntitySpec, Exposure

POSTGRES = "postgresql"
SQLITE = "sqlite"

MAX_SELECT = 40
MAX_GROUP_BY = 4
MAX_AGGREGATES = 8
MAX_FILTER_NODES = 60
MAX_FILTER_DEPTH = 4
MAX_IN_VALUES = 100
MAX_TEXT_LEN = 200

_NUMERIC: frozenset[str] = frozenset({"int", "float", "decimal"})
_TEMPORAL: frozenset[str] = frozenset({"date", "datetime"})
_ALIAS_RE = re.compile(r"^[a-z][a-z0-9_]{0,40}$")
_BUCKETS: frozenset[str] = frozenset({"day", "week", "month", "quarter", "year"})

_EQ_OPS = ("eq", "ne", "in", "not_in", "is_null", "not_null")
_ORDERED_OPS = ("lt", "lte", "gt", "gte", "between")
_TEXT_OPS = ("contains", "starts_with")


class CatalogConfigError(RuntimeError):
    """The catalog is inconsistent (a scope that cannot resolve). Fails closed."""


def ops_for_type(ftype: str) -> list[str]:
    if ftype in ("string", "text"):
        return [*_EQ_OPS, *_TEXT_OPS]
    if ftype in _NUMERIC or ftype in _TEMPORAL:
        return [*_EQ_OPS, *_ORDERED_OPS]
    return list(_EQ_OPS)  # bool, enum, uuid


def aggregates_for_type(ftype: str) -> list[str]:
    fns = ["count", "count_distinct"]
    if ftype in _NUMERIC:
        fns += ["sum", "avg", "min", "max", "median", "percentile"]
    elif ftype in _TEMPORAL or ftype in ("string", "text"):
        fns += ["min", "max"]
    return fns


@dataclass(frozen=True)
class FieldInfo:
    """A field Molly may use for this caller."""

    name: str
    type: str
    description: str = ""
    enum_values: tuple[str, ...] | None = None
    derived: bool = False


def _enum_values(spec_values: tuple[str, ...] | None, col: Any) -> Any:
    if spec_values:
        return spec_values
    enum_class = getattr(getattr(col, "type", None), "enum_class", None)
    if enum_class is not None:
        return tuple(str(getattr(m, "value", m)) for m in enum_class)
    return None


def _column_allowed(col: Any, permissions: Collection[str]) -> bool:
    return col.exposure is Exposure.ALLOWED or (
        col.exposure is Exposure.REQUIRES
        and col.requires_permission is not None
        and col.requires_permission in permissions
    )


def allowed_fields(
    entity: EntitySpec, permissions: Collection[str]
) -> dict[str, FieldInfo]:
    """Columns and derived fields this caller may use on ``entity``."""
    out: dict[str, FieldInfo] = {}
    for name, col in entity.columns.items():
        if not _column_allowed(col, permissions):
            continue
        phys = entity.table.c.get(name)
        values = (
            _enum_values(col.enum_values, phys)
            if col.type == "enum"
            else col.enum_values
        )
        out[name] = FieldInfo(name, col.type, col.description, values)
    for name, d in entity.derived.items():
        if name in out:
            continue
        if d.requires_permission is None or d.requires_permission in permissions:
            out[name] = FieldInfo(
                name, d.type, d.description, d.enum_values, derived=True
            )
    return out


@dataclass
class _Resolved:
    name: str
    type: str
    expr: ColumnElement[Any]
    enum_values: tuple[str, ...] | None = None
    enum_class: Any = None


@dataclass
class CompiledQuery:
    rows: Select
    #: ``None`` when the result is always one row (aggregates without group_by).
    count: Select | None
    columns: list[ColumnOut]
    grouped: bool
    notes: list[str] = field(default_factory=list)


def _bad_value(entity: str, name: str | None, message: str) -> QueryError:
    return QueryError("bad_value", message, entity=entity, field=name)


class _Compiler:
    def __init__(
        self,
        catalog: Mapping[str, EntitySpec],
        client_id: int,
        permissions: Collection[str],
        dialect: str,
    ) -> None:
        self.catalog = catalog
        self.client_id = client_id
        self.perms = permissions
        self.dialect = dialect
        self.nodes = 0

    # -- guards ---------------------------------------------------------------

    def tenant(self, spec: EntitySpec, alias: FromClause, depth: int = 0):
        """The tenant predicate for ``alias`` (an alias of ``spec.table``)."""
        if depth > 5:
            raise CatalogConfigError(f"tenant scope of {spec.name} is too deep")
        scope = spec.tenant
        if scope.column is not None:
            col = alias.c.get(scope.column)
            if col is None:
                raise CatalogConfigError(f"{spec.name}: no tenant column")
            return col == self.client_id
        rel = spec.relations.get(scope.via or "")
        parent = self.catalog.get(rel.target) if rel is not None else None
        if rel is None or rel.many or parent is None:
            raise CatalogConfigError(f"{spec.name}: tenant via cannot resolve")
        parent_alias = parent.table.alias()
        return sa.exists(
            sa.select(sa.literal_column("1"))
            .select_from(parent_alias)
            .where(
                rel.join(alias, parent_alias),
                self.tenant(parent, parent_alias, depth + 1),
            )
        ).correlate_except(parent_alias)

    def guards(self, spec: EntitySpec, alias: FromClause) -> list[ColumnElement]:
        out = [self.tenant(spec, alias)]
        if spec.base_filter is not None:
            out.append(spec.base_filter(alias))
        return out

    # -- fields ---------------------------------------------------------------

    def valid_names(self, spec: EntitySpec) -> list[str]:
        return list(allowed_fields(spec, self.perms))

    def resolve(
        self, spec: EntitySpec, alias: FromClause, name: str, usage: str
    ) -> _Resolved:
        col = spec.columns.get(name)
        if col is not None:
            if not _column_allowed(col, self.perms):
                raise QueryError(
                    "not_allowed",
                    f"'{name}' on {spec.name} is not available to Molly Query "
                    f"and cannot be used in {usage}.",
                    entity=spec.name,
                    field=name,
                    valid=self.valid_names(spec),
                )
            phys = alias.c.get(name)
            if phys is None:
                raise CatalogConfigError(f"{spec.name}.{name}: no such column")
            values = (
                _enum_values(col.enum_values, phys)
                if col.type == "enum"
                else col.enum_values
            )
            return _Resolved(
                name,
                col.type,
                phys,
                values,
                getattr(phys.type, "enum_class", None),
            )
        derived = spec.derived.get(name)
        if derived is not None:
            if (
                derived.requires_permission is not None
                and derived.requires_permission not in self.perms
            ):
                raise QueryError(
                    "not_allowed",
                    f"'{name}' on {spec.name} needs a permission you do not "
                    f"hold and cannot be used in {usage}.",
                    entity=spec.name,
                    field=name,
                    valid=self.valid_names(spec),
                )
            return _Resolved(
                name,
                derived.type,
                derived.expression(alias),
                derived.enum_values,
            )
        raise QueryError(
            "unknown_field",
            f"{spec.name} has no field '{name}'. Use one of the valid fields.",
            entity=spec.name,
            field=name,
            valid=self.valid_names(spec),
        )

    # -- values ---------------------------------------------------------------

    def coerce(self, spec: EntitySpec, f: _Resolved, value: Any) -> Any:
        """Type-check ``value`` for ``f``. Messages never echo the value."""
        t = f.type
        name = f.name

        def err(msg: str) -> QueryError:
            return _bad_value(spec.name, name, msg)

        if value is None or isinstance(value, (list, dict)):
            raise err(
                f"'{name}' needs a single {t} value here "
                "(use is_null / not_null to test for missing)."
            )
        if t in ("string", "text"):
            if not isinstance(value, str):
                raise err(f"'{name}' is text; send a string.")
            if len(value) > 500:
                raise err(f"Value for '{name}' is too long.")
            return value
        if t == "int":
            if isinstance(value, bool):
                raise err(f"'{name}' is an integer; send a whole number.")
            if isinstance(value, int):
                return value
            if isinstance(value, float) and value.is_integer():
                return int(value)
            if isinstance(value, str) and re.fullmatch(r"-?\d{1,18}", value.strip()):
                return int(value.strip())
            raise err(f"'{name}' is an integer; send a whole number.")
        if t in ("float", "decimal"):
            if isinstance(value, bool):
                raise err(f"'{name}' is numeric; send a number.")
            try:
                num = Decimal(str(value).strip())
            except (InvalidOperation, ValueError):
                raise err(f"'{name}' is numeric; send a number.") from None
            if not num.is_finite():
                raise err(f"'{name}' is numeric; send a finite number.")
            return float(num) if t == "float" else num
        if t == "bool":
            if isinstance(value, bool):
                return value
            if isinstance(value, str) and value.strip().lower() in ("true", "false"):
                return value.strip().lower() == "true"
            raise err(f"'{name}' is true/false.")
        if t == "date":
            day = parse_date_value(value)
            if day is None:
                raise err(f"'{name}' is a date; send {DATE_HINT}.")
            return day
        if t == "datetime":
            if is_date_only(value):
                day = parse_date_value(value)
                if day is not None:
                    return start_of_day(day)
            moment = parse_datetime_value(value)
            if moment is None:
                raise err(f"'{name}' is a datetime; send {DATE_HINT} or ISO 8601.")
            return moment
        if t == "uuid":
            try:
                return UUID(str(value))
            except ValueError:
                raise err(f"'{name}' is a UUID.") from None
        if t == "enum":
            if not isinstance(value, str):
                raise err(f"'{name}' must be one of its listed values.")
            valid = f.enum_values
            if valid is not None:
                match = next(
                    (v for v in valid if v.lower() == value.strip().lower()), None
                )
                if match is None:
                    raise QueryError(
                        "bad_value",
                        f"'{name}' must be one of the listed values.",
                        entity=spec.name,
                        field=name,
                        valid=list(valid),
                    )
                value = match
            if f.enum_class is not None:
                try:
                    return f.enum_class(value)
                except ValueError:
                    raise err(f"'{name}' must be one of the listed values.") from None
            return value
        raise err(f"'{name}' cannot be filtered.")

    # -- filters --------------------------------------------------------------

    def where_clauses(
        self, spec: EntitySpec, alias: FromClause, filters: list, depth: int
    ) -> list[ColumnElement]:
        return [self.filter(spec, alias, f, depth) for f in filters]

    def filter(self, spec: EntitySpec, alias: FromClause, node: Any, depth: int):
        self.nodes += 1
        if self.nodes > MAX_FILTER_NODES:
            raise _bad_value(spec.name, None, "Too many filters in one query.")
        if depth > MAX_FILTER_DEPTH:
            raise _bad_value(spec.name, None, "Filters are nested too deeply.")
        if isinstance(node, Condition):
            return self.condition(spec, alias, node)
        if isinstance(node, AnyOf):
            if not node.any_of:
                raise _bad_value(spec.name, None, "any_of needs at least one filter.")
            return sa.or_(
                *[self.filter(spec, alias, f, depth + 1) for f in node.any_of]
            )
        if isinstance(node, Has):
            return self.has(spec, alias, node, depth)
        raise _bad_value(spec.name, None, "Unrecognised filter.")

    def has(self, spec: EntitySpec, alias: FromClause, node: Has, depth: int):
        rel = spec.relations.get(node.has)
        if rel is None:
            raise QueryError(
                "unknown_field",
                f"{spec.name} has no relation '{node.has}'.",
                entity=spec.name,
                field=node.has,
                valid=list(spec.relations),
            )
        target = self.catalog.get(rel.target)
        if target is None:
            raise CatalogConfigError(f"{spec.name}.{rel.name}: target missing")
        if target.permission not in self.perms:
            readable = [
                n
                for n, r in spec.relations.items()
                if (t := self.catalog.get(r.target)) and t.permission in self.perms
            ]
            raise QueryError(
                "not_allowed",
                f"'{node.has}' needs permission to read {target.name}, which "
                "you do not hold.",
                entity=spec.name,
                field=node.has,
                valid=readable,
            )
        inner = target.table.alias()
        conds = [rel.join(alias, inner), *self.guards(target, inner)]
        conds += self.where_clauses(target, inner, node.where, depth + 1)
        exists = sa.exists(
            sa.select(sa.literal_column("1")).select_from(inner).where(sa.and_(*conds))
        ).correlate_except(inner)
        return sa.not_(exists) if node.negate else exists

    def condition(self, spec: EntitySpec, alias: FromClause, cond: Condition):
        f = self.resolve(spec, alias, cond.field, "a filter")
        op = cond.op
        allowed = ops_for_type(f.type)
        if op not in allowed:
            raise QueryError(
                "bad_op",
                f"'{op}' does not apply to {f.type} field '{f.name}'.",
                entity=spec.name,
                field=f.name,
                valid=allowed,
            )
        expr = f.expr
        if op in ("is_null", "not_null"):
            if cond.value is not None:
                raise _bad_value(
                    spec.name, f.name, f"'{op}' takes no value; omit 'value'."
                )
            return expr.is_(None) if op == "is_null" else expr.is_not(None)
        if op in ("in", "not_in"):
            vals = cond.value
            if not isinstance(vals, list) or not 1 <= len(vals) <= MAX_IN_VALUES:
                raise _bad_value(
                    spec.name,
                    f.name,
                    f"'{op}' needs a list of 1 to {MAX_IN_VALUES} values.",
                )
            clause = expr.in_([self.coerce(spec, f, v) for v in vals])
            return sa.not_(clause) if op == "not_in" else clause
        if op == "between":
            vals = cond.value
            if not isinstance(vals, list) or len(vals) != 2:
                raise _bad_value(
                    spec.name, f.name, "'between' needs a list of [low, high]."
                )
            lo = self.coerce(spec, f, vals[0])
            hi = self.coerce(spec, f, vals[1])
            if f.type == "datetime" and is_date_only(vals[1]):
                return sa.and_(expr >= lo, expr < hi + timedelta(days=1))
            return sa.and_(expr >= lo, expr <= hi)
        if op in _TEXT_OPS:
            text = cond.value
            if not isinstance(text, str) or not text:
                raise _bad_value(spec.name, f.name, f"'{op}' needs a non-empty string.")
            if len(text) > MAX_TEXT_LEN:
                raise _bad_value(
                    spec.name, f.name, f"Value for '{f.name}' is too long."
                )
            if op == "contains":
                return expr.icontains(text, autoescape=True)
            return expr.istartswith(text, autoescape=True)
        value = self.coerce(spec, f, cond.value)
        # A date with no time against a datetime column means the whole day.
        day_only = f.type == "datetime" and is_date_only(cond.value)
        nxt = value + timedelta(days=1) if day_only else None
        if op == "eq":
            return sa.and_(expr >= value, expr < nxt) if day_only else expr == value
        if op == "ne":
            return sa.or_(expr < value, expr >= nxt) if day_only else expr != value
        if op == "lt":
            return expr < value
        if op == "lte":
            return expr < nxt if day_only else expr <= value
        if op == "gt":
            return expr >= nxt if day_only else expr > value
        if op == "gte":
            return expr >= value
        raise QueryError("bad_op", f"Unsupported operator '{op}'.", entity=spec.name)

    # -- grouping and aggregates ---------------------------------------------

    def bucket_expr(self, f: _Resolved, bucket: Bucket) -> ColumnElement[Any]:
        if bucket not in _BUCKETS:  # defence in depth; the schema already limits it
            raise CatalogConfigError("bucket")
        expr = f.expr
        if self.dialect == POSTGRES:
            if f.type == "date":
                expr = sa.cast(expr, sa.DateTime())
            return sa.func.date_trunc(sa.literal_column(f"'{bucket}'"), expr)
        if bucket == "day":
            return sa.func.date(expr)
        if bucket == "week":
            return sa.func.date(expr, "weekday 0", "-6 days")
        if bucket == "month":
            return sa.func.strftime("%Y-%m-01", expr)
        if bucket == "year":
            return sa.func.strftime("%Y-01-01", expr)
        month = sa.cast(sa.func.strftime("%m", expr), sa.Integer)
        return sa.func.printf(
            "%s-%02d-01", sa.func.strftime("%Y", expr), (month - 1) / 3 * 3 + 1
        )

    def aggregate(
        self, spec: EntitySpec, alias: FromClause, agg: Aggregate
    ) -> tuple[str, str, ColumnElement[Any]]:
        fn = agg.fn
        if fn in ("median", "percentile") and self.dialect != POSTGRES:
            raise QueryError(
                "bad_op",
                f"'{fn}' is not available on this database.",
                entity=spec.name,
                valid=["count", "count_distinct", "sum", "avg", "min", "max"],
            )
        if fn != "percentile" and agg.p is not None:
            raise _bad_value(spec.name, agg.field, "'p' is only for percentile.")
        if fn == "percentile" and agg.p is None:
            raise _bad_value(spec.name, agg.field, "percentile needs 'p' (0 to 1).")
        if agg.field is None:
            if fn != "count":
                raise _bad_value(spec.name, None, f"'{fn}' needs a field.")
            return agg.alias or "count", "int", sa.func.count()
        f = self.resolve(spec, alias, agg.field, "an aggregate")
        valid_fns = aggregates_for_type(f.type)
        if fn not in valid_fns:
            raise QueryError(
                "bad_op",
                f"'{fn}' does not apply to {f.type} field '{f.name}'.",
                entity=spec.name,
                field=f.name,
                valid=valid_fns,
            )
        rtype = "float"
        if fn == "count":
            expr, rtype = sa.func.count(f.expr), "int"
        elif fn == "count_distinct":
            expr, rtype = sa.func.count(sa.distinct(f.expr)), "int"
        elif fn == "sum":
            expr, rtype = sa.func.sum(f.expr), ("int" if f.type == "int" else "float")
        elif fn == "avg":
            expr = sa.func.avg(f.expr)
        elif fn == "min":
            expr, rtype = sa.func.min(f.expr), f.type
        elif fn == "max":
            expr, rtype = sa.func.max(f.expr), f.type
        else:
            p = 0.5 if fn == "median" else float(agg.p or 0.0)
            expr = sa.func.percentile_cont(sa.literal_column(repr(p))).within_group(
                f.expr
            )
        default = (
            f"p{round((agg.p or 0) * 100)}_{f.name}"
            if fn == "percentile"
            else f"{fn}_{f.name}"
        )
        return agg.alias or default, rtype, expr


def compile_query(
    request: QueryRequest,
    *,
    catalog: Mapping[str, EntitySpec],
    client_id: int,
    permissions: Collection[str],
    dialect: str,
    row_cap: int | None = None,
) -> CompiledQuery:
    """Build the row and count statements for ``request``.

    ``export`` ignores ``limit`` and ``offset``: the rows are the first
    ``row_cap`` (default ``EXPORT_ROW_CAP``) in the usual stable order.

    ``client_id`` is the carrier the route resolved; it is the only tenant value
    that ever reaches SQL. Raises :class:`QueryError` for a request the engine
    refuses and :class:`EntityPermissionDenied` when the caller may not read the
    entity at all.
    """
    spec = catalog.get(request.entity)
    if spec is None:
        raise QueryError(
            "unknown_entity",
            f"No entity '{request.entity}'. Pick one of the valid entities.",
            entity=request.entity,
            valid=[n for n, e in catalog.items() if e.permission in permissions],
        )
    if spec.permission not in permissions:
        raise EntityPermissionDenied(spec.name)
    if request.export:
        limit, offset = min(row_cap or EXPORT_ROW_CAP, EXPORT_ROW_CAP), 0
    else:
        limit, offset = request.limit, request.offset

    c = _Compiler(catalog, client_id, permissions, dialect)
    alias = spec.table.alias()
    cond = sa.and_(
        *c.guards(spec, alias), *c.where_clauses(spec, alias, request.where, 0)
    )

    if len(request.group_by) > MAX_GROUP_BY:
        raise _bad_value(spec.name, None, f"At most {MAX_GROUP_BY} group_by entries.")
    if len(request.aggregates) > MAX_AGGREGATES:
        raise _bad_value(spec.name, None, f"At most {MAX_AGGREGATES} aggregates.")

    if request.group_by or request.aggregates:
        return _aggregated(c, spec, alias, cond, request, limit, offset)
    return _plain(c, spec, alias, cond, request, limit, offset)


def _plain(
    c: _Compiler,
    spec: EntitySpec,
    alias: FromClause,
    cond: ColumnElement,
    request: QueryRequest,
    limit: int,
    offset: int,
) -> CompiledQuery:
    names = list(dict.fromkeys(request.select or spec.default_select))
    if not names:
        raise _bad_value(spec.name, None, "Say which fields to select.")
    if len(names) > MAX_SELECT:
        raise _bad_value(spec.name, None, f"At most {MAX_SELECT} fields per query.")
    labelled: dict[str, ColumnElement] = {}
    columns: list[ColumnOut] = []
    for n in names:
        f = c.resolve(spec, alias, n, "select")
        labelled[n] = f.expr.label(n)
        columns.append(ColumnOut(name=n, type=f.type))

    order: list[ColumnElement] = []
    for o in request.order_by:
        if o.field in labelled:
            target: ColumnElement = labelled[o.field]
        else:
            target = c.resolve(spec, alias, o.field, "order_by").expr
        order.append(target.desc() if o.dir == "desc" else target.asc())
    # A stable tiebreak so paging with offset never repeats or skips a row.
    order += list(alias.primary_key)

    rows = (
        sa.select(*labelled.values())
        .select_from(alias)
        .where(cond)
        .order_by(*order)
        .limit(limit)
        .offset(offset)
    )
    count = sa.select(sa.func.count()).select_from(alias).where(cond)
    return CompiledQuery(rows, count, columns, grouped=False)


def _aggregated(
    c: _Compiler,
    spec: EntitySpec,
    alias: FromClause,
    cond: ColumnElement,
    request: QueryRequest,
    limit: int,
    offset: int,
) -> CompiledQuery:
    keys: dict[str, ColumnElement] = {}
    key_exprs: list[ColumnElement] = []
    columns: list[ColumnOut] = []

    for g in request.group_by:
        if isinstance(g, TimeBucket):
            f = c.resolve(spec, alias, g.field, "group_by")
            if f.type not in _TEMPORAL:
                raise _bad_value(
                    spec.name,
                    f.name,
                    f"'{f.name}' is not a date; it cannot be bucketed.",
                )
            name = f"{g.field}_{g.bucket}"
            expr = c.bucket_expr(f, g.bucket)
            ftype = "date"
        else:
            f = c.resolve(spec, alias, g, "group_by")
            name, expr, ftype = g, f.expr, f.type
        if name in keys:
            raise _bad_value(spec.name, name, f"'{name}' is grouped twice.")
        keys[name] = expr.label(name)
        key_exprs.append(expr)
        columns.append(ColumnOut(name=name, type=ftype))

    for s in request.select:
        if s not in keys:
            raise _bad_value(
                spec.name,
                s,
                "With group_by or aggregates, select may only name group_by "
                "fields; leave it empty.",
            )

    aggs: dict[str, ColumnElement] = {}
    for a in request.aggregates:
        name, atype, expr = c.aggregate(spec, alias, a)
        if not _ALIAS_RE.match(name):
            raise _bad_value(
                spec.name, None, "Aggregate alias must be lowercase letters, digits, _."
            )
        if name in keys or name in aggs:
            raise _bad_value(spec.name, name, f"Name '{name}' is used twice.")
        aggs[name] = expr.label(name)
        columns.append(ColumnOut(name=name, type=atype))

    available = {**keys, **aggs}
    order: list[ColumnElement] = []
    for o in request.order_by:
        target = available.get(o.field)
        if target is None:
            raise QueryError(
                "unknown_field",
                "When grouping, order_by must be a group_by field or aggregate alias.",
                entity=spec.name,
                field=o.field,
                valid=list(available),
            )
        order.append(target.desc() if o.dir == "desc" else target.asc())
    if not order:
        order = list(keys.values())

    stmt = sa.select(*available.values()).select_from(alias).where(cond)
    if not keys:
        return CompiledQuery(stmt, None, columns, grouped=True)
    stmt = stmt.group_by(*key_exprs)
    sub = (
        sa.select(*keys.values())
        .select_from(alias)
        .where(cond)
        .group_by(*key_exprs)
        .subquery()
    )
    return CompiledQuery(
        stmt.order_by(*order).limit(limit).offset(offset),
        sa.select(sa.func.count()).select_from(sub),
        columns,
        grouped=True,
    )
