"""Build the Molly Query catalog from the SQLModel metadata and the reviewed
exposure table (:mod:`.exposure`).

Everything unreviewed is ``NEVER``; the build raises instead of guessing when
the reviewed table disagrees with the models (unknown column, unknown table,
a NEVER-pattern column marked readable, a tenant scope that does not resolve).
"""

from __future__ import annotations

import collections
import functools
import importlib
from dataclasses import dataclass

import sqlalchemy as sa
from sqlalchemy import Table
from sqlalchemy.sql import FromClause

from src.services.molly_query.catalog.exposure import (
    BASE_FILTERS,
    ENTITY_DEFS,
    EXCLUDED_TABLES,
    EntityDef,
    never_reason,
)
from src.services.molly_query.types import (
    ColumnSpec,
    EntitySpec,
    Exposure,
    FieldType,
    Relation,
)


class CatalogError(RuntimeError):
    """The reviewed exposure table and the models disagree."""


def load_tables() -> dict[str, Table]:
    """Every table of the model registry, by name."""
    import fleetmule_core.models  # noqa: F401  (registers every table)
    from sqlmodel import SQLModel

    return dict(SQLModel.metadata.tables)


def field_type(column: sa.Column) -> FieldType:
    t = column.type
    if isinstance(t, sa.Enum):
        return "enum"
    if isinstance(t, sa.Boolean):
        return "bool"
    if isinstance(t, sa.Integer):
        return "int"
    if isinstance(t, sa.Float):
        return "float"
    if isinstance(t, sa.Numeric):
        return "decimal"
    if isinstance(t, sa.DateTime):
        return "datetime"
    if isinstance(t, sa.Date):
        return "date"
    if isinstance(t, sa.Uuid):
        return "uuid"
    if isinstance(t, sa.String):
        return "string" if getattr(t, "length", None) else "text"
    return "text"  # JSON, binary and anything else: never readable anyway


def enum_values(column: sa.Column) -> tuple[str, ...] | None:
    t = column.type
    if not isinstance(t, sa.Enum):
        return None
    cls = getattr(t, "enum_class", None)
    if cls is not None:
        return tuple(str(m.value) for m in cls)
    return tuple(t.enums)


@functools.cache
def schema_fields(path: str) -> frozenset[str]:
    """Field names of a read schema given as ``module:Class``."""
    module_name, _, class_name = path.partition(":")
    try:
        cls = getattr(importlib.import_module(module_name), class_name)
        return frozenset(cls.model_fields)
    except (ImportError, AttributeError) as exc:
        raise CatalogError(f"read schema {path!r} cannot be loaded: {exc}") from exc


def schema_label(path: str) -> str:
    return path.partition(":")[2]


@dataclass(frozen=True)
class ColumnReview:
    """One row of the review table: how a column got its exposure."""

    column: str
    type: str
    exposure: Exposure
    source: str  # read schema, permission, or the reason it is NEVER
    requires_permission: str | None = None


def review_columns(defn: EntityDef, table: Table) -> list[ColumnReview]:
    """Classify every physical column of an entity's table."""
    rows: list[ColumnReview] = []
    for col in table.columns:
        name, ftype = col.name, field_type(col)
        never = never_reason(name)
        if never is None and isinstance(col.type, sa.JSON | sa.LargeBinary):
            never = "raw JSON / binary blob"
        if never is not None:
            rows.append(ColumnReview(name, ftype, Exposure.NEVER, never))
            continue
        home = next((s for s in defn.schemas if name in schema_fields(s)), None)
        if home is not None:
            rows.append(
                ColumnReview(
                    name, ftype, Exposure.ALLOWED, f"schema {schema_label(home)}"
                )
            )
            continue
        gated = next(
            ((s, p) for s, p in defn.requires_from if name in schema_fields(s)), None
        )
        if gated is not None:
            schema, perm = gated
            rows.append(
                ColumnReview(
                    name,
                    ftype,
                    Exposure.REQUIRES,
                    f"permission {perm} (schema {schema_label(schema)})",
                    perm,
                )
            )
            continue
        rows.append(
            ColumnReview(name, ftype, Exposure.NEVER, "no read schema returns it")
        )
    return rows


def _columns(defn: EntityDef, table: Table) -> dict[str, ColumnSpec]:
    specs: dict[str, ColumnSpec] = {}
    for review in review_columns(defn, table):
        col = table.c[review.column]
        specs[review.column] = ColumnSpec(
            name=review.column,
            type=field_type(col),
            exposure=review.exposure,
            requires_permission=review.requires_permission,
            description=defn.desc.get(review.column, ""),
            enum_values=enum_values(col),
        )
    return specs


def _check_definition(
    defn: EntityDef, table: Table, columns: dict[str, ColumnSpec]
) -> None:
    where = f"entity {defn.name!r} (table {defn.table!r})"
    for name in defn.desc:
        if name not in table.c:
            raise CatalogError(f"{where}: unknown column {name!r}")
    if defn.base_filter is not None and defn.base_filter not in BASE_FILTERS:
        raise CatalogError(f"{where}: unknown base filter {defn.base_filter!r}")
    if not any(c.exposure is Exposure.ALLOWED for c in columns.values()):
        raise CatalogError(f"{where}: no read schema field maps to a column")
    for name in ([defn.label] if defn.label else []) + list(defn.select):
        if columns[name].exposure is not Exposure.ALLOWED:
            raise CatalogError(f"{where}: {name!r} is not an allowed column")
    for name, column in columns.items():
        if column.exposure is not Exposure.NEVER and never_reason(name):
            raise CatalogError(f"{where}: column {name!r} must be NEVER")
    tenant_col = defn.tenant.column
    if tenant_col is not None and tenant_col not in table.c:
        raise CatalogError(f"{where}: tenant column {tenant_col!r} missing")


def _fk_relations(
    tables: dict[str, Table], exposed: dict[str, dict[str, Exposure]]
) -> dict[str, dict[str, Relation]]:
    """Parent links (many=False) and their reverse (many=True) from the FKs."""
    primary: dict[str, str] = {}
    for d in ENTITY_DEFS:
        primary.setdefault(d.table, d.name)

    relations: dict[str, dict[str, Relation]] = {d.name: {} for d in ENTITY_DEFS}
    pairs: dict[tuple[str, str], int] = collections.Counter()  # (parent, child)
    links: list[tuple[EntityDef, str, str, str, str]] = []
    for d in ENTITY_DEFS:
        table = tables[d.table]
        for col in table.columns:
            for fk in col.foreign_keys:
                target_table = fk.column.table.name
                if target_table == d.table or target_table == "carriers":
                    continue  # self reference; the tenant link is the engine's
                if col.name in d.parents:
                    rel_name, target = d.parents[col.name]
                elif target_table in primary:
                    rel_name = col.name.removesuffix("_id")
                    target = primary[target_table]
                else:
                    continue  # parent is not an entity
                if exposed[d.name][col.name] is not Exposure.ALLOWED and (
                    rel_name != d.tenant.via
                ):
                    continue  # a link through a column Molly cannot read is no link
                pairs[(target, d.name)] += 1
                links.append((d, col.name, rel_name, target, fk.column.name))

    for child, col_name, rel_name, target, pk_name in links:
        if rel_name in relations[child.name]:
            raise CatalogError(f"{child.name}: duplicate relation {rel_name!r}")
        relations[child.name][rel_name] = Relation(
            name=rel_name,
            target=target,
            join=_to_parent(col_name, pk_name),
            many=False,
            description=f"The {rel_name.replace('_', ' ')} this row belongs to.",
        )
        reverse = child.relation_name or child.name
        if pairs[(target, child.name)] > 1:
            reverse = f"{child.name}_as_{rel_name}"
        if reverse in relations[target]:
            raise CatalogError(f"{target}: duplicate relation {reverse!r}")
        relations[target][reverse] = Relation(
            name=reverse,
            target=child.name,
            join=_to_children(col_name, pk_name),
            many=True,
            description=f"The {child.name.replace('_', ' ')} of this row.",
        )
    _add_document_relations(relations)
    return relations


def _to_parent(col_name: str, pk_name: str):
    def join(outer: FromClause, inner: FromClause):
        return outer.c[col_name] == inner.c[pk_name]

    return join


def _to_children(col_name: str, pk_name: str):
    def join(outer: FromClause, inner: FromClause):
        return inner.c[col_name] == outer.c[pk_name]

    return join


# ``documents`` point at their owner by (entity_type, entity_id), no FK.
_DOCUMENT_OWNERS = (
    ("drivers", "driver", "driver"),
    ("candidates", "candidate", "driver"),
    ("vehicles", "vehicle", "vehicle"),
    ("inspections", "inspection", "inspection"),
)


def _add_document_relations(relations: dict[str, dict[str, Relation]]) -> None:
    for target, rel_name, entity_type in _DOCUMENT_OWNERS:
        relations["documents"][rel_name] = Relation(
            name=rel_name,
            target=target,
            join=_doc_to_owner(entity_type),
            many=False,
            description=f"The {rel_name} this document belongs to.",
        )
        relations[target]["documents"] = Relation(
            name="documents",
            target="documents",
            join=_owner_to_docs(entity_type),
            many=True,
            description=f"Documents on file for this {rel_name}.",
        )


def _doc_to_owner(entity_type: str):
    def join(outer: FromClause, inner: FromClause):
        return sa.and_(
            outer.c.entity_type == entity_type, outer.c.entity_id == inner.c.id
        )

    return join


def _owner_to_docs(entity_type: str):
    def join(outer: FromClause, inner: FromClause):
        return sa.and_(
            inner.c.entity_type == entity_type, inner.c.entity_id == outer.c.id
        )

    return join


def _check_tenant(specs: dict[str, EntitySpec]) -> None:
    """Every entity must resolve to a client_id-style column; no cycles."""
    for name, spec in specs.items():
        seen: list[str] = []
        current = spec
        while current.tenant.via is not None:
            if current.name in seen:
                raise CatalogError(f"{name}: tenant scope loops via {seen}")
            seen.append(current.name)
            relation = current.relations.get(current.tenant.via)
            if relation is None or relation.many:
                raise CatalogError(
                    f"{name}: tenant via {current.tenant.via!r} is not a parent link"
                )
            current = specs[relation.target]
        column = current.tenant.column
        if column is None or column not in current.table.c:
            raise CatalogError(f"{name}: tenant scope does not resolve to a column")


def build_entities() -> dict[str, EntitySpec]:
    """The catalog without derived fields."""
    tables = load_tables()
    names = [d.name for d in ENTITY_DEFS]
    if len(set(names)) != len(names):
        raise CatalogError("duplicate entity names")
    included = {d.table for d in ENTITY_DEFS}
    overlap = included & set(EXCLUDED_TABLES)
    if overlap:
        raise CatalogError(f"tables both included and excluded: {sorted(overlap)}")
    unknown = (included | set(EXCLUDED_TABLES)) - set(tables)
    if unknown:
        raise CatalogError(f"unknown tables in the exposure table: {sorted(unknown)}")
    missing = set(tables) - included - set(EXCLUDED_TABLES)
    if missing:
        raise CatalogError(f"tables nobody reviewed: {sorted(missing)}")

    all_columns = {d.name: _columns(d, tables[d.table]) for d in ENTITY_DEFS}
    for d in ENTITY_DEFS:
        _check_definition(d, tables[d.table], all_columns[d.name])
    exposed = {
        n: {c: spec.exposure for c, spec in cols.items()}
        for n, cols in all_columns.items()
    }
    relations = _fk_relations(tables, exposed)

    specs: dict[str, EntitySpec] = {}
    for d in ENTITY_DEFS:
        table = tables[d.table]
        columns = all_columns[d.name]
        default_select = d.select or _default_select(d, columns)
        specs[d.name] = EntitySpec(
            name=d.name,
            table=table,
            permission=d.permission,
            tenant=d.tenant,
            description=d.description,
            columns=columns,
            relations=relations[d.name],
            default_select=default_select,
            base_filter=BASE_FILTERS[d.base_filter] if d.base_filter else None,
            label_field=d.label,
        )
    _check_tenant(specs)
    return specs


def _readable(columns: dict[str, ColumnSpec], name: str) -> bool:
    return name in columns and columns[name].exposure is Exposure.ALLOWED


def _default_select(d: EntityDef, columns: dict[str, ColumnSpec]) -> tuple[str, ...]:
    picked = ["id"] if _readable(columns, "id") else []
    if d.label:
        picked.append(d.label)
    for name, spec in columns.items():
        if len(picked) >= 5:
            break
        if (
            spec.exposure is Exposure.ALLOWED
            and name not in picked
            and not name.endswith("_id")
            and name not in ("created_at", "updated_at")
        ):
            picked.append(name)
    return tuple(picked)
