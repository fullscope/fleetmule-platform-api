"""Catalog types shared by the catalog, the derived fields and the engine.

These are the fixed interface between the Molly Query workstreams: change them
only together with the contract (``docs/tickets/molly-query/MQ-00-CONTRACT.md``).
"""

from __future__ import annotations

from collections.abc import Callable
from dataclasses import dataclass, field
from enum import StrEnum
from typing import Any, Literal

from sqlalchemy.sql import ColumnElement, FromClause

FieldType = Literal[
    "string",
    "text",
    "int",
    "float",
    "decimal",
    "bool",
    "date",
    "datetime",
    "enum",
    "uuid",
]


class Exposure(StrEnum):
    """What Molly may see of a column. Anything not reviewed is ``NEVER``."""

    ALLOWED = "allowed"  # readable with the entity's permission
    REQUIRES = "requires"  # readable only with ``ColumnSpec.requires_permission`` too
    DERIVED_ONLY = (
        "derived_only"  # never returned or filtered; derived fields may use it
    )
    NEVER = "never"  # not selectable, not filterable, not usable in derived fields


@dataclass(frozen=True)
class ColumnSpec:
    """One physical column of an entity's table."""

    name: str
    type: FieldType
    exposure: Exposure = Exposure.NEVER
    requires_permission: str | None = None
    description: str = ""
    enum_values: tuple[str, ...] | None = None


# An expression builder gets the entity's (aliased) table and returns a column
# expression over it, e.g. a correlated scalar subquery. It must be usable in
# SELECT, WHERE, GROUP BY and ORDER BY, on PostgreSQL and on SQLite (tests).
ExpressionBuilder = Callable[[FromClause], ColumnElement[Any]]


@dataclass(frozen=True)
class DerivedField:
    """A computed field with the same meaning as the app's screens."""

    name: str
    type: FieldType
    expression: ExpressionBuilder
    description: str = ""
    requires_permission: str | None = None
    enum_values: tuple[str, ...] | None = None


# A relation builder gets (outer, inner) aliased tables and returns the
# correlation condition, e.g. ``inner.c.driver_id == outer.c.id``.
JoinBuilder = Callable[[FromClause, FromClause], ColumnElement[bool]]


@dataclass(frozen=True)
class Relation:
    """A link from one entity to another, used by ``has`` filters and tenant ``via``."""

    name: str  # as Molly writes it: "documents", "inspection", "violations"
    target: str  # target entity name
    join: JoinBuilder
    many: bool = True  # False for a parent link (child -> parent)
    description: str = ""


@dataclass(frozen=True)
class TenantScope:
    """How an entity's rows are tied to one carrier.

    Exactly one of ``column`` (a ``client_id``-style column on this table) or
    ``via`` (a ``many=False`` relation name whose target entity is itself scoped)
    is set. The engine always applies it; there is no unscoped entity.
    """

    column: str | None = None
    via: str | None = None

    def __post_init__(self) -> None:
        if (self.column is None) == (self.via is None):
            raise ValueError("TenantScope needs exactly one of column= or via=")


# Rows every query excludes, e.g. soft-deleted or archived records.
BaseFilter = Callable[[FromClause], ColumnElement[bool]]


@dataclass(frozen=True)
class EntitySpec:
    """One queryable entity."""

    name: str  # plural, as Molly writes it: "drivers", "vehicles", "documents"
    table: FromClause  # the SQLModel table (``Model.__table__``)
    permission: str  # carrier permission key needed to query it at all
    tenant: TenantScope
    description: str = ""
    columns: dict[str, ColumnSpec] = field(default_factory=dict)
    derived: dict[str, DerivedField] = field(default_factory=dict)
    relations: dict[str, Relation] = field(default_factory=dict)
    default_select: tuple[str, ...] = ()
    base_filter: BaseFilter | None = None
    label_field: str | None = (
        None  # the field that names a row ("full_name", "unit_number")
    )
