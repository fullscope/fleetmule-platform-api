"""Derived fields for ``documents`` (the ``entity_documents`` table)."""

from __future__ import annotations

from typing import Any

import sqlalchemy as sa
from fleetmule_core.models.carrier import Carrier
from fleetmule_core.models.document import DocumentStatus, EntityType
from fleetmule_core.models.driver import Driver, Vehicle
from sqlalchemy.sql import ColumnElement, FromClause

from src.services.molly_query.derived import _sql
from src.services.molly_query.types import DerivedField

#: Carrier permission the vehicle half of the owner name needs
#: (``services/document_names.entity_names`` withholds a unit number without it).
FLEET_VIEW_PERMISSION = "fleet.view"


def _document_type_name(t: FromClause) -> ColumnElement[Any]:
    return sa.func.trim(t.c.document_type)


def _owner_name(t: FromClause) -> ColumnElement[Any]:
    """Driver name or carrier name, as ``document_names.entity_names`` gives them.

    Candidates are drivers (``entity_type`` is ``driver`` whatever the status).
    Lookups are tenant-scoped on the name table too, like the app's, and a blank
    name reads as none.
    """
    d = Driver.__table__.alias("mq_doc_drv")
    c = Carrier.__table__.alias("mq_doc_car")
    driver_name = (
        sa.select(_sql.blank_to_null(_sql.full_name(d.c.first_name, d.c.last_name)))
        .where(d.c.id == t.c.entity_id, d.c.client_id == t.c.client_id)
        .correlate(t)
        .scalar_subquery()
    )
    carrier_name = (
        sa.select(_sql.blank_to_null(c.c.name))
        .where(c.c.id == t.c.client_id, t.c.entity_id == t.c.client_id)
        .correlate(t)
        .scalar_subquery()
    )
    return sa.case(
        (t.c.entity_type == EntityType.driver, driver_name),
        (t.c.entity_type == EntityType.carrier, carrier_name),
        else_=sa.null(),
    )


def _owner_unit_number(t: FromClause) -> ColumnElement[Any]:
    v = Vehicle.__table__.alias("mq_doc_veh")
    unit = (
        sa.select(_sql.blank_to_null(v.c.unit_number))
        .where(v.c.id == t.c.entity_id, v.c.client_id == t.c.client_id)
        .correlate(t)
        .scalar_subquery()
    )
    return sa.case((t.c.entity_type == EntityType.vehicle, unit), else_=sa.null())


def _days_until_expiry(t: FromClause) -> ColumnElement[Any]:
    return _sql.days_until_instant(t.c.expiry_date)


def _is_expired(t: FromClause) -> ColumnElement[Any]:
    """Past its expiry date, as ``compliance_service._expire_document_if_due``
    decides, or already marked expired."""
    return sa.case(
        (
            sa.or_(
                t.c.status == DocumentStatus.expired,
                _sql.days_until_instant(t.c.expiry_date) < 0,
            ),
            sa.true(),
        ),
        else_=sa.false(),
    )


_DOCUMENT_FIELDS: list[DerivedField] = [
    DerivedField(
        name="document_type_name",
        type="string",
        expression=_document_type_name,
        description="The document's type as filed (Medical Card, CDL Front, ...).",
    ),
    DerivedField(
        name="owner_name",
        type="string",
        expression=_owner_name,
        description=(
            "Driver (or candidate) name, or the company name, the document is "
            "filed under; empty for vehicle documents (see owner_unit_number)."
        ),
    ),
    DerivedField(
        name="owner_unit_number",
        type="string",
        expression=_owner_unit_number,
        requires_permission=FLEET_VIEW_PERMISSION,
        description="Unit number of the vehicle the document is filed under.",
    ),
    DerivedField(
        name="days_until_expiry",
        type="int",
        expression=_days_until_expiry,
        description=(
            "Days from now to the document's expiry date, negative when past "
            "(the compliance scan's day count); empty without an expiry date."
        ),
    ),
    DerivedField(
        name="is_expired",
        type="bool",
        expression=_is_expired,
        description="True when the expiry date has passed or the status is expired.",
    ),
]


def document_fields() -> list[DerivedField]:
    return list(_DOCUMENT_FIELDS)
