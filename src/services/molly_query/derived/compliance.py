"""Derived fields for ``alerts``, ``inspections`` and ``violations``.

These are label joins and day counts, not new business rules: the list screens
name a unit and a driver, and an alert's due date counts down the way the
compliance scan words it ("Expiring in N days").
"""

from __future__ import annotations

from typing import Any

import sqlalchemy as sa
from fleetmule_core.models.driver import Driver, Vehicle
from fleetmule_core.models.fmcsa import FmcsaInspection
from sqlalchemy.sql import ColumnElement, FromClause

from src.services.molly_query.derived import _sql
from src.services.molly_query.types import DerivedField


def _days_until_due(t: FromClause) -> ColumnElement[Any]:
    return _sql.days_until_instant(t.c.due_date)


def _inspection_driver_name(t: FromClause) -> ColumnElement[Any]:
    d = Driver.__table__.alias("mq_insp_drv")
    return (
        sa.select(_sql.blank_to_null(_sql.full_name(d.c.first_name, d.c.last_name)))
        .where(d.c.id == t.c.driver_id, d.c.client_id == t.c.client_id)
        .correlate(t)
        .scalar_subquery()
    )


def _inspection_vehicle_unit(t: FromClause) -> ColumnElement[Any]:
    v = Vehicle.__table__.alias("mq_insp_veh")
    return (
        sa.select(_sql.blank_to_null(v.c.unit_number))
        .where(v.c.id == t.c.vehicle_id, v.c.client_id == t.c.client_id)
        .correlate(t)
        .scalar_subquery()
    )


def _violation_parent(t: FromClause, column: str) -> ColumnElement[Any]:
    i = FmcsaInspection.__table__.alias("mq_viol_insp")
    return (
        sa.select(i.c[column])
        .where(i.c.id == t.c.inspection_id)
        .correlate(t)
        .scalar_subquery()
    )


def _violation_inspection_date(t: FromClause) -> ColumnElement[Any]:
    return _violation_parent(t, "inspection_date")


def _violation_report_number(t: FromClause) -> ColumnElement[Any]:
    return _violation_parent(t, "report_number")


_ALERT_FIELDS: list[DerivedField] = [
    DerivedField(
        name="days_until_due",
        type="int",
        expression=_days_until_due,
        description=(
            "Days from now to the alert's due date, negative when past (the "
            "compliance scan's day count); empty without a due date."
        ),
    ),
]

_INSPECTION_FIELDS: list[DerivedField] = [
    DerivedField(
        name="driver_name",
        type="string",
        expression=_inspection_driver_name,
        description="Name of the driver the inspection is linked to, if linked.",
    ),
    DerivedField(
        name="vehicle_unit_number",
        type="string",
        expression=_inspection_vehicle_unit,
        description="Unit number of the vehicle the inspection is linked to, if linked.",
    ),
]

_VIOLATION_FIELDS: list[DerivedField] = [
    DerivedField(
        name="inspection_date",
        type="date",
        expression=_violation_inspection_date,
        description="Date of the inspection the violation was cited on.",
    ),
    DerivedField(
        name="inspection_report_number",
        type="string",
        expression=_violation_report_number,
        description="Report number of the inspection the violation was cited on.",
    ),
]


def alert_fields() -> list[DerivedField]:
    return list(_ALERT_FIELDS)


def inspection_fields() -> list[DerivedField]:
    return list(_INSPECTION_FIELDS)


def violation_fields() -> list[DerivedField]:
    return list(_VIOLATION_FIELDS)
