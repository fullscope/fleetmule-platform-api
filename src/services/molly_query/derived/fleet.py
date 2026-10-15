"""Derived fields for ``vehicles``."""

from __future__ import annotations

from typing import Any

import sqlalchemy as sa
from fleetmule_core.models.driver import (
    AssignmentRole,
    AssignmentStatus,
    Driver,
    VehicleAssignment,
)
from sqlalchemy.sql import ColumnElement, FromClause

from src.services.molly_query.derived import _sql
from src.services.molly_query.types import DerivedField

_ASSIGNMENT_TABLE = VehicleAssignment.__table__
_DRIVER_TABLE = Driver.__table__


def _driver_name_in_slot(t: FromClause, role: AssignmentRole) -> ColumnElement[Any]:
    """Name of the active driver in one slot of the unit.

    ``fleet_service.get_vehicle_with_current_driver``: active assignment, the
    slot's role, newest ``start_date`` wins and ``id`` breaks a tie. The list
    route shows the same primary driver and co-driver by first and last name.
    """
    a = _ASSIGNMENT_TABLE.alias("mq_veh_asg")
    d = _DRIVER_TABLE.alias("mq_veh_drv")
    name = _sql.blank_to_null(_sql.full_name(d.c.first_name, d.c.last_name))
    return (
        sa.select(name)
        .select_from(a.join(d, a.c.driver_id == d.c.id))
        .where(
            a.c.vehicle_id == t.c.id,
            a.c.status == AssignmentStatus.active,
            a.c.role == role,
        )
        .order_by(a.c.start_date.desc(), a.c.id.desc())
        .limit(1)
        .correlate(t)
        .scalar_subquery()
    )


def _current_driver_name(t: FromClause) -> ColumnElement[Any]:
    return _driver_name_in_slot(t, AssignmentRole.primary)


def _co_driver_name(t: FromClause) -> ColumnElement[Any]:
    return _driver_name_in_slot(t, AssignmentRole.co_driver)


def _days_until_registration(t: FromClause) -> ColumnElement[Any]:
    return _sql.days_until_instant(t.c.registration_expiry)


def _days_until_inspection(t: FromClause) -> ColumnElement[Any]:
    return _sql.days_until_instant(t.c.inspection_expiry)


_VEHICLE_FIELDS: list[DerivedField] = [
    DerivedField(
        name="current_driver_name",
        type="string",
        expression=_current_driver_name,
        description="Name of the primary driver assigned to the unit now.",
    ),
    DerivedField(
        name="co_driver_name",
        type="string",
        expression=_co_driver_name,
        description="Name of the co-driver assigned to the unit now.",
    ),
    DerivedField(
        name="days_until_registration_expiry",
        type="int",
        expression=_days_until_registration,
        description=(
            "Days from now to the registration expiry, negative when expired "
            "(the compliance scan's day count: elapsed time rounded down)."
        ),
    ),
    DerivedField(
        name="days_until_inspection_expiry",
        type="int",
        expression=_days_until_inspection,
        description=(
            "Days from now to the annual inspection expiry, negative when "
            "expired (elapsed time rounded down)."
        ),
    ),
]


def vehicle_fields() -> list[DerivedField]:
    return list(_VEHICLE_FIELDS)
