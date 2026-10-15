"""Derived fields for ``drivers`` and ``candidates`` (both read the ``drivers`` table).

Each expression mirrors a rule the app already applies; ``tests/unit/molly_query/
test_derived.py`` holds them equal to the list endpoint and the core service.
Nothing here reads or derives from the date of birth.
"""

from __future__ import annotations

from typing import Any

import sqlalchemy as sa
from fleetmule_core.models.document import DocumentStatus, EntityDocument, EntityType
from fleetmule_core.models.driver import (
    AssignmentRole,
    AssignmentStatus,
    Vehicle,
    VehicleAssignment,
)
from sqlalchemy.sql import ColumnElement, FromClause

from src.services.molly_query.derived import _sql
from src.services.molly_query.types import DerivedField

#: Days ahead that read "expiring soon" (``schemas.driver_list.EXPIRING_SOON_DAYS``).
EXPIRING_SOON_DAYS = 30

#: CDL slots as the driver list spells them (``_CDL_DOCUMENT_TYPE_KEYS`` in
#: ``endpoints/drivers.py``), compared as ``lower(trim(document_type))``.
CDL_DOCUMENT_TYPE_KEYS = ("cdl", "cdl front", "cdl back")
MEDICAL_DOCUMENT_TYPE_KEY = "medical card"

_ASSIGNMENT_TABLE = VehicleAssignment.__table__
_VEHICLE_TABLE = Vehicle.__table__
_DOCUMENT_TABLE = EntityDocument.__table__


def _latest_document_expiry(
    t: FromClause, type_keys: tuple[str, ...]
) -> ColumnElement[Any]:
    """Latest ``expiry_date`` among the driver's non-rejected documents of a type.

    The list endpoint's grouped query: ``max(expiry_date)`` for the driver, type
    matched as ``lower(trim(document_type))``, rejected copies out, undated out.
    """
    docs = _DOCUMENT_TABLE.alias("mq_drv_docs")
    key = sa.func.lower(sa.func.trim(docs.c.document_type))
    return (
        sa.select(sa.func.max(docs.c.expiry_date))
        .where(
            docs.c.entity_type == EntityType.driver,
            docs.c.entity_id == t.c.id,
            docs.c.client_id == t.c.client_id,
            key.in_(type_keys),
            docs.c.status != DocumentStatus.rejected,
            docs.c.expiry_date.isnot(None),
        )
        .correlate(t)
        .scalar_subquery()
    )


def _medical_expiry_instant(t: FromClause) -> ColumnElement[Any]:
    return _latest_document_expiry(t, (MEDICAL_DOCUMENT_TYPE_KEY,))


def _cdl_expiry_instant(t: FromClause) -> ColumnElement[Any]:
    """``license_expiry``, else the CDL document's date (api commit 841d464b)."""
    return sa.func.coalesce(
        t.c.license_expiry, _latest_document_expiry(t, CDL_DOCUMENT_TYPE_KEYS)
    )


def _active_assignment(t: FromClause, column: str) -> ColumnElement[Any]:
    """One ``column`` of the driver's active vehicle, the primary slot first.

    ``fleet_service.get_driver_current_vehicle``: any active assignment counts,
    ``primary`` beats ``co_driver``. Ties (which the app leaves arbitrary) go to
    the newest assignment so the answer is stable.
    """
    a = _ASSIGNMENT_TABLE.alias("mq_drv_asg")
    v = _VEHICLE_TABLE.alias("mq_drv_veh")
    source = {"unit_number": v.c.unit_number, "role": a.c.role}[column]
    priority = sa.case((a.c.role == AssignmentRole.primary, 0), else_=1)
    return (
        sa.select(source)
        .select_from(a.join(v, a.c.vehicle_id == v.c.id))
        .where(a.c.driver_id == t.c.id, a.c.status == AssignmentStatus.active)
        .order_by(priority.asc(), a.c.start_date.desc(), a.c.id.desc())
        .limit(1)
        .correlate(t)
        .scalar_subquery()
    )


def _full_name(t: FromClause) -> ColumnElement[Any]:
    return _sql.full_name(t.c.first_name, t.c.last_name)


def _medical_card_expiry(t: FromClause) -> ColumnElement[Any]:
    return _sql.as_utc_date(_medical_expiry_instant(t))


def _days_until_medical(t: FromClause) -> ColumnElement[Any]:
    return _sql.days_until_date(_medical_expiry_instant(t))


def _medical_card_status(t: FromClause) -> ColumnElement[Any]:
    """``schemas.driver_list._derive_medical_card_status`` in SQL."""
    days = _days_until_medical(t)
    # No ELSE: a missing card leaves every comparison NULL, so the status is NULL.
    return sa.case(
        (days < 0, "expired"),
        (days <= EXPIRING_SOON_DAYS, "expiring_soon"),
        (days > EXPIRING_SOON_DAYS, "valid"),
    )


def _cdl_expiry(t: FromClause) -> ColumnElement[Any]:
    return _sql.as_utc_date(_cdl_expiry_instant(t))


def _days_until_cdl(t: FromClause) -> ColumnElement[Any]:
    return _sql.days_until_instant(_cdl_expiry_instant(t))


def _current_vehicle_unit(t: FromClause) -> ColumnElement[Any]:
    return _active_assignment(t, "unit_number")


def _current_vehicle_role(t: FromClause) -> ColumnElement[Any]:
    return sa.cast(_active_assignment(t, "role"), sa.String)


def _years_of_service(t: FromClause) -> ColumnElement[Any]:
    """Whole years since ``date_of_hire`` (365.25-day years, rounded down)."""
    days = _sql.days_between_dates(_sql.utc_today(), _sql.as_utc_date(t.c.date_of_hire))
    # Integer division truncates on both dialects, which floors for a past hire.
    return sa.cast(days * 100 // 36525, sa.Integer)


_FULL_NAME = DerivedField(
    name="full_name",
    type="string",
    expression=_full_name,
    description="First and last name as the app shows a person.",
)

_DRIVER_FIELDS: list[DerivedField] = [
    _FULL_NAME,
    DerivedField(
        name="cdl_expiry",
        type="date",
        expression=_cdl_expiry,
        description=(
            "CDL expiry date as the driver list shows it: the driver record's "
            "license expiry, else the latest non-rejected CDL document's expiry."
        ),
    ),
    DerivedField(
        name="days_until_cdl_expiry",
        type="int",
        expression=_days_until_cdl,
        description=(
            "Days from now to cdl_expiry, negative when expired; the compliance "
            "scan's rule (elapsed time rounded down)."
        ),
    ),
    DerivedField(
        name="medical_card_expiry",
        type="date",
        expression=_medical_card_expiry,
        description=(
            "DOT medical card expiry from the driver's latest non-rejected "
            "Medical card document, as the driver list shows it."
        ),
    ),
    DerivedField(
        name="days_until_medical_expiry",
        type="int",
        expression=_days_until_medical,
        description=(
            "Calendar days from today (UTC) to medical_card_expiry; "
            "negative when expired."
        ),
    ),
    DerivedField(
        name="medical_card_status",
        type="enum",
        expression=_medical_card_status,
        enum_values=("valid", "expiring_soon", "expired"),
        description=(
            "Medical card status the driver list shows: expired, expiring_soon "
            f"(within {EXPIRING_SOON_DAYS} days) or valid; empty with no dated card."
        ),
    ),
    DerivedField(
        name="current_vehicle_unit",
        type="string",
        expression=_current_vehicle_unit,
        description=(
            "Unit number of the truck the driver is assigned to now (primary first)."
        ),
    ),
    DerivedField(
        name="current_vehicle_role",
        type="enum",
        expression=_current_vehicle_role,
        enum_values=("primary", "co_driver"),
        description="Whether the driver is primary or co-driver on the current truck.",
    ),
    DerivedField(
        name="years_of_service",
        type="int",
        expression=_years_of_service,
        description="Whole years since the hire date; empty without a hire date.",
    ),
]

#: Candidates are ``drivers`` rows in a hiring status, so they share the name.
_CANDIDATE_FIELDS: list[DerivedField] = [_FULL_NAME]


def driver_fields() -> list[DerivedField]:
    return list(_DRIVER_FIELDS)


def candidate_fields() -> list[DerivedField]:
    return list(_CANDIDATE_FIELDS)
