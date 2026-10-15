"""Derived fields per entity (MQ-02).

``DERIVED[entity_name]`` lists the computed fields the catalog adds to that
entity. Each one means exactly what the app's screens show; the parity tests in
``tests/unit/molly_query/test_derived.py`` hold them to the list endpoints and
core services. Nothing derives from the date of birth.
"""

from __future__ import annotations

from src.services.molly_query.derived.compliance import (
    alert_fields,
    inspection_fields,
    violation_fields,
)
from src.services.molly_query.derived.documents import document_fields
from src.services.molly_query.derived.drivers import candidate_fields, driver_fields
from src.services.molly_query.derived.fleet import vehicle_fields
from src.services.molly_query.types import DerivedField

DERIVED: dict[str, list[DerivedField]] = {
    "drivers": driver_fields(),
    "candidates": candidate_fields(),
    "vehicles": vehicle_fields(),
    "documents": document_fields(),
    "alerts": alert_fields(),
    "inspections": inspection_fields(),
    "violations": violation_fields(),
}
