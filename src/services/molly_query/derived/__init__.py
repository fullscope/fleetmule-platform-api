"""Derived fields per entity (MQ-02 fills this in).

``DERIVED[entity_name]`` lists the computed fields the catalog adds to that
entity. Each one must mean exactly what the app's screens show (parity tests).
"""

from __future__ import annotations

from src.services.molly_query.types import DerivedField

DERIVED: dict[str, list[DerivedField]] = {}
