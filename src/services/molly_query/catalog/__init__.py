"""The Molly Query catalog (MQ-01).

``get_catalog()`` returns every queryable entity by name. It is built once from
the SQLModel metadata plus the reviewed exposure table
(:mod:`.exposure`), with ``DERIVED`` merged in; a column nobody reviewed is
``Exposure.NEVER``.
"""

from __future__ import annotations

from dataclasses import replace
from functools import lru_cache

import structlog

from src.services.molly_query.catalog.builder import CatalogError, build_entities
from src.services.molly_query.catalog.exposure import ENTITY_DEFS
from src.services.molly_query.types import EntitySpec

log = structlog.get_logger()

__all__ = ["CatalogError", "get_catalog"]


def _merge_derived(entities: dict[str, EntitySpec]) -> dict[str, EntitySpec]:
    from src.services.molly_query.derived import DERIVED

    prefer = {d.name: d.prefer_label for d in ENTITY_DEFS if d.prefer_label}
    merged: dict[str, EntitySpec] = {}
    for name, spec in entities.items():
        fields = DERIVED.get(name, [])
        derived = {}
        for field in fields:
            if field.name in spec.columns or field.name in derived:
                raise CatalogError(
                    f"derived field {name}.{field.name} collides with another field"
                )
            derived[field.name] = field
        label = spec.label_field
        if name in prefer and prefer[name] in derived:
            label = prefer[name]
        merged[name] = replace(spec, derived=derived, label_field=label)
    for name in DERIVED:
        if name not in entities:
            log.warning("molly_query_derived_unknown_entity", entity=name)
    return merged


@lru_cache(maxsize=1)
def get_catalog() -> dict[str, EntitySpec]:
    """Every queryable entity, keyed by its plural name."""
    return _merge_derived(build_entities())
