"""The Molly Query catalog (MQ-01 fills this in).

``get_catalog()`` returns every queryable entity by name. It is built once from
the SQLModel metadata plus the reviewed exposure table, with ``DERIVED`` merged
in; a column nobody reviewed is ``Exposure.NEVER``.
"""

from __future__ import annotations

from functools import lru_cache

from src.services.molly_query.types import EntitySpec


@lru_cache(maxsize=1)
def get_catalog() -> dict[str, EntitySpec]:
    """Every queryable entity, keyed by its plural name."""
    return {}
