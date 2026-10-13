"""Tags on the driver, candidate and unit lists and reads (ENG-818).

A tag is the carrier's own key and optional value on a person or a unit;
fleetmule-core's ``resource_tag_service`` stores and filters them. Lists take a
repeatable ``tag`` filter and every row carries ``tags``; the reads of one
record carry ``tags`` too.

At a fleetmule-core pin that predates the service the lists take no ``tag``
parameter at all, ``tags`` stays null and ``endpoints/resource_tags.py`` is not
mounted — so the app still boots and the committed agent tool manifest offers
nothing the service cannot run. The pin bump that carries it retires
``TAGS_IN_CORE``, ``_NoTagFilterParams``, the conditional mount,
``schemas/resource_tag.py``'s fallback, the condition on Molly Query's
``resource_tags`` exclusion (``molly_query/catalog/exposure.py``) and
``requires_eng818_core``.
"""

from __future__ import annotations

import importlib.util
from collections.abc import Sequence
from dataclasses import dataclass
from typing import Any

from fastapi import HTTPException, Query, status
from fleetmule_core.exceptions import ValidationError as DomainValidationError
from sqlalchemy.ext.asyncio import AsyncSession

from src.schemas.resource_tag import TagRead

TAGS_IN_CORE = (
    importlib.util.find_spec("fleetmule_core.services.resource_tag_service") is not None
)

#: Tag filters one list request may carry. Each is an ``EXISTS`` on the
#: list's statement; ten is past what anyone combines and keeps it bounded.
MAX_TAG_FILTERS = 10

#: The ``tag`` parameter's description, which the agent tool manifest carries
#: as the model's account of it once the parameter exists.
TAG_FILTER_DESCRIPTION = (
    "Only records carrying this tag (the carrier's own labels). Repeat for "
    "more; all must match. 'key' matches any value, 'key=value' exactly that "
    "value, 'key=' the key with no value. Keys are case-sensitive."
)


@dataclass
class _TagFilterParams:
    """The lists' ``tag`` filter, as its own dependency so it can disappear."""

    tag: list[str] | None = Query(None, description=TAG_FILTER_DESCRIPTION)

    def clause(self, target: str) -> Any:
        """A WHERE clause for ``target``'s statement, or ``None`` for no filter.

        A blank key or too many filters is a 400 naming the problem: an empty
        page would read as the answer rather than as a mistake in the question.
        """
        if not self.tag:
            return None
        if len(self.tag) > MAX_TAG_FILTERS:
            raise HTTPException(
                status_code=status.HTTP_400_BAD_REQUEST,
                detail=f"At most {MAX_TAG_FILTERS} tag filters per request.",
            )
        from fleetmule_core.services import resource_tag_service  # noqa: PLC0415

        try:
            filters = [resource_tag_service.parse_tag_filter(t) for t in self.tag]
        except DomainValidationError as exc:
            raise HTTPException(
                status_code=status.HTTP_400_BAD_REQUEST, detail=str(exc)
            ) from exc
        return resource_tag_service.tag_filter_clause(target, filters)


@dataclass
class _NoTagFilterParams:
    """What the lists take at a core without tags: nothing."""

    def clause(self, target: str) -> Any:
        return None


TagFilterParams: type = _TagFilterParams if TAGS_IN_CORE else _NoTagFilterParams


async def attach_tags(
    db: AsyncSession, *, client_id: int, target: str, items: Sequence[Any]
) -> None:
    """Set ``tags`` on each item (anything with ``id`` and ``tags``), one query.

    An item with no tags gets ``[]``. At a core without tags this does nothing
    and ``tags`` stays null — "not reported", never "none".
    """
    if not TAGS_IN_CORE or not items:
        return
    from fleetmule_core.services import resource_tag_service  # noqa: PLC0415

    found = await resource_tag_service.tags_by_resource(
        db, client_id=client_id, target=target, ids=[it.id for it in items]
    )
    for it in items:
        it.tags = [TagRead(key=t.key, value=t.value) for t in found.get(it.id, [])]
