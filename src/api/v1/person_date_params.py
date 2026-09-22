"""Date-range query parameters for the driver and candidate listings.

One dependency for both endpoints, because both list the same people through
fleetmule-core's ``PersonDateFilters``. The descriptions reach callers through
OpenAPI and the agent tool manifest, so they say what a model needs to answer
from the result: which people a bound leaves out.
"""

from __future__ import annotations

import importlib.util
from dataclasses import asdict, dataclass
from datetime import date
from typing import Any

from fastapi import HTTPException, Query, status
from fleetmule_core.exceptions import ValidationError as DomainValidationError
from fleetmule_core.models.driver import Driver

#: Whether the installed fleetmule-core has the filters and the issue-date
#: column. At a pin that predates them the lists take no date parameters and
#: sort by no issue date — exactly as before — rather than the app failing to
#: import. Delete with the pin bump that carries them, and its test marker.
PERSON_DATE_FILTERS_IN_CORE = (
    importlib.util.find_spec("fleetmule_core.services.person_date_filters") is not None
)

#: ``Driver.license_issue_date``, or ``None`` on a core without the column.
LICENSE_ISSUE_DATE_COLUMN: Any = getattr(Driver, "license_issue_date", None)

_LEFT_OUT = "People with no {what} on file are left out."


def _bound(side: str, subject: str, what: str) -> str:
    edge = "on or after" if side == "from" else "on or before"
    return f"Only people {subject} {edge} this date (YYYY-MM-DD). " + _LEFT_OUT.format(
        what=what
    )


@dataclass
class _PersonDateRangeParams:
    """Inclusive date bounds; each is optional and they combine with AND."""

    date_of_birth_from: date | None = Query(
        None, description=_bound("from", "born", "date of birth")
    )
    date_of_birth_to: date | None = Query(
        None, description=_bound("to", "born", "date of birth")
    )
    date_of_hire_from: date | None = Query(
        None, description=_bound("from", "hired", "hire date")
    )
    date_of_hire_to: date | None = Query(
        None, description=_bound("to", "hired", "hire date")
    )
    license_issue_date_from: date | None = Query(
        None,
        description=_bound("from", "whose CDL on file was issued", "issue date")
        + " A renewed licence shows its renewal date, not the first one issued.",
    )
    license_issue_date_to: date | None = Query(
        None,
        description=_bound("to", "whose CDL on file was issued", "issue date")
        + " A renewed licence shows its renewal date, not the first one issued.",
    )
    license_expiry_from: date | None = Query(
        None, description=_bound("from", "whose CDL expires", "CDL expiry")
    )
    license_expiry_to: date | None = Query(
        None, description=_bound("to", "whose CDL expires", "CDL expiry")
    )

    def service_kwargs(self) -> dict[str, Any]:
        """``{"date_filters": ...}`` for the list service, or ``{}`` for none.

        An inverted range is refused with 422: it matches nobody, and an empty
        page would read as the answer rather than as a mistake in the question.
        """
        from fleetmule_core.services.person_date_filters import (  # noqa: PLC0415
            PersonDateFilters,
        )

        try:
            filters = PersonDateFilters(**asdict(self))
        except DomainValidationError as exc:
            raise HTTPException(
                status_code=status.HTTP_422_UNPROCESSABLE_ENTITY, detail=str(exc)
            ) from exc
        return {} if filters.is_empty() else {"date_filters": filters}


@dataclass
class _NoDateRangeParams:
    """What the lists take at a core without the filters: nothing."""

    def service_kwargs(self) -> dict[str, Any]:
        return {}


PersonDateRangeParams: type = (
    _PersonDateRangeParams if PERSON_DATE_FILTERS_IN_CORE else _NoDateRangeParams
)
