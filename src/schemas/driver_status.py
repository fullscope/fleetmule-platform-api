"""Requests and responses of a driver's status change (ENG-968)."""

from fleetmule_core.models.driver import DriverStatus
from fleetmule_core.schemas.driver_status import (  # noqa: F401
    REASON_MAX_LENGTH,
    DriverStatusChangeRequest,
    StatusChangeTarget,
)
from sqlmodel import Field, SQLModel

from src.schemas.candidate import DatatruckHireResult
from src.schemas.driver import DriverRead


class DriverStatusChangeRead(SQLModel):
    """What a status change did.

    ``driver`` is the record as it now stands. ``possible_duplicate_ids``
    names live records a restored one now looks like a duplicate of, for the
    carrier to merge or leave. ``datatruck`` carries the Datatruck push
    outcome when a hire asked for one (else ``None``).
    """

    driver: DriverRead
    previous_status: DriverStatus
    status: DriverStatus
    possible_duplicate_ids: list[int] = []
    datatruck: DatatruckHireResult | None = None


class ArchiveRequest(SQLModel):
    """The optional body of the deprecated archive routes."""

    reason: str | None = Field(
        default=None,
        max_length=REASON_MAX_LENGTH,
        description="Why the record is being archived.",
    )
