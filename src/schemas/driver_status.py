"""Requests and responses of a driver's status change (ENG-968), and of the
dedicated moves of a hired driver (ENG-1092)."""

from fleetmule_core.models.driver import DriverStatus
from fleetmule_core.models.enums import CIEnum
from fleetmule_core.schemas.driver_status import (  # noqa: F401
    NOTES_MAX_LENGTH,
    REASON_MAX_LENGTH,
    DriverStatusChangeRequest,
    StatusChangeTarget,
)
from pydantic import ConfigDict, field_validator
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


class HiringStage(CIEnum):
    """The stages of the hiring pipeline, in order — the statuses a record
    has before it is hired (``driver_status_service.HIRING_STATUSES``)."""

    lead = "lead"
    screening = "screening"
    background_check = "background_check"
    offer = "offer"
    onboarding = "onboarding"


class _StatusMoveRequest(SQLModel):
    """What the dedicated moves share: nothing but the fields they name, and
    notes that are text or absent, never blank."""

    model_config = ConfigDict(extra="forbid")

    @field_validator("notes", mode="before", check_fields=False)
    @classmethod
    def _blank_is_none(cls, v: object) -> object:
        if isinstance(v, str):
            return v.strip() or None
        return v


class DriverMoveToHiringRequest(_StatusMoveRequest):
    """Send a hired driver back into the hiring pipeline."""

    stage: HiringStage = Field(
        description="The hiring stage the driver goes back to.",
    )
    notes: str | None = Field(
        default=None,
        max_length=NOTES_MAX_LENGTH,
        description="Why, in the user's words. Kept on the record's timeline.",
    )


class DriverActivateRequest(_StatusMoveRequest):
    """Make an inactive driver active again."""

    notes: str | None = Field(
        default=None,
        max_length=NOTES_MAX_LENGTH,
        description="Why, in the user's words. Kept on the record's timeline.",
    )


class DriverDeactivateRequest(_StatusMoveRequest):
    """Make an active driver inactive."""

    notes: str = Field(
        max_length=NOTES_MAX_LENGTH,
        description="Why the driver is inactive. Required.",
    )
