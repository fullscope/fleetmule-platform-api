"""Driver schemas — re-exported from fleetmule-core."""

from datetime import datetime

from fleetmule_core.schemas.candidate import CandidateActivityRead
from fleetmule_core.schemas.driver import (  # noqa: F401
    CandidateListItem,
    CDLScanResult,
    DriverCreate,
    DriverListItem,
    DriverRead,
    DriverTerminateRequest,
    DriverUpdate,
)
from pydantic import BaseModel, Field

from src.schemas.application_question import (
    CandidateQuestionAnswerRead,
    CandidateReferralRead,
)
from src.schemas.billing import BalanceAlert
from src.schemas.resource_tag import TagRead


class ScreeningRunResult(DriverRead):
    """A driver record returned by a screening run (MVR / PSP), plus an optional
    inline balance alert when the run pushed the carrier-owner's prepaid balance
    negative.  Shape is backward-compatible with :class:`DriverRead` — every
    driver field stays at the top level; ``balance_alert`` is simply added.
    """

    balance_alert: BalanceAlert | None = None


class DriverDetailRead(DriverRead):
    """One driver, plus the two blocks a recruiter reads on their profile.

    Additive over :class:`DriverRead` so every existing consumer of the drivers
    detail endpoint keeps working. The same two blocks appear on the candidate
    profile — a candidate becomes a driver without either changing, and a
    referral is often only worth confirming once someone is actually hired.
    """

    #: The carrier's extra application questions with this driver's answers,
    #: skips included. Empty unless they applied through the driver portal.
    question_answers: list[CandidateQuestionAnswerRead] = Field(default_factory=list)
    #: Where they came from. Null when the apply link carried no tags.
    referral: CandidateReferralRead | None = None
    #: Whether an SSN is on file — never the number, which is write-only
    #: (``ssn`` on the update). The edit form shows this in its place.
    ssn_on_file: bool = False
    #: Recent activity log, newest first, capped (a hired driver keeps the
    #: log their candidate record gathered).
    activities: list[CandidateActivityRead] = Field(default_factory=list)
    #: The driver's tags, alphabetical by key. Null where the route did not
    #: look them up, so it never reads as "no tags".
    tags: list[TagRead] | None = None


class PossibleDuplicateRead(BaseModel):
    """Another live record at this carrier that looks like the same person.

    Surfaced on the driver/candidate profile so a carrier can see that a
    person's history is split across two rows.  Nothing is merged — documents,
    PEV and the application stay where they are; this only says where the
    other half is.
    """

    id: int
    first_name: str
    last_name: str
    email: str | None = None
    license_number: str | None = None
    status: str | None = None
    created_at: datetime | None = None
    #: Stable keys explaining the match: ``driver_account``, ``email``,
    #: ``license_number``, ``name_and_dob``, ``name_and_phone``.
    match_reasons: list[str] = Field(default_factory=list)


class DriverMergeRequest(BaseModel):
    """Which record to fold into the one in the path."""

    duplicate_id: int = Field(
        description=(
            "The other record for the same person. Its data moves to the record "
            "in the path and it is archived."
        )
    )


class DriverMergeRead(BaseModel):
    """What a merge did: the record kept, the one archived, what crossed."""

    survivor_id: int
    merged_id: int
    #: Columns on the kept record that were blank and are now filled.
    filled_fields: list[str] = Field(default_factory=list)
    #: Rows re-pointed at the kept record, by table.
    moved: dict[str, int] = Field(default_factory=dict)
