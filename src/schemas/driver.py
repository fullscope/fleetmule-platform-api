"""Driver schemas — re-exported from fleetmule-core."""

from fleetmule_core.schemas.driver import (  # noqa: F401
    CandidateListItem,
    CDLScanResult,
    DriverCreate,
    DriverListItem,
    DriverRead,
    DriverTerminateRequest,
    DriverUpdate,
)
from pydantic import Field

from src.schemas.application_question import (
    CandidateQuestionAnswerRead,
    CandidateReferralRead,
)
from src.schemas.billing import BalanceAlert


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
