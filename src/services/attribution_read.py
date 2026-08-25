"""Read-assembly for a person's source and extra-question answers.

Both the candidate detail endpoint and the driver detail endpoint show the same
two blocks — where this person came from, and what they answered to the
carrier's own application questions — and a candidate becomes a driver without
either changing. The assembly lives here rather than in one of those two
endpoint modules so neither imports the other.

Read-only: everything it needs is written at apply time (see
``fleetmule_core.services.referral_service``) and by the driver portal's last
application step.
"""

from fleetmule_core.models.driver import Driver
from fleetmule_core.services import application_question_service as questions_service
from fleetmule_core.services import referral_service
from sqlalchemy.ext.asyncio import AsyncSession

from src.schemas.application_question import (
    CandidateQuestionAnswerRead,
    CandidateReferralRead,
)


async def load_question_answers(
    db: AsyncSession, person: Driver
) -> list[CandidateQuestionAnswerRead]:
    """The carrier's extra questions paired with this person's answers.

    Empty unless they applied through the driver portal: answers are keyed to
    the portable ``DriverAccount``, which someone a recruiter typed in by hand
    does not have.

    Skipped questions are included. "Declined to say" is information a
    recruiter wants, and omitting the row would read as "we never asked".
    """
    if person.driver_account_id is None:
        return []

    pairs = await questions_service.answers_for_driver_account(
        db,
        carrier_id=person.client_id,
        driver_account_id=person.driver_account_id,
    )
    return [
        CandidateQuestionAnswerRead(
            question_id=question.id,
            prompt=question.prompt,
            question_type=question.question_type,
            answer=answer.display_value(),
            selected_options=answer.selected_options,
            skipped=answer.skipped,
            answered_at=answer.answered_at,
        )
        for question, answer in pairs
    ]


async def build_referral_read(
    db: AsyncSession, person: Driver
) -> CandidateReferralRead | None:
    """Where they came from, with the referring driver resolved to a name.

    None when the apply link carried no tags, so the UI hides the block rather
    than rendering a card of empty rows — the coarse ``source`` bucket is
    already shown in the profile header.
    """
    if not person.utm_source and person.referrer_driver_account_id is None:
        return None

    referrer_name = None
    if person.referrer_driver_account_id is not None:
        names = await referral_service.load_referrer_names(
            db, [person.referrer_driver_account_id]
        )
        referrer_name = names.get(person.referrer_driver_account_id)

    return CandidateReferralRead(
        source=getattr(person.source, "value", None),
        utm_source=person.utm_source,
        utm_medium=person.utm_medium,
        utm_campaign=person.utm_campaign,
        referrer_driver_account_id=person.referrer_driver_account_id,
        referrer_name=referrer_name,
    )
