"""Schemas for the carrier's extra application questions.

A carrier appends up to ten of its own questions to the end of the driver
application. These schemas cover the recruiter-facing editor in
Settings → Hiring Pipeline (list / create / edit / reorder / delete) and the
read-back of a candidate's answers on their profile.

The driver-facing side of the same tables lives in `fleetmule-driver-api`;
both sit on `fleetmule_core.services.application_question_service`.
"""

from datetime import datetime

from fleetmule_core.models.carrier_application_question import (
    MAX_QUESTIONS_PER_CARRIER,
    ApplicationQuestionType,
)
from pydantic import BaseModel, ConfigDict, Field, field_validator


class ApplicationQuestionRead(BaseModel):
    """One question as the editor and the driver both see it."""

    model_config = ConfigDict(from_attributes=True)

    id: int
    prompt: str
    question_type: ApplicationQuestionType
    options: list[str] | None = None
    position: int
    #: Non-null on the platform-seeded questions the code special-cases. The
    #: editor shows a hint on these ("used to attribute where drivers came
    #: from") so a recruiter understands why one question sometimes hides
    #: itself; everything else about them is editable.
    system_key: str | None = None
    active: bool = True


class ApplicationQuestionCreate(BaseModel):
    """Body for POST .../application-questions."""

    prompt: str = Field(min_length=1, max_length=300)
    question_type: ApplicationQuestionType = ApplicationQuestionType.single_select
    options: list[str] | None = None

    @field_validator("prompt")
    @classmethod
    def _strip_prompt(cls, v: str) -> str:
        cleaned = v.strip()
        if not cleaned:
            raise ValueError("Enter the question you want to ask.")
        return cleaned


class ApplicationQuestionUpdate(BaseModel):
    """Body for PATCH .../application-questions/{id}. All fields optional."""

    model_config = ConfigDict(extra="ignore")

    prompt: str | None = Field(default=None, max_length=300)
    question_type: ApplicationQuestionType | None = None
    options: list[str] | None = None
    active: bool | None = None

    @field_validator("prompt")
    @classmethod
    def _strip_prompt(cls, v: str | None) -> str | None:
        if v is None:
            return None
        cleaned = v.strip()
        if not cleaned:
            raise ValueError("Enter the question you want to ask.")
        return cleaned


class ApplicationQuestionReorder(BaseModel):
    """Body for POST .../application-questions/reorder."""

    ordered_ids: list[int] = Field(min_length=1, max_length=MAX_QUESTIONS_PER_CARRIER)


class ApplicationQuestionSet(BaseModel):
    """The whole editor payload: the switch plus the questions."""

    enabled: bool
    max_questions: int = MAX_QUESTIONS_PER_CARRIER
    questions: list[ApplicationQuestionRead] = []


class ApplicationQuestionSetUpdate(BaseModel):
    """Body for PATCH .../application-questions — the on/off switch."""

    model_config = ConfigDict(extra="ignore")

    enabled: bool


class CandidateQuestionAnswerRead(BaseModel):
    """One question with this candidate's answer, for their profile."""

    question_id: int
    prompt: str
    question_type: ApplicationQuestionType
    #: The answer as a single readable string, or None when skipped.
    answer: str | None = None
    #: Chosen options unjoined, for a UI that wants to render them as chips.
    selected_options: list[str] | None = None
    skipped: bool = False
    answered_at: datetime


class CandidateReferralRead(BaseModel):
    """Where this candidate came from, resolved for display.

    Distinct from the raw columns on the candidate: ``referrer_name`` costs a
    lookup, so it is assembled once by the detail endpoint rather than by
    every consumer of a driver row.
    """

    source: str | None = None
    utm_source: str | None = None
    utm_medium: str | None = None
    utm_campaign: str | None = None
    referrer_driver_account_id: int | None = None
    referrer_name: str | None = None

    @property
    def is_empty(self) -> bool:
        return not (self.utm_source or self.referrer_driver_account_id)
