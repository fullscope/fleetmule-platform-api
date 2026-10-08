"""Schemas for the carrier's pre-qualification questions.

Up to five yes/no questions a carrier asks drivers applying from its apply
link, each with the answer it is looking for. These cover the recruiter-facing
editor in Settings → Hiring Pipeline. The answers are read back on the
candidate itself (``prequal_answers`` / ``prequal_mismatch_count`` on the
candidate and driver reads), and the driver-facing side lives in the driver
portal; both sit on ``fleetmule_core.services.lead_prequal_service``.
"""

from typing import Literal

from fleetmule_core.models.lead_prequal_question import (
    MAX_PREQUAL_PROMPT_CHARS,
    MAX_PREQUAL_QUESTIONS,
)
from fleetmule_core.services.lead_prequal_service import AUDIENCES
from pydantic import BaseModel, ConfigDict, Field, field_validator, model_validator

#: Who is asked: ``everyone``, or ``ad_links`` — only drivers arriving on a link
#: tagged for an advertised channel. Built from core's own tuple so the API can
#: never accept a value the service refuses.
PrequalAudience = Literal[AUDIENCES]  # type: ignore[valid-type]


def _clean_prompt(v: str | None) -> str | None:
    if v is None:
        return None
    cleaned = v.strip()
    if not cleaned:
        raise ValueError("Enter the question you want to ask.")
    return cleaned


class LeadPrequalQuestionRead(BaseModel):
    """One question as the editor shows it."""

    model_config = ConfigDict(from_attributes=True)

    id: int
    prompt: str
    #: The answer the carrier is looking for. A different answer flags the
    #: candidate; it never stops them applying.
    expected_answer: bool
    position: int
    active: bool = True


class LeadPrequalQuestionCreate(BaseModel):
    """Body for POST .../lead-prequal."""

    # Bound at the column's own width: the table model does not validate it,
    # and PostgreSQL would refuse an over-long prompt as an opaque 500.
    prompt: str = Field(min_length=1, max_length=MAX_PREQUAL_PROMPT_CHARS)
    expected_answer: bool = True

    @field_validator("prompt")
    @classmethod
    def _strip_prompt(cls, v: str) -> str:
        return _clean_prompt(v)


class LeadPrequalQuestionUpdate(BaseModel):
    """Body for PATCH .../lead-prequal/{id}. All fields optional."""

    model_config = ConfigDict(extra="ignore")

    prompt: str | None = Field(default=None, max_length=MAX_PREQUAL_PROMPT_CHARS)
    expected_answer: bool | None = None
    active: bool | None = None

    @field_validator("prompt")
    @classmethod
    def _strip_prompt(cls, v: str | None) -> str | None:
        return _clean_prompt(v)


class LeadPrequalSet(BaseModel):
    """The whole editor payload: the switch, who is asked, and the questions."""

    enabled: bool
    audience: PrequalAudience
    max_questions: int = MAX_PREQUAL_QUESTIONS
    #: The longest prompt the create and edit bodies accept, so the editor
    #: counts against the server's own limit rather than a copy of it.
    max_prompt_chars: int = MAX_PREQUAL_PROMPT_CHARS
    questions: list[LeadPrequalQuestionRead] = []


class LeadPrequalSetUpdate(BaseModel):
    """Body for PATCH .../lead-prequal — the switch and/or who is asked."""

    model_config = ConfigDict(extra="ignore")

    enabled: bool | None = None
    audience: PrequalAudience | None = None

    @model_validator(mode="after")
    def _names_something(self) -> "LeadPrequalSetUpdate":
        # An empty body changes nothing, and answering 200 over it would read
        # as a saved setting.
        if self.enabled is None and self.audience is None:
            raise ValueError("Send enabled, audience, or both.")
        return self
