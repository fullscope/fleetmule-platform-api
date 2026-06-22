"""Pydantic/SQLModel schemas for carrier onboarding endpoints."""

from datetime import datetime

from sqlmodel import SQLModel


class OnboardingStateRead(SQLModel):
    """Public representation of a carrier's onboarding state."""

    id: int | None = None
    client_id: int
    completed_steps: list[str]
    skipped_steps: list[str]
    current_step: str | None = None
    completed_at: datetime | None = None
    created_at: datetime | None = None
    updated_at: datetime | None = None
    is_complete: bool = False
    remaining_steps: list[str] = []


class OnboardingStepRequest(SQLModel):
    """Body for complete-step and skip-step endpoints."""

    step: str
