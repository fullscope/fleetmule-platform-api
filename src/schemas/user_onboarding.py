"""Schemas for the "Meet Molly" setup wizard endpoints (user-scoped)."""

from datetime import datetime

from sqlmodel import SQLModel


class UserOnboardingStepRequest(SQLModel):
    """Request body for complete-step / skip-step."""

    step: str


class UserOnboardingStateRead(SQLModel):
    """Onboarding progress for the current user, with derived fields.

    ``is_complete`` and ``remaining_steps`` are computed from
    ``completed_at`` / the ordered step list; ``telegram_connected`` /
    ``calendar_connected`` are recomputed fresh on every response.
    """

    id: int
    user_id: int
    completed_steps: list[str]
    skipped_steps: list[str]
    current_step: str | None = None
    dismissed_at: datetime | None = None
    completed_at: datetime | None = None
    created_at: datetime
    updated_at: datetime | None = None
    is_complete: bool
    remaining_steps: list[str]
    telegram_connected: bool
    calendar_connected: bool
