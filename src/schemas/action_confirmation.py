"""Pydantic schemas for action confirmation API responses."""

from __future__ import annotations

from pydantic import BaseModel


class DuplicateWarning(BaseModel):
    last_run_at: str
    last_run_status: str
    message: str


class ActionConfirmationResponse(BaseModel):
    """Response for a pending action confirmation."""

    confirmation_id: str
    action_type: str  # mvr, psp, clearinghouse, agreement_send
    summary: str
    status: str  # pending, confirmed, cancelled
    duplicate_warning: DuplicateWarning | None = None
    expires_at: str  # ISO datetime
    created_at: str  # ISO datetime


class ConfirmActionResponse(BaseModel):
    """Response after confirming an action."""

    confirmation_id: str
    action_type: str
    status: str  # "confirmed"
    result: str  # Human-readable result of the executed action


class CancelActionResponse(BaseModel):
    """Response after cancelling an action."""

    confirmation_id: str
    status: str  # "cancelled"
