"""Request/response schemas for agent actions and the decisions on them."""

from __future__ import annotations

from datetime import datetime
from typing import Any

from fleetmule_core.models.agent_action import AgentActionFeedback
from pydantic import BaseModel, ConfigDict, Field
from sqlmodel import SQLModel


class AgentActionListItem(SQLModel):
    """One action as a listing shows it: what, where it stands, and what next.

    The request it holds (``payload``) is left to :class:`AgentActionRead`: a
    listing is read by the agent too, and a page of request bodies is a page of
    context nobody asked for.
    """

    id: int
    carrier_id: int
    action_type: str
    risk_tier: str
    status: str
    mode: str
    source_kind: str
    summary: str
    requested_by_user_id: int | None
    entity_type: str | None
    entity_id: int | None
    duplicate_warning: dict | None
    expires_at: datetime | None
    execute_after: datetime | None
    decided_by_user_id: int | None
    decided_at: datetime | None
    executed_at: datetime | None
    undone_at: datetime | None
    error: str | None
    feedback: str | None
    created_at: datetime | None
    #: Whether the person reading may approve or reject it now. Computed by the
    #: rule the approve endpoint enforces, so the button cannot drift from it.
    can_decide: bool
    #: Whether an undo would be attempted rather than refused, for this person.
    can_undo: bool
    #: Whether this person may say whether Molly got it right.
    can_give_feedback: bool

    @classmethod
    def fields_from(
        cls, row: Any, *, can_decide: bool, can_undo: bool, can_give_feedback: bool
    ) -> dict:
        return {
            "id": row.id,
            "carrier_id": row.client_id,
            "action_type": row.action_type.value,
            "risk_tier": row.risk_tier.value,
            "status": row.status.value,
            "mode": row.mode.value,
            "source_kind": row.source_kind.value,
            "summary": row.summary,
            "requested_by_user_id": row.requested_by_user_id,
            "entity_type": row.entity_type,
            "entity_id": row.entity_id,
            "duplicate_warning": row.duplicate_warning,
            "expires_at": row.expires_at,
            "execute_after": row.execute_after,
            "decided_by_user_id": row.decided_by_user_id,
            "decided_at": row.decided_at,
            "executed_at": row.executed_at,
            "undone_at": row.undone_at,
            "error": row.error,
            "feedback": row.feedback.value if row.feedback is not None else None,
            "created_at": row.created_at,
            "can_decide": can_decide,
            "can_undo": can_undo,
            "can_give_feedback": can_give_feedback,
        }

    @classmethod
    def from_model(
        cls, row: Any, *, can_decide: bool, can_undo: bool, can_give_feedback: bool
    ) -> AgentActionListItem:
        return cls(
            **cls.fields_from(
                row,
                can_decide=can_decide,
                can_undo=can_undo,
                can_give_feedback=can_give_feedback,
            )
        )


class AgentActionRead(AgentActionListItem):
    """One action in full, including the request it holds and what came back."""

    acting_user_id: int | None
    source_ref: dict
    payload: dict
    permission_key: str | None
    decision_note: str | None
    result: dict | None
    undo: dict | None
    undone_by_user_id: int | None
    feedback_note: str | None
    autopilot_event_id: int | None

    @classmethod
    def from_model(
        cls, row: Any, *, can_decide: bool, can_undo: bool, can_give_feedback: bool
    ) -> AgentActionRead:
        return cls(
            **AgentActionListItem.fields_from(
                row,
                can_decide=can_decide,
                can_undo=can_undo,
                can_give_feedback=can_give_feedback,
            ),
            acting_user_id=row.acting_user_id,
            source_ref=row.source_ref or {},
            payload=row.payload or {},
            permission_key=row.permission_key,
            decision_note=row.decision_note,
            result=row.result,
            undo=row.undo,
            undone_by_user_id=row.undone_by_user_id,
            feedback_note=row.feedback_note,
            autopilot_event_id=row.autopilot_event_id,
        )


class AgentActionPage(SQLModel):
    """A page of actions, newest first; ``has_more`` from a ``limit + 1`` probe."""

    items: list[AgentActionListItem]
    limit: int
    offset: int
    has_more: bool


class AgentActionDecision(BaseModel):
    """Optional note on an approval or a rejection."""

    model_config = ConfigDict(extra="forbid")

    note: str | None = Field(default=None, max_length=500)


class AgentActionFeedbackCreate(BaseModel):
    model_config = ConfigDict(extra="forbid")

    feedback: AgentActionFeedback
    note: str | None = Field(default=None, max_length=500)


class AgentApprovalCount(BaseModel):
    """Proposals, across the caller's carriers, the caller could decide now."""

    count: int


class AgentApprovalItem(AgentActionListItem):
    """A proposal in the caller's approvals inbox, which spans their carriers."""

    carrier_name: str | None


class AgentApprovalPage(SQLModel):
    """A page of the approvals inbox, newest first; ``has_more`` from a probe."""

    items: list[AgentApprovalItem]
    limit: int
    offset: int
    has_more: bool
