"""Request/response schemas for the Molly Autopilot surface.

Three UI surfaces are served from here (PRD §11):

* **Rule Manager** — ``PatternRuleRead`` carries everything the manager shows in
  one row: the stage, the tier, the windowed occurrence count, the grace window,
  and the override history. ``in_grace`` and ``prompt_text`` are computed rather
  than stored, so the frontend never has to re-derive policy.
* **Activity log** — ``ActionEventRead``, with the ``result`` payload exposed so
  a reviewer can see exactly which records an action touched.
* **Triage queue** — ``MessageClassificationRead``, including the extraction, so
  the inbox can pre-fill the operator's form with what Molly read.
"""

from __future__ import annotations

import json
from datetime import UTC, datetime
from typing import Any

from pydantic import ConfigDict, Field, field_validator
from sqlmodel import SQLModel

# ──────────────────────────────────────────────
# Reads
# ──────────────────────────────────────────────


class MessageClassificationRead(SQLModel):
    id: int
    carrier_id: int
    message_id: int
    conversation_id: int
    category: str
    subtype: str
    confidence: float
    extracted_fields: dict
    model_version: str
    reasoning: str | None
    above_confidence_floor: bool
    created_at: datetime | None

    @classmethod
    def from_model(cls, row: Any) -> MessageClassificationRead:
        return cls(
            id=row.id,
            carrier_id=row.carrier_id,
            message_id=row.message_id,
            conversation_id=row.conversation_id,
            category=row.category.value,
            subtype=row.subtype,
            confidence=row.confidence,
            extracted_fields=row.extracted_fields or {},
            model_version=row.model_version,
            reasoning=row.reasoning,
            above_confidence_floor=row.above_confidence_floor,
            created_at=row.created_at,
        )


class PatternRuleRead(SQLModel):
    id: int
    carrier_id: int
    pattern_key: str
    category: str
    subtype: str
    action_type: str
    destination: str
    tier: str
    status: str
    occurrence_count: int
    execution_count: int
    override_count: int
    first_seen_at: datetime | None
    last_seen_at: datetime | None
    suggested_at: datetime | None
    activated_at: datetime | None
    grace_until: datetime | None
    last_overridden_at: datetime | None
    #: Why the rule is not running, in the words the card shows: the admin's
    #: pause note, or the drift explanation behind a demotion.
    status_reason: str | None
    automation_rule_id: int | None
    #: True while the rule is live but still inside its pending-review window —
    #: the state the Rule Manager flags and offers a one-click revert for.
    in_grace: bool
    #: The sentence shown on the suggestion card. None unless status is
    #: ``suggested``.
    prompt_text: str | None

    @classmethod
    def from_model(cls, row: Any) -> PatternRuleRead:
        from fleetmule_core.models.autopilot import AutopilotRuleStatus

        return cls(
            id=row.id,
            carrier_id=row.carrier_id,
            pattern_key=row.pattern_key,
            category=row.category.value,
            subtype=row.subtype,
            action_type=row.action_type.value,
            destination=row.destination,
            tier=row.tier.value,
            status=row.status.value,
            occurrence_count=row.occurrence_count,
            execution_count=row.execution_count,
            override_count=row.override_count,
            first_seen_at=row.first_seen_at,
            last_seen_at=row.last_seen_at,
            suggested_at=row.suggested_at,
            activated_at=row.activated_at,
            grace_until=row.grace_until,
            last_overridden_at=row.last_overridden_at,
            status_reason=row.status_reason,
            automation_rule_id=row.automation_rule_id,
            in_grace=row.is_in_grace(datetime.now(UTC)),
            prompt_text=(
                _prompt_text(row)
                if row.status is AutopilotRuleStatus.suggested
                else None
            ),
        )


def _prompt_text(row: Any) -> str:
    """The one-click prompt's copy, phrased from what actually happened.

    Written here rather than in the frontend so the number in the sentence and
    the number the ladder counted can never disagree.
    """
    if row.status_reason:
        return row.status_reason
    subject = row.subtype.replace("-", " ")
    action = row.action_type.value.replace("_", " ")
    where = "" if row.destination == "none" else f" to {row.destination}"
    return (
        f"You've handled {row.occurrence_count} {subject} messages the same way "
        f"({action}{where}). Turn this into an automatic rule?"
    )


class PatternRulePage(SQLModel):
    """Paginated envelope for the Rule Manager listing.

    ``has_more`` comes from a ``limit + 1`` probe rather than a COUNT — the same
    shape the carrier-knowledge list uses, so both screens drive the frontend's
    ``useInfiniteQuery`` wiring identically.
    """

    items: list[PatternRuleRead]
    limit: int
    offset: int
    has_more: bool


class ActionEventRead(SQLModel):
    id: int
    carrier_id: int
    pattern_key: str
    category: str
    subtype: str
    action_type: str
    destination: str
    performed_by: str
    actor_user_id: int | None
    status: str
    message_id: int | None
    conversation_id: int | None
    classification_id: int | None
    pattern_rule_id: int | None
    ran_from_rule: bool
    in_grace_window: bool
    is_override: bool
    result: dict
    summary: str | None
    error: str | None
    undone_at: datetime | None
    created_at: datetime | None
    #: Whether an undo would be acted on rather than refused. Computed by the
    #: undo service's own rule and required of the caller, so the activity
    #: log's button cannot drift from the endpoint that answers it.
    undoable: bool

    @classmethod
    def from_model(cls, row: Any, *, undoable: bool) -> ActionEventRead:
        return cls(
            id=row.id,
            carrier_id=row.carrier_id,
            pattern_key=row.pattern_key,
            category=row.category.value,
            subtype=row.subtype,
            action_type=row.action_type.value,
            destination=row.destination,
            performed_by=row.performed_by.value,
            actor_user_id=row.actor_user_id,
            status=row.status.value,
            message_id=row.message_id,
            conversation_id=row.conversation_id,
            classification_id=row.classification_id,
            pattern_rule_id=row.pattern_rule_id,
            ran_from_rule=row.ran_from_rule,
            in_grace_window=row.in_grace_window,
            is_override=row.is_override,
            result=row.result or {},
            summary=row.summary,
            error=row.error,
            undone_at=row.undone_at,
            created_at=row.created_at,
            undoable=undoable,
        )


class ActionEventPage(SQLModel):
    """Paginated envelope for the activity log. See :class:`PatternRulePage`.

    The log grows by one row per action taken on every message, so this is the
    listing that actually needs paging — a busy carrier passes a single page
    within days.
    """

    items: list[ActionEventRead]
    limit: int
    offset: int
    has_more: bool


class AutopilotConfigRead(SQLModel):
    carrier_id: int
    enabled: bool
    claim_autopilot_enabled: bool
    suggest_threshold: int
    autopilot_threshold: int
    window_days: int
    grace_hours: int
    confidence_floor: float
    claim_deadline_buffer_days: int
    escalation_window_hours: int
    sla_reminder_hours: int
    escalation_roles: dict
    #: False when the carrier has never saved settings and is running on
    #: platform defaults. The settings screen uses this to say so.
    is_configured: bool

    @classmethod
    def from_policy(cls, policy: Any) -> AutopilotConfigRead:
        return cls(
            carrier_id=policy.carrier_id,
            enabled=policy.enabled,
            claim_autopilot_enabled=policy.claim_autopilot_enabled,
            suggest_threshold=policy.suggest_threshold,
            autopilot_threshold=policy.autopilot_threshold,
            window_days=policy.window_days,
            grace_hours=policy.grace_hours,
            confidence_floor=policy.confidence_floor,
            claim_deadline_buffer_days=policy.claim_deadline_buffer_days,
            escalation_window_hours=policy.escalation_window_hours,
            sla_reminder_hours=policy.sla_reminder_hours,
            escalation_roles=policy.escalation_roles or {},
            is_configured=policy.is_configured,
        )


class StarterTemplateRead(SQLModel):
    key: str
    label: str
    description: str
    category: str
    subtype: str
    action_type: str
    tier: str
    #: True when accepting this needs the user to pick a recipient. Templates
    #: never carry a destination themselves — where *this* carrier's rate
    #: confirmations go is the one thing that genuinely differs between
    #: carriers, so no other carrier's mapping is ever copied in.
    requires_destination: bool
    #: True when the carrier already has this pattern (learned or previously
    #: seeded), so the UI can show it as already handled rather than offering
    #: it again.
    already_present: bool = False

    @classmethod
    def from_template(
        cls, template: Any, *, already_present: bool = False
    ) -> StarterTemplateRead:
        return cls(
            key=template.key,
            label=template.label,
            description=template.description,
            category=template.category.value,
            subtype=template.subtype,
            action_type=template.action_type.value,
            tier=template.tier.value,
            requires_destination=template.requires_destination,
            already_present=already_present,
        )


class StarterTemplateApply(SQLModel):
    """Accept one starter template, supplying the destination it needs."""

    model_config = ConfigDict(extra="ignore")

    assignee_id: int | None = None
    role: str | None = None
    team_id: int | None = None
    telegram_chat_id: str | None = None
    label: str | None = None


class UndoResult(SQLModel):
    reversed_: bool = Field(alias="reversed")
    reason: str
    details: list[str] = []
    #: True when this undo tripped the drift check and paused the rule.
    demoted: bool = False

    model_config = ConfigDict(populate_by_name=True)


# ──────────────────────────────────────────────
# Writes
# ──────────────────────────────────────────────

#: Keys ``services.autopilot.undo`` resolves records from. A client-supplied
#: payload must never carry them — an undo reading one would be following an id
#: the caller chose rather than one Molly wrote.
_REVERSAL_KEYS = frozenset(
    {
        "claim_event_ids",
        "claim_id",
        "conversation_id",
        "document_id",
        "previous_assignee_id",
        "task_id",
    }
)

#: A note for the activity log, not a document store.
_MAX_RESULT_KEYS = 25

#: …and the key count alone bounds nothing — one key holding a base64 PDF
#: passes it. Every value is measured on its JSON form, so a nested structure
#: is counted by what actually gets written to ``autopilot_action_events``.
_MAX_RESULT_VALUE_CHARS = 2_000


class AutopilotConfigUpdate(SQLModel):
    model_config = ConfigDict(extra="ignore")

    enabled: bool | None = None
    claim_autopilot_enabled: bool | None = None
    suggest_threshold: int | None = Field(default=None, ge=2, le=1000)
    autopilot_threshold: int | None = Field(default=None, ge=3, le=1000)
    window_days: int | None = Field(default=None, ge=7, le=730)
    grace_hours: int | None = Field(default=None, ge=1, le=720)
    confidence_floor: float | None = Field(default=None, ge=0.5, le=0.99)
    claim_deadline_buffer_days: int | None = Field(default=None, ge=0, le=30)
    escalation_window_hours: int | None = Field(default=None, ge=1, le=720)
    sla_reminder_hours: int | None = Field(default=None, ge=1, le=720)
    escalation_roles: dict[str, list[str]] | None = None


class SuggestionsPrompted(SQLModel):
    """The suggestion cards a client has actually put on screen.

    Sent after rendering, not after fetching — see
    ``POST /rules/suggestions/prompted``.
    """

    model_config = ConfigDict(extra="ignore")

    rule_ids: list[int] = Field(default_factory=list, max_length=50)


class PromptedResult(SQLModel):
    #: How many rules moved their re-prompt clock. Lower than ``rule_ids`` when
    #: some were already prompted this cycle or have left ``suggested``.
    marked: int


class ManualActionCreate(SQLModel):
    """A human's triage decision, recorded so the ladder can learn from it.

    ``destination`` is optional and free-form on the wire; the endpoint
    normalizes it into a pattern-key token, so a client may send
    ``{"assignee_id": 12}`` or a role name without knowing the key format.

    ``result`` is a note for the activity log, nothing more. It is capped, and
    the keys an undo would act on are stripped: this payload is caller input,
    and the ids inside a Molly-written payload are what one-click undo resolves
    records from. See ``services.autopilot.undo`` — undo also refuses to reverse
    a human-recorded event outright, so this is the second of two locks.
    """

    model_config = ConfigDict(extra="ignore")

    action_type: str
    assignee_id: int | None = None
    role: str | None = None
    team_id: int | None = None
    telegram_chat_id: str | None = None
    label: str | None = None
    summary: str | None = Field(default=None, max_length=500)
    result: dict = {}

    @field_validator("result")
    @classmethod
    def _strip_reversal_keys(cls, v: dict) -> dict:
        if len(v) > _MAX_RESULT_KEYS:
            raise ValueError(
                f"result may hold at most {_MAX_RESULT_KEYS} keys; got {len(v)}."
            )
        kept = {k: val for k, val in v.items() if k not in _REVERSAL_KEYS}
        for key, val in kept.items():
            rendered = val if isinstance(val, str) else json.dumps(val, default=str)
            if len(rendered) > _MAX_RESULT_VALUE_CHARS:
                raise ValueError(
                    f"result[{key!r}] is {len(rendered)} characters; the limit is "
                    f"{_MAX_RESULT_VALUE_CHARS}."
                )
        return kept

    @field_validator("action_type")
    @classmethod
    def _validate_action_type(cls, v: str) -> str:
        from fleetmule_core.models.autopilot import AutopilotActionType

        try:
            return AutopilotActionType(v).value
        except ValueError as exc:
            valid = ", ".join(a.value for a in AutopilotActionType)
            raise ValueError(
                f"Invalid action_type {v!r}. Must be one of: {valid}"
            ) from exc


class RulePauseRequest(SQLModel):
    model_config = ConfigDict(extra="ignore")

    reason: str = Field(default="Paused by an administrator.", max_length=255)


__all__ = [
    "ActionEventPage",
    "ActionEventRead",
    "AutopilotConfigRead",
    "AutopilotConfigUpdate",
    "ManualActionCreate",
    "MessageClassificationRead",
    "PatternRulePage",
    "PatternRuleRead",
    "PromptedResult",
    "RulePauseRequest",
    "StarterTemplateApply",
    "StarterTemplateRead",
    "SuggestionsPrompted",
    "UndoResult",
]
