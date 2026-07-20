from datetime import datetime
from typing import Annotated, Any

from fleetmule_core.models.notification_preferences import NotificationEventType
from pydantic import ConfigDict, EmailStr, Field, field_validator
from sqlmodel import SQLModel

# Recipient lists are capped to guard against unbounded fan-out on delivery
# (each entry triggers a downstream email/Telegram send).
_MAX_RECIPIENTS = 50

# Event lists are capped generously above realistic usage; the cap exists to
# guard against pathological payloads rather than a real product limit.
_MAX_EVENTS = 50


def _validate_and_dedupe_event_names(v: list[str]) -> list[str]:
    """Validate against ``NotificationEventType`` and canonicalize.

    ``NotificationEventType`` is a case-insensitive ``CIEnum``, so
    non-canonical casing (e.g. uppercase) still validates. Always store the
    canonical ``.value`` — dispatch matching is a case-sensitive ``in``
    against the canonical payload value, so storing raw input would create
    rules that never fire. Deduping happens on the canonical value.
    """
    seen: set[str] = set()
    deduped: list[str] = []
    for event_name in v:
        try:
            canonical = NotificationEventType(event_name).value
        except ValueError as exc:
            raise ValueError(f"Invalid event_names entry: {event_name!r}") from exc
        if canonical not in seen:
            seen.add(canonical)
            deduped.append(canonical)
    return deduped


def _dedupe_preserving_order(v: list[str]) -> list[str]:
    seen: set[str] = set()
    deduped: list[str] = []
    for item in v:
        if item not in seen:
            seen.add(item)
            deduped.append(item)
    return deduped


class NotificationAutomationCreate(SQLModel):
    model_config = ConfigDict(extra="ignore")

    name: str = Field(min_length=1, max_length=255)
    description: str | None = Field(default=None, max_length=2000)
    event_names: Annotated[
        list[str], Field(min_length=1, max_length=_MAX_EVENTS)
    ]  # NotificationEventType values
    emails: Annotated[list[EmailStr], Field(max_length=_MAX_RECIPIENTS)] = []
    telegram_chat_ids: Annotated[list[str], Field(max_length=_MAX_RECIPIENTS)] = []
    active: bool = True

    @field_validator("name")
    @classmethod
    def _strip_and_require_name(cls, v: str) -> str:
        v = v.strip()
        if not v:
            raise ValueError("name must not be empty or whitespace-only")
        return v

    @field_validator("event_names")
    @classmethod
    def _validate_event_names(cls, v: list[str]) -> list[str]:
        return _validate_and_dedupe_event_names(v)

    @field_validator("emails", "telegram_chat_ids")
    @classmethod
    def _dedupe_recipients(cls, v: list) -> list:
        return _dedupe_preserving_order([str(item) for item in v])


class NotificationAutomationUpdate(SQLModel):
    model_config = ConfigDict(extra="ignore")

    name: str | None = Field(default=None, min_length=1, max_length=255)
    description: str | None = Field(default=None, max_length=2000)
    event_names: (
        Annotated[list[str], Field(min_length=1, max_length=_MAX_EVENTS)] | None
    ) = None
    emails: Annotated[list[EmailStr], Field(max_length=_MAX_RECIPIENTS)] | None = None
    telegram_chat_ids: (
        Annotated[list[str], Field(max_length=_MAX_RECIPIENTS)] | None
    ) = None
    active: bool | None = None

    @field_validator("name")
    @classmethod
    def _strip_and_require_name(cls, v: str | None) -> str | None:
        if v is None:
            return v
        v = v.strip()
        if not v:
            raise ValueError("name must not be empty or whitespace-only")
        return v

    @field_validator("event_names")
    @classmethod
    def _validate_event_names(cls, v: list[str] | None) -> list[str] | None:
        if v is None:
            return v
        return _validate_and_dedupe_event_names(v)

    @field_validator("emails", "telegram_chat_ids")
    @classmethod
    def _dedupe_recipients(cls, v: list | None) -> list | None:
        if v is None:
            return v
        return _dedupe_preserving_order([str(item) for item in v])


class NotificationAutomationRead(SQLModel):
    id: int
    carrier_id: int
    name: str
    description: str | None
    event_names: list[str]
    emails: list[str]
    telegram_chat_ids: list[str]
    active: bool
    created_at: datetime | None
    updated_at: datetime | None

    @classmethod
    def from_model(cls, rule: Any) -> "NotificationAutomationRead":
        """Build a client-facing read schema from a ``UcAutomationRule``.

        Derives ``emails``/``telegram_chat_ids`` from the rule's raw
        ``actions`` dict rather than exposing the ``actions``/``conditions``
        blobs directly to clients. ``event_names`` falls back to a
        single-element list wrapping the legacy ``event_name`` column for
        rules created before multi-event support.
        """
        actions = rule.actions or {}
        return cls(
            id=rule.id,
            carrier_id=rule.carrier_id,
            name=rule.name,
            description=rule.description,
            event_names=rule.event_names or [rule.event_name],
            emails=actions.get("emails", []),
            telegram_chat_ids=actions.get("telegram_chat_ids", []),
            active=rule.active,
            created_at=rule.created_at,
            updated_at=rule.updated_at,
        )
