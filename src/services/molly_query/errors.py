"""Errors Molly Query raises, written so a model can fix its next call."""

from __future__ import annotations

from typing import Any, Literal

ErrorCode = Literal[
    "unknown_entity",
    "unknown_field",
    "bad_op",
    "bad_value",
    "not_allowed",
]

#: How many valid names an error lists at most.
VALID_LIST_CAP = 80


class QueryError(Exception):
    """A request the engine refuses. Maps to HTTP 422.

    The message never echoes a filter value: it names the field, the operator
    and what would be accepted instead.
    """

    def __init__(
        self,
        code: ErrorCode,
        message: str,
        *,
        entity: str | None = None,
        field: str | None = None,
        valid: list[str] | None = None,
    ) -> None:
        super().__init__(message)
        self.code: ErrorCode = code
        self.message = message
        self.entity = entity
        self.field = field
        self.valid = sorted(valid)[:VALID_LIST_CAP] if valid is not None else None

    def to_detail(self) -> dict[str, Any]:
        return {
            "error": self.code,
            "entity": self.entity,
            "field": self.field,
            "valid": self.valid or [],
            "message": self.message,
        }


class EntityPermissionDenied(Exception):
    """The caller lacks the carrier permission the entity needs. Maps to HTTP 403."""

    def __init__(self, entity: str) -> None:
        super().__init__(f"No permission to query {entity}")
        self.entity = entity
