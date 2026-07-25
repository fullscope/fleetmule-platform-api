"""Schemas for Molly memory endpoints."""

from datetime import datetime

from pydantic import ConfigDict
from sqlmodel import SQLModel


class UserMemoryCreate(SQLModel):
    """Request body for creating a new memory."""

    model_config = ConfigDict(extra="ignore")

    content: str
    category: str = "general"


class UserMemoryRead(SQLModel):
    """Response schema for a single memory."""

    id: int
    content: str
    category: str
    created_at: datetime
    updated_at: datetime | None = None


# ---------------------------------------------------------------------------
# Carrier memory (Molly-Carrier knowledge) — carrier-scoped
# ---------------------------------------------------------------------------


class CarrierMemoryCreate(SQLModel):
    """Request body for creating a carrier-knowledge fact."""

    model_config = ConfigDict(extra="ignore")

    content: str
    category: str = "general"


class CarrierMemoryUpdate(SQLModel):
    """Request body for editing a carrier-knowledge fact (partial)."""

    model_config = ConfigDict(extra="ignore")

    content: str | None = None
    category: str | None = None


class CarrierMemoryRead(SQLModel):
    """Response schema for a single carrier-knowledge fact."""

    id: int
    content: str
    category: str
    source: str
    source_conversation_id: int | None = None
    created_at: datetime
    updated_at: datetime | None = None


class CarrierMemoryPage(SQLModel):
    """Paginated envelope for the carrier-knowledge list/search endpoint.

    ``has_more`` is derived from a ``limit + 1`` probe (no separate COUNT):
    True when another page exists after this one.
    """

    items: list[CarrierMemoryRead]
    limit: int
    offset: int
    has_more: bool
