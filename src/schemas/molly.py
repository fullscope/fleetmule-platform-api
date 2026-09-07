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


class CarrierMemorySourceConversation(SQLModel):
    """Where an AI-captured fact came from — enough to name and link the thread.

    Hydrated by the endpoints from ``source_conversation_id``; absent when the
    fact was added by hand, or when the origin conversation has since been
    deleted (the FK is ``SET NULL``) or re-homed to another carrier.
    """

    id: int
    # Channel of the conversation's most recent message (email / sms /
    # phone_call / telegram) — the same signal the inbox list badges on.
    channel: str | None = None
    # The contact's address on that channel: their email, phone number, or
    # Telegram handle — the Telegram group title when the thread is a group.
    # NULL when the contact has nothing on record for the channel.
    contact_address: str | None = None


class CarrierMemoryRead(SQLModel):
    """Response schema for a single carrier-knowledge fact."""

    id: int
    content: str
    category: str
    source: str
    source_conversation_id: int | None = None
    source_conversation: CarrierMemorySourceConversation | None = None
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
