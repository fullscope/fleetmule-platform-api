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
