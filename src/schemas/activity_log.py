from datetime import datetime

from pydantic import ConfigDict
from sqlmodel import SQLModel


class ActivityLogRead(SQLModel):
    """Single audit log entry for the carrier activity feed."""

    model_config = ConfigDict(from_attributes=True)

    id: int
    actor_user_id: int | None = None
    actor_name: str | None = None
    action: str
    target_type: str
    target_id: str | None = None
    metadata_: dict | None = None
    created_at: datetime


class ActivityLogPage(SQLModel):
    """Paginated activity log response."""

    items: list[ActivityLogRead]
    total: int
    page: int
    size: int
    pages: int
