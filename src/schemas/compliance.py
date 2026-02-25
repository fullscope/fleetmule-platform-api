from datetime import datetime

from sqlmodel import SQLModel

from src.db.models.client import AlertCategory, AlertSeverity, AlertStatus


class AlertRead(SQLModel):
    id: int
    client_id: int
    severity: AlertSeverity
    status: AlertStatus
    category: AlertCategory
    title: str
    message: str
    entity_type: str | None = None
    entity_id: int | None = None
    entity_name: str | None = None
    due_date: datetime | None = None
    resolved_at: datetime | None = None
    resolved_by: str | None = None
    metadata_: dict | None = None
    created_at: datetime | None = None
    updated_at: datetime | None = None


class AlertSummary(SQLModel):
    total: int = 0
    critical: int = 0
    warning: int = 0
    info: int = 0


class AlertGenerateResponse(SQLModel):
    generated: int
    updated: int
    total_active: int
