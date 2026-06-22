"""Schemas for the document-request feature (design 5.8b "Request window")."""

from datetime import datetime

from pydantic import BaseModel, ConfigDict, Field


class DocumentRequestCreate(BaseModel):
    """Body sent by the frontend to request documents from a driver."""

    driver_id: int
    document_types: list[str] = Field(
        min_length=1,
        description="One or more document type labels to request (e.g. ['CDL', 'Medical Card']).",
    )


class DocumentRequestRead(BaseModel):
    """Serialised view of a DocumentRequest record returned to the caller."""

    model_config = ConfigDict(from_attributes=True)

    id: int
    client_id: int
    driver_id: int
    requested_by_user_id: int | None
    document_types: list[str]
    status: str
    token: str | None
    sent_via: str | None
    sent_at: datetime | None
    completed_at: datetime | None
    expires_at: datetime | None
    created_at: datetime
    updated_at: datetime | None
