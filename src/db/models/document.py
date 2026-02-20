from datetime import datetime, timezone
from enum import Enum
from typing import Optional

import sqlalchemy as sa
from sqlmodel import Column, Field, SQLModel

from .base import CRUDMixin, TimestampMixin


class RequiredEntityType(str, Enum):
    driver = "driver"
    vehicle = "vehicle"
    carrier = "carrier"


class EntityType(str, Enum):
    driver = "driver"
    vehicle = "vehicle"


class DocumentStatus(str, Enum):
    pending_review = "pending_review"
    valid = "valid"
    rejected = "rejected"
    expired = "expired"


class EntityDocumentBase(SQLModel):
    client_id: int = Field(
        default=None,
        sa_column=Column(
            sa.Integer,
            sa.ForeignKey("clients.id", ondelete="CASCADE"),
            nullable=False,
            index=True,
        ),
    )
    entity_type: EntityType = Field(nullable=False)
    entity_id: int = Field(
        nullable=False, index=True
    )  # ID of the driver, vehicle, etc.

    document_type: str = Field(nullable=False, max_length=50)  # CDL, Medical Card, etc.
    status: DocumentStatus = Field(default=DocumentStatus.pending_review)

    issue_date: Optional[datetime] = Field(default=None)
    expiry_date: Optional[datetime] = Field(default=None)

    extracted_data: Optional[dict] = Field(
        default=None,
        sa_column=Column("extracted_data", sa.JSON, nullable=True),
    )
    validation_errors: Optional[dict] = Field(
        default=None,
        sa_column=Column("validation_errors", sa.JSON, nullable=True),
    )

    reviewed_at: Optional[datetime] = Field(default=None)
    reviewed_by_id: Optional[str] = Field(default=None, max_length=255)

    notes: Optional[str] = Field(default=None)


class EntityDocument(
    EntityDocumentBase, TimestampMixin, CRUDMixin, SQLModel, table=True
):
    __tablename__ = "entity_documents"

    id: Optional[int] = Field(default=None, primary_key=True)


class EntityDocumentFileBase(SQLModel):
    document_id: int = Field(
        default=None,
        sa_column=Column(
            sa.Integer,
            sa.ForeignKey("entity_documents.id", ondelete="CASCADE"),
            nullable=False,
            index=True,
        ),
    )
    s3_key: str = Field(nullable=False, max_length=1024)
    filename: str = Field(nullable=False, max_length=255)
    mime_type: str = Field(nullable=False, max_length=100)
    size_bytes: int = Field(default=0)

    page_count: Optional[int] = Field(default=None)
    is_primary: bool = Field(default=False)

    uploaded_at: datetime = Field(default_factory=lambda: datetime.now(timezone.utc))
    uploaded_by_id: Optional[str] = Field(default=None, max_length=255)


class EntityDocumentFile(
    EntityDocumentFileBase, TimestampMixin, CRUDMixin, SQLModel, table=True
):
    __tablename__ = "entity_document_files"

    id: Optional[int] = Field(default=None, primary_key=True)
