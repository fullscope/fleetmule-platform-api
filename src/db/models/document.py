from datetime import UTC, datetime
from enum import Enum

import sqlalchemy as sa
from sqlmodel import Column, Field, SQLModel, Relationship

from .base import CRUDMixin, TimestampMixin


class RequiredEntityType(str, Enum):
    driver = "driver"
    vehicle = "vehicle"
    carrier = "carrier"


class EntityType(str, Enum):
    driver = "driver"
    vehicle = "vehicle"
    candidate = "candidate"
    carrier = "carrier"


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

    requirement_id: int | None = Field(default=None, index=True)

    document_type: str = Field(nullable=False, max_length=50)  # CDL, Medical Card, etc.
    status: DocumentStatus = Field(default=DocumentStatus.pending_review)

    issue_date: datetime | None = Field(default=None)
    expiry_date: datetime | None = Field(default=None)

    extracted_data: dict | None = Field(
        default=None,
        sa_column=Column("extracted_data", sa.JSON, nullable=True),
    )
    validation_errors: dict | None = Field(
        default=None,
        sa_column=Column("validation_errors", sa.JSON, nullable=True),
    )

    reviewed_at: datetime | None = Field(default=None)
    reviewed_by_id: str | None = Field(default=None, max_length=255)

    notes: str | None = Field(default=None)


class EntityDocument(
    EntityDocumentBase, TimestampMixin, CRUDMixin, SQLModel, table=True
):
    __tablename__ = "entity_documents"

    id: int | None = Field(default=None, primary_key=True)

    files: list["EntityDocumentFile"] = Relationship(
        back_populates="document",
        sa_relationship_kwargs={"cascade": "all, delete-orphan"},
    )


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

    page_count: int | None = Field(default=None)
    is_primary: bool = Field(default=False)

    uploaded_at: datetime = Field(default_factory=lambda: datetime.now(UTC))
    uploaded_by_id: str | None = Field(default=None, max_length=255)


class EntityDocumentFile(
    EntityDocumentFileBase, TimestampMixin, CRUDMixin, SQLModel, table=True
):
    __tablename__ = "entity_document_files"

    id: int | None = Field(default=None, primary_key=True)

    document: EntityDocument = Relationship(back_populates="files")
