from typing import Any

from sqlmodel import SQLModel


class BulkIntakeFileResult(SQLModel):
    """Result for a single file in the bulk intake."""

    filename: str
    index: int
    action: str
    document_type: str
    confidence: float
    entity_type: str | None = None
    entity_id: int | None = None
    document_id: int | None = None
    warnings: list[str] = []
    error: str | None = None
    extracted_data: dict[str, Any] | None = None


class BulkIntakeResponse(SQLModel):
    """Response from bulk document intake."""

    total_files: int
    processed: int
    succeeded: int
    failed: int
    results: list[BulkIntakeFileResult]
