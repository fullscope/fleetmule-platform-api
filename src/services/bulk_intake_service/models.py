"""Data models, enums, and shared module-level state for bulk intake."""

import asyncio
from enum import StrEnum
from typing import Any

import structlog
from pydantic import BaseModel

logger = structlog.get_logger()

# Limit concurrent Gemini API calls to avoid rate-limiting
_GEMINI_SEMAPHORE = asyncio.Semaphore(5)


class IntakeAction(StrEnum):
    created_driver = "created_driver"
    created_vehicle = "created_vehicle"
    linked_document = "linked_document"
    pending_review = "pending_review"
    duplicate_found = "duplicate_found"
    failed = "failed"


class IntakeFileResult(BaseModel):
    filename: str
    index: int
    action: IntakeAction
    document_type: str
    confidence: float
    entity_type: str | None = None
    entity_id: int | None = None
    document_id: int | None = None
    warnings: list[str] = []
    error: str | None = None
    extracted_data: dict[str, Any] | None = None


class BulkIntakeResult(BaseModel):
    total_files: int
    processed: int
    succeeded: int
    failed: int
    results: list[IntakeFileResult]
