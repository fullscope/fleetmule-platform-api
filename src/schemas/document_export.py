from typing import Literal

from pydantic import BaseModel, Field

from src.services.document_export import ExportCategory


class DocumentExportCreate(BaseModel):
    categories: list[ExportCategory] = Field(min_length=1)


class DocumentExportRead(BaseModel):
    export_id: str
    status: Literal["queued", "running", "succeeded", "failed"]
    categories: list[ExportCategory]
    created_at: str
    finished_at: str | None = None
    #: Files the selection held when it was submitted.
    expected_file_count: int = 0
    #: Files in the zip, once built.
    file_count: int | None = None
    #: Files with a record but no stored object; listed in the zip's index.csv.
    missing_count: int | None = None
    size_bytes: int | None = None
    filename: str | None = None
    #: Short-lived; ask for the export again for a fresh one.
    download_url: str | None = None
    error: str | None = None
