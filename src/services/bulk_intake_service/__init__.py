"""Bulk document intake service — processes multiple uploaded files via AI vision,
detects document types, extracts data, and auto-creates entities."""

from .models import BulkIntakeResult, IntakeAction, IntakeFileResult
from .orchestrator import process_bulk_intake

__all__ = [
    "process_bulk_intake",
    "BulkIntakeResult",
    "IntakeFileResult",
    "IntakeAction",
]
