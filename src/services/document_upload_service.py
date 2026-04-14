"""Shared helper for uploading system-generated PDFs to the Documents tab.

Thin shim — all logic lives in fleetmule_core.services.docs.documents.
"""

from fleetmule_core.services.docs.documents import upload_system_document  # noqa: F401

__all__ = ["upload_system_document"]
