"""Reusable service for running AI extraction on an existing document.

Thin shim — all logic lives in fleetmule_core.services.docs.documents.
"""

from fleetmule_core.services.docs.documents import extract_document_data  # noqa: F401

__all__ = ["extract_document_data"]
