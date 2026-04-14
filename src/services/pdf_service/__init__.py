"""PDF generation service.

Thin shim — all logic lives in fleetmule_core.services.docs.pdf.
"""

from fleetmule_core.services.docs.pdf import PDFService, pdf_service  # noqa: F401

__all__ = ["PDFService", "pdf_service"]
