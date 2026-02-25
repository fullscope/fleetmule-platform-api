"""PDF generation service with support for applications and electronic signatures."""

from .application_pdf import ApplicationPDFMixin
from .base import PDFBase
from .esign_pdf import EsignPDFMixin


class PDFService(ApplicationPDFMixin, EsignPDFMixin, PDFBase):
    """Composed PDF service with application and esign capabilities."""

    pass


# Singleton instance
pdf_service = PDFService()

__all__ = ["PDFService", "pdf_service"]
