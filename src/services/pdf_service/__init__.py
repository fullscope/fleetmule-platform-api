"""PDF generation service with support for applications, electronic signatures, and consents."""

from .application_pdf import ApplicationPDFMixin
from .base import PDFBase
from .consent_pdf import ConsentPDFMixin
from .esign_pdf import EsignPDFMixin


class PDFService(ApplicationPDFMixin, EsignPDFMixin, ConsentPDFMixin, PDFBase):
    """Composed PDF service with application, esign, and consent capabilities."""

    pass


# Singleton instance
pdf_service = PDFService()

__all__ = ["PDFService", "pdf_service"]
