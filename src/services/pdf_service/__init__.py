"""PDF generation service with support for applications, electronic signatures, and consents."""

from .application_pdf import ApplicationPDFMixin
from .base import PDFBase
from .consent_pdf import ConsentPDFMixin
from .esign_pdf import EsignPDFMixin
from .signed_document_pdf import SignedDocumentPDFMixin


class PDFService(
    ApplicationPDFMixin, EsignPDFMixin, ConsentPDFMixin, SignedDocumentPDFMixin, PDFBase
):
    """Composed PDF service with application, esign, consent, and signed document capabilities."""

    pass


# Singleton instance
pdf_service = PDFService()

__all__ = ["PDFService", "pdf_service"]
