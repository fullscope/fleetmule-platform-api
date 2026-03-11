"""PDF generation service with support for applications, electronic signatures, and consents."""

from .application_pdf import ApplicationPDFMixin
from .base import PDFBase
from .consent_pdf import ConsentPDFMixin
from .esign_pdf import EsignPDFMixin
from .overlay_pdf import OverlayPDFMixin
from .signed_document_pdf import SignedDocumentPDFMixin
from .weasyprint_pdf import WeasyPrintPDFMixin


class PDFService(
    ApplicationPDFMixin,
    EsignPDFMixin,
    ConsentPDFMixin,
    SignedDocumentPDFMixin,
    OverlayPDFMixin,
    WeasyPrintPDFMixin,
    PDFBase,
):
    """Composed PDF service with application, esign, consent, overlay, weasyprint, and signed document capabilities."""

    pass


# Singleton instance
pdf_service = PDFService()

__all__ = ["PDFService", "pdf_service"]
