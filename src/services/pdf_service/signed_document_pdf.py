"""Signed document PDF mixin (thin shim — logic lives in fleetmule_core.services.docs.pdf)."""

from fleetmule_core.services.docs.pdf.signed_document_pdf import (  # noqa: F401
    EXAMPLE_SIGNATURE_B64,
    SignedDocumentPDFMixin,
)

__all__ = ["EXAMPLE_SIGNATURE_B64", "SignedDocumentPDFMixin"]
