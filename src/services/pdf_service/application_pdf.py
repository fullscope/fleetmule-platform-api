"""Application PDF mixin (thin shim — logic lives in fleetmule_core.services.docs.pdf)."""

from fleetmule_core.services.docs.pdf.application_pdf import (  # noqa: F401
    ApplicationPDFMixin,
)

__all__ = ["ApplicationPDFMixin"]
