"""OCR service (placeholder for legacy compatibility).

Thin shim — logic lives in fleetmule_core.services.docs.ocr.
"""

from fleetmule_core.services.docs.ocr import OCRService, ocr_service  # noqa: F401

__all__ = ["OCRService", "ocr_service"]
