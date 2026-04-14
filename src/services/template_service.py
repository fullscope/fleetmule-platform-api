"""Template service: upload, convert, compile, and generate PDFs from document templates.

Thin shim — all logic lives in fleetmule_core.services.docs.templates.
"""

from fleetmule_core.services.docs.templates import (  # noqa: F401
    TemplateService,
    template_service,
)

__all__ = ["TemplateService", "template_service"]
