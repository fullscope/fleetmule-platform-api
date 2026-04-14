"""AI-powered document label and summary generation.

Thin shim — all logic lives in fleetmule_core.services.docs.documents.
"""

from fleetmule_core.services.docs.documents import (  # noqa: F401
    GeneratedLabel,
    LabelGenerationResult,
    generate_labels_and_summary,
    load_entity_context,
)

__all__ = [
    "GeneratedLabel",
    "LabelGenerationResult",
    "generate_labels_and_summary",
    "load_entity_context",
]
