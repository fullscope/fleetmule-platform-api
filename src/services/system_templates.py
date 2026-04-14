"""Sync file-based system eSign templates into the database.

Thin shim — all logic lives in fleetmule_core.services.docs.system_templates.
The TEMPLATES_DIR path is passed explicitly so the API can point at its own
src/templates/system/ directory.
"""

from pathlib import Path

from fleetmule_core.services.docs.system_templates import (  # noqa: F401
    sync_system_templates,
)

# Expose the templates directory used by the API (matches original behaviour).
TEMPLATES_DIR = Path(__file__).parent.parent / "templates" / "system"

__all__ = ["sync_system_templates", "TEMPLATES_DIR"]
