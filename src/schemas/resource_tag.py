"""The tag shape the driver, candidate and unit reads carry (ENG-818).

fleetmule-core's own ``TagRead`` where the pinned release has it, so the API
publishes one schema of that name; a stand-in of the same shape where it does
not. The stand-in goes with the pin bump — see ``api/v1/resource_tag_params.py``.
"""

from __future__ import annotations

try:
    from fleetmule_core.schemas.resource_tag import TagRead
except ImportError:  # fleetmule-core before ENG-818's release
    from sqlmodel import SQLModel

    class TagRead(SQLModel):  # type: ignore[no-redef]
        key: str
        value: str | None = None


__all__ = ["TagRead"]
