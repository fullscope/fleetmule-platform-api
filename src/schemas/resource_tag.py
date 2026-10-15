"""The tag shape the driver, candidate and unit reads carry (ENG-818).

fleetmule-core's own ``TagRead``, re-exported so the API publishes one schema of
that name.
"""

from fleetmule_core.schemas.resource_tag import TagRead

__all__ = ["TagRead"]
