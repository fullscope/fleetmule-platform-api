# Transition shim — P1.8 rewired all imports to fleetmule_core.db.
# P1.9 removes this package entirely. Do not import from here in new code.
from fleetmule_core.db.session import drop_db, get_db, init_db  # noqa: F401

__all__ = ["drop_db", "get_db", "init_db"]
