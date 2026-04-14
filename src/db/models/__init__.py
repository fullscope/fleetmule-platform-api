# Transition shim — P1.8 rewired all imports to fleetmule_core.models.
# P1.9 removes this package entirely. Do not import from here in new code.
from fleetmule_core.models import *  # noqa: F401,F403
