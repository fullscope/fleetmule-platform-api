# Transition shim — P1.4 moved PERMISSIONS to fleetmule-core.
# P1.5 moved RBAC tables + PERMISSION_CATEGORIES to fleetmule-core.
# P1.8 rewires all import sites; P1.9 removes this file entirely.
from fleetmule_core.auth.permissions import PERMISSIONS  # noqa: F401
from fleetmule_core.models.rbac import (  # noqa: F401
    PERMISSION_CATEGORIES,
    Permission,
    Role,
    RolePermission,
    UserRoleAssignment,
)
