"""
Unit test: DEFAULT_ROLES must cover every UserRole enum value.

This enforces that whenever a new role is added to UserRole, a matching
entry is added to DEFAULT_ROLES in src/bootstrap/rbac_service.py.
"""

from fleetmule_core.models.user import UserRole

from src.bootstrap.rbac_service import DEFAULT_ROLES


class TestDefaultRolesCoverage:
    """Ensure DEFAULT_ROLES is a superset of UserRole enum values."""

    def test_default_roles_cover_all_user_role_enum_values(self):
        """Every UserRole enum value must have a matching key in DEFAULT_ROLES."""
        default_role_keys = {r["key"] for r in DEFAULT_ROLES}
        user_role_values = {v.value for v in UserRole}

        missing = user_role_values - default_role_keys
        assert not missing, (
            f"DEFAULT_ROLES is missing entries for UserRole values: {sorted(missing)}. "
            "Add a Role entry to DEFAULT_ROLES in src/bootstrap/rbac_service.py "
            "for each missing value."
        )

        # Superset assertion (matches the canonical form from the task spec)
        assert default_role_keys >= user_role_values
