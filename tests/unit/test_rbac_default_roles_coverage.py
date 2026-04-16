"""
Unit test: RBAC v2 seed data must include entries for all legacy UserRole values
that map to system roles.

The legacy ``DEFAULT_ROLES`` list has been removed in RBV2.7; RBAC seeding is
now handled entirely by ``fleetmule_core.rbac.seed.seed_rbac_v2``.  This test
verifies that the v2 system_roles cover the platform-administration subset of
the legacy UserRole enum so that the auth system remains coherent.
"""

from fleetmule_core.models.user import UserRole
from fleetmule_core.rbac.seed import _SYSTEM_ROLES

# These legacy UserRole values map to system (platform-admin) roles in v2.
_SYSTEM_TIER_ROLES = {"super_admin", "admin", "manager", "user"}


class TestV2SystemRolesCoverage:
    """Ensure v2 system roles cover the expected platform-admin role names."""

    def test_v2_system_roles_include_super_admin_and_admin(self):
        """super_admin and admin must always be present in v2 system roles."""
        v2_names = {r["name"] for r in _SYSTEM_ROLES}
        assert "super_admin" in v2_names
        assert "admin" in v2_names

    def test_v2_system_roles_include_manager(self):
        """manager must be present in v2 system roles."""
        v2_names = {r["name"] for r in _SYSTEM_ROLES}
        assert "manager" in v2_names

    def test_legacy_admin_roles_covered_by_v2_system_roles(self):
        """Legacy UserRole admin-tier values must be covered by v2 system role names."""
        v2_names = {r["name"] for r in _SYSTEM_ROLES}
        legacy_admin_roles = {
            v.value for v in UserRole if v.value in ("super_admin", "admin", "manager")
        }
        missing = legacy_admin_roles - v2_names
        assert not missing, (
            f"v2 system roles are missing legacy admin-tier values: {sorted(missing)}. "
            "Check _SYSTEM_ROLES in fleetmule_core/rbac/seed.py."
        )
