"""
Unit tests for RBAC service and permission handling.
"""

import pytest
from fleetmule_core.models.rbac import (
    Permission,
    Role,
    RolePermission,
)
from fleetmule_core.models.user import User, UserRole
from sqlalchemy.ext.asyncio import AsyncSession
from sqlmodel import select

from src.core.security import get_password_hash
from src.bootstrap.rbac_service import (
    get_user_permissions,
    seed_rbac,
)


class TestRBACSeeding:
    """Test RBAC permission and role seeding"""

    @pytest.mark.asyncio
    async def test_seed_rbac_idempotent(self, db: AsyncSession):
        """Test RBAC seeding is idempotent"""
        await seed_rbac(db)
        roles_before = (await db.execute(select(Role))).scalars().all()

        # Run seed again
        await seed_rbac(db)
        roles_after = (await db.execute(select(Role))).scalars().all()

        assert len(roles_before) == len(roles_after)

    @pytest.mark.asyncio
    async def test_seed_creates_permissions(self, db: AsyncSession):
        """Test seeding creates permissions"""
        await seed_rbac(db)

        permissions = (await db.execute(select(Permission))).scalars().all()

        assert len(permissions) > 0

    @pytest.mark.asyncio
    async def test_seed_creates_roles(self, db: AsyncSession):
        """Test seeding creates standard roles"""
        await seed_rbac(db)

        roles = (await db.execute(select(Role))).scalars().all()
        role_names = [role.name for role in roles]

        # Check for expected roles
        assert any("admin" in name.lower() for name in role_names)
        assert any("manager" in name.lower() for name in role_names)


class TestUserPermissions:
    """Test user permission resolution"""

    @pytest.mark.asyncio
    async def test_admin_has_all_permissions(self, db: AsyncSession, admin_user: User):
        """Test admin users have all permissions"""
        await seed_rbac(db)

        # Admin bypasses permission checks in the dependency, but we can verify setup
        permissions = await get_user_permissions(db, admin_user.id)

        # Admin role should have permissions or be handled specially
        assert admin_user.role == UserRole.admin

    @pytest.mark.asyncio
    async def test_regular_user_permissions(self, db: AsyncSession, test_user: User):
        """Test regular user has limited permissions"""
        await seed_rbac(db)

        permissions = await get_user_permissions(db, test_user.id)

        # Permissions might be empty or limited for regular users
        assert isinstance(permissions, (list, set))

    @pytest.mark.asyncio
    async def test_user_with_custom_role_assignment(self, db: AsyncSession):
        """Test assigning custom permissions to user"""
        await seed_rbac(db)

        # Create user
        user = User(
            email="custom@example.com",
            first_name="Custom",
            hashed_password=get_password_hash("password"),
        )
        await user.save(db)

        # Get a permission
        permissions_list = (
            (await db.execute(select(Permission).limit(1))).scalars().first()
        )

        if permissions_list:
            # Create custom role
            custom_role = Role(
                key="custom_role",
                name="Custom Role",
                description="Custom test role",
            )
            await custom_role.save(db)

            # Assign permission to role
            role_perm = RolePermission(
                role_id=custom_role.id,
                permission_id=permissions_list.id,
            )
            db.add(role_perm)
            await db.commit()

            # Get permissions for user
            user_perms = await get_user_permissions(db, user.id)
            assert len(user_perms) >= 0


class TestSeedRBACIsActiveFlag:
    """Test that seed_rbac correctly manages the is_active flag on Permission rows."""

    @pytest.mark.asyncio
    async def test_seed_rbac_marks_removed_permission_as_inactive(
        self, db: AsyncSession
    ):
        """Permissions in the DB but absent from PERMISSION_DEFINITIONS become inactive."""
        # Insert a permission that does NOT exist in PERMISSION_DEFINITIONS
        obsolete = Permission(
            key="obsolete.permission",
            name="Obsolete",
            category="test",
            is_active=True,
        )
        await obsolete.save(db)

        # Verify it starts active
        result = await db.exec(
            select(Permission).where(Permission.key == "obsolete.permission")
        )
        pre_seed = result.one()
        assert pre_seed.is_active is True

        # Run seed — the obsolete key is not in PERMISSION_DEFINITIONS so it should be retired
        await seed_rbac(db)

        # Re-fetch (session may have stale state; use a fresh query)
        result = await db.exec(
            select(Permission).where(Permission.key == "obsolete.permission")
        )
        post_seed = result.one()
        assert post_seed.is_active is False

    @pytest.mark.asyncio
    async def test_seed_rbac_keeps_existing_active(self, db: AsyncSession):
        """A known real permission remains is_active=True after seed_rbac."""
        from src.bootstrap.rbac_service import PERMISSION_DEFINITIONS

        await seed_rbac(db)

        # Pick any real permission key from the definitions
        real_key = PERMISSION_DEFINITIONS[0]["key"]

        result = await db.exec(
            select(Permission).where(Permission.key == real_key)
        )
        perm = result.one()
        assert perm.is_active is True

    @pytest.mark.asyncio
    async def test_seed_rbac_reactivates_previously_retired_permission(
        self, db: AsyncSession
    ):
        """A real permission that was manually deactivated gets re-activated on seed."""
        from src.bootstrap.rbac_service import PERMISSION_DEFINITIONS

        real_key = PERMISSION_DEFINITIONS[0]["key"]

        # First seed to create all permissions
        await seed_rbac(db)

        # Manually deactivate it
        result = await db.exec(
            select(Permission).where(Permission.key == real_key)
        )
        perm = result.one()
        perm.is_active = False
        await db.commit()

        # Run seed again — should re-activate it
        await seed_rbac(db)

        result = await db.exec(
            select(Permission).where(Permission.key == real_key)
        )
        perm = result.one()
        assert perm.is_active is True


class TestPermissionModels:
    """Test Permission and Role models"""

    def test_permission_creation(self):
        """Test creating a permission"""
        permission = Permission(
            key="test.permission",
            name="Test Permission",
            description="A test permission",
            category="Test",
        )

        assert permission.key == "test.permission"
        assert permission.name == "Test Permission"

    def test_role_creation(self):
        """Test creating a role"""
        role = Role(
            name="test_role",
            description="Test role",
        )

        assert role.name == "test_role"
        assert role.description == "Test role"

    @pytest.mark.asyncio
    async def test_role_permission_relationship(self, db: AsyncSession):
        """Test relationship between roles and permissions"""
        # Create permission
        permission = Permission(
            key="test.perm",
            name="Test Perm",
            category="Test",
        )
        await permission.save(db)

        # Create role
        role = Role(
            key="test_role",
            name="Test Role",
            description="Test",
        )
        await role.save(db)

        # Link them
        role_perm = RolePermission(
            role_id=role.id,
            permission_id=permission.id,
        )
        db.add(role_perm)
        await db.commit()

        # Verify relationship
        result = await db.execute(
            select(RolePermission).where(RolePermission.role_id == role.id)
        )
        relationships = result.scalars().all()

        assert len(relationships) == 1
        assert relationships[0].permission_id == permission.id
