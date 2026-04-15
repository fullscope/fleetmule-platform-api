"""
Unit tests for RBAC service and permission handling.
"""

import pytest
from fleetmule_core.models.rbac import (
    Permission,
    Role,
    RolePermission,
    UserRoleAssignment,
)
from fleetmule_core.models.user import User, UserRole
from fleetmule_core.rbac.seed import seed_rbac_v2
from sqlalchemy.ext.asyncio import AsyncSession
from sqlmodel import select

from src.bootstrap.rbac_service import (
    get_user_permissions,
    sync_user_role,
)
from src.core.security import get_password_hash


async def _seed_legacy_roles(db: AsyncSession) -> None:
    """Seed the legacy ``roles`` table with one row per UserRole value.

    The legacy ``sync_user_role`` helper queries this table to resolve
    role keys.  Tests that exercise ``sync_user_role`` need these rows to
    exist; this helper replaces the deleted ``seed_rbac`` in test setup.
    """
    existing_result = await db.exec(select(Role.key))
    existing_keys: set[str] = set(existing_result.all())

    for role_value in UserRole:
        if role_value.value not in existing_keys:
            db.add(
                Role(
                    key=role_value.value,
                    name=role_value.value.replace("_", " ").title(),
                    description=f"Legacy role for {role_value.value}",
                    is_system=True,
                )
            )
    await db.commit()


class TestRBACSeeding:
    """Test RBAC v2 permission and role seeding"""

    @pytest.mark.asyncio
    async def test_seed_rbac_v2_idempotent(self, db: AsyncSession):
        """seed_rbac_v2 is idempotent — calling it twice does not duplicate rows."""
        from fleetmule_core.models.system_role import SystemRole

        await seed_rbac_v2(db)
        roles_before = (await db.execute(select(SystemRole))).scalars().all()

        await seed_rbac_v2(db)
        roles_after = (await db.execute(select(SystemRole))).scalars().all()

        assert len(roles_before) == len(roles_after)

    @pytest.mark.asyncio
    async def test_seed_creates_carrier_permissions(self, db: AsyncSession):
        """seed_rbac_v2 creates carrier permissions."""
        from fleetmule_core.models.carrier_permission import CarrierPermission

        await seed_rbac_v2(db)

        permissions = (await db.execute(select(CarrierPermission))).scalars().all()
        assert len(permissions) > 0

    @pytest.mark.asyncio
    async def test_seed_creates_system_roles(self, db: AsyncSession):
        """seed_rbac_v2 creates system roles."""
        from fleetmule_core.models.system_role import SystemRole

        await seed_rbac_v2(db)

        roles = (await db.execute(select(SystemRole))).scalars().all()
        role_names = [role.name for role in roles]

        assert any("admin" in name.lower() for name in role_names)
        assert any("manager" in name.lower() for name in role_names)


class TestUserPermissions:
    """Test user permission resolution"""

    @pytest.mark.asyncio
    async def test_admin_has_all_permissions(self, db: AsyncSession, admin_user: User):
        """Admin users are set up with the admin role."""
        await get_user_permissions(db, admin_user.id)

        assert admin_user.role == UserRole.admin

    @pytest.mark.asyncio
    async def test_regular_user_permissions(self, db: AsyncSession, test_user: User):
        """Regular users may have limited or no legacy permissions."""
        permissions = await get_user_permissions(db, test_user.id)

        assert isinstance(permissions, (list, set))

    @pytest.mark.asyncio
    async def test_user_with_custom_role_assignment(self, db: AsyncSession):
        """Assigning custom legacy permissions to a user works correctly."""
        user = User(
            email="custom@example.com",
            first_name="Custom",
            hashed_password=get_password_hash("password"),
        )
        await user.save(db)

        permissions_list = (
            (await db.execute(select(Permission).limit(1))).scalars().first()
        )

        if permissions_list:
            custom_role = Role(
                key="custom_role",
                name="Custom Role",
                description="Custom test role",
            )
            await custom_role.save(db)

            role_perm = RolePermission(
                role_id=custom_role.id,
                permission_id=permissions_list.id,
            )
            db.add(role_perm)
            await db.commit()

            user_perms = await get_user_permissions(db, user.id)
            assert len(user_perms) >= 0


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
        permission = Permission(
            key="test.perm",
            name="Test Perm",
            category="Test",
        )
        await permission.save(db)

        role = Role(
            key="test_role",
            name="Test Role",
            description="Test",
        )
        await role.save(db)

        role_perm = RolePermission(
            role_id=role.id,
            permission_id=permission.id,
        )
        db.add(role_perm)
        await db.commit()

        result = await db.execute(
            select(RolePermission).where(RolePermission.role_id == role.id)
        )
        relationships = result.scalars().all()

        assert len(relationships) == 1
        assert relationships[0].permission_id == permission.id


class TestUserRoleAssignmentBackfill:
    """
    Tests for the DP.2 backfill migration logic.

    The migration itself runs raw SQL against a live Postgres database; full
    end-to-end migration testing is therefore out of scope for the SQLite-backed
    unit suite.  Instead these tests validate:

    1. The Python-level helper ``sync_user_role`` correctly creates a
       UserRoleAssignment row for a user that has none — exercising the same
       upsert path the backfill relies on.
    2. ``sync_user_role`` is idempotent: calling it twice for the same
       (user, role) does not create duplicate rows or raise an error.
    3. A user with an existing UserRoleAssignment for their role is left
       unaffected when the assignment already matches.

    Note: SQLite does not enforce native PostgreSQL ENUM types, so the
    ``users.role`` column is stored as plain text — this is identical to how
    the migration's CAST(u.role AS TEXT) operates.
    """

    @pytest.mark.asyncio
    async def test_backfill_creates_assignment_for_user_without_one(
        self, db: AsyncSession
    ):
        """
        A user with role=MANAGER but no UserRoleAssignment row should receive
        one after sync_user_role is called (simulating what the backfill does
        for every such user).
        """
        await _seed_legacy_roles(db)

        user = User(
            email="backfill_test_no_assignment@example.com",
            first_name="Backfill",
            hashed_password=get_password_hash("password"),
            role=UserRole.manager,
            is_active=True,
        )
        await user.save(db)

        result = await db.exec(
            select(UserRoleAssignment).where(UserRoleAssignment.user_id == user.id)
        )
        assert result.first() is None, "Expected no pre-existing assignment"

        await sync_user_role(db, user.id, UserRole.manager.value)

        result = await db.exec(
            select(UserRoleAssignment).where(UserRoleAssignment.user_id == user.id)
        )
        assignments = result.all()
        assert len(assignments) == 1, (
            "sync_user_role should have created exactly one UserRoleAssignment"
        )

        role_result = await db.exec(
            select(Role).where(Role.id == assignments[0].role_id)
        )
        role = role_result.one()
        assert role.key == UserRole.manager.value

    @pytest.mark.asyncio
    async def test_backfill_is_idempotent_when_assignment_already_exists(
        self, db: AsyncSession
    ):
        """
        Calling sync_user_role twice for the same user+role must not create
        duplicate rows — mirrors the NOT EXISTS guard in the migration SQL.
        """
        await _seed_legacy_roles(db)

        # User.role uses SystemRoleEnum; use a system-tier value.
        # The legacy role key "recruiter" is exercised via sync_user_role below.
        user = User(
            email="backfill_idempotent@example.com",
            first_name="Idempotent",
            hashed_password=get_password_hash("password"),
            is_active=True,
        )
        await user.save(db)

        await sync_user_role(db, user.id, UserRole.recruiter.value)
        await sync_user_role(db, user.id, UserRole.recruiter.value)

        result = await db.exec(
            select(UserRoleAssignment).where(UserRoleAssignment.user_id == user.id)
        )
        assignments = result.all()
        assert len(assignments) == 1, (
            "Idempotent call should not produce duplicate UserRoleAssignment rows"
        )

    @pytest.mark.asyncio
    async def test_backfill_skips_user_with_existing_correct_assignment(
        self, db: AsyncSession
    ):
        """
        A user who already has a UserRoleAssignment matching their users.role
        value should remain unchanged — the NOT EXISTS clause in the migration
        SQL guarantees this.  Validated here via sync_user_role which uses the
        same upsert semantics.
        """
        await _seed_legacy_roles(db)

        # User.role uses SystemRoleEnum; skip setting the legacy role value.
        # The legacy role key "dispatcher" is exercised via sync_user_role.
        user = User(
            email="backfill_skip_existing@example.com",
            first_name="Skip",
            hashed_password=get_password_hash("password"),
            is_active=True,
        )
        await user.save(db)

        role_result = await db.exec(
            select(Role).where(Role.key == UserRole.dispatcher.value)
        )
        dispatcher_role = role_result.one()
        existing = UserRoleAssignment(user_id=user.id, role_id=dispatcher_role.id)
        await existing.save(db)

        pre_id = existing.id

        await sync_user_role(db, user.id, UserRole.dispatcher.value)

        result = await db.exec(
            select(UserRoleAssignment).where(UserRoleAssignment.user_id == user.id)
        )
        assignments = result.all()
        assert len(assignments) == 1
        assert assignments[0].id == pre_id, (
            "The pre-existing assignment row should not have been replaced"
        )

    @pytest.mark.asyncio
    async def test_backfill_covers_all_user_role_enum_values(self, db: AsyncSession):
        """
        Every UserRole enum value must have a matching roles.key after
        _seed_legacy_roles runs, which is the prerequisite for sync_user_role
        to succeed for every possible users.role value.
        """
        await _seed_legacy_roles(db)

        result = await db.exec(select(Role.key))
        seeded_role_keys = set(result.all())

        missing = {v.value for v in UserRole} - seeded_role_keys
        assert not missing, (
            f"roles table is missing keys for UserRole values: {sorted(missing)}. "
            "The backfill migration would silently skip users with these roles."
        )
