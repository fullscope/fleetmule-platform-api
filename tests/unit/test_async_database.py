"""
Unit tests for async database operations.
Tests SQLModel async operations and session management.
"""

import pytest
from sqlalchemy.ext.asyncio import AsyncSession

from src.core.security import get_password_hash
from fleetmule_core.models.user import User, UserRole


class TestAsyncDatabaseSaveOperation:
    """Test basic save operations with async database"""

    @pytest.mark.asyncio
    async def test_save_user_to_database(self, db: AsyncSession):
        """Test saving a user to the database"""
        user = User(
            email="savetest@example.com",
            first_name="Save",
            last_name="Test",
            hashed_password=get_password_hash("password123"),
            role=UserRole.manager,
            is_active=True,
        )

        await user.save(db)

        assert user.id is not None

    @pytest.mark.asyncio
    async def test_save_and_retrieve_user(self, db: AsyncSession):
        """Test saving and retrieving a user"""
        user = User(
            email="retrievetest@example.com",
            first_name="Retrieve",
            last_name="Test",
            hashed_password=get_password_hash("password123"),
            role=UserRole.manager,
            is_active=True,
        )

        await user.save(db)
        user_id = user.id

        # Retrieve the user
        retrieved = await db.get(User, user_id)

        assert retrieved is not None
        assert retrieved.email == "retrievetest@example.com"
        assert retrieved.first_name == "Retrieve"

    @pytest.mark.asyncio
    async def test_save_multiple_users(self, db: AsyncSession):
        """Test saving multiple users"""
        users = []
        for i in range(3):
            user = User(
                email=f"multiuser{i}@example.com",
                first_name=f"Multi{i}",
                last_name="User",
                hashed_password=get_password_hash("password123"),
                role=UserRole.manager,
                is_active=True,
            )
            await user.save(db)
            users.append(user)

        assert all(u.id is not None for u in users)
        assert len(users) == 3

    @pytest.mark.asyncio
    async def test_save_user_with_different_roles(self, db: AsyncSession):
        """Test saving users with different roles"""
        roles = [UserRole.admin, UserRole.manager, UserRole.super_admin]

        for role in roles:
            user = User(
                email=f"{role.value}@example.com",
                first_name=role.value.capitalize(),
                last_name="User",
                hashed_password=get_password_hash("password123"),
                role=role,
                is_active=True,
            )
            await user.save(db)

            assert user.id is not None
            assert user.role == role


class TestAsyncDatabaseQueryOperations:
    """Test query operations with async database"""

    @pytest.mark.asyncio
    async def test_query_users_by_email(self, db: AsyncSession):
        """Test querying users by email"""
        from sqlmodel import select

        # Create test user
        user = User(
            email="querytest@example.com",
            first_name="Query",
            last_name="Test",
            hashed_password=get_password_hash("password123"),
            role=UserRole.manager,
            is_active=True,
        )
        await user.save(db)

        # Query the user
        stmt = select(User).where(User.email == "querytest@example.com")
        result = await db.execute(stmt)
        found_user = result.scalar_one_or_none()

        assert found_user is not None
        assert found_user.id == user.id
        assert found_user.email == "querytest@example.com"

    @pytest.mark.asyncio
    async def test_query_all_users(self, db: AsyncSession):
        """Test querying all users"""
        from sqlmodel import select

        # Create multiple users
        for i in range(3):
            user = User(
                email=f"allquery{i}@example.com",
                first_name=f"Query{i}",
                last_name="User",
                hashed_password=get_password_hash("password123"),
                role=UserRole.manager,
                is_active=True,
            )
            await user.save(db)

        # Query all
        stmt = select(User)
        result = await db.execute(stmt)
        users = result.scalars().all()

        assert len(users) >= 3

    @pytest.mark.asyncio
    async def test_query_users_by_role(self, db: AsyncSession):
        """Test filtering users by role"""
        from sqlmodel import select

        # Create users with different roles
        admin = User(
            email="role_admin@example.com",
            first_name="Admin",
            last_name="User",
            hashed_password=get_password_hash("password123"),
            role=UserRole.admin,
            is_active=True,
        )
        manager = User(
            email="role_manager@example.com",
            first_name="Manager",
            last_name="User",
            hashed_password=get_password_hash("password123"),
            role=UserRole.manager,
            is_active=True,
        )

        await admin.save(db)
        await manager.save(db)

        # Query by role
        stmt = select(User).where(User.role == UserRole.admin)
        result = await db.execute(stmt)
        admin_users = result.scalars().all()

        assert any(u.email == "role_admin@example.com" for u in admin_users)
        assert not any(u.email == "role_manager@example.com" for u in admin_users)


class TestAsyncDatabaseUpdateOperations:
    """Test update operations with async database"""

    @pytest.mark.asyncio
    async def test_update_user_email(self, db: AsyncSession):
        """Test updating user email"""
        # Create user
        user = User(
            email="oldupdate@example.com",
            first_name="Update",
            last_name="Test",
            hashed_password=get_password_hash("password123"),
            role=UserRole.manager,
            is_active=True,
        )
        await user.save(db)
        user_id = user.id

        # Update user
        user.email = "newupdate@example.com"
        await user.save(db)

        # Retrieve and verify
        updated_user = await db.get(User, user_id)
        assert updated_user.email == "newupdate@example.com"

    @pytest.mark.asyncio
    async def test_update_user_role(self, db: AsyncSession):
        """Test updating user role"""
        # Create user
        user = User(
            email="rolechanger@example.com",
            first_name="Role",
            last_name="Changer",
            hashed_password=get_password_hash("password123"),
            role=UserRole.manager,
            is_active=True,
        )
        await user.save(db)
        user_id = user.id

        # Update role
        user.role = UserRole.admin
        await user.save(db)

        # Retrieve and verify
        updated_user = await db.get(User, user_id)
        assert updated_user.role == UserRole.admin

    @pytest.mark.asyncio
    async def test_update_user_active_status(self, db: AsyncSession):
        """Test toggling user active status"""
        # Create active user
        user = User(
            email="activetoggle@example.com",
            first_name="Active",
            last_name="Toggle",
            hashed_password=get_password_hash("password123"),
            role=UserRole.manager,
            is_active=True,
        )
        await user.save(db)
        user_id = user.id

        # Deactivate
        user.is_active = False
        await user.save(db)

        deactivated_user = await db.get(User, user_id)
        assert deactivated_user.is_active is False

        # Reactivate
        deactivated_user.is_active = True
        await deactivated_user.save(db)

        reactivated_user = await db.get(User, user_id)
        assert reactivated_user.is_active is True


class TestAsyncDatabaseDeleteOperations:
    """Test delete operations with async database"""

    @pytest.mark.asyncio
    async def test_delete_user(self, db: AsyncSession):
        """Test deleting a user"""
        from sqlmodel import delete

        # Create user
        user = User(
            email="todelete@example.com",
            first_name="Delete",
            last_name="Me",
            hashed_password=get_password_hash("password123"),
            role=UserRole.manager,
            is_active=True,
        )
        await user.save(db)
        user_id = user.id

        # Delete user
        stmt = delete(User).where(User.id == user_id)
        await db.execute(stmt)

        # Verify deletion
        deleted_user = await db.get(User, user_id)
        assert deleted_user is None


class TestAsyncDatabaseTransactionBehavior:
    """Test transaction behavior in async database"""

    @pytest.mark.asyncio
    async def test_session_is_functional(self, db: AsyncSession):
        """Test that session is properly configured for async operations"""
        # Create a user
        user = User(
            email="sessiontest@example.com",
            first_name="Session",
            last_name="Test",
            hashed_password=get_password_hash("password123"),
            role=UserRole.manager,
            is_active=True,
        )
        await user.save(db)

        # Verify the user was saved
        from sqlmodel import select

        stmt = select(User).where(User.email == "sessiontest@example.com")
        result = await db.execute(stmt)
        found = result.scalar_one_or_none()

        # User should exist in the session
        assert found is not None
        assert found.first_name == "Session"
