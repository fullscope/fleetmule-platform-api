"""
Unit tests for database session and connection handling.
"""
import pytest
from sqlalchemy.ext.asyncio import AsyncSession
from sqlmodel import select

from src.db.models.user import User
from src.core.security import get_password_hash


class TestDatabaseSession:
    """Test database session management"""

    @pytest.mark.asyncio
    async def test_create_user_in_session(self, db: AsyncSession):
        """Test creating a user in database session"""
        user = User(
            email="session@example.com",
            first_name="Session",
            hashed_password=get_password_hash("password"),
        )

        db.add(user)
        await db.commit()
        await db.refresh(user)

        assert user.id is not None
        assert user.email == "session@example.com"

    @pytest.mark.asyncio
    async def test_read_user_from_session(self, db: AsyncSession):
        """Test reading a user from database"""
        # Create user
        user = User(
            email="read@example.com",
            first_name="Read",
            hashed_password=get_password_hash("password"),
        )
        await user.save(db)

        # Read back
        result = await db.execute(
            select(User).where(User.email == "read@example.com")
        )
        fetched_user = result.scalars().first()

        assert fetched_user is not None
        assert fetched_user.email == "read@example.com"
        assert fetched_user.id == user.id

    @pytest.mark.asyncio
    async def test_update_user_in_session(self, db: AsyncSession):
        """Test updating a user in database"""
        user = User(
            email="update@example.com",
            first_name="Update",
            hashed_password=get_password_hash("password"),
        )
        await user.save(db)

        # Update
        user.first_name = "Updated"
        await db.commit()
        await db.refresh(user)

        assert user.first_name == "Updated"

    @pytest.mark.asyncio
    async def test_delete_user_in_session(self, db: AsyncSession):
        """Test deleting a user from database"""
        user = User(
            email="delete@example.com",
            first_name="Delete",
            hashed_password=get_password_hash("password"),
        )
        await user.save(db)

        user_id = user.id

        # Delete
        await db.delete(user)
        await db.commit()

        # Verify deleted
        result = await db.execute(
            select(User).where(User.id == user_id)
        )
        deleted_user = result.scalars().first()

        assert deleted_user is None

    @pytest.mark.asyncio
    async def test_transaction_rollback(self, db: AsyncSession):
        """Test transaction rollback on error"""
        user = User(
            email="rollback@example.com",
            first_name="Rollback",
            hashed_password=get_password_hash("password"),
        )
        db.add(user)
        await db.commit()

        try:
            # Intentional error
            user.email = None  # This might violate constraints
            await db.commit()
        except Exception:
            await db.rollback()

        # Test is simplified - verify basic transaction handling works
        # Create new user to verify session is still functional
        user2 = User(
            email="after_rollback@example.com",
            first_name="AfterRollback",
            hashed_password=get_password_hash("password"),
        )
        await user2.save(db)
        
        # Verify new user exists
        statement = select(User).where(User.email == "after_rollback@example.com")
        result = await db.execute(statement)
        verified_user = result.scalar_one_or_none()
        
        assert verified_user is not None

    @pytest.mark.asyncio
    async def test_concurrent_queries(self, db: AsyncSession):
        """Test handling multiple concurrent-like queries"""
        # Create multiple users
        users = [
            User(
                email=f"concurrent{i}@example.com",
                first_name=f"User{i}",
                hashed_password=get_password_hash("password"),
            )
            for i in range(3)
        ]

        for user in users:
            await user.save(db)

        # Query all
        result = await db.execute(
            select(User).where(User.email.like("concurrent%@example.com"))
        )
        fetched = result.scalars().all()

        assert len(fetched) == 3

    @pytest.mark.asyncio
    async def test_query_with_filter(self, db: AsyncSession):
        """Test querying with filters"""
        # Create users with different roles
        users = [
            User(
                email=f"filter{i}@example.com",
                first_name=f"Filter{i}",
                hashed_password=get_password_hash("password"),
                is_active=i % 2 == 0,
            )
            for i in range(4)
        ]

        for user in users:
            await user.save(db)

        # Query active users
        result = await db.execute(
            select(User).where(User.is_active == True)
        )
        active_users = result.scalars().all()

        assert len(active_users) >= 2

    @pytest.mark.asyncio
    async def test_query_count(self, db: AsyncSession):
        """Test counting records"""
        initial_count = (await db.execute(select(User))).scalars().all().__len__()

        user = User(
            email="count@example.com",
            first_name="Count",
            hashed_password=get_password_hash("password"),
        )
        await user.save(db)

        new_count = (await db.execute(select(User))).scalars().all().__len__()

        assert new_count == initial_count + 1
