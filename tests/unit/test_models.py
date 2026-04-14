# tests/unit/test_models.py
from datetime import datetime
from uuid import UUID

import pytest
from sqlalchemy.ext.asyncio import AsyncSession

from fleetmule_core.models.user import User, UserRole


class TestUserModelBasics:
    """Test User model creation and properties"""

    def test_user_creation_minimal(self):
        """Test creating a user with minimal fields"""
        user = User(
            email="test@example.com",
            first_name="John",
            hashed_password="hashed_pwd",
        )

        assert user.email == "test@example.com"
        assert user.first_name == "John"
        assert user.is_active is True
        assert user.role == UserRole.manager

    def test_user_creation_full(self):
        """Test creating a user with all fields"""
        user = User(
            email="admin@example.com",
            first_name="Jane",
            last_name="Doe",
            hashed_password="hashed_pwd",
            role=UserRole.admin,
            is_active=True,
        )

        assert user.email == "admin@example.com"
        assert user.first_name == "Jane"
        assert user.last_name == "Doe"
        assert user.role == UserRole.admin
        assert user.is_active is True

    def test_user_uuid_auto_generated(self):
        """Test that UUID is auto-generated on creation"""
        user = User(
            email="test@example.com",
            first_name="John",
            hashed_password="hashed_pwd",
        )

        assert user.uuid is not None
        assert isinstance(user.uuid, UUID)

    def test_user_is_admin_property(self):
        """Test is_admin property for different roles"""
        super_admin = User(
            email="super@example.com",
            first_name="Super",
            hashed_password="pwd",
            role=UserRole.super_admin,
        )
        admin = User(
            email="admin@example.com",
            first_name="Admin",
            hashed_password="pwd",
            role=UserRole.admin,
        )
        manager = User(
            email="manager@example.com",
            first_name="Manager",
            hashed_password="pwd",
            role=UserRole.manager,
        )
        recruiter = User(
            email="recruiter@example.com",
            first_name="Recruiter",
            hashed_password="pwd",
            role=UserRole.recruiter,
        )
        client = User(
            email="client@example.com",
            first_name="Client",
            hashed_password="pwd",
            role=UserRole.client,
        )

        assert super_admin.is_admin is True
        assert admin.is_admin is True
        assert manager.is_admin is False
        assert recruiter.is_admin is False
        assert client.is_admin is False

    def test_user_is_authenticated_property(self):
        """Test is_authenticated property"""
        user = User(
            email="test@example.com",
            first_name="John",
            hashed_password="pwd",
        )

        assert user.is_authenticated is True

    def test_user_inactive(self):
        """Test creating an inactive user"""
        user = User(
            email="inactive@example.com",
            first_name="Inactive",
            hashed_password="pwd",
            is_active=False,
        )

        assert user.is_active is False
        assert user.is_authenticated is True

    def test_user_google_oauth_fields(self):
        """Test Google OAuth fields"""
        user = User(
            email="google@example.com",
            first_name="Google",
            hashed_password="pwd",
            google_id="google_123456",
            google_picture="https://example.com/pic.jpg",
        )

        assert user.google_id == "google_123456"
        assert user.google_picture == "https://example.com/pic.jpg"

    def test_user_role_enum_values(self):
        """Test all UserRole enum values are valid"""
        roles = [
            UserRole.super_admin,
            UserRole.admin,
            UserRole.manager,
            UserRole.recruiter,
            UserRole.client,
        ]

        for role in roles:
            user = User(
                email=f"{role.value}@example.com",
                first_name="Test",
                hashed_password="pwd",
                role=role,
            )
            assert user.role == role
            assert user.role.value == role.value


@pytest.mark.asyncio
async def test_user_creation_in_db(db: AsyncSession, sample_user):
    """Test creating and saving user in database"""
    user = User(**sample_user)
    await user.save(db)

    assert user.id is not None
    assert user.email == sample_user["email"]
