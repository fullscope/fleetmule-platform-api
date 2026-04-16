# tests/unit/test_models.py
from datetime import datetime
from uuid import UUID

import pytest
from fleetmule_core.models.user import SystemRoleEnum, User, UserRole
from sqlalchemy.ext.asyncio import AsyncSession


class TestUserModelBasics:
    """Test User model creation and properties"""

    def test_user_creation_minimal(self):
        """Test creating a user with minimal fields.

        RBV2.7: User.role default is None (no system role assigned at creation
        time). Use SystemRoleEnum for explicit assignments.
        """
        user = User(
            email="test@example.com",
            first_name="John",
            hashed_password="hashed_pwd",
        )

        assert user.email == "test@example.com"
        assert user.first_name == "John"
        assert user.is_active is True
        # RBV2.7: default role is None, not UserRole.manager
        assert user.role is None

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

    def test_user_is_authenticated_property_exists(self):
        """RBV2.7: User.is_admin sync property was removed. Admin check is now
        an inline SystemRoleEnum comparison: user.role in (SystemRoleEnum.super_admin,
        SystemRoleEnum.admin). Verify the User model still has is_authenticated.
        """
        user = User(
            email="check@example.com",
            first_name="Check",
            hashed_password="pwd",
        )
        # is_admin sync property is gone — use inline SystemRoleEnum check instead.
        assert not hasattr(user.__class__, "is_admin") or callable(
            getattr(user.__class__, "is_admin", None)
        ), "User.is_admin should not be a plain sync property anymore"
        assert user.is_authenticated is True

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
        """Test all SystemRoleEnum values are valid for User.role.

        RBV2.7: User.role is now typed to SystemRoleEnum. The legacy
        UserRole values recruiter/client/dispatcher/compliance_officer
        are carrier-tier roles stored in user_carrier_roles, NOT on User.role.
        Only the 4 system roles are accepted: super_admin, admin, manager, user.
        """
        roles = [
            SystemRoleEnum.super_admin,
            SystemRoleEnum.admin,
            SystemRoleEnum.manager,
            SystemRoleEnum.user,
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
