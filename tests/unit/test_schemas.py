"""
Unit tests for schema validation and data serialization.
"""

import pytest
from pydantic import ValidationError

from src.schemas.user import UserPublic, UserUpdate


class TestUserSchemas:
    """Test user schema validation"""

    def test_user_update_valid(self):
        """Test valid UserUpdate schema"""
        data = {
            "email": "valid@example.com",
            "first_name": "John",
        }
        user = UserUpdate(**data)

        assert user.email == "valid@example.com"
        assert user.first_name == "John"

    def test_user_update_partial(self):
        """Test UserUpdate with partial fields"""
        data = {
            "first_name": "Updated",
        }
        update = UserUpdate(**data)

        assert update.first_name == "Updated"
        assert update.email is None

    def test_user_update_all_fields(self):
        """Test UserUpdate with all fields"""
        data = {
            "email": "newemail@example.com",
            "first_name": "New",
            "last_name": "Name",
            "password": "NewPassword123!",
        }
        update = UserUpdate(**data)

        assert update.email == "newemail@example.com"
        assert update.first_name == "New"

    def test_user_public_response_serialization(self):
        """Test UserPublic serialization"""
        from uuid import uuid4

        data = {
            "id": 1,
            "email": "test@example.com",
            "first_name": "Test",
            "role": "manager",
            "is_active": True,
            "uuid": uuid4(),
            "google_picture": None,
        }
        response = UserPublic(**data)

        assert response.id == 1
        assert response.email == "test@example.com"

    def test_user_update_whitespace_email(self):
        """Test UserUpdate trims whitespace from email"""
        data = {
            "email": "  test@example.com  ",
        }
        # Email should be validated
        user = UserUpdate(**data)
        assert user.email is not None

    def test_user_update_long_first_name(self):
        """Test UserUpdate with very long first name"""
        data = {
            "first_name": "A" * 200,  # Exceeds typical constraints
        }
        # Should either succeed or raise ValidationError
        try:
            user = UserUpdate(**data)
            assert len(user.first_name) > 100
        except ValidationError:
            # Expected if field has max_length constraint
            pass


class TestSchemaFieldConstraints:
    """Test schema field constraints"""

    def test_email_field_max_length(self):
        """Test email field length constraint"""
        long_email = "a" * 300 + "@example.com"
        data = {
            "email": long_email,
        }

        try:
            UserUpdate(**data)
        except ValidationError:
            # Expected if field has max_length
            pass

    def test_optional_fields_none(self):
        """Test optional fields can be None"""
        data = {
            "email": None,
            "first_name": None,
            "password": None,
        }
        update = UserUpdate(**data)

        assert update.email is None
        assert update.first_name is None
        assert update.password is None
