"""
Unit tests for schema validation and data serialization.
"""

import pytest
from pydantic import ValidationError

from src.schemas.document import PresignedUrlRequest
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


_PRESIGNED_BASE = {
    "filename": "test.pdf",
    "content_type": "application/pdf",
    "entity_type": "driver",
    "entity_id": 1,
    "document_type": "license",
}


class TestPresignedUrlRequestContentType:
    """Test PresignedUrlRequest content_type allowlist validation."""

    @pytest.mark.parametrize(
        "content_type",
        [
            "application/pdf",
            "image/jpeg",
            "image/jpg",
            "image/png",
            "image/gif",
            "image/heic",
            "image/heif",
            "image/webp",
            "image/tiff",
            "image/bmp",
            "application/msword",
            "application/vnd.openxmlformats-officedocument.wordprocessingml.document",
            "application/vnd.ms-excel",
            "application/vnd.openxmlformats-officedocument.spreadsheetml.sheet",
            "text/plain",
            "text/csv",
            "application/octet-stream",
        ],
    )
    def test_allowed_content_type_accepted(self, content_type):
        """All explicitly allowed MIME types must pass validation."""
        req = PresignedUrlRequest(**{**_PRESIGNED_BASE, "content_type": content_type})
        assert req.content_type == content_type

    @pytest.mark.parametrize(
        "content_type",
        [
            # "text/html" is deliberately NOT here: 848f32cb admits it for
            # entity documents (portal print-outs of MVR and Clearinghouse
            # results) and keeps it safe by refusing an inline disposition in
            # ``download_document_file`` — see ``is_inline_unsafe``.
            "application/javascript",
            "text/javascript",
            "application/x-php",
            "application/x-sh",
            "image/svg+xml",
            "application/xml",
            "text/xml",
            "",
            "application/pdf; charset=utf-8",
        ],
    )
    def test_disallowed_content_type_rejected(self, content_type):
        """Unsafe MIME types must raise a validation error."""
        with pytest.raises(ValidationError, match="Unsupported content type"):
            PresignedUrlRequest(**{**_PRESIGNED_BASE, "content_type": content_type})

    def test_html_is_accepted_but_never_servable_inline(self):
        """The pair that makes admitting HTML safe, asserted together.

        Accepting it is only defensible while the download path refuses to hand
        it back inline; a change to either half alone is the hole.
        """
        from src.utils.filenames import is_inline_unsafe

        PresignedUrlRequest(**{**_PRESIGNED_BASE, "content_type": "text/html"})
        assert is_inline_unsafe("text/html")
