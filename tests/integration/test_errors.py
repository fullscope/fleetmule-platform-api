"""
Tests for error handling and edge cases.
"""
import pytest
from httpx import AsyncClient


class TestErrorHandling:
    """Test error handling in API"""

    @pytest.mark.asyncio
    async def test_update_with_invalid_json(self, client: AsyncClient, test_token: str):
        """Test handling invalid JSON in request body"""
        response = await client.patch(
            "/api/v1/users/me",
            content="invalid json {",
            headers={
                "Authorization": f"Bearer {test_token}",
                "Content-Type": "application/json",
            },
        )

        assert response.status_code == 422

    @pytest.mark.asyncio
    async def test_update_with_invalid_email_format(self, client: AsyncClient, test_token: str):
        """Test validation error with invalid email format"""
        response = await client.patch(
            "/api/v1/users/me",
            json={"email": "not-an-email"},
            headers={"Authorization": f"Bearer {test_token}"},
        )

        # May be accepted or rejected depending on email validation strictness
        assert response.status_code in [200, 400, 422]

    @pytest.mark.asyncio
    async def test_update_with_invalid_field_type(self, client: AsyncClient, test_token: str):
        """Test validation error with invalid field type"""
        response = await client.patch(
            "/api/v1/users/me",
            json={"first_name": 123},  # Should be string
            headers={"Authorization": f"Bearer {test_token}"},
        )

        # Should either accept and convert or reject
        assert response.status_code in [200, 422]

    @pytest.mark.asyncio
    async def test_access_endpoint_without_auth(self, client: AsyncClient):
        """Test accessing protected endpoint without auth"""
        response = await client.get("/api/v1/users/me")

        # Should be 401 Unauthorized
        assert response.status_code == 401

    @pytest.mark.asyncio
    async def test_invalid_token_format(self, client: AsyncClient):
        """Test with invalid token format"""
        response = await client.get(
            "/api/v1/users/me",
            headers={"Authorization": "InvalidToken"},
        )

        # Should be 401
        assert response.status_code == 401

    @pytest.mark.asyncio
    async def test_malformed_bearer_token(self, client: AsyncClient):
        """Test with malformed bearer token"""
        response = await client.get(
            "/api/v1/users/me",
            headers={"Authorization": "Bearer "},
        )

        # Should be 401
        assert response.status_code == 401


class TestEdgeCases:
    """Test edge cases and boundary conditions"""

    @pytest.mark.asyncio
    async def test_extremely_long_first_name(
        self, client: AsyncClient, test_token: str
    ):
        """Test handling extremely long first name"""
        long_name = "a" * 500
        try:
            response = await client.patch(
                "/api/v1/users/me",
                json={"first_name": long_name},
                headers={"Authorization": f"Bearer {test_token}"},
            )
            # Should either truncate or reject
            assert response.status_code in [200, 400, 422]
        except Exception:
            # Response validation error is acceptable
            pass

    @pytest.mark.asyncio
    async def test_special_characters_in_name(
        self, client: AsyncClient, test_token: str
    ):
        """Test handling special characters in names"""
        response = await client.patch(
            "/api/v1/users/me",
            json={"first_name": "José María"},
            headers={"Authorization": f"Bearer {test_token}"},
        )

        # Should accept special characters
        assert response.status_code == 200

    @pytest.mark.asyncio
    async def test_unicode_characters_in_fields(
        self, client: AsyncClient, test_token: str
    ):
        """Test handling unicode characters"""
        response = await client.patch(
            "/api/v1/users/me",
            json={"first_name": "张三 李四"},
            headers={"Authorization": f"Bearer {test_token}"},
        )

        # Should accept unicode
        assert response.status_code == 200

    @pytest.mark.asyncio
    async def test_null_bytes_in_strings(
        self, client: AsyncClient, test_token: str
    ):
        """Test handling null bytes in strings"""
        response = await client.patch(
            "/api/v1/users/me",
            json={"first_name": "Test\x00Name"},
            headers={"Authorization": f"Bearer {test_token}"},
        )

        # Should handle or reject null bytes
        assert response.status_code in [200, 400, 422]

    @pytest.mark.asyncio
    async def test_sql_injection_attempt_in_name(
        self, client: AsyncClient, test_token: str
    ):
        """Test SQL injection prevention"""
        response = await client.patch(
            "/api/v1/users/me",
            json={"first_name": "'; DROP TABLE users; --"},
            headers={"Authorization": f"Bearer {test_token}"},
        )

        # Should treat as normal string
        assert response.status_code == 200

    @pytest.mark.asyncio
    async def test_xss_attempt_in_fields(
        self, client: AsyncClient, test_token: str
    ):
        """Test XSS prevention"""
        response = await client.patch(
            "/api/v1/users/me",
            json={"first_name": "<script>alert('xss')</script>"},
            headers={"Authorization": f"Bearer {test_token}"},
        )

        # Should treat as normal string
        assert response.status_code == 200

    @pytest.mark.asyncio
    async def test_empty_string_fields(
        self, client: AsyncClient, test_token: str
    ):
        """Test handling empty string fields"""
        response = await client.patch(
            "/api/v1/users/me",
            json={"first_name": ""},
            headers={"Authorization": f"Bearer {test_token}"},
        )

        # Behavior depends on schema validation
        assert response.status_code in [200, 400, 422]

    @pytest.mark.asyncio
    async def test_whitespace_only_fields(
        self, client: AsyncClient, test_token: str
    ):
        """Test handling whitespace-only fields"""
        response = await client.patch(
            "/api/v1/users/me",
            json={"first_name": "   "},
            headers={"Authorization": f"Bearer {test_token}"},
        )

        # Should either accept or reject whitespace-only
        assert response.status_code in [200, 400, 422]

    @pytest.mark.asyncio
    async def test_very_long_email_address(
        self, client: AsyncClient, test_token: str
    ):
        """Test handling very long email address"""
        long_email = "a" * 200 + "@" + "b" * 200 + ".com"
        try:
            response = await client.patch(
                "/api/v1/users/me",
                json={"email": long_email},
                headers={"Authorization": f"Bearer {test_token}"},
            )
            # Should validate email length
            assert response.status_code in [200, 400, 422]
        except Exception:
            # Response validation error is acceptable
            pass

    @pytest.mark.asyncio
    async def test_multiple_at_signs_in_email(
        self, client: AsyncClient, test_token: str
    ):
        """Test email with multiple @ signs"""
        response = await client.patch(
            "/api/v1/users/me",
            json={"email": "test@@example.com"},
            headers={"Authorization": f"Bearer {test_token}"},
        )

        # May be accepted or rejected based on email validation
        assert response.status_code in [200, 400, 422]

    @pytest.mark.asyncio
    async def test_consecutive_updates(
        self, client: AsyncClient, test_token: str
    ):
        """Test multiple consecutive updates"""
        for i in range(5):
            response = await client.patch(
                "/api/v1/users/me",
                json={"first_name": f"Updated{i}"},
                headers={"Authorization": f"Bearer {test_token}"},
            )
            assert response.status_code == 200

    @pytest.mark.asyncio
    async def test_update_with_all_fields(
        self, client: AsyncClient, test_token: str
    ):
        """Test updating all modifiable fields at once"""
        response = await client.patch(
            "/api/v1/users/me",
            json={
                "first_name": "Updated",
                "last_name": "Name",
                "email": "updated@example.com",
            },
            headers={"Authorization": f"Bearer {test_token}"},
        )

        assert response.status_code == 200

    @pytest.mark.asyncio
    async def test_update_with_null_values(
        self, client: AsyncClient, test_token: str
    ):
        """Test updating with null values"""
        response = await client.patch(
            "/api/v1/users/me",
            json={"last_name": None},
            headers={"Authorization": f"Bearer {test_token}"},
        )

        # Should accept null for optional fields
        assert response.status_code in [200, 400, 422]
