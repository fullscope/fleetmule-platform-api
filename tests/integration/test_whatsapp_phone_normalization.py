"""
Regression tests for E.164 normalization of whatsapp_phone at write time.

Covers both the self-service PATCH /api/v1/users/me endpoint (UserUpdate schema)
and the admin PATCH /api/v1/admin/users/{user_id} endpoint (UserAdminUpdate schema).

Guard: digits-only input must be stored as E.164 (+digits).  Invalid input must
return 422, not 500.
"""

import pytest
from fleetmule_core.models.user import User
from httpx import AsyncClient
from sqlalchemy.ext.asyncio import AsyncSession

from src.core.security import get_password_hash


class TestWhatsappPhoneNormalizationSelfService:
    """PATCH /api/v1/users/me — self-service profile update."""

    @pytest.mark.asyncio
    async def test_digits_only_stored_as_e164(
        self, client: AsyncClient, db: AsyncSession, test_user: User, test_token: str
    ):
        """Digits-only input (no +) must be stored as +<digits>."""
        response = await client.patch(
            "/api/v1/users/me",
            json={"whatsapp_phone": "15551234567"},
            headers={"Authorization": f"Bearer {test_token}"},
        )

        assert response.status_code == 200

        # Verify the DB value via a fresh fetch of the user.
        await db.refresh(test_user)
        assert test_user.whatsapp_phone == "+15551234567"

    @pytest.mark.asyncio
    async def test_already_e164_stored_unchanged(
        self, client: AsyncClient, db: AsyncSession, test_user: User, test_token: str
    ):
        """Input already in E.164 is a no-op and stored verbatim."""
        response = await client.patch(
            "/api/v1/users/me",
            json={"whatsapp_phone": "+15551234567"},
            headers={"Authorization": f"Bearer {test_token}"},
        )

        assert response.status_code == 200

        await db.refresh(test_user)
        assert test_user.whatsapp_phone == "+15551234567"

    @pytest.mark.asyncio
    async def test_invalid_phone_returns_422(
        self, client: AsyncClient, test_token: str
    ):
        """Invalid phone (non-digit content) must return 422, not 500."""
        response = await client.patch(
            "/api/v1/users/me",
            json={"whatsapp_phone": "not-a-phone"},
            headers={"Authorization": f"Bearer {test_token}"},
        )

        assert response.status_code == 422

    @pytest.mark.asyncio
    async def test_none_clears_whatsapp_phone(
        self, client: AsyncClient, db: AsyncSession, test_user: User, test_token: str
    ):
        """Passing null/None should clear the field."""
        # First set a value.
        test_user.whatsapp_phone = "+15559999999"
        await test_user.save(db)

        response = await client.patch(
            "/api/v1/users/me",
            json={"whatsapp_phone": None},
            headers={"Authorization": f"Bearer {test_token}"},
        )

        assert response.status_code == 200

        await db.refresh(test_user)
        assert test_user.whatsapp_phone is None

    @pytest.mark.asyncio
    async def test_separators_stripped_and_stored_as_e164(
        self, client: AsyncClient, db: AsyncSession, test_user: User, test_token: str
    ):
        """Input with dashes and spaces is normalised to E.164."""
        response = await client.patch(
            "/api/v1/users/me",
            json={"whatsapp_phone": "+1-555 123-4567"},
            headers={"Authorization": f"Bearer {test_token}"},
        )

        assert response.status_code == 200

        await db.refresh(test_user)
        assert test_user.whatsapp_phone == "+15551234567"

    @pytest.mark.asyncio
    async def test_too_short_phone_returns_422(
        self, client: AsyncClient, test_token: str
    ):
        """Phone with too few digits must return 422."""
        response = await client.patch(
            "/api/v1/users/me",
            json={"whatsapp_phone": "123"},
            headers={"Authorization": f"Bearer {test_token}"},
        )

        assert response.status_code == 422


class TestWhatsappPhoneNormalizationAdmin:
    """PATCH /api/v1/admin/users/{user_id} — admin user update."""

    @pytest.mark.asyncio
    async def test_admin_digits_only_stored_as_e164(
        self,
        client: AsyncClient,
        db: AsyncSession,
        admin_user: User,
        admin_token: str,
        test_user: User,
    ):
        """Admin setting digits-only whatsapp_phone must be stored as E.164."""
        response = await client.patch(
            f"/api/v1/admin/users/{test_user.id}",
            json={"whatsapp_phone": "15551234567"},
            headers={"Authorization": f"Bearer {admin_token}"},
        )

        assert response.status_code == 200

        await db.refresh(test_user)
        assert test_user.whatsapp_phone == "+15551234567"

    @pytest.mark.asyncio
    async def test_admin_invalid_phone_returns_422(
        self,
        client: AsyncClient,
        admin_token: str,
        test_user: User,
    ):
        """Admin sending an invalid phone must get 422, not 500."""
        response = await client.patch(
            f"/api/v1/admin/users/{test_user.id}",
            json={"whatsapp_phone": "not-a-phone"},
            headers={"Authorization": f"Bearer {admin_token}"},
        )

        assert response.status_code == 422

    @pytest.mark.asyncio
    async def test_admin_already_e164_stored_unchanged(
        self,
        client: AsyncClient,
        db: AsyncSession,
        admin_user: User,
        admin_token: str,
        test_user: User,
    ):
        """Admin setting already-E.164 phone is a no-op."""
        response = await client.patch(
            f"/api/v1/admin/users/{test_user.id}",
            json={"whatsapp_phone": "+12125551234"},
            headers={"Authorization": f"Bearer {admin_token}"},
        )

        assert response.status_code == 200

        await db.refresh(test_user)
        assert test_user.whatsapp_phone == "+12125551234"
