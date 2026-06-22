"""
Integration tests for ClientPaymentCard CRUD endpoints.
"""

import pytest
from fleetmule_core.models.carrier import Carrier as Client
from fleetmule_core.models.carrier import UserClientMembership
from fleetmule_core.models.payment_card import ClientPaymentCard
from fleetmule_core.models.user import SystemRoleEnum, User
from fleetmule_core.rbac.carrier_role_service import (
    assign_carrier_role,
    auto_assign_carrier_owner,
)
from httpx import AsyncClient
from sqlmodel.ext.asyncio.session import AsyncSession

from src.core.security import create_access_token, get_password_hash

# ---------------------------------------------------------------------------
# Helpers
# ---------------------------------------------------------------------------


async def _create_carrier(
    db: AsyncSession,
    user: User,
    usdot: str = "8111111",
) -> Client:
    """Create a carrier and give *user* carrier_owner membership."""
    carrier = Client(
        name="Payment Card Test Carrier",
        usdot_number=usdot,
        driver_count=5,
        vehicle_count=3,
    )
    await carrier.save(db)
    membership = UserClientMembership(
        user_id=user.id,
        client_id=carrier.id,
        access_scope="full",
    )
    await membership.save(db)
    await auto_assign_carrier_owner(db, user=user, carrier=carrier)
    return carrier


async def _create_payment_card(
    db: AsyncSession,
    client_id: int,
    *,
    card_label: str = "Main Visa",
    card_last_four: str = "4242",
    card_holder_name: str = "Fleet Manager",
    card_number: str = "enc_1234",
    card_expiry: str = "enc_1226",
    card_cvv: str = "enc_123",
    billing_zip: str | None = "90210",
    is_default_backup: bool = False,
    is_active: bool = True,
) -> ClientPaymentCard:
    """Persist and return a ClientPaymentCard fixture."""
    card = ClientPaymentCard(
        client_id=client_id,
        card_label=card_label,
        card_last_four=card_last_four,
        card_holder_name=card_holder_name,
        card_number=card_number,
        card_expiry=card_expiry,
        card_cvv=card_cvv,
        billing_zip=billing_zip,
        is_default_backup=is_default_backup,
        is_active=is_active,
    )
    await card.save(db)
    return card


def _token_for(user: User) -> str:
    from datetime import timedelta

    return create_access_token(subject=user.id, expires_delta=timedelta(hours=24))


# ===========================================================================
# LIST  GET /api/v1/carriers/{client_id}/payment-cards/
# ===========================================================================


class TestPaymentCardListEndpoint:
    """GET /api/v1/carriers/{client_id}/payment-cards/"""

    @pytest.mark.asyncio
    async def test_list_payment_cards_empty(
        self,
        client: AsyncClient,
        db: AsyncSession,
        admin_user: User,
        admin_token: str,
    ):
        """Returns empty list for carrier with no payment cards."""
        carrier = await _create_carrier(db, admin_user, "8100001")
        response = await client.get(
            f"/api/v1/carriers/{carrier.id}/payment-cards/",
            headers={"Authorization": f"Bearer {admin_token}"},
        )
        assert response.status_code == 200
        assert response.json()["items"] == []

    @pytest.mark.asyncio
    async def test_list_payment_cards_with_cards(
        self,
        client: AsyncClient,
        db: AsyncSession,
        admin_user: User,
        admin_token: str,
    ):
        """Returns active payment cards for the carrier."""
        carrier = await _create_carrier(db, admin_user, "8100002")
        await _create_payment_card(db, carrier.id, card_label="Visa")
        await _create_payment_card(db, carrier.id, card_label="Mastercard")

        response = await client.get(
            f"/api/v1/carriers/{carrier.id}/payment-cards/",
            headers={"Authorization": f"Bearer {admin_token}"},
        )
        assert response.status_code == 200
        data = response.json()
        assert len(data["items"]) == 2
        labels = {c["card_label"] for c in data["items"]}
        assert labels == {"Visa", "Mastercard"}

    @pytest.mark.asyncio
    async def test_list_payment_cards_excludes_inactive(
        self,
        client: AsyncClient,
        db: AsyncSession,
        admin_user: User,
        admin_token: str,
    ):
        """Inactive (soft-deleted) cards are not returned in the list."""
        carrier = await _create_carrier(db, admin_user, "8100003")
        await _create_payment_card(db, carrier.id, card_label="Active Card")
        await _create_payment_card(
            db, carrier.id, card_label="Inactive Card", is_active=False
        )

        response = await client.get(
            f"/api/v1/carriers/{carrier.id}/payment-cards/",
            headers={"Authorization": f"Bearer {admin_token}"},
        )
        assert response.status_code == 200
        data = response.json()
        assert len(data["items"]) == 1
        assert data["items"][0]["card_label"] == "Active Card"


# ===========================================================================
# CREATE  POST /api/v1/carriers/{client_id}/payment-cards/
# ===========================================================================


class TestPaymentCardCreateEndpoint:
    """POST /api/v1/carriers/{client_id}/payment-cards/"""

    @pytest.mark.asyncio
    async def test_create_payment_card(
        self,
        client: AsyncClient,
        db: AsyncSession,
        admin_user: User,
        admin_token: str,
    ):
        """Create a payment card and verify the response excludes encrypted fields."""
        carrier = await _create_carrier(db, admin_user, "8200001")

        payload = {
            "card_label": "Fleet Visa",
            "card_last_four": "1234",
            "card_holder_name": "John Doe",
            "card_number": "4111111111111234",
            "card_expiry": "12/27",
            "card_cvv": "456",
            "billing_zip": "12345",
            "is_default_backup": True,
        }
        response = await client.post(
            f"/api/v1/carriers/{carrier.id}/payment-cards/",
            headers={"Authorization": f"Bearer {admin_token}"},
            json=payload,
        )
        assert response.status_code == 201
        data = response.json()
        assert data["card_label"] == "Fleet Visa"
        assert data["card_last_four"] == "1234"
        assert data["card_holder_name"] == "John Doe"
        assert data["billing_zip"] == "12345"
        assert data["is_default_backup"] is True
        assert data["is_active"] is True
        assert data["client_id"] == carrier.id
        assert data["id"] is not None
        # Sensitive card fields must NOT appear in the read response
        assert "card_number" not in data
        assert "card_expiry" not in data
        assert "card_cvv" not in data

    @pytest.mark.asyncio
    async def test_create_payment_card_missing_required_fields(
        self,
        client: AsyncClient,
        db: AsyncSession,
        admin_user: User,
        admin_token: str,
    ):
        """Missing required fields returns 422."""
        carrier = await _create_carrier(db, admin_user, "8200002")
        response = await client.post(
            f"/api/v1/carriers/{carrier.id}/payment-cards/",
            headers={"Authorization": f"Bearer {admin_token}"},
            json={"card_label": "Only Label"},
        )
        assert response.status_code == 422

    @pytest.mark.asyncio
    async def test_create_payment_card_with_billing_email_and_phone(
        self,
        client: AsyncClient,
        db: AsyncSession,
        admin_user: User,
        admin_token: str,
    ):
        """Create a card with billing_email and billing_phone; both round-trip in the read response."""
        carrier = await _create_carrier(db, admin_user, "8200003")

        payload = {
            "card_label": "NM Fleet Visa",
            "card_last_four": "5678",
            "card_holder_name": "Jane Smith",
            "card_number": "4111111111115678",
            "card_expiry": "06/28",
            "card_cvv": "789",
            "billing_zip": "87101",
            "billing_email": "billing@carrier.com",
            "billing_phone": "+1 (505) 555-0100",
        }
        response = await client.post(
            f"/api/v1/carriers/{carrier.id}/payment-cards/",
            headers={"Authorization": f"Bearer {admin_token}"},
            json=payload,
        )
        assert response.status_code == 201
        data = response.json()
        assert data["billing_email"] == "billing@carrier.com"
        assert data["billing_phone"] == "+1 (505) 555-0100"
        assert data["billing_zip"] == "87101"

    @pytest.mark.asyncio
    async def test_create_payment_card_invalid_email_returns_422(
        self,
        client: AsyncClient,
        db: AsyncSession,
        admin_user: User,
        admin_token: str,
    ):
        """Invalid email format in billing_email returns 422."""
        carrier = await _create_carrier(db, admin_user, "8200004")

        payload = {
            "card_label": "Bad Email Visa",
            "card_last_four": "0000",
            "card_holder_name": "Test User",
            "card_number": "4111111111110000",
            "card_expiry": "01/29",
            "card_cvv": "000",
            "billing_email": "not-an-email",
        }
        response = await client.post(
            f"/api/v1/carriers/{carrier.id}/payment-cards/",
            headers={"Authorization": f"Bearer {admin_token}"},
            json=payload,
        )
        assert response.status_code == 422

    @pytest.mark.asyncio
    async def test_create_payment_card_invalid_phone_returns_422(
        self,
        client: AsyncClient,
        db: AsyncSession,
        admin_user: User,
        admin_token: str,
    ):
        """Invalid phone format in billing_phone returns 422."""
        carrier = await _create_carrier(db, admin_user, "8200005")

        payload = {
            "card_label": "Bad Phone Visa",
            "card_last_four": "1111",
            "card_holder_name": "Test User",
            "card_number": "4111111111111111",
            "card_expiry": "02/30",
            "card_cvv": "111",
            "billing_phone": "abc!@#",
        }
        response = await client.post(
            f"/api/v1/carriers/{carrier.id}/payment-cards/",
            headers={"Authorization": f"Bearer {admin_token}"},
            json=payload,
        )
        assert response.status_code == 422


# ===========================================================================
# UPDATE  PATCH /api/v1/carriers/{client_id}/payment-cards/{card_id}
# ===========================================================================


class TestPaymentCardUpdateEndpoint:
    """PATCH /api/v1/carriers/{client_id}/payment-cards/{card_id}"""

    @pytest.mark.asyncio
    async def test_update_payment_card_label(
        self,
        client: AsyncClient,
        db: AsyncSession,
        admin_user: User,
        admin_token: str,
    ):
        """PATCH to update card label returns 200 with updated value."""
        carrier = await _create_carrier(db, admin_user, "8300001")
        card = await _create_payment_card(db, carrier.id, card_label="Old Label")

        response = await client.patch(
            f"/api/v1/carriers/{carrier.id}/payment-cards/{card.id}",
            headers={"Authorization": f"Bearer {admin_token}"},
            json={"card_label": "New Label"},
        )
        assert response.status_code == 200
        data = response.json()
        assert data["card_label"] == "New Label"

    @pytest.mark.asyncio
    async def test_update_payment_card_not_found(
        self,
        client: AsyncClient,
        db: AsyncSession,
        admin_user: User,
        admin_token: str,
    ):
        """PATCH on non-existent card_id returns 404."""
        carrier = await _create_carrier(db, admin_user, "8300002")
        response = await client.patch(
            f"/api/v1/carriers/{carrier.id}/payment-cards/99999",
            headers={"Authorization": f"Bearer {admin_token}"},
            json={"card_label": "Updated"},
        )
        assert response.status_code == 404

    @pytest.mark.asyncio
    async def test_update_payment_card_billing_email_and_phone(
        self,
        client: AsyncClient,
        db: AsyncSession,
        admin_user: User,
        admin_token: str,
    ):
        """PATCH billing_email and billing_phone persists and returns updated values."""
        carrier = await _create_carrier(db, admin_user, "8300004")
        card = await _create_payment_card(db, carrier.id, card_label="NM Card")

        response = await client.patch(
            f"/api/v1/carriers/{carrier.id}/payment-cards/{card.id}",
            headers={"Authorization": f"Bearer {admin_token}"},
            json={
                "billing_email": "dispatch@carrier.com",
                "billing_phone": "505-555-0199",
            },
        )
        assert response.status_code == 200
        data = response.json()
        assert data["billing_email"] == "dispatch@carrier.com"
        assert data["billing_phone"] == "505-555-0199"

    @pytest.mark.asyncio
    async def test_update_payment_card_ignores_unknown_fields(
        self,
        client: AsyncClient,
        db: AsyncSession,
        admin_user: User,
        admin_token: str,
    ):
        """Extra unknown fields in PATCH are silently ignored."""
        carrier = await _create_carrier(db, admin_user, "8300003")
        card = await _create_payment_card(db, carrier.id, card_label="My Card")

        response = await client.patch(
            f"/api/v1/carriers/{carrier.id}/payment-cards/{card.id}",
            headers={"Authorization": f"Bearer {admin_token}"},
            json={"card_label": "Updated Card", "nonexistent_field": "ignored"},
        )
        assert response.status_code == 200
        assert response.json()["card_label"] == "Updated Card"


# ===========================================================================
# DELETE  DELETE /api/v1/carriers/{client_id}/payment-cards/{card_id}
# ===========================================================================


class TestPaymentCardDeleteEndpoint:
    """DELETE /api/v1/carriers/{client_id}/payment-cards/{card_id}"""

    @pytest.mark.asyncio
    async def test_delete_payment_card_soft_deletes(
        self,
        client: AsyncClient,
        db: AsyncSession,
        admin_user: User,
        admin_token: str,
    ):
        """DELETE sets is_active=False (soft delete) and returns 204."""
        carrier = await _create_carrier(db, admin_user, "8400001")
        card = await _create_payment_card(db, carrier.id, card_label="To Delete")

        delete_resp = await client.delete(
            f"/api/v1/carriers/{carrier.id}/payment-cards/{card.id}",
            headers={"Authorization": f"Bearer {admin_token}"},
        )
        assert delete_resp.status_code == 204

        # The card should no longer appear in the list (inactive)
        list_resp = await client.get(
            f"/api/v1/carriers/{carrier.id}/payment-cards/",
            headers={"Authorization": f"Bearer {admin_token}"},
        )
        assert list_resp.status_code == 200
        assert list_resp.json()["items"] == []

    @pytest.mark.asyncio
    async def test_delete_payment_card_not_found(
        self,
        client: AsyncClient,
        db: AsyncSession,
        admin_user: User,
        admin_token: str,
    ):
        """DELETE on non-existent card_id returns 404."""
        carrier = await _create_carrier(db, admin_user, "8400002")
        response = await client.delete(
            f"/api/v1/carriers/{carrier.id}/payment-cards/99999",
            headers={"Authorization": f"Bearer {admin_token}"},
        )
        assert response.status_code == 404


# ===========================================================================
# RBAC  — permission enforcement
# ===========================================================================


class TestPaymentCardRBAC:
    """Verify RBAC enforcement for payment card endpoints."""

    @pytest.mark.asyncio
    async def test_user_without_credentials_permission_gets_403(
        self,
        client: AsyncClient,
        db: AsyncSession,
        admin_user: User,
        admin_token: str,
    ):
        """User with fleet_manager role (no permits.credentials) gets 403."""
        carrier = await _create_carrier(db, admin_user, "8500001")

        # Create a user with fleet_manager role (has permits.view + permits.manage
        # but NOT permits.credentials)
        fleet_user = User(
            email="fleet_card@example.com",
            first_name="Fleet",
            last_name="Manager",
            hashed_password=get_password_hash("fleet_pass"),
            role=SystemRoleEnum.user,
            is_active=True,
        )
        await fleet_user.save(db)
        membership = UserClientMembership(
            user_id=fleet_user.id,
            client_id=carrier.id,
            access_scope="full",
        )
        await membership.save(db)
        await assign_carrier_role(
            db,
            user=fleet_user,
            carrier_id=carrier.id,
            role_name="viewer",
            actor=admin_user,
        )
        fleet_token = _token_for(fleet_user)

        response = await client.get(
            f"/api/v1/carriers/{carrier.id}/payment-cards/",
            headers={"Authorization": f"Bearer {fleet_token}"},
        )
        assert response.status_code == 403

    @pytest.mark.asyncio
    async def test_unauthenticated_request_returns_401(
        self,
        client: AsyncClient,
        db: AsyncSession,
        admin_user: User,
        admin_token: str,
    ):
        """Unauthenticated request is rejected with 401."""
        carrier = await _create_carrier(db, admin_user, "8500002")
        response = await client.get(
            f"/api/v1/carriers/{carrier.id}/payment-cards/",
        )
        assert response.status_code == 401
