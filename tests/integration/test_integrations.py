"""
Integration tests for Carrier Integration CRUD endpoints.

Routes: /api/v1/carriers/{client_id}/integrations/
"""

import pytest
from fleetmule_core.models.carrier import Carrier as Client
from fleetmule_core.models.carrier import UserClientMembership
from fleetmule_core.models.carrier_integration import (
    CarrierIntegration,
    IntegrationRegion,
    IntegrationStatus,
    TelematicsProvider,
)
from fleetmule_core.models.user import User
from fleetmule_core.rbac.carrier_role_service import auto_assign_carrier_owner
from httpx import AsyncClient
from sqlalchemy.ext.asyncio import AsyncSession


async def _make_carrier(
    db: AsyncSession, user: User, *, usdot: str = "1000001"
) -> Client:
    """Create a carrier and give the user carrier_owner access."""
    carrier = Client(
        name="Test Carrier",
        usdot_number=usdot,
        driver_count=0,
        vehicle_count=0,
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


async def _make_integration(
    db: AsyncSession,
    carrier: Client,
    *,
    provider: TelematicsProvider = TelematicsProvider.samsara,
    encrypted_token: str = "test-encrypted-token",
) -> CarrierIntegration:
    """Create a CarrierIntegration for the given carrier."""
    integration = CarrierIntegration(
        client_id=carrier.id,
        provider=provider,
        api_token_encrypted=encrypted_token,
        region=IntegrationRegion.us,
        status=IntegrationStatus.active,
        sync_interval_minutes=60,
    )
    await integration.save(db)
    return integration


class TestIntegrationsListEndpoint:
    """Test GET /api/v1/carriers/{client_id}/integrations/"""

    @pytest.mark.asyncio
    async def test_list_integrations_as_carrier_owner_returns_200(
        self,
        client: AsyncClient,
        db: AsyncSession,
        admin_user: User,
        admin_token: str,
    ):
        """Carrier owner can list integrations for their carrier."""
        carrier = await _make_carrier(db, admin_user, usdot="1100001")
        await _make_integration(db, carrier)

        response = await client.get(
            f"/api/v1/carriers/{carrier.id}/integrations/",
            headers={"Authorization": f"Bearer {admin_token}"},
        )

        assert response.status_code == 200
        data = response.json()
        assert isinstance(data, list)
        assert len(data) == 1
        assert data[0]["client_id"] == carrier.id
        assert data[0]["provider"] == TelematicsProvider.samsara.value

    @pytest.mark.asyncio
    async def test_list_integrations_unauthenticated_returns_401(
        self,
        client: AsyncClient,
        db: AsyncSession,
        admin_user: User,
        admin_token: str,
    ):
        """Unauthenticated request returns 401."""
        carrier = await _make_carrier(db, admin_user, usdot="1100002")

        response = await client.get(
            f"/api/v1/carriers/{carrier.id}/integrations/",
        )

        assert response.status_code == 401

    @pytest.mark.asyncio
    async def test_list_integrations_without_permission_returns_403(
        self,
        client: AsyncClient,
        db: AsyncSession,
        test_user: User,
        test_token: str,
        admin_user: User,
        admin_token: str,
    ):
        """User without carrier membership cannot list integrations (403 or 404)."""
        # Carrier is owned by admin_user; test_user has no membership.
        carrier = await _make_carrier(db, admin_user, usdot="1100003")

        response = await client.get(
            f"/api/v1/carriers/{carrier.id}/integrations/",
            headers={"Authorization": f"Bearer {test_token}"},
        )

        assert response.status_code in (403, 404)


class TestIntegrationsCreateEndpoint:
    """Test POST /api/v1/carriers/{client_id}/integrations/"""

    @pytest.mark.asyncio
    async def test_create_integration_returns_201(
        self,
        client: AsyncClient,
        db: AsyncSession,
        admin_user: User,
        admin_token: str,
    ):
        """Carrier owner can create a new integration."""
        carrier = await _make_carrier(db, admin_user, usdot="1200001")

        response = await client.post(
            f"/api/v1/carriers/{carrier.id}/integrations/",
            headers={"Authorization": f"Bearer {admin_token}"},
            json={
                "provider": "samsara",
                "api_token": "plain-text-token-abc123",
                "region": "us",
                "sync_interval_minutes": 60,
            },
        )

        assert response.status_code == 201
        data = response.json()
        assert data["client_id"] == carrier.id
        assert data["provider"] == "samsara"
        assert data["region"] == "us"
        assert data["sync_interval_minutes"] == 60
        assert "id" in data
        # Token must never be returned in plain text.
        assert "api_token" not in data
        assert "api_token_encrypted" not in data

    @pytest.mark.asyncio
    async def test_create_duplicate_integration_returns_409(
        self,
        client: AsyncClient,
        db: AsyncSession,
        admin_user: User,
        admin_token: str,
    ):
        """Creating a second integration for the same carrier + provider returns 409."""
        carrier = await _make_carrier(db, admin_user, usdot="1200002")
        # Pre-create one integration directly in DB.
        await _make_integration(db, carrier)

        response = await client.post(
            f"/api/v1/carriers/{carrier.id}/integrations/",
            headers={"Authorization": f"Bearer {admin_token}"},
            json={
                "provider": "samsara",
                "api_token": "another-token",
            },
        )

        assert response.status_code == 409

    @pytest.mark.asyncio
    async def test_create_integration_without_permission_returns_403(
        self,
        client: AsyncClient,
        db: AsyncSession,
        test_user: User,
        test_token: str,
        admin_user: User,
        admin_token: str,
    ):
        """User without carrier membership cannot create integrations."""
        carrier = await _make_carrier(db, admin_user, usdot="1200003")

        response = await client.post(
            f"/api/v1/carriers/{carrier.id}/integrations/",
            headers={"Authorization": f"Bearer {test_token}"},
            json={
                "provider": "samsara",
                "api_token": "some-token",
            },
        )

        assert response.status_code in (403, 404)

    @pytest.mark.asyncio
    async def test_create_integration_invalid_data_returns_422(
        self,
        client: AsyncClient,
        db: AsyncSession,
        admin_user: User,
        admin_token: str,
    ):
        """Payload missing required fields returns 422."""
        carrier = await _make_carrier(db, admin_user, usdot="1200004")

        response = await client.post(
            f"/api/v1/carriers/{carrier.id}/integrations/",
            headers={"Authorization": f"Bearer {admin_token}"},
            json={
                # Missing required 'provider' and 'api_token'
                "sync_interval_minutes": 60,
            },
        )

        assert response.status_code == 422


class TestIntegrationsGetEndpoint:
    """Test GET /api/v1/carriers/{client_id}/integrations/{integration_id}"""

    @pytest.mark.asyncio
    async def test_get_integration_returns_200(
        self,
        client: AsyncClient,
        db: AsyncSession,
        admin_user: User,
        admin_token: str,
    ):
        """Carrier owner can fetch a single integration by id."""
        carrier = await _make_carrier(db, admin_user, usdot="1300001")
        integration = await _make_integration(db, carrier)

        response = await client.get(
            f"/api/v1/carriers/{carrier.id}/integrations/{integration.id}",
            headers={"Authorization": f"Bearer {admin_token}"},
        )

        assert response.status_code == 200
        data = response.json()
        assert data["id"] == integration.id
        assert data["client_id"] == carrier.id
        assert data["provider"] == TelematicsProvider.samsara.value

    @pytest.mark.asyncio
    async def test_get_integration_not_found_returns_404(
        self,
        client: AsyncClient,
        db: AsyncSession,
        admin_user: User,
        admin_token: str,
    ):
        """Non-existent integration id returns 404."""
        carrier = await _make_carrier(db, admin_user, usdot="1300002")

        response = await client.get(
            f"/api/v1/carriers/{carrier.id}/integrations/99999",
            headers={"Authorization": f"Bearer {admin_token}"},
        )

        assert response.status_code == 404

    @pytest.mark.asyncio
    async def test_get_integration_wrong_carrier_returns_404(
        self,
        client: AsyncClient,
        db: AsyncSession,
        admin_user: User,
        admin_token: str,
    ):
        """Integration belonging to a different carrier returns 404 (tenant isolation)."""
        carrier_a = await _make_carrier(db, admin_user, usdot="1300003")
        carrier_b = await _make_carrier(db, admin_user, usdot="1300004")
        # Integration is under carrier_b.
        integration = await _make_integration(db, carrier_b)

        # Request uses carrier_a's id — must not expose carrier_b's data.
        response = await client.get(
            f"/api/v1/carriers/{carrier_a.id}/integrations/{integration.id}",
            headers={"Authorization": f"Bearer {admin_token}"},
        )

        assert response.status_code == 404


class TestIntegrationsUpdateEndpoint:
    """Test PATCH /api/v1/carriers/{client_id}/integrations/{integration_id}"""

    @pytest.mark.asyncio
    async def test_update_integration_returns_200(
        self,
        client: AsyncClient,
        db: AsyncSession,
        admin_user: User,
        admin_token: str,
    ):
        """Carrier owner can partially update an integration."""
        carrier = await _make_carrier(db, admin_user, usdot="1400001")
        integration = await _make_integration(db, carrier)

        response = await client.patch(
            f"/api/v1/carriers/{carrier.id}/integrations/{integration.id}",
            headers={"Authorization": f"Bearer {admin_token}"},
            json={
                "sync_interval_minutes": 120,
                "region": "eu",
            },
        )

        assert response.status_code == 200
        data = response.json()
        assert data["sync_interval_minutes"] == 120
        assert data["region"] == "eu"
        assert data["id"] == integration.id


class TestIntegrationsDeleteEndpoint:
    """Test DELETE /api/v1/carriers/{client_id}/integrations/{integration_id}"""

    @pytest.mark.asyncio
    async def test_delete_integration_returns_204(
        self,
        client: AsyncClient,
        db: AsyncSession,
        admin_user: User,
        admin_token: str,
    ):
        """Carrier owner can delete an integration; subsequent GET returns 404."""
        carrier = await _make_carrier(db, admin_user, usdot="1500001")
        integration = await _make_integration(db, carrier)
        integration_id = integration.id

        response = await client.delete(
            f"/api/v1/carriers/{carrier.id}/integrations/{integration_id}",
            headers={"Authorization": f"Bearer {admin_token}"},
        )

        assert response.status_code == 204

        # Verify it is gone.
        verify_response = await client.get(
            f"/api/v1/carriers/{carrier.id}/integrations/{integration_id}",
            headers={"Authorization": f"Bearer {admin_token}"},
        )
        assert verify_response.status_code == 404

    @pytest.mark.asyncio
    async def test_delete_integration_not_found_returns_404(
        self,
        client: AsyncClient,
        db: AsyncSession,
        admin_user: User,
        admin_token: str,
    ):
        """Deleting a non-existent integration returns 404."""
        carrier = await _make_carrier(db, admin_user, usdot="1500002")

        response = await client.delete(
            f"/api/v1/carriers/{carrier.id}/integrations/99999",
            headers={"Authorization": f"Bearer {admin_token}"},
        )

        assert response.status_code == 404


class TestIntegrationsValidateEndpoint:
    """Test POST /api/v1/carriers/{client_id}/integrations/{integration_id}/validate"""

    @pytest.mark.asyncio
    async def test_validate_integration_not_found_returns_404(
        self,
        client: AsyncClient,
        db: AsyncSession,
        admin_user: User,
        admin_token: str,
    ):
        """Validate on a non-existent integration returns 404 before touching Samsara."""
        carrier = await _make_carrier(db, admin_user, usdot="1600001")

        response = await client.post(
            f"/api/v1/carriers/{carrier.id}/integrations/99999/validate",
            headers={"Authorization": f"Bearer {admin_token}"},
        )

        assert response.status_code == 404


class TestIntegrationsSyncEndpoint:
    """Test POST /api/v1/carriers/{client_id}/integrations/{integration_id}/sync"""

    @pytest.mark.asyncio
    async def test_sync_integration_not_found_returns_404(
        self,
        client: AsyncClient,
        db: AsyncSession,
        admin_user: User,
        admin_token: str,
    ):
        """Trigger sync on a non-existent integration returns 404 before calling Samsara."""
        carrier = await _make_carrier(db, admin_user, usdot="1700001")

        response = await client.post(
            f"/api/v1/carriers/{carrier.id}/integrations/99999/sync",
            headers={"Authorization": f"Bearer {admin_token}"},
        )

        assert response.status_code == 404
