"""
Integration tests for Driver Mapping endpoints (per carrier integration).

Routes: /api/v1/carriers/{client_id}/integrations/{integration_id}/driver-mappings/
"""

from datetime import UTC, datetime

import pytest
from fleetmule_core.models.carrier import Carrier as Client
from fleetmule_core.models.carrier import UserClientMembership
from fleetmule_core.models.carrier_integration import (
    CarrierIntegration,
    IntegrationRegion,
    IntegrationStatus,
    TelematicsProvider,
)
from fleetmule_core.models.driver import Driver, LifecycleStage
from fleetmule_core.models.telematics_driver_mapping import TelematicsDriverMapping
from fleetmule_core.models.user import User
from fleetmule_core.rbac.carrier_role_service import auto_assign_carrier_owner
from httpx import AsyncClient
from sqlalchemy.ext.asyncio import AsyncSession


async def _make_carrier(
    db: AsyncSession, user: User, *, usdot: str = "3000001"
) -> Client:
    """Create a carrier and give the user carrier_owner access."""
    carrier = Client(
        name="Mapping Test Carrier",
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
    db: AsyncSession, carrier: Client
) -> CarrierIntegration:
    """Create a CarrierIntegration for the given carrier."""
    integration = CarrierIntegration(
        client_id=carrier.id,
        provider=TelematicsProvider.samsara,
        api_token_encrypted="test-encrypted-token",
        region=IntegrationRegion.us,
        status=IntegrationStatus.active,
        sync_interval_minutes=60,
    )
    await integration.save(db)
    return integration


async def _make_driver(
    db: AsyncSession, carrier: Client, *, email: str = "driver@example.com"
) -> Driver:
    """Create a Driver belonging to the given carrier."""
    driver = Driver(
        client_id=carrier.id,
        first_name="Test",
        last_name="Driver",
        email=email,
        status="active",
        driver_type="company",
        lifecycle_stage=LifecycleStage.active,
    )
    await driver.save(db)
    return driver


async def _make_mapping(
    db: AsyncSession,
    integration: CarrierIntegration,
    driver: Driver,
    user: User,
    *,
    external_driver_id: str = "ext-driver-001",
) -> TelematicsDriverMapping:
    """Create a TelematicsDriverMapping directly in the database."""
    mapping = TelematicsDriverMapping(
        integration_id=integration.id,
        driver_id=driver.id,
        external_driver_id=external_driver_id,
        external_driver_name="Samsara Driver Name",
        match_method="manual",
        matched_at=datetime.now(UTC),
        matched_by_user_id=user.id,
    )
    await mapping.save(db)
    return mapping


class TestDriverMappingsListEndpoint:
    """Test GET /api/v1/carriers/{client_id}/integrations/{integration_id}/driver-mappings/"""

    @pytest.mark.asyncio
    async def test_list_mappings_returns_200(
        self,
        client: AsyncClient,
        db: AsyncSession,
        admin_user: User,
        admin_token: str,
    ):
        """Carrier owner can list driver mappings for an integration."""
        carrier = await _make_carrier(db, admin_user, usdot="3100001")
        integration = await _make_integration(db, carrier)
        driver = await _make_driver(db, carrier, email="listmapping@example.com")
        await _make_mapping(db, integration, driver, admin_user)

        response = await client.get(
            f"/api/v1/carriers/{carrier.id}/integrations/{integration.id}/driver-mappings/",
            headers={"Authorization": f"Bearer {admin_token}"},
        )

        assert response.status_code == 200
        data = response.json()
        assert isinstance(data, list)
        assert len(data) == 1
        assert data[0]["integration_id"] == integration.id
        assert data[0]["driver_id"] == driver.id
        assert data[0]["external_driver_id"] == "ext-driver-001"

    @pytest.mark.asyncio
    async def test_list_mappings_without_permission_returns_403(
        self,
        client: AsyncClient,
        db: AsyncSession,
        test_user: User,
        test_token: str,
        admin_user: User,
        admin_token: str,
    ):
        """User without carrier membership cannot list driver mappings."""
        carrier = await _make_carrier(db, admin_user, usdot="3100002")
        integration = await _make_integration(db, carrier)

        response = await client.get(
            f"/api/v1/carriers/{carrier.id}/integrations/{integration.id}/driver-mappings/",
            headers={"Authorization": f"Bearer {test_token}"},
        )

        assert response.status_code in (403, 404)

    @pytest.mark.asyncio
    async def test_list_mappings_returns_empty_when_none_exist(
        self,
        client: AsyncClient,
        db: AsyncSession,
        admin_user: User,
        admin_token: str,
    ):
        """List returns empty list when no mappings exist for the integration."""
        carrier = await _make_carrier(db, admin_user, usdot="3100003")
        integration = await _make_integration(db, carrier)

        response = await client.get(
            f"/api/v1/carriers/{carrier.id}/integrations/{integration.id}/driver-mappings/",
            headers={"Authorization": f"Bearer {admin_token}"},
        )

        assert response.status_code == 200
        assert response.json() == []


class TestDriverMappingsCreateEndpoint:
    """Test POST /api/v1/carriers/{client_id}/integrations/{integration_id}/driver-mappings/"""

    @pytest.mark.asyncio
    async def test_create_mapping_returns_201(
        self,
        client: AsyncClient,
        db: AsyncSession,
        admin_user: User,
        admin_token: str,
    ):
        """Carrier owner can create a new driver mapping."""
        carrier = await _make_carrier(db, admin_user, usdot="3200001")
        integration = await _make_integration(db, carrier)
        driver = await _make_driver(db, carrier, email="createmapping@example.com")

        response = await client.post(
            f"/api/v1/carriers/{carrier.id}/integrations/{integration.id}/driver-mappings/",
            headers={"Authorization": f"Bearer {admin_token}"},
            json={
                "driver_id": driver.id,
                "external_driver_id": "samsara-driver-42",
                "external_driver_name": "John Doe (Samsara)",
            },
        )

        assert response.status_code == 201
        data = response.json()
        assert data["driver_id"] == driver.id
        assert data["integration_id"] == integration.id
        assert data["external_driver_id"] == "samsara-driver-42"
        assert data["external_driver_name"] == "John Doe (Samsara)"
        assert data["match_method"] == "manual"
        assert "id" in data

    @pytest.mark.asyncio
    async def test_create_duplicate_mapping_returns_409(
        self,
        client: AsyncClient,
        db: AsyncSession,
        admin_user: User,
        admin_token: str,
    ):
        """Creating a second mapping for the same external_driver_id returns 409."""
        carrier = await _make_carrier(db, admin_user, usdot="3200002")
        integration = await _make_integration(db, carrier)
        driver = await _make_driver(db, carrier, email="dupmapping@example.com")
        # Pre-create the mapping.
        await _make_mapping(
            db, integration, driver, admin_user, external_driver_id="samsara-dup"
        )

        # Attempt to create the same external_driver_id again (even for a different driver).
        driver2 = await _make_driver(db, carrier, email="dupmapping2@example.com")
        response = await client.post(
            f"/api/v1/carriers/{carrier.id}/integrations/{integration.id}/driver-mappings/",
            headers={"Authorization": f"Bearer {admin_token}"},
            json={
                "driver_id": driver2.id,
                "external_driver_id": "samsara-dup",
            },
        )

        assert response.status_code == 409

    @pytest.mark.asyncio
    async def test_create_mapping_driver_not_found_returns_404(
        self,
        client: AsyncClient,
        db: AsyncSession,
        admin_user: User,
        admin_token: str,
    ):
        """Referencing a non-existent driver_id returns 404."""
        carrier = await _make_carrier(db, admin_user, usdot="3200003")
        integration = await _make_integration(db, carrier)

        response = await client.post(
            f"/api/v1/carriers/{carrier.id}/integrations/{integration.id}/driver-mappings/",
            headers={"Authorization": f"Bearer {admin_token}"},
            json={
                "driver_id": 99999,
                "external_driver_id": "samsara-ghost",
            },
        )

        assert response.status_code == 404

    @pytest.mark.asyncio
    async def test_create_mapping_wrong_carrier_driver_returns_404(
        self,
        client: AsyncClient,
        db: AsyncSession,
        admin_user: User,
        admin_token: str,
    ):
        """Driver belonging to a different carrier returns 404 (tenant isolation)."""
        carrier_a = await _make_carrier(db, admin_user, usdot="3200004")
        carrier_b = await _make_carrier(db, admin_user, usdot="3200005")
        integration_a = await _make_integration(db, carrier_a)
        # Driver belongs to carrier_b, not carrier_a.
        driver_b = await _make_driver(
            db, carrier_b, email="wrongcarrier@example.com"
        )

        response = await client.post(
            f"/api/v1/carriers/{carrier_a.id}/integrations/{integration_a.id}/driver-mappings/",
            headers={"Authorization": f"Bearer {admin_token}"},
            json={
                "driver_id": driver_b.id,
                "external_driver_id": "samsara-cross-tenant",
            },
        )

        assert response.status_code == 404


class TestDriverMappingsDeleteEndpoint:
    """Test DELETE /api/v1/carriers/{client_id}/integrations/{integration_id}/driver-mappings/{mapping_id}"""

    @pytest.mark.asyncio
    async def test_delete_mapping_returns_204(
        self,
        client: AsyncClient,
        db: AsyncSession,
        admin_user: User,
        admin_token: str,
    ):
        """Carrier owner can delete a driver mapping; subsequent list excludes it."""
        carrier = await _make_carrier(db, admin_user, usdot="3300001")
        integration = await _make_integration(db, carrier)
        driver = await _make_driver(db, carrier, email="deletemapping@example.com")
        mapping = await _make_mapping(db, integration, driver, admin_user)
        mapping_id = mapping.id

        response = await client.delete(
            f"/api/v1/carriers/{carrier.id}/integrations/{integration.id}/driver-mappings/{mapping_id}",
            headers={"Authorization": f"Bearer {admin_token}"},
        )

        assert response.status_code == 204

        # Confirm the mapping is gone via list.
        list_response = await client.get(
            f"/api/v1/carriers/{carrier.id}/integrations/{integration.id}/driver-mappings/",
            headers={"Authorization": f"Bearer {admin_token}"},
        )
        assert list_response.status_code == 200
        ids = [m["id"] for m in list_response.json()]
        assert mapping_id not in ids

    @pytest.mark.asyncio
    async def test_delete_mapping_not_found_returns_404(
        self,
        client: AsyncClient,
        db: AsyncSession,
        admin_user: User,
        admin_token: str,
    ):
        """Deleting a non-existent mapping returns 404."""
        carrier = await _make_carrier(db, admin_user, usdot="3300002")
        integration = await _make_integration(db, carrier)

        response = await client.delete(
            f"/api/v1/carriers/{carrier.id}/integrations/{integration.id}/driver-mappings/99999",
            headers={"Authorization": f"Bearer {admin_token}"},
        )

        assert response.status_code == 404
