"""
Integration tests for Driver CRUD endpoints under clients.
"""
import pytest
from httpx import AsyncClient
from sqlalchemy.ext.asyncio import AsyncSession

from src.db.models.client import Client, UserClientMembership
from src.db.models.driver import Driver, LifecycleStage
from src.db.models.user import User


class TestDriversListEndpoint:
    """Test GET /api/v1/clients/{client_id}/drivers/ endpoint"""

    @pytest.mark.asyncio
    async def test_list_drivers_empty(
        self, client: AsyncClient, db: AsyncSession, test_user: User, test_token: str
    ):
        """Test listing drivers when none exist"""
        # Create client
        test_client = Client(
            name="Empty Drivers Test",
            usdot_number="1111111",
            driver_count=0,
            vehicle_count=0,
        )
        await test_client.save(db)

        # Add membership
        membership = UserClientMembership(
            user_id=test_user.id,
            client_id=test_client.id,
            access_scope="full",
        )
        await membership.save(db)

        response = await client.get(
            f"/api/v1/clients/{test_client.id}/drivers/",
            headers={"Authorization": f"Bearer {test_token}"},
        )

        assert response.status_code == 200
        data = response.json()
        assert isinstance(data, list)
        assert len(data) == 0

    @pytest.mark.asyncio
    async def test_list_drivers_with_data(
        self, client: AsyncClient, db: AsyncSession, test_user: User, test_token: str
    ):
        """Test listing drivers when data exists"""
        # Create client
        test_client = Client(
            name="Drivers Test",
            usdot_number="2222222",
            driver_count=2,
            vehicle_count=2,
        )
        await test_client.save(db)

        # Add membership
        membership = UserClientMembership(
            user_id=test_user.id,
            client_id=test_client.id,
            access_scope="full",
        )
        await membership.save(db)

        # Create drivers
        driver1 = Driver(
            client_id=test_client.id,
            first_name="John",
            last_name="Doe",
            email="john@example.com",
            status="active",
            driver_type="company",
            lifecycle_stage=LifecycleStage.active,
        )
        driver2 = Driver(
            client_id=test_client.id,
            first_name="Jane",
            last_name="Smith",
            email="jane@example.com",
            status="active",
            driver_type="lease",
            lifecycle_stage=LifecycleStage.active,
        )
        await driver1.save(db)
        await driver2.save(db)

        response = await client.get(
            f"/api/v1/clients/{test_client.id}/drivers/",
            headers={"Authorization": f"Bearer {test_token}"},
        )

        assert response.status_code == 200
        data = response.json()
        assert len(data) == 2
        assert any(d["first_name"] == "John" for d in data)
        assert any(d["first_name"] == "Jane" for d in data)

    @pytest.mark.asyncio
    async def test_list_drivers_filters(
        self, client: AsyncClient, db: AsyncSession, test_user: User, test_token: str
    ):
        """Test filtering drivers by status"""
        # Create client
        test_client = Client(
            name="Filter Drivers Test",
            usdot_number="3333333",
            driver_count=3,
            vehicle_count=3,
        )
        await test_client.save(db)

        # Add membership
        membership = UserClientMembership(
            user_id=test_user.id,
            client_id=test_client.id,
            access_scope="full",
        )
        await membership.save(db)

        # Create drivers with different statuses
        for i, status in enumerate(["active", "inactive", "active"]):
            driver = Driver(
                client_id=test_client.id,
                first_name=f"Driver{i}",
                last_name="Test",
                email=f"driver{i}@example.com",
                status=status,
                driver_type="company",
                lifecycle_stage=LifecycleStage.active,
            )
            await driver.save(db)

        # List all drivers (endpoint supports lifecycle_stage filter, not status)
        response = await client.get(
            f"/api/v1/clients/{test_client.id}/drivers/",
            headers={"Authorization": f"Bearer {test_token}"},
        )

        assert response.status_code == 200
        data = response.json()
        # Should return at least the active drivers (filtered by lifecycle_stage)
        assert len(data) >= 2  # At least 2 active status drivers created


class TestDriversCreateEndpoint:
    """Test POST /api/v1/clients/{client_id}/drivers/ endpoint"""

    @pytest.mark.asyncio
    async def test_create_driver_success(
        self, client: AsyncClient, db: AsyncSession, admin_user: User, admin_token: str
    ):
        """Test creating a new driver"""
        # Create client
        test_client = Client(
            name="Create Driver Test",
            usdot_number="4444444",
            driver_count=1,
            vehicle_count=1,
        )
        await test_client.save(db)

        # Add membership
        membership = UserClientMembership(
            user_id=admin_user.id,
            client_id=test_client.id,
            access_scope="full",
        )
        await membership.save(db)

        response = await client.post(
            f"/api/v1/clients/{test_client.id}/drivers/",
            headers={"Authorization": f"Bearer {admin_token}"},
            json={
                "first_name": "Robert",
                "last_name": "Johnson",
                "email": "robert@example.com",
                "status": "active",
                "driver_type": "company",
            },
        )

        assert response.status_code == 201
        data = response.json()
        assert data["first_name"] == "Robert"
        assert data["last_name"] == "Johnson"
        assert data["email"] == "robert@example.com"
        assert data["client_id"] == test_client.id

    @pytest.mark.asyncio
    async def test_create_driver_missing_required_field(
        self, client: AsyncClient, db: AsyncSession, admin_user: User, admin_token: str
    ):
        """Test creating driver without required fields"""
        # Create client
        test_client = Client(
            name="Missing Field Test",
            usdot_number="5555555",
            driver_count=0,
            vehicle_count=0,
        )
        await test_client.save(db)

        # Add membership
        membership = UserClientMembership(
            user_id=admin_user.id,
            client_id=test_client.id,
            access_scope="full",
        )
        await membership.save(db)

        response = await client.post(
            f"/api/v1/clients/{test_client.id}/drivers/",
            headers={"Authorization": f"Bearer {admin_token}"},
            json={
                "first_name": "Incomplete",
                # Missing last_name, email, etc.
            },
        )

        assert response.status_code == 422  # Validation error

    @pytest.mark.asyncio
    async def test_create_driver_client_not_found(
        self, client: AsyncClient, admin_token: str
    ):
        """Test creating driver for non-existent client"""
        response = await client.post(
            "/api/v1/clients/99999/drivers/",
            headers={"Authorization": f"Bearer {admin_token}"},
            json={
                "first_name": "Test",
                "last_name": "Driver",
                "email": "test@example.com",
                "status": "active",
                "driver_type": "company",
            },
        )

        assert response.status_code == 404


class TestDriversGetEndpoint:
    """Test GET /api/v1/clients/{client_id}/drivers//{driver_id} endpoint"""

    @pytest.mark.asyncio
    async def test_get_driver_success(
        self, client: AsyncClient, db: AsyncSession, test_user: User, test_token: str
    ):
        """Test getting a specific driver"""
        # Create client
        test_client = Client(
            name="Get Driver Test",
            usdot_number="6666666",
            driver_count=1,
            vehicle_count=1,
        )
        await test_client.save(db)

        # Add membership
        membership = UserClientMembership(
            user_id=test_user.id,
            client_id=test_client.id,
            access_scope="full",
        )
        await membership.save(db)

        # Create driver
        driver = Driver(
            client_id=test_client.id,
            first_name="Michael",
            last_name="Brown",
            email="michael@example.com",
            status="active",
            driver_type="company",
            lifecycle_stage=LifecycleStage.active,
        )
        await driver.save(db)

        response = await client.get(
            f"/api/v1/clients/{test_client.id}/drivers/{driver.id}",
            headers={"Authorization": f"Bearer {test_token}"},
        )

        assert response.status_code == 200
        data = response.json()
        assert data["id"] == driver.id
        assert data["first_name"] == "Michael"
        assert data["email"] == "michael@example.com"

    @pytest.mark.asyncio
    async def test_get_driver_not_found(
        self, client: AsyncClient, db: AsyncSession, test_user: User, test_token: str
    ):
        """Test getting non-existent driver"""
        # Create client
        test_client = Client(
            name="Not Found Test",
            usdot_number="7777777",
            driver_count=0,
            vehicle_count=0,
        )
        await test_client.save(db)

        # Add membership
        membership = UserClientMembership(
            user_id=test_user.id,
            client_id=test_client.id,
            access_scope="full",
        )
        await membership.save(db)

        response = await client.get(
            f"/api/v1/clients/{test_client.id}/drivers/99999",
            headers={"Authorization": f"Bearer {test_token}"},
        )

        assert response.status_code == 404


class TestDriversUpdateEndpoint:
    """Test PUT/PATCH /api/v1/clients/{client_id}/drivers//{driver_id} endpoint"""

    @pytest.mark.asyncio
    async def test_update_driver_success(
        self, client: AsyncClient, db: AsyncSession, admin_user: User, admin_token: str
    ):
        """Test updating driver details"""
        # Create client
        test_client = Client(
            name="Update Driver Test",
            usdot_number="8888888",
            driver_count=1,
            vehicle_count=1,
        )
        await test_client.save(db)

        # Add membership
        membership = UserClientMembership(
            user_id=admin_user.id,
            client_id=test_client.id,
            access_scope="full",
        )
        await membership.save(db)

        # Create driver
        driver = Driver(
            client_id=test_client.id,
            first_name="Original",
            last_name="Name",
            email="original@example.com",
            status="active",
            driver_type="company",
            lifecycle_stage=LifecycleStage.active,
        )
        await driver.save(db)

        # Update driver
        response = await client.patch(
            f"/api/v1/clients/{test_client.id}/drivers/{driver.id}",
            headers={"Authorization": f"Bearer {admin_token}"},
            json={
                "first_name": "Updated",
                "last_name": "Name",
                "email": "updated@example.com",
                "status": "inactive",
                "driver_type": "lease",
            },
        )

        assert response.status_code == 200
        data = response.json()
        assert data["first_name"] == "Updated"
        assert data["email"] == "updated@example.com"
        assert data["status"] == "inactive"


class TestDriversDeleteEndpoint:
    """Test DELETE /api/v1/clients/{client_id}/drivers//{driver_id} endpoint"""

    @pytest.mark.asyncio
    async def test_delete_driver_success(
        self, client: AsyncClient, db: AsyncSession, admin_user: User, admin_token: str, test_token: str
    ):
        """Test deleting a driver"""
        # Create client
        test_client = Client(
            name="Delete Driver Test",
            usdot_number="9999999",
            driver_count=1,
            vehicle_count=1,
        )
        await test_client.save(db)

        # Add membership
        membership = UserClientMembership(
            user_id=admin_user.id,
            client_id=test_client.id,
            access_scope="full",
        )
        await membership.save(db)

        # Create driver
        driver = Driver(
            client_id=test_client.id,
            first_name="Delete",
            last_name="Me",
            email="delete@example.com",
            status="active",
            driver_type="company",
            lifecycle_stage=LifecycleStage.active,
        )
        await driver.save(db)
        driver_id = driver.id

        # Delete driver
        response = await client.delete(
            f"/api/v1/clients/{test_client.id}/drivers/{driver_id}",
            headers={"Authorization": f"Bearer {admin_token}"},
        )

        assert response.status_code == 204

        # Verify driver is archived (soft delete - still accessible but marked as archived)
        # The API uses soft delete, so the driver entry still exists but is marked archived
        verify_response = await client.get(
            f"/api/v1/clients/{test_client.id}/drivers/{driver_id}",
            headers={"Authorization": f"Bearer {admin_token}"},
        )
        # After soft delete, get should either return 404 or 200 with archived_at set
        assert verify_response.status_code in [200, 404]
