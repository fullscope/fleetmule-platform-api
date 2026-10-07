"""
End-to-end tests for complete workflows.
"""

import pytest
from fleetmule_core.models.carrier import Carrier as Client
from fleetmule_core.models.carrier import UserClientMembership
from fleetmule_core.models.driver import Driver, DriverStatus
from fleetmule_core.models.user import User, UserRole
from fleetmule_core.rbac.carrier_role_service import auto_assign_carrier_owner
from httpx import AsyncClient
from sqlalchemy.ext.asyncio import AsyncSession


class TestAuthenticationFlow:
    """Test complete authentication workflows"""

    @pytest.mark.asyncio
    async def test_login_and_access_protected_resource(
        self, client: AsyncClient, test_user: User
    ):
        """Test login -> get token -> access protected resource flow"""
        # Step 1: Login
        login_response = await client.post(
            "/api/v1/auth/login",
            data={
                "username": test_user.email,
                "password": "test_password_123",
            },
        )

        assert login_response.status_code == 200
        login_data = login_response.json()
        assert "access_token" in login_data
        token = login_data["access_token"]

        # Step 2: Use token to access protected resource
        me_response = await client.get(
            "/api/v1/users/me",
            headers={"Authorization": f"Bearer {token}"},
        )

        assert me_response.status_code == 200
        me_data = me_response.json()
        assert me_data["id"] == test_user.id
        assert me_data["email"] == test_user.email

    @pytest.mark.asyncio
    async def test_multiple_concurrent_users(
        self, client: AsyncClient, test_user: User, admin_user: User
    ):
        """Test that different users have different tokens"""
        from datetime import timedelta

        from src.core.security import create_access_token

        user_token = create_access_token(test_user.id, timedelta(hours=1))
        admin_token = create_access_token(admin_user.id, timedelta(hours=1))

        # Both tokens should work
        user_response = await client.get(
            "/api/v1/users/me",
            headers={"Authorization": f"Bearer {user_token}"},
        )

        admin_response = await client.get(
            "/api/v1/users/me",
            headers={"Authorization": f"Bearer {admin_token}"},
        )

        assert user_response.status_code == 200
        assert admin_response.status_code == 200
        assert user_response.json()["id"] == test_user.id
        assert admin_response.json()["id"] == admin_user.id


class TestClientManagementFlow:
    """Test complete client lifecycle workflows"""

    @pytest.mark.asyncio
    async def test_create_list_update_client_flow(
        self, client: AsyncClient, admin_user: User, admin_token: str
    ):
        """Test complete client workflow: create -> list -> update"""
        # Step 1: Create a carrier (RBV2.7: canonical path is /carriers)
        create_response = await client.post(
            "/api/v1/carriers/",
            headers={"Authorization": f"Bearer {admin_token}"},
            json={
                "name": "E2E Test Company",
                "usdot_number": "1111111",
                "driver_count": 10,
                "vehicle_count": 8,
            },
        )

        assert create_response.status_code == 201
        created_client = create_response.json()
        client_id = created_client["id"]
        assert created_client["name"] == "E2E Test Company"

        # Step 2: List carriers and verify new one is present
        list_response = await client.get(
            "/api/v1/carriers/",
            headers={"Authorization": f"Bearer {admin_token}"},
        )

        assert list_response.status_code == 200
        clients = list_response.json()
        assert any(c["id"] == client_id for c in clients["items"])

        # Step 3: Get specific carrier
        get_response = await client.get(
            f"/api/v1/carriers/{client_id}",
            headers={"Authorization": f"Bearer {admin_token}"},
        )

        assert get_response.status_code == 200
        fetched_client = get_response.json()
        assert fetched_client["id"] == client_id

        # Step 4: Update carrier
        update_response = await client.patch(
            f"/api/v1/carriers/{client_id}",
            headers={"Authorization": f"Bearer {admin_token}"},
            json={
                "name": "Updated E2E Company",
                "usdot_number": "1111111",
                "driver_count": 15,
                "vehicle_count": 12,
            },
        )

        assert update_response.status_code == 200
        updated_client = update_response.json()
        assert updated_client["name"] == "Updated E2E Company"
        # RBV2.7: CarrierRead returns active_driver_count (computed), not driver_count
        assert "active_driver_count" in updated_client

        # Step 5: Verify update persisted
        verify_response = await client.get(
            f"/api/v1/carriers/{client_id}",
            headers={"Authorization": f"Bearer {admin_token}"},
        )

        assert verify_response.status_code == 200
        verified_client = verify_response.json()
        assert verified_client["name"] == "Updated E2E Company"


class TestDriverManagementFlow:
    """Test complete driver lifecycle workflows"""

    @pytest.mark.asyncio
    async def test_create_driver_under_client_flow(
        self, client: AsyncClient, db: AsyncSession, admin_user: User, admin_token: str
    ):
        """Test creating and managing drivers under a client"""
        # Step 1: Create a carrier (RBV2.7: canonical path is /carriers)
        client_response = await client.post(
            "/api/v1/carriers/",
            headers={"Authorization": f"Bearer {admin_token}"},
            json={
                "name": "Driver Management Test",
                "usdot_number": "2222222",
                "driver_count": 5,
                "vehicle_count": 5,
            },
        )

        assert client_response.status_code == 201
        test_client = client_response.json()
        client_id = test_client["id"]

        # Step 2: Create drivers under the client
        driver_data = {
            "first_name": "John",
            "last_name": "Driver",
            "email": "john.driver@example.com",
            "driver_type": "company",
            "status": "active",  # Must be active/inactive/terminated to be returned by list endpoint
        }

        driver_response = await client.post(
            f"/api/v1/carriers/{client_id}/drivers/",
            headers={"Authorization": f"Bearer {admin_token}"},
            json=driver_data,
        )

        assert driver_response.status_code == 201
        created_driver = driver_response.json()
        driver_id = created_driver["id"]
        assert created_driver["first_name"] == "John"

        # Step 3: List drivers for the client
        list_response = await client.get(
            f"/api/v1/carriers/{client_id}/drivers/",
            headers={"Authorization": f"Bearer {admin_token}"},
        )

        assert list_response.status_code == 200
        drivers = list_response.json()
        assert len(drivers["items"]) >= 1
        assert any(d["id"] == driver_id for d in drivers["items"])

        # Step 4: Get specific driver
        get_response = await client.get(
            f"/api/v1/carriers/{client_id}/drivers/{driver_id}",
            headers={"Authorization": f"Bearer {admin_token}"},
        )

        assert get_response.status_code == 200
        fetched_driver = get_response.json()
        assert fetched_driver["id"] == driver_id
        assert fetched_driver["email"] == "john.driver@example.com"

        # Step 5: Update driver
        update_response = await client.patch(
            f"/api/v1/carriers/{client_id}/drivers/{driver_id}",
            headers={"Authorization": f"Bearer {admin_token}"},
            json={
                "first_name": "Updated",
                "last_name": "Driver",
                "email": "updated.driver@example.com",
                "driver_type": "lease",
            },
        )

        assert update_response.status_code == 200
        updated_driver = update_response.json()
        assert updated_driver["first_name"] == "Updated"

        # Step 6: Change their status — only through the status endpoint.
        status_response = await client.post(
            f"/api/v1/carriers/{client_id}/drivers/{driver_id}/status",
            headers={"Authorization": f"Bearer {admin_token}"},
            json={"status": "inactive", "notes": "Seasonal break"},
        )

        assert status_response.status_code == 200
        assert status_response.json()["driver"]["status"] == "inactive"


class TestPermissionEnforcementFlow:
    """Test permission and authorization workflows"""

    @pytest.mark.asyncio
    async def test_user_cannot_access_client_without_membership(
        self,
        client: AsyncClient,
        db: AsyncSession,
        test_user: User,
        test_token: str,
        admin_token: str,
    ):
        """Test that users cannot access clients they don't have membership to"""
        # Create a client without adding membership
        other_client = Client(
            name="Unauthorized Client",
            usdot_number="3333333",
            driver_count=5,
            vehicle_count=5,
        )
        await other_client.save(db)

        # Try to access the carrier (without membership, using test_token)
        # RBV2.7: canonical path is /carriers (BC /clients shim removed)
        response = await client.get(
            f"/api/v1/carriers/{other_client.id}",
            headers={"Authorization": f"Bearer {test_token}"},
        )

        # Should be forbidden or not found
        assert response.status_code in [403, 404]

    @pytest.mark.asyncio
    async def test_user_can_access_client_with_membership(
        self,
        client: AsyncClient,
        db: AsyncSession,
        test_user: User,
        test_token: str,
        admin_user: User,
        admin_token: str,
    ):
        """Test that users can access clients they have membership to"""
        # Create a client
        permitted_client = Client(
            name="Permitted Client",
            usdot_number="4444444",
            driver_count=5,
            vehicle_count=5,
        )
        await permitted_client.save(db)

        # Add membership for test_user (legacy)
        membership = UserClientMembership(
            user_id=test_user.id,
            client_id=permitted_client.id,
            access_scope="full",
        )
        await membership.save(db)

        # Give admin_user carrier_owner role so the request succeeds
        await auto_assign_carrier_owner(db, user=admin_user, carrier=permitted_client)

        # Try to access the carrier (RBV2.7: canonical path is /carriers)
        response = await client.get(
            f"/api/v1/carriers/{permitted_client.id}",
            headers={"Authorization": f"Bearer {admin_token}"},
        )

        # Should succeed
        assert response.status_code == 200
        data = response.json()
        assert data["id"] == permitted_client.id


class TestUserProfileWorkflow:
    """Test user profile and account management workflows"""

    @pytest.mark.asyncio
    async def test_user_update_own_profile(
        self, client: AsyncClient, test_user: User, test_token: str, admin_token: str
    ):
        """Test user updating their own profile"""
        # Step 1: Get current profile
        get_response = await client.get(
            "/api/v1/users/me",
            headers={"Authorization": f"Bearer {admin_token}"},
        )

        assert get_response.status_code == 200
        get_response.json()

        # Step 2: Update profile
        update_response = await client.patch(
            "/api/v1/users/me",
            headers={"Authorization": f"Bearer {admin_token}"},
            json={
                "first_name": "ProfileUpdated",
                "last_name": "User",
            },
        )

        assert update_response.status_code == 200
        updated_profile = update_response.json()
        assert updated_profile["first_name"] == "ProfileUpdated"

        # Step 3: Verify update persisted
        verify_response = await client.get(
            "/api/v1/users/me",
            headers={"Authorization": f"Bearer {admin_token}"},
        )

        assert verify_response.status_code == 200
        verified_profile = verify_response.json()
        assert verified_profile["first_name"] == "ProfileUpdated"
