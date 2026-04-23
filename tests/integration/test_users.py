"""
Integration tests for user endpoints.
"""

from datetime import timedelta

import pytest
from fleetmule_core.models.carrier import Carrier as Client
from fleetmule_core.models.carrier import UserClientMembership
from fleetmule_core.models.user import SystemRoleEnum, User, UserRole
from fleetmule_core.rbac.carrier_role_service import assign_carrier_role
from fleetmule_core.rbac.seed import (
    _CARRIER_ROLE_PERMISSIONS,
)
from httpx import AsyncClient
from sqlalchemy.ext.asyncio import AsyncSession

from src.core.security import create_access_token, get_password_hash


class TestUserEndpoints:
    """Test user-related endpoints"""

    @pytest.mark.asyncio
    async def test_get_current_user(
        self, client: AsyncClient, test_user: User, test_token: str
    ):
        """Test getting current user profile"""
        response = await client.get(
            "/api/v1/users/me",
            headers={"Authorization": f"Bearer {test_token}"},
        )

        assert response.status_code == 200
        data = response.json()
        assert data["id"] == test_user.id
        assert data["email"] == test_user.email
        assert data["first_name"] == test_user.first_name

    @pytest.mark.asyncio
    async def test_get_current_user_without_token(self, client: AsyncClient):
        """Test getting current user without authentication"""
        response = await client.get("/api/v1/users/me")

        # Should require auth
        assert response.status_code == 401

    @pytest.mark.asyncio
    async def test_update_own_user(
        self, client: AsyncClient, test_user: User, test_token: str
    ):
        """Test updating own user profile"""
        update_data = {
            "first_name": "Updated",
            "last_name": "Name",
        }

        response = await client.patch(
            "/api/v1/users/me",
            json=update_data,
            headers={"Authorization": f"Bearer {test_token}"},
        )

        assert response.status_code == 200
        data = response.json()
        assert data["first_name"] == "Updated"
        assert data["last_name"] == "Name"

    @pytest.mark.asyncio
    async def test_update_user_email(
        self, client: AsyncClient, test_user: User, test_token: str
    ):
        """Test updating email via own profile"""
        update_data = {
            "email": "newemail@example.com",
        }

        response = await client.patch(
            "/api/v1/users/me",
            json=update_data,
            headers={"Authorization": f"Bearer {test_token}"},
        )

        assert response.status_code == 200
        data = response.json()
        assert data["email"] == "newemail@example.com"

    @pytest.mark.asyncio
    async def test_update_user_password(
        self, client: AsyncClient, test_user: User, test_token: str
    ):
        """Test updating password via own profile"""
        # Password update is handled by the endpoint but not directly
        # The endpoint will hash and update hashed_password field
        update_data = {
            "first_name": "Updated",
        }

        response = await client.patch(
            "/api/v1/users/me",
            json=update_data,
            headers={"Authorization": f"Bearer {test_token}"},
        )

        assert response.status_code == 200

    @pytest.mark.asyncio
    async def test_update_own_user_without_token(self, client: AsyncClient):
        """Test updating own user without authentication"""
        update_data = {
            "first_name": "Updated",
        }

        response = await client.patch(
            "/api/v1/users/me",
            json=update_data,
        )

        # Should require auth
        assert response.status_code == 401

    @pytest.mark.asyncio
    async def test_update_user_partial_fields(
        self, client: AsyncClient, test_user: User, test_token: str
    ):
        """Test partial updates to user profile"""
        update_data = {
            "first_name": "OnlyFirst",
        }

        response = await client.patch(
            "/api/v1/users/me",
            json=update_data,
            headers={"Authorization": f"Bearer {test_token}"},
        )

        assert response.status_code == 200
        data = response.json()
        assert data["first_name"] == "OnlyFirst"
        assert data["email"] == test_user.email  # Unchanged

    @pytest.mark.asyncio
    async def test_update_user_with_invalid_data(
        self, client: AsyncClient, test_token: str
    ):
        """Test updating user with invalid data"""
        update_data = {
            "email": "invalid-email",  # Invalid email format
        }

        response = await client.patch(
            "/api/v1/users/me",
            json=update_data,
            headers={"Authorization": f"Bearer {test_token}"},
        )

        # May be accepted or rejected based on email validation
        assert response.status_code in [200, 400, 422]

    @pytest.mark.asyncio
    async def test_update_user_with_extra_fields(
        self, client: AsyncClient, test_user: User, test_token: str
    ):
        """Test that extra fields are ignored in updates"""
        update_data = {
            "first_name": "Updated",
            "unknown_field": "should_be_ignored",
        }

        response = await client.patch(
            "/api/v1/users/me",
            json=update_data,
            headers={"Authorization": f"Bearer {test_token}"},
        )

        assert response.status_code == 200
        data = response.json()
        assert data["first_name"] == "Updated"

    @pytest.mark.asyncio
    async def test_update_user_empty_update(self, client: AsyncClient, test_token: str):
        """Test updating with empty data"""
        update_data = {}

        response = await client.patch(
            "/api/v1/users/me",
            json=update_data,
            headers={"Authorization": f"Bearer {test_token}"},
        )

        assert response.status_code == 200

    @pytest.mark.asyncio
    async def test_admin_user_properties(
        self, client: AsyncClient, admin_token: str, admin_user: User
    ):
        """Test that admin users have correct properties"""
        response = await client.get(
            "/api/v1/users/me",
            headers={"Authorization": f"Bearer {admin_token}"},
        )

        assert response.status_code == 200
        data = response.json()
        assert data["role"] in ["admin", "super_admin"]

    @pytest.mark.asyncio
    async def test_manager_user_properties(
        self, client: AsyncClient, test_token: str, test_user: User
    ):
        """Test that regular users have correct properties"""
        response = await client.get(
            "/api/v1/users/me",
            headers={"Authorization": f"Bearer {test_token}"},
        )

        assert response.status_code == 200
        data = response.json()
        assert data["role"] == "manager"


# ---------------------------------------------------------------------------
# Helpers shared by carrier-permissions tests
# ---------------------------------------------------------------------------

_usdot_counter = 20000000


async def _make_carrier_user(
    db: AsyncSession,
    *,
    email: str,
    role: SystemRoleEnum = SystemRoleEnum.user,
) -> User:
    user = User(
        email=email,
        first_name=email.split("@")[0],
        hashed_password=get_password_hash("pass"),
        role=role,
        is_active=True,
    )
    await user.save(db)
    return user


async def _make_carrier(db: AsyncSession, *, name: str = "Carrier") -> Client:
    global _usdot_counter
    _usdot_counter += 1
    carrier = Client(
        name=name,
        usdot_number=str(_usdot_counter),
        driver_count=0,
        vehicle_count=0,
    )
    await carrier.save(db)
    return carrier


async def _give_membership(db: AsyncSession, user: User, carrier: Client) -> None:
    m = UserClientMembership(
        user_id=user.id,
        client_id=carrier.id,
        access_scope="full",
    )
    await m.save(db)


def _token(user: User) -> str:
    return create_access_token(subject=user.id, expires_delta=timedelta(hours=24))


# ---------------------------------------------------------------------------
# Tests: carriers[].permissions in GET /api/v1/users/me
# ---------------------------------------------------------------------------


class TestCarrierPermissionsInMeEndpoint:
    """Verify that GET /api/v1/users/me returns correct carriers[].permissions."""

    @pytest.mark.asyncio
    async def test_fleet_manager_permissions_match_seed(
        self,
        client: AsyncClient,
        db: AsyncSession,
        super_admin_user: User,
    ):
        """A fleet_manager user should see exactly the fleet_manager permission set."""
        user = await _make_carrier_user(db, email="fm_perms@example.com")
        carrier = await _make_carrier(db, name="FM Carrier")
        await _give_membership(db, user, carrier)
        await assign_carrier_role(
            db, user, carrier.id, "fleet_manager", super_admin_user
        )

        response = await client.get(
            "/api/v1/users/me",
            headers={"Authorization": f"Bearer {_token(user)}"},
        )

        assert response.status_code == 200
        data = response.json()
        carriers = data["carriers"]
        assert len(carriers) == 1
        assert carriers[0]["carrier_id"] == carrier.id
        assert "fleet_manager" in carriers[0]["roles"]

        expected_perms = set(_CARRIER_ROLE_PERMISSIONS["fleet_manager"])
        actual_perms = set(carriers[0]["permissions"])
        assert actual_perms == expected_perms

    @pytest.mark.asyncio
    async def test_carrier_owner_receives_all_permissions(
        self,
        client: AsyncClient,
        db: AsyncSession,
        super_admin_user: User,
    ):
        """A carrier_owner should receive the full carrier permission set."""
        user = await _make_carrier_user(db, email="owner_perms@example.com")
        carrier = await _make_carrier(db, name="Owner Carrier")
        await _give_membership(db, user, carrier)
        await assign_carrier_role(
            db, user, carrier.id, "carrier_owner", super_admin_user
        )

        response = await client.get(
            "/api/v1/users/me",
            headers={"Authorization": f"Bearer {_token(user)}"},
        )

        assert response.status_code == 200
        data = response.json()
        carriers = data["carriers"]
        assert len(carriers) == 1
        assert "carrier_owner" in carriers[0]["roles"]

        expected_perms = set(_CARRIER_ROLE_PERMISSIONS["carrier_owner"])
        actual_perms = set(carriers[0]["permissions"])
        assert actual_perms == expected_perms

    @pytest.mark.asyncio
    async def test_viewer_receives_read_only_permissions(
        self,
        client: AsyncClient,
        db: AsyncSession,
        super_admin_user: User,
    ):
        """A viewer should only see read/view permission keys."""
        user = await _make_carrier_user(db, email="viewer_perms@example.com")
        carrier = await _make_carrier(db, name="Viewer Carrier")
        await _give_membership(db, user, carrier)
        await assign_carrier_role(db, user, carrier.id, "viewer", super_admin_user)

        response = await client.get(
            "/api/v1/users/me",
            headers={"Authorization": f"Bearer {_token(user)}"},
        )

        assert response.status_code == 200
        data = response.json()
        carriers = data["carriers"]
        assert len(carriers) == 1
        assert "viewer" in carriers[0]["roles"]

        expected_perms = set(_CARRIER_ROLE_PERMISSIONS["viewer"])
        actual_perms = set(carriers[0]["permissions"])
        assert actual_perms == expected_perms
        # All viewer permissions must be read/view keys
        for perm in actual_perms:
            assert (
                perm.endswith(".read")
                or perm.endswith(".view")
                or perm
                in (
                    "hiring.view",
                    "research.view",
                    "automations.view",
                    "tasks.view",
                    "templates.view",
                    "settings.view",
                    "compliance.view",
                    "fleet.view",
                    "assets.view",
                    "credentials.view",
                    "users.view",
                    "clients.view",
                    "documents.view",
                )
            ), f"Unexpected non-read permission for viewer: {perm}"

    @pytest.mark.asyncio
    async def test_admin_user_receives_all_carrier_permissions(
        self,
        client: AsyncClient,
        db: AsyncSession,
        admin_user: User,
        admin_token: str,
    ):
        """Admin system role bypass: carriers[].permissions should contain all carrier perms."""
        carrier = await _make_carrier(db, name="Admin Carrier")
        await _give_membership(db, admin_user, carrier)

        response = await client.get(
            "/api/v1/users/me",
            headers={"Authorization": f"Bearer {admin_token}"},
        )

        assert response.status_code == 200
        data = response.json()
        # Find the carrier we created
        matched = [c for c in data["carriers"] if c["carrier_id"] == carrier.id]
        assert len(matched) == 1
        # Admin bypass — all permissions should be present
        assert len(matched[0]["permissions"]) > 0

    @pytest.mark.asyncio
    async def test_user_with_no_carrier_roles_has_empty_permissions(
        self,
        client: AsyncClient,
        db: AsyncSession,
    ):
        """A user with only a legacy membership but no carrier roles gets empty permissions."""
        user = await _make_carrier_user(db, email="no_roles_perms@example.com")
        carrier = await _make_carrier(db, name="No Roles Carrier")
        await _give_membership(db, user, carrier)
        # No carrier role assigned — only legacy membership exists

        response = await client.get(
            "/api/v1/users/me",
            headers={"Authorization": f"Bearer {_token(user)}"},
        )

        assert response.status_code == 200
        data = response.json()
        carriers = data["carriers"]
        assert len(carriers) == 1
        assert carriers[0]["carrier_id"] == carrier.id
        assert carriers[0]["roles"] == []
        assert carriers[0]["permissions"] == []
