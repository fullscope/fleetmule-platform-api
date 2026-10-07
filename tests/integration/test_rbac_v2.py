"""
Comprehensive RBAC v2 integration tests.

Verifies that carrier-scoped and system-scoped permission gates behave
correctly for all relevant role combinations.  Tests are organized into
three classes:

- TestCarrierPermissionGates  — carrier-tier require_carrier_permission checks
- TestSystemPermissionGates   — system-tier require_system_permission / AdminUser checks
- TestCrossCarrierIsolation   — tenant isolation (carrier A member cannot see carrier B)
"""

from datetime import timedelta

import pytest
from fleetmule_core.models.carrier import Carrier as Client
from fleetmule_core.models.carrier import UserClientMembership
from fleetmule_core.models.user import SystemRoleEnum, User
from fleetmule_core.rbac.carrier_role_service import (
    assign_carrier_role,
    auto_assign_carrier_owner,
)
from httpx import AsyncClient
from sqlalchemy.ext.asyncio import AsyncSession

from src.core.security import create_access_token, get_password_hash

# ---------------------------------------------------------------------------
# Helpers
# ---------------------------------------------------------------------------


async def _make_carrier(
    db: AsyncSession, usdot: str, name: str = "Test Carrier"
) -> Client:
    """Create and persist a Carrier."""
    carrier = Client(
        name=name,
        usdot_number=usdot,
        driver_count=0,
        vehicle_count=0,
    )
    await carrier.save(db)
    return carrier


async def _make_user(
    db: AsyncSession,
    email: str,
    role: SystemRoleEnum = SystemRoleEnum.user,
) -> tuple[User, str]:
    """Create a user and return (user, jwt_token)."""
    user = User(
        email=email,
        first_name="Test",
        last_name="User",
        hashed_password=get_password_hash("password123"),
        role=role,
        is_active=True,
    )
    await user.save(db)
    token = create_access_token(
        token_version=0, subject=user.id, expires_delta=timedelta(hours=24)
    )
    return user, token


async def _give_carrier_role(
    db: AsyncSession,
    actor: User,
    user: User,
    carrier: Client,
    role_slug: str,
) -> None:
    """Create membership and assign a specific carrier role to user.

    actor must hold system.users.manage (super_admin / admin) so that
    assign_carrier_role's permission gate passes without a carrier-level role.

    ``carrier_owner`` is transfer-only (RBV2.9) — ``assign_carrier_role``
    rejects it directly, so route that case through
    ``auto_assign_carrier_owner`` instead (idempotent seed, used elsewhere for
    the same purpose).
    """
    membership = UserClientMembership(
        user_id=user.id,
        client_id=carrier.id,
        access_scope="full",
    )
    await membership.save(db)
    if role_slug == "carrier_owner":
        await auto_assign_carrier_owner(db, user=user, carrier=carrier)
        return
    await assign_carrier_role(
        db,
        user=user,
        carrier_id=carrier.id,
        role_name=role_slug,
        actor=actor,
    )


# ---------------------------------------------------------------------------
# TestCarrierPermissionGates
# ---------------------------------------------------------------------------


class TestCarrierPermissionGates:
    """Verify that carrier-scoped endpoints enforce RBAC v2 permissions."""

    # ── Drivers list (ClientDep membership check, no explicit perm gate) ────

    async def test_list_drivers_without_carrier_access_returns_403(
        self,
        client: AsyncClient,
        db: AsyncSession,
        admin_user: User,
    ):
        """User with no carrier membership cannot list drivers."""
        carrier = await _make_carrier(db, "1000001")
        user, token = await _make_user(db, "nocarrier@example.com")

        response = await client.get(
            f"/api/v1/carriers/{carrier.id}/drivers/",
            headers={"Authorization": f"Bearer {token}"},
        )

        assert response.status_code == 403

    async def test_list_drivers_with_carrier_owner_returns_200(
        self,
        client: AsyncClient,
        db: AsyncSession,
        admin_user: User,
        admin_token: str,
    ):
        """carrier_owner can list drivers."""
        carrier = await _make_carrier(db, "1000002")
        membership = UserClientMembership(
            user_id=admin_user.id, client_id=carrier.id, access_scope="full"
        )
        await membership.save(db)
        await auto_assign_carrier_owner(db, user=admin_user, carrier=carrier)

        response = await client.get(
            f"/api/v1/carriers/{carrier.id}/drivers/",
            headers={"Authorization": f"Bearer {admin_token}"},
        )

        assert response.status_code == 200

    # ── Create driver (requires drivers.create) ──────────────────────────────

    async def test_create_driver_without_permission_returns_403(
        self,
        client: AsyncClient,
        db: AsyncSession,
        admin_user: User,
    ):
        """viewer role (read-only) cannot create a driver."""
        carrier = await _make_carrier(db, "1000003")
        user, token = await _make_user(db, "viewer@example.com")
        await _give_carrier_role(db, admin_user, user, carrier, "viewer")

        response = await client.post(
            f"/api/v1/carriers/{carrier.id}/drivers/",
            json={
                "first_name": "Jane",
                "last_name": "Doe",
                "email": "janedoe@example.com",
                "driver_type": "company",
            },
            headers={"Authorization": f"Bearer {token}"},
        )

        assert response.status_code == 403

    async def test_create_driver_with_driver_ops_role_succeeds(
        self,
        client: AsyncClient,
        db: AsyncSession,
        admin_user: User,
    ):
        """driver_ops holds drivers.create and can create a driver."""
        carrier = await _make_carrier(db, "1000004")
        user, token = await _make_user(db, "driverops@example.com")
        await _give_carrier_role(db, admin_user, user, carrier, "driver_ops")

        response = await client.post(
            f"/api/v1/carriers/{carrier.id}/drivers/",
            json={
                "first_name": "John",
                "last_name": "Smith",
                "email": "johnsmith@example.com",
                "driver_type": "company",
            },
            headers={"Authorization": f"Bearer {token}"},
        )

        assert response.status_code == 201

    # ── Vehicles list (requires fleet.view) ──────────────────────────────────

    async def test_list_vehicles_without_fleet_view_returns_403(
        self,
        client: AsyncClient,
        db: AsyncSession,
        admin_user: User,
    ):
        """recruiter role lacks fleet.view and cannot list vehicles."""
        carrier = await _make_carrier(db, "1000005")
        user, token = await _make_user(db, "recruiter@example.com")
        await _give_carrier_role(db, admin_user, user, carrier, "recruiter")

        response = await client.get(
            f"/api/v1/carriers/{carrier.id}/vehicles/",
            headers={"Authorization": f"Bearer {token}"},
        )

        assert response.status_code == 403

    async def test_list_vehicles_with_fleet_manager_role_returns_200(
        self,
        client: AsyncClient,
        db: AsyncSession,
        admin_user: User,
    ):
        """fleet_manager holds fleet.view and can list vehicles."""
        carrier = await _make_carrier(db, "1000006")
        user, token = await _make_user(db, "fleetmgr@example.com")
        await _give_carrier_role(db, admin_user, user, carrier, "fleet_manager")

        response = await client.get(
            f"/api/v1/carriers/{carrier.id}/vehicles/",
            headers={"Authorization": f"Bearer {token}"},
        )

        assert response.status_code == 200

    # ── Documents list (requires documents.view) ─────────────────────────────

    async def test_list_documents_without_documents_view_returns_403(
        self,
        client: AsyncClient,
        db: AsyncSession,
        admin_user: User,
    ):
        """A user with membership but no carrier role lacks documents.view."""
        carrier = await _make_carrier(db, "1000007")
        user, token = await _make_user(db, "nomember@example.com")
        # Give membership only — no carrier role, so no carrier permissions
        membership = UserClientMembership(
            user_id=user.id, client_id=carrier.id, access_scope="full"
        )
        await membership.save(db)

        response = await client.get(
            f"/api/v1/carriers/{carrier.id}/documents/",
            headers={"Authorization": f"Bearer {token}"},
        )

        assert response.status_code == 403

    async def test_list_documents_with_viewer_role_returns_200(
        self,
        client: AsyncClient,
        db: AsyncSession,
        admin_user: User,
    ):
        """viewer role holds documents.view and can list documents."""
        carrier = await _make_carrier(db, "1000008")
        user, token = await _make_user(db, "viewerdocs@example.com")
        await _give_carrier_role(db, admin_user, user, carrier, "viewer")

        response = await client.get(
            f"/api/v1/carriers/{carrier.id}/documents/",
            headers={"Authorization": f"Bearer {token}"},
        )

        assert response.status_code == 200

    # ── Compliance list (requires compliance.view) ───────────────────────────

    async def test_list_compliance_without_permission_returns_403(
        self,
        client: AsyncClient,
        db: AsyncSession,
        admin_user: User,
    ):
        """recruiter role lacks compliance.view and cannot access compliance."""
        carrier = await _make_carrier(db, "1000009")
        user, token = await _make_user(db, "recruitercompliance@example.com")
        await _give_carrier_role(db, admin_user, user, carrier, "recruiter")

        response = await client.get(
            f"/api/v1/carriers/{carrier.id}/compliance/inspections",
            headers={"Authorization": f"Bearer {token}"},
        )

        assert response.status_code == 403

    async def test_list_compliance_with_viewer_role_returns_200(
        self,
        client: AsyncClient,
        db: AsyncSession,
        admin_user: User,
    ):
        """viewer role holds compliance.view and can access compliance."""
        carrier = await _make_carrier(db, "1000010")
        user, token = await _make_user(db, "viewercompliance@example.com")
        await _give_carrier_role(db, admin_user, user, carrier, "viewer")

        response = await client.get(
            f"/api/v1/carriers/{carrier.id}/compliance/inspections",
            headers={"Authorization": f"Bearer {token}"},
        )

        assert response.status_code == 200

    # ── Credentials list (requires credentials.view) ─────────────────────────

    async def test_list_credentials_without_permission_returns_403(
        self,
        client: AsyncClient,
        db: AsyncSession,
        admin_user: User,
    ):
        """driver_ops role lacks credentials.view and cannot list credentials."""
        carrier = await _make_carrier(db, "1000011")
        user, token = await _make_user(db, "driveropscreds@example.com")
        await _give_carrier_role(db, admin_user, user, carrier, "driver_ops")

        response = await client.get(
            f"/api/v1/carriers/{carrier.id}/credentials/",
            headers={"Authorization": f"Bearer {token}"},
        )

        assert response.status_code == 403

    async def test_list_credentials_with_carrier_owner_returns_200(
        self,
        client: AsyncClient,
        db: AsyncSession,
        admin_user: User,
        admin_token: str,
    ):
        """carrier_owner holds credentials.view and can list credentials."""
        carrier = await _make_carrier(db, "1000012")
        membership = UserClientMembership(
            user_id=admin_user.id, client_id=carrier.id, access_scope="full"
        )
        await membership.save(db)
        await auto_assign_carrier_owner(db, user=admin_user, carrier=carrier)

        response = await client.get(
            f"/api/v1/carriers/{carrier.id}/credentials/",
            headers={"Authorization": f"Bearer {admin_token}"},
        )

        assert response.status_code == 200

    async def test_list_credentials_with_viewer_role_returns_200(
        self,
        client: AsyncClient,
        db: AsyncSession,
        admin_user: User,
    ):
        """viewer role holds credentials.view and can list credentials."""
        carrier = await _make_carrier(db, "1000013")
        user, token = await _make_user(db, "viewercreds@example.com")
        await _give_carrier_role(db, admin_user, user, carrier, "viewer")

        response = await client.get(
            f"/api/v1/carriers/{carrier.id}/credentials/",
            headers={"Authorization": f"Bearer {token}"},
        )

        assert response.status_code == 200

    # ── Hiring candidates (requires hiring.view) ─────────────────────────────

    async def test_create_candidate_without_hiring_manage_returns_403(
        self,
        client: AsyncClient,
        db: AsyncSession,
        admin_user: User,
    ):
        """fleet_manager lacks hiring.manage and cannot create candidates."""
        carrier = await _make_carrier(db, "1000014")
        user, token = await _make_user(db, "fleetmgrhiring@example.com")
        await _give_carrier_role(db, admin_user, user, carrier, "fleet_manager")

        response = await client.post(
            f"/api/v1/carriers/{carrier.id}/candidates/",
            json={
                "first_name": "Alice",
                "last_name": "Cand",
                "email": "alicecand@example.com",
                "driver_type": "company",
            },
            headers={"Authorization": f"Bearer {token}"},
        )

        assert response.status_code == 403

    async def test_create_candidate_with_recruiter_role_succeeds(
        self,
        client: AsyncClient,
        db: AsyncSession,
        admin_user: User,
    ):
        """recruiter role holds hiring.manage and can create candidates."""
        carrier = await _make_carrier(db, "1000015")
        user, token = await _make_user(db, "recruiter2@example.com")
        await _give_carrier_role(db, admin_user, user, carrier, "recruiter")

        response = await client.post(
            f"/api/v1/carriers/{carrier.id}/candidates/",
            json={
                "first_name": "Bob",
                "last_name": "Cand",
                "email": "bobcand@example.com",
                "driver_type": "company",
            },
            headers={"Authorization": f"Bearer {token}"},
        )

        assert response.status_code == 201

    # ── Admin (system-role) without carrier membership still gets 403 ────────

    async def test_admin_without_carrier_membership_gets_403_on_drivers(
        self,
        client: AsyncClient,
        db: AsyncSession,
        admin_user: User,
        admin_token: str,
    ):
        """admin system role without carrier membership is rejected (no bypass)."""
        carrier = await _make_carrier(db, "1000016")
        # Deliberately do NOT give admin_user any membership or carrier role

        response = await client.get(
            f"/api/v1/carriers/{carrier.id}/drivers/",
            headers={"Authorization": f"Bearer {admin_token}"},
        )

        assert response.status_code == 403

    async def test_super_admin_without_carrier_membership_gets_403_on_vehicles(
        self,
        client: AsyncClient,
        db: AsyncSession,
        super_admin_user: User,
        super_admin_token: str,
    ):
        """super_admin system role without carrier membership is rejected."""
        carrier = await _make_carrier(db, "1000017")
        # Deliberately do NOT give super_admin_user any membership

        response = await client.get(
            f"/api/v1/carriers/{carrier.id}/vehicles/",
            headers={"Authorization": f"Bearer {super_admin_token}"},
        )

        assert response.status_code == 403


# ---------------------------------------------------------------------------
# TestSystemPermissionGates
# ---------------------------------------------------------------------------


class TestSystemPermissionGates:
    """Verify system-tier permission enforcement."""

    async def test_regular_user_cannot_access_admin_users_list(
        self,
        client: AsyncClient,
        db: AsyncSession,
        test_user: User,
        test_token: str,
    ):
        """manager-role user is blocked from the admin /users endpoint."""
        response = await client.get(
            "/api/v1/admin/users",
            headers={"Authorization": f"Bearer {test_token}"},
        )

        assert response.status_code == 403

    async def test_admin_can_access_admin_users_list(
        self,
        client: AsyncClient,
        db: AsyncSession,
        admin_user: User,
        admin_token: str,
    ):
        """admin system role can list users via /admin/users."""
        response = await client.get(
            "/api/v1/admin/users",
            headers={"Authorization": f"Bearer {admin_token}"},
        )

        assert response.status_code == 200

    async def test_super_admin_can_access_admin_users_list(
        self,
        client: AsyncClient,
        db: AsyncSession,
        super_admin_user: User,
        super_admin_token: str,
    ):
        """super_admin system role can list users via /admin/users."""
        response = await client.get(
            "/api/v1/admin/users",
            headers={"Authorization": f"Bearer {super_admin_token}"},
        )

        assert response.status_code == 200

    async def test_unauthenticated_request_returns_401(
        self,
        client: AsyncClient,
    ):
        """Request with no token is rejected with 401."""
        response = await client.get("/api/v1/admin/users")

        assert response.status_code == 401

    async def test_user_role_cannot_access_admin_endpoint(
        self,
        client: AsyncClient,
        db: AsyncSession,
    ):
        """user system role (lowest) is blocked from admin-only endpoints."""
        user, token = await _make_user(
            db, "lowrole@example.com", role=SystemRoleEnum.user
        )

        response = await client.get(
            "/api/v1/admin/users",
            headers={"Authorization": f"Bearer {token}"},
        )

        assert response.status_code == 403


# ---------------------------------------------------------------------------
# TestCrossCarrierIsolation
# ---------------------------------------------------------------------------


class TestCrossCarrierIsolation:
    """Verify users cannot access carriers they have no membership for."""

    async def test_user_with_carrier_a_cannot_access_carrier_b_drivers(
        self,
        client: AsyncClient,
        db: AsyncSession,
        admin_user: User,
    ):
        """A member of carrier A gets 403 when requesting carrier B resources."""
        carrier_a = await _make_carrier(db, "2000001", "Carrier A")
        carrier_b = await _make_carrier(db, "2000002", "Carrier B")

        user, token = await _make_user(db, "only_a@example.com")
        await _give_carrier_role(db, admin_user, user, carrier_a, "carrier_owner")
        # No membership for carrier_b

        response = await client.get(
            f"/api/v1/carriers/{carrier_b.id}/drivers/",
            headers={"Authorization": f"Bearer {token}"},
        )

        assert response.status_code == 403

    async def test_user_with_carrier_a_can_access_carrier_a_drivers(
        self,
        client: AsyncClient,
        db: AsyncSession,
        admin_user: User,
    ):
        """Same user can access their own carrier A resources."""
        carrier_a = await _make_carrier(db, "2000003", "Carrier A2")

        user, token = await _make_user(db, "only_a2@example.com")
        await _give_carrier_role(db, admin_user, user, carrier_a, "carrier_owner")

        response = await client.get(
            f"/api/v1/carriers/{carrier_a.id}/drivers/",
            headers={"Authorization": f"Bearer {token}"},
        )

        assert response.status_code == 200

    async def test_user_with_carrier_a_cannot_access_carrier_b_vehicles(
        self,
        client: AsyncClient,
        db: AsyncSession,
        admin_user: User,
    ):
        """fleet_manager on carrier A cannot access carrier B vehicles."""
        carrier_a = await _make_carrier(db, "2000004", "Carrier A3")
        carrier_b = await _make_carrier(db, "2000005", "Carrier B2")

        user, token = await _make_user(db, "fleetmgr_a@example.com")
        await _give_carrier_role(db, admin_user, user, carrier_a, "fleet_manager")

        response = await client.get(
            f"/api/v1/carriers/{carrier_b.id}/vehicles/",
            headers={"Authorization": f"Bearer {token}"},
        )

        assert response.status_code == 403

    async def test_user_with_multi_carrier_access_can_access_both(
        self,
        client: AsyncClient,
        db: AsyncSession,
        admin_user: User,
    ):
        """A user enrolled in both carrier A and carrier B can access both."""
        carrier_a = await _make_carrier(db, "2000006", "Multi A")
        carrier_b = await _make_carrier(db, "2000007", "Multi B")

        user, token = await _make_user(db, "multi@example.com")
        await _give_carrier_role(db, admin_user, user, carrier_a, "viewer")
        await _give_carrier_role(db, admin_user, user, carrier_b, "viewer")

        resp_a = await client.get(
            f"/api/v1/carriers/{carrier_a.id}/drivers/",
            headers={"Authorization": f"Bearer {token}"},
        )
        resp_b = await client.get(
            f"/api/v1/carriers/{carrier_b.id}/drivers/",
            headers={"Authorization": f"Bearer {token}"},
        )

        assert resp_a.status_code == 200
        assert resp_b.status_code == 200
