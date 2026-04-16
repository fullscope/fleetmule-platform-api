"""
Integration tests for client-scoped user endpoints.
GET /api/v1/clients/{client_id}/users/
POST /api/v1/clients/{client_id}/users/invite

RBV2.7: User.role is now typed to SystemRoleEnum. The client_users endpoint
reads from the legacy user_role_assignments junction table (via
UserRoleAssignment) to exclude admin users from the list.

Invite permission check (RBV2.7): user_service.get_user_role_keys now reads
from users.system_role (user.role column) rather than the junction table.
"manager" in SystemRoleEnum is the system-tier role that grants invite
permission.  _make_user accepts an optional system_role parameter so that
manager-role test users can be created correctly.
"""

from datetime import timedelta

import pytest
from fleetmule_core.models.carrier import Carrier as Client
from fleetmule_core.models.carrier import UserClientMembership
from fleetmule_core.models.user import SystemRoleEnum, User, UserRole
from httpx import AsyncClient
from sqlalchemy.ext.asyncio import AsyncSession

from src.bootstrap.rbac_service import sync_user_role
from src.core.security import create_access_token, get_password_hash

# ---------------------------------------------------------------------------
# Helpers
# ---------------------------------------------------------------------------


async def _make_client_with_membership(
    db: AsyncSession, user: User, usdot: str
) -> Client:
    """Create a carrier client and give *user* full membership."""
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
    return carrier


async def _make_user(
    db: AsyncSession,
    *,
    email: str,
    junction_role: str = "recruiter",
    system_role: SystemRoleEnum = SystemRoleEnum.user,
    is_active: bool = True,
) -> User:
    """Create and persist a user.

    RBV2.7: user_service.get_user_role_keys reads from users.system_role
    (users.role column) rather than the junction table.  The *system_role*
    parameter controls which SystemRoleEnum value is stored on users.role.

    The *junction_role* still writes to the legacy user_role_assignments
    table via sync_user_role so the list endpoint's admin-exclusion filter
    (which reads that table) works correctly.
    """
    user = User(
        email=email,
        first_name="Test",
        last_name="Person",
        hashed_password=get_password_hash("password123"),
        role=system_role,
        is_active=is_active,
    )
    await user.save(db)
    # Write legacy junction entry so list endpoint's admin-exclusion works.
    await sync_user_role(db, user.id, junction_role)
    return user


def _token_for(user: User) -> str:
    return create_access_token(subject=user.id, expires_delta=timedelta(hours=24))


# ===========================================================================
# LIST  GET /api/v1/clients/{client_id}/users/
# ===========================================================================


class TestListClientUsersEndpoint:
    """GET /api/v1/clients/{client_id}/users/"""

    @pytest.mark.asyncio
    async def test_list_client_users_returns_only_non_admin_members(
        self,
        client: AsyncClient,
        db: AsyncSession,
        admin_user: User,
        admin_token: str,
    ):
        """List returns recruiter/manager members but NOT admin/super_admin."""
        carrier = await _make_client_with_membership(db, admin_user, "8100001")

        # Add a recruiter member (junction role = recruiter)
        recruiter = await _make_user(
            db, email="rec@carrier.com", junction_role="recruiter"
        )
        await UserClientMembership(
            user_id=recruiter.id, client_id=carrier.id, access_scope="full"
        ).save(db)

        # Add a manager member (junction role = manager)
        manager = await _make_user(
            db, email="mgr@carrier.com", junction_role="manager"
        )
        await UserClientMembership(
            user_id=manager.id, client_id=carrier.id, access_scope="full"
        ).save(db)

        # admin_user is also a member but should be excluded (junction role=admin,
        # seeded via conftest admin_user fixture + sync_user_role)
        response = await client.get(
            f"/api/v1/clients/{carrier.id}/users/",
            headers={"Authorization": f"Bearer {admin_token}"},
        )

        assert response.status_code == 200
        data = response.json()
        emails = {u["email"] for u in data["items"]}
        # recruiter and manager are included
        assert "rec@carrier.com" in emails
        assert "mgr@carrier.com" in emails
        # admin is excluded
        assert "admin@example.com" not in emails

    @pytest.mark.asyncio
    async def test_list_client_users_excludes_inactive(
        self,
        client: AsyncClient,
        db: AsyncSession,
        admin_user: User,
        admin_token: str,
    ):
        """Inactive users are not returned."""
        carrier = await _make_client_with_membership(db, admin_user, "8100002")

        active_user = await _make_user(
            db, email="active@carrier.com", junction_role="recruiter", is_active=True
        )
        inactive_user = await _make_user(
            db, email="inactive@carrier.com", junction_role="recruiter", is_active=False
        )

        for u in [active_user, inactive_user]:
            await UserClientMembership(
                user_id=u.id, client_id=carrier.id, access_scope="full"
            ).save(db)

        response = await client.get(
            f"/api/v1/clients/{carrier.id}/users/",
            headers={"Authorization": f"Bearer {admin_token}"},
        )

        assert response.status_code == 200
        data = response.json()
        emails = {u["email"] for u in data["items"]}
        assert "active@carrier.com" in emails
        assert "inactive@carrier.com" not in emails

    @pytest.mark.asyncio
    async def test_list_client_users_empty_when_no_non_admin_members(
        self,
        client: AsyncClient,
        db: AsyncSession,
        admin_user: User,
        admin_token: str,
    ):
        """Returns empty list when only admin members exist."""
        carrier = await _make_client_with_membership(db, admin_user, "8100003")

        response = await client.get(
            f"/api/v1/clients/{carrier.id}/users/",
            headers={"Authorization": f"Bearer {admin_token}"},
        )

        assert response.status_code == 200
        assert response.json()["items"] == []

    @pytest.mark.asyncio
    async def test_list_client_users_requires_authentication(
        self,
        client: AsyncClient,
        db: AsyncSession,
        admin_user: User,
        admin_token: str,
    ):
        """Unauthenticated request returns 401."""
        carrier = await _make_client_with_membership(db, admin_user, "8100004")

        response = await client.get(f"/api/v1/clients/{carrier.id}/users/")

        assert response.status_code == 401

    @pytest.mark.asyncio
    async def test_list_client_users_forbidden_without_membership(
        self,
        client: AsyncClient,
        db: AsyncSession,
        test_user: User,
        test_token: str,
    ):
        """User without membership for the client gets 403."""
        carrier = Client(
            name="No Access Carrier",
            usdot_number="8100005",
            driver_count=0,
            vehicle_count=0,
        )
        await carrier.save(db)

        response = await client.get(
            f"/api/v1/clients/{carrier.id}/users/",
            headers={"Authorization": f"Bearer {test_token}"},
        )

        assert response.status_code == 403


# ===========================================================================
# INVITE  POST /api/v1/clients/{client_id}/users/invite
# ===========================================================================


class TestInviteClientUserEndpoint:
    """POST /api/v1/clients/{client_id}/users/invite"""

    @pytest.mark.asyncio
    async def test_invite_user_creates_user_and_membership(
        self,
        client: AsyncClient,
        db: AsyncSession,
        admin_user: User,
        admin_token: str,
    ):
        """Inviting a brand-new email creates the user and a membership, returns 201."""
        carrier = await _make_client_with_membership(db, admin_user, "8200001")

        response = await client.post(
            f"/api/v1/clients/{carrier.id}/users/invite",
            headers={"Authorization": f"Bearer {admin_token}"},
            json={
                "email": "newrecruiter@carrier.com",
                "first_name": "New",
                "last_name": "Recruiter",
                "role": "recruiter",
            },
        )

        assert response.status_code == 201
        data = response.json()
        assert data["email"] == "newrecruiter@carrier.com"
        assert data["first_name"] == "New"
        assert data["id"] is not None

        # Verify the membership was created in DB
        from sqlmodel import select

        membership_result = await db.execute(
            select(UserClientMembership).where(
                UserClientMembership.client_id == carrier.id,
                UserClientMembership.user_id == data["id"],
            )
        )
        assert membership_result.scalar_one_or_none() is not None

    @pytest.mark.asyncio
    async def test_invite_existing_user_creates_membership_only(
        self,
        client: AsyncClient,
        db: AsyncSession,
        admin_user: User,
        admin_token: str,
    ):
        """Inviting an existing user (no membership yet) creates membership only, returns 201."""
        carrier = await _make_client_with_membership(db, admin_user, "8200002")

        # Pre-create the user without a membership
        existing = await _make_user(
            db, email="existing@carrier.com", junction_role="recruiter"
        )

        response = await client.post(
            f"/api/v1/clients/{carrier.id}/users/invite",
            headers={"Authorization": f"Bearer {admin_token}"},
            json={
                "email": "existing@carrier.com",
                "first_name": "Existing",
                "role": "recruiter",
            },
        )

        assert response.status_code == 201
        data = response.json()
        assert data["id"] == existing.id
        assert data["email"] == "existing@carrier.com"

    @pytest.mark.asyncio
    async def test_invite_duplicate_membership_returns_409(
        self,
        client: AsyncClient,
        db: AsyncSession,
        admin_user: User,
        admin_token: str,
    ):
        """Inviting a user who is already a member returns 409 Conflict."""
        carrier = await _make_client_with_membership(db, admin_user, "8200003")

        # Create user with an existing membership
        existing = await _make_user(
            db, email="member@carrier.com", junction_role="recruiter"
        )
        await UserClientMembership(
            user_id=existing.id, client_id=carrier.id, access_scope="full"
        ).save(db)

        response = await client.post(
            f"/api/v1/clients/{carrier.id}/users/invite",
            headers={"Authorization": f"Bearer {admin_token}"},
            json={
                "email": "member@carrier.com",
                "first_name": "Member",
                "role": "recruiter",
            },
        )

        assert response.status_code == 409

    @pytest.mark.asyncio
    async def test_recruiter_cannot_invite(
        self,
        client: AsyncClient,
        db: AsyncSession,
    ):
        """A recruiter-role user gets 403 when trying to invite.

        RBV2.7: user_service.get_user_role_keys reads from users.system_role.
        A user with system_role=SystemRoleEnum.user has "user" in their
        role_keys, which is NOT in _NON_ADMIN_INVITE_ALLOWED_ROLE_KEYS =
        {"manager", "client"}, so 403 is returned.
        """
        recruiter = await _make_user(
            db, email="recruiter@carrier.com", junction_role="recruiter"
        )
        carrier = await _make_client_with_membership(db, recruiter, "8200004")
        token = _token_for(recruiter)

        response = await client.post(
            f"/api/v1/clients/{carrier.id}/users/invite",
            headers={"Authorization": f"Bearer {token}"},
            json={
                "email": "someone@carrier.com",
                "first_name": "Someone",
                "role": "recruiter",
            },
        )

        assert response.status_code == 403

    @pytest.mark.asyncio
    async def test_invite_only_allows_recruiter_role(
        self,
        client: AsyncClient,
        db: AsyncSession,
        admin_user: User,
        admin_token: str,
    ):
        """Sending role != recruiter in the payload returns 422 validation error."""
        carrier = await _make_client_with_membership(db, admin_user, "8200005")

        response = await client.post(
            f"/api/v1/clients/{carrier.id}/users/invite",
            headers={"Authorization": f"Bearer {admin_token}"},
            json={
                "email": "manager@carrier.com",
                "first_name": "Manager",
                "role": "manager",
            },
        )

        assert response.status_code == 422

    @pytest.mark.asyncio
    async def test_invite_manager_role_can_invite(
        self,
        client: AsyncClient,
        db: AsyncSession,
    ):
        """A manager-role user is permitted to invite.

        RBV2.7: user_service.get_user_role_keys reads from users.system_role.
        A user with system_role=SystemRoleEnum.manager has "manager" in their
        role_keys, which IS in _NON_ADMIN_INVITE_ALLOWED_ROLE_KEYS = {"manager",
        "client"}, so 201 is returned.
        """
        manager = await _make_user(
            db,
            email="manager@carrier.com",
            junction_role="manager",
            system_role=SystemRoleEnum.manager,
        )
        carrier = await _make_client_with_membership(db, manager, "8200006")
        token = _token_for(manager)

        response = await client.post(
            f"/api/v1/clients/{carrier.id}/users/invite",
            headers={"Authorization": f"Bearer {token}"},
            json={
                "email": "newrec@carrier.com",
                "first_name": "New",
                "role": "recruiter",
            },
        )

        assert response.status_code == 201

    @pytest.mark.asyncio
    async def test_invite_requires_authentication(
        self,
        client: AsyncClient,
        db: AsyncSession,
        admin_user: User,
        admin_token: str,
    ):
        """Unauthenticated invite returns 401."""
        carrier = await _make_client_with_membership(db, admin_user, "8200007")

        response = await client.post(
            f"/api/v1/clients/{carrier.id}/users/invite",
            json={
                "email": "anon@carrier.com",
                "first_name": "Anon",
                "role": "recruiter",
            },
        )

        assert response.status_code == 401

    @pytest.mark.asyncio
    async def test_invite_missing_required_fields_returns_422(
        self,
        client: AsyncClient,
        db: AsyncSession,
        admin_user: User,
        admin_token: str,
    ):
        """Missing email or first_name returns 422."""
        carrier = await _make_client_with_membership(db, admin_user, "8200008")

        response = await client.post(
            f"/api/v1/clients/{carrier.id}/users/invite",
            headers={"Authorization": f"Bearer {admin_token}"},
            json={"first_name": "NoEmail"},
        )

        assert response.status_code == 422
