"""Integration tests for carrier custom-role management endpoints.

Covers:
- GET  /{carrier_id}/roles       — list built-in + custom roles (users.view gate)
- GET  /{carrier_id}/permissions-catalog — list permission catalog (roles.manage gate)
- POST /{carrier_id}/roles       — create custom role (roles.manage gate)
- PUT  /{carrier_id}/roles/{id}  — update custom role (roles.manage gate)
- DELETE /{carrier_id}/roles/{id} — delete custom role (roles.manage gate)

Permission matrix under test:
- carrier_owner / carrier_admin: full access (roles.manage + users.view)
- recruiter / viewer: no roles.manage → 403 on create/update/delete/catalog
- viewer: has users.view → can GET /roles (200)
- recruiter: lacks users.view → 403 on GET /roles

Business rules:
- Name collision with built-in or existing custom role → 409
- Built-in role cannot be edited/deleted → 403
- Custom role with active member assignment cannot be deleted → 409
- Cross-tenant: carrier B's owner cannot see/edit carrier A's custom roles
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
from sqlmodel.ext.asyncio.session import AsyncSession

from src.core.security import create_access_token, get_password_hash

# ---------------------------------------------------------------------------
# Helpers (mirrors test_carriers_router.py)
# ---------------------------------------------------------------------------

_usdot_counter = 20000000  # Use a different range than the carriers router tests


async def _make_user(
    db: AsyncSession,
    *,
    email: str,
    role: SystemRoleEnum = SystemRoleEnum.user,
) -> User:
    user = User(
        email=email,
        first_name=email.split("@")[0],
        hashed_password=get_password_hash("test_password"),
        role=role,
        is_active=True,
    )
    await user.save(db)
    return user


def _token_for(user: User) -> str:
    return create_access_token(subject=user.id, expires_delta=timedelta(hours=24))


async def _make_carrier(db: AsyncSession, *, name: str = "Test Carrier") -> Client:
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
    """Add legacy UserClientMembership row (needed by ClientDep)."""
    m = UserClientMembership(
        user_id=user.id,
        client_id=carrier.id,
        access_scope="full",
    )
    await m.save(db)


async def _setup_owner(
    db: AsyncSession, *, email: str, carrier: Client
) -> tuple[User, str]:
    """Create a carrier_owner user and return (user, token)."""
    owner = await _make_user(db, email=email)
    await auto_assign_carrier_owner(db, user=owner, carrier=carrier)
    await _give_membership(db, owner, carrier)
    await db.commit()
    return owner, _token_for(owner)


async def _setup_member_with_role(
    db: AsyncSession,
    *,
    email: str,
    carrier: Client,
    role_name: str,
    actor: User,
) -> tuple[User, str]:
    """Create a user, give membership, assign carrier role, return (user, token)."""
    member = await _make_user(db, email=email)
    await _give_membership(db, member, carrier)
    await assign_carrier_role(
        db,
        user=member,
        carrier_id=carrier.id,
        role_name=role_name,
        actor=actor,
    )
    await db.commit()
    return member, _token_for(member)


# ---------------------------------------------------------------------------
# Class: GET /carriers/{id}/roles
# ---------------------------------------------------------------------------


class TestListRoles:
    """GET /{carrier_id}/roles — gate: users.view."""

    @pytest.mark.asyncio
    async def test_owner_can_list_roles_returns_200(
        self,
        client: AsyncClient,
        db: AsyncSession,
    ):
        """carrier_owner gets 200 with built-in roles present."""
        carrier = await _make_carrier(db, name="List Roles Carrier")
        owner, token = await _setup_owner(
            db, email="lr_owner@example.com", carrier=carrier
        )

        resp = await client.get(
            f"/api/v1/carriers/{carrier.id}/roles",
            headers={"Authorization": f"Bearer {token}"},
        )
        assert resp.status_code == 200
        data = resp.json()
        assert isinstance(data, list)
        names = [r["name"] for r in data]
        # Built-in roles must appear
        assert "carrier_owner" in names
        assert "viewer" in names
        # All built-in roles must be is_system=True
        for r in data:
            if r["name"] in (
                "carrier_owner",
                "carrier_admin",
                "recruiter",
                "driver_ops",
                "fleet_manager",
                "viewer",
                "billing_manager",
            ):
                assert r["is_system"] is True

    @pytest.mark.asyncio
    async def test_viewer_can_list_roles_returns_200(
        self,
        client: AsyncClient,
        db: AsyncSession,
    ):
        """viewer has users.view → GET /roles returns 200."""
        carrier = await _make_carrier(db, name="Viewer List Roles Carrier")
        owner, _owner_token = await _setup_owner(
            db, email="lr_viewowner@example.com", carrier=carrier
        )
        _viewer, viewer_token = await _setup_member_with_role(
            db,
            email="lr_viewer@example.com",
            carrier=carrier,
            role_name="viewer",
            actor=owner,
        )

        resp = await client.get(
            f"/api/v1/carriers/{carrier.id}/roles",
            headers={"Authorization": f"Bearer {viewer_token}"},
        )
        assert resp.status_code == 200

    @pytest.mark.asyncio
    async def test_recruiter_cannot_list_roles_returns_403(
        self,
        client: AsyncClient,
        db: AsyncSession,
    ):
        """recruiter lacks users.view → GET /roles returns 403."""
        carrier = await _make_carrier(db, name="Recruiter List Roles Carrier")
        owner, _owner_token = await _setup_owner(
            db, email="lr_recowner@example.com", carrier=carrier
        )
        _recruiter, recruiter_token = await _setup_member_with_role(
            db,
            email="lr_recruiter@example.com",
            carrier=carrier,
            role_name="recruiter",
            actor=owner,
        )

        resp = await client.get(
            f"/api/v1/carriers/{carrier.id}/roles",
            headers={"Authorization": f"Bearer {recruiter_token}"},
        )
        assert resp.status_code == 403

    @pytest.mark.asyncio
    async def test_custom_role_appears_in_list(
        self,
        client: AsyncClient,
        db: AsyncSession,
    ):
        """After creating a custom role, it appears in GET /roles."""
        carrier = await _make_carrier(db, name="Custom List Carrier")
        owner, token = await _setup_owner(
            db, email="lr_custowner@example.com", carrier=carrier
        )

        # Create a custom role first
        create_resp = await client.post(
            f"/api/v1/carriers/{carrier.id}/roles",
            json={"name": "Dispatcher", "permission_keys": ["drivers.read"]},
            headers={"Authorization": f"Bearer {token}"},
        )
        assert create_resp.status_code == 201

        # List should include it
        list_resp = await client.get(
            f"/api/v1/carriers/{carrier.id}/roles",
            headers={"Authorization": f"Bearer {token}"},
        )
        assert list_resp.status_code == 200
        names = [r["name"] for r in list_resp.json()]
        assert "Dispatcher" in names


# ---------------------------------------------------------------------------
# Class: GET /carriers/{id}/permissions-catalog
# ---------------------------------------------------------------------------


class TestPermissionsCatalog:
    """GET /{carrier_id}/permissions-catalog — gate: roles.manage."""

    @pytest.mark.asyncio
    async def test_owner_can_get_catalog_returns_200(
        self,
        client: AsyncClient,
        db: AsyncSession,
    ):
        """carrier_owner gets 200 with non-empty catalog."""
        carrier = await _make_carrier(db, name="Catalog Carrier")
        owner, token = await _setup_owner(
            db, email="cat_owner@example.com", carrier=carrier
        )

        resp = await client.get(
            f"/api/v1/carriers/{carrier.id}/permissions-catalog",
            headers={"Authorization": f"Bearer {token}"},
        )
        assert resp.status_code == 200
        data = resp.json()
        assert len(data) > 0
        # Each entry has key, description, category
        for entry in data:
            assert "key" in entry
            assert "category" in entry
        # Spot-check a known key
        keys = [e["key"] for e in data]
        assert "drivers.read" in keys

    @pytest.mark.asyncio
    async def test_category_derived_from_key_prefix(
        self,
        client: AsyncClient,
        db: AsyncSession,
    ):
        """Category is the prefix before the first dot."""
        carrier = await _make_carrier(db, name="Category Carrier")
        owner, token = await _setup_owner(
            db, email="cat2_owner@example.com", carrier=carrier
        )

        resp = await client.get(
            f"/api/v1/carriers/{carrier.id}/permissions-catalog",
            headers={"Authorization": f"Bearer {token}"},
        )
        assert resp.status_code == 200
        by_key = {e["key"]: e for e in resp.json()}

        assert by_key["drivers.read"]["category"] == "drivers"
        assert by_key["vehicles.create"]["category"] == "vehicles"
        assert by_key["roles.manage"]["category"] == "roles"

    @pytest.mark.asyncio
    async def test_viewer_cannot_get_catalog_returns_403(
        self,
        client: AsyncClient,
        db: AsyncSession,
    ):
        """viewer lacks roles.manage → GET /permissions-catalog returns 403."""
        carrier = await _make_carrier(db, name="Catalog Viewer Carrier")
        owner, _owner_token = await _setup_owner(
            db, email="cat_viewowner@example.com", carrier=carrier
        )
        _viewer, viewer_token = await _setup_member_with_role(
            db,
            email="cat_viewer@example.com",
            carrier=carrier,
            role_name="viewer",
            actor=owner,
        )

        resp = await client.get(
            f"/api/v1/carriers/{carrier.id}/permissions-catalog",
            headers={"Authorization": f"Bearer {viewer_token}"},
        )
        assert resp.status_code == 403


# ---------------------------------------------------------------------------
# Class: POST /carriers/{id}/roles — create custom role
# ---------------------------------------------------------------------------


class TestCreateCustomRole:
    """POST /{carrier_id}/roles — gate: roles.manage."""

    @pytest.mark.asyncio
    async def test_owner_can_create_custom_role_returns_201(
        self,
        client: AsyncClient,
        db: AsyncSession,
    ):
        """carrier_owner creates a custom role, gets 201 with correct fields."""
        carrier = await _make_carrier(db, name="Create Role Carrier")
        owner, token = await _setup_owner(
            db, email="cr_owner@example.com", carrier=carrier
        )

        resp = await client.post(
            f"/api/v1/carriers/{carrier.id}/roles",
            json={
                "name": "Safety Lead",
                "description": "Manages safety compliance",
                "permission_keys": ["drivers.read", "compliance.view"],
            },
            headers={"Authorization": f"Bearer {token}"},
        )
        assert resp.status_code == 201
        data = resp.json()
        assert data["name"] == "Safety Lead"
        assert data["description"] == "Manages safety compliance"
        assert data["is_system"] is False
        assert data["carrier_id"] == carrier.id
        assert "id" in data
        # permissions list should include the requested keys (possibly with aliases)
        assert "drivers.read" in data["permissions"]
        assert "compliance.view" in data["permissions"]

    @pytest.mark.asyncio
    async def test_carrier_admin_can_create_custom_role_returns_201(
        self,
        client: AsyncClient,
        db: AsyncSession,
    ):
        """carrier_admin has roles.manage → can create custom role."""
        carrier = await _make_carrier(db, name="CA Create Role Carrier")
        owner, _owner_token = await _setup_owner(
            db, email="cr_caowner@example.com", carrier=carrier
        )
        ca, ca_token = await _setup_member_with_role(
            db,
            email="cr_ca@example.com",
            carrier=carrier,
            role_name="carrier_admin",
            actor=owner,
        )

        resp = await client.post(
            f"/api/v1/carriers/{carrier.id}/roles",
            json={"name": "Dispatcher", "permission_keys": ["drivers.read"]},
            headers={"Authorization": f"Bearer {ca_token}"},
        )
        assert resp.status_code == 201

    @pytest.mark.asyncio
    async def test_viewer_cannot_create_custom_role_returns_403(
        self,
        client: AsyncClient,
        db: AsyncSession,
    ):
        """viewer lacks roles.manage → POST /roles returns 403."""
        carrier = await _make_carrier(db, name="Viewer Create Role Carrier")
        owner, _owner_token = await _setup_owner(
            db, email="cr_viewowner@example.com", carrier=carrier
        )
        _viewer, viewer_token = await _setup_member_with_role(
            db,
            email="cr_viewer@example.com",
            carrier=carrier,
            role_name="viewer",
            actor=owner,
        )

        resp = await client.post(
            f"/api/v1/carriers/{carrier.id}/roles",
            json={"name": "My Role", "permission_keys": ["drivers.read"]},
            headers={"Authorization": f"Bearer {viewer_token}"},
        )
        assert resp.status_code == 403

    @pytest.mark.asyncio
    async def test_recruiter_cannot_create_custom_role_returns_403(
        self,
        client: AsyncClient,
        db: AsyncSession,
    ):
        """recruiter lacks roles.manage → POST /roles returns 403."""
        carrier = await _make_carrier(db, name="Recruiter Create Role Carrier")
        owner, _owner_token = await _setup_owner(
            db, email="cr_recowner@example.com", carrier=carrier
        )
        _rec, rec_token = await _setup_member_with_role(
            db,
            email="cr_recruiter@example.com",
            carrier=carrier,
            role_name="recruiter",
            actor=owner,
        )

        resp = await client.post(
            f"/api/v1/carriers/{carrier.id}/roles",
            json={"name": "My Role", "permission_keys": ["drivers.read"]},
            headers={"Authorization": f"Bearer {rec_token}"},
        )
        assert resp.status_code == 403

    @pytest.mark.asyncio
    async def test_create_role_name_collides_with_builtin_returns_409(
        self,
        client: AsyncClient,
        db: AsyncSession,
    ):
        """Name collision with built-in role returns 409 Conflict."""
        carrier = await _make_carrier(db, name="Builtin Collision Carrier")
        owner, token = await _setup_owner(
            db, email="cr_colowner@example.com", carrier=carrier
        )

        resp = await client.post(
            f"/api/v1/carriers/{carrier.id}/roles",
            json={"name": "carrier_owner", "permission_keys": ["drivers.read"]},
            headers={"Authorization": f"Bearer {token}"},
        )
        assert resp.status_code == 409

    @pytest.mark.asyncio
    async def test_create_role_duplicate_name_returns_409(
        self,
        client: AsyncClient,
        db: AsyncSession,
    ):
        """Creating a second custom role with the same name returns 409."""
        carrier = await _make_carrier(db, name="Dup Name Carrier")
        owner, token = await _setup_owner(
            db, email="cr_dupowner@example.com", carrier=carrier
        )

        # First creation succeeds
        resp1 = await client.post(
            f"/api/v1/carriers/{carrier.id}/roles",
            json={"name": "UniqueRole", "permission_keys": ["drivers.read"]},
            headers={"Authorization": f"Bearer {token}"},
        )
        assert resp1.status_code == 201

        # Second creation with same name returns 409
        resp2 = await client.post(
            f"/api/v1/carriers/{carrier.id}/roles",
            json={"name": "UniqueRole", "permission_keys": ["vehicles.read"]},
            headers={"Authorization": f"Bearer {token}"},
        )
        assert resp2.status_code == 409

    @pytest.mark.asyncio
    async def test_create_role_unknown_permission_key_returns_422(
        self,
        client: AsyncClient,
        db: AsyncSession,
    ):
        """Unknown permission key returns 422 Unprocessable Entity."""
        carrier = await _make_carrier(db, name="Bad Key Carrier")
        owner, token = await _setup_owner(
            db, email="cr_badowner@example.com", carrier=carrier
        )

        resp = await client.post(
            f"/api/v1/carriers/{carrier.id}/roles",
            json={
                "name": "Bad Role",
                "permission_keys": ["totally.bogus.permission.key"],
            },
            headers={"Authorization": f"Bearer {token}"},
        )
        assert resp.status_code == 422

    @pytest.mark.asyncio
    async def test_create_role_blank_name_returns_422(
        self,
        client: AsyncClient,
        db: AsyncSession,
    ):
        """Blank or whitespace-only name returns 422 Unprocessable Entity."""
        carrier = await _make_carrier(db, name="Blank Name Carrier")
        owner, token = await _setup_owner(
            db, email="cr_blankowner@example.com", carrier=carrier
        )

        for bad_name in ("", "   ", "\t\n"):
            resp = await client.post(
                f"/api/v1/carriers/{carrier.id}/roles",
                json={"name": bad_name, "permission_keys": ["drivers.read"]},
                headers={"Authorization": f"Bearer {token}"},
            )
            assert resp.status_code == 422, f"expected 422 for name={bad_name!r}"

    @pytest.mark.asyncio
    async def test_create_role_name_exceeds_50_chars_returns_422(
        self,
        client: AsyncClient,
        db: AsyncSession,
    ):
        """Name longer than 50 characters returns 422 Unprocessable Entity."""
        carrier = await _make_carrier(db, name="Long Name Carrier")
        owner, token = await _setup_owner(
            db, email="cr_longowner@example.com", carrier=carrier
        )

        long_name = "A" * 51
        resp = await client.post(
            f"/api/v1/carriers/{carrier.id}/roles",
            json={"name": long_name, "permission_keys": ["drivers.read"]},
            headers={"Authorization": f"Bearer {token}"},
        )
        assert resp.status_code == 422


# ---------------------------------------------------------------------------
# Class: PUT /carriers/{id}/roles/{role_id} — update custom role
# ---------------------------------------------------------------------------


class TestUpdateCustomRole:
    """PUT /{carrier_id}/roles/{role_id} — gate: roles.manage."""

    @pytest.mark.asyncio
    async def test_owner_can_update_custom_role_returns_200(
        self,
        client: AsyncClient,
        db: AsyncSession,
    ):
        """carrier_owner updates description and permissions of custom role."""
        carrier = await _make_carrier(db, name="Update Role Carrier")
        owner, token = await _setup_owner(
            db, email="ur_owner@example.com", carrier=carrier
        )

        # Create the role first
        create_resp = await client.post(
            f"/api/v1/carriers/{carrier.id}/roles",
            json={
                "name": "UpdateTarget",
                "description": "Original desc",
                "permission_keys": ["drivers.read"],
            },
            headers={"Authorization": f"Bearer {token}"},
        )
        assert create_resp.status_code == 201
        role_id = create_resp.json()["id"]

        # Update it
        update_resp = await client.put(
            f"/api/v1/carriers/{carrier.id}/roles/{role_id}",
            json={
                "description": "Updated desc",
                "permission_keys": ["vehicles.read", "fleet.view"],
            },
            headers={"Authorization": f"Bearer {token}"},
        )
        assert update_resp.status_code == 200
        data = update_resp.json()
        assert data["description"] == "Updated desc"
        assert "vehicles.read" in data["permissions"]
        assert "fleet.view" in data["permissions"]

    @pytest.mark.asyncio
    async def test_viewer_cannot_update_custom_role_returns_403(
        self,
        client: AsyncClient,
        db: AsyncSession,
    ):
        """viewer lacks roles.manage → PUT /roles/{id} returns 403."""
        carrier = await _make_carrier(db, name="Update Role Viewer Carrier")
        owner, owner_token = await _setup_owner(
            db, email="ur_viewowner@example.com", carrier=carrier
        )
        _viewer, viewer_token = await _setup_member_with_role(
            db,
            email="ur_viewer@example.com",
            carrier=carrier,
            role_name="viewer",
            actor=owner,
        )

        # Owner creates the role
        create_resp = await client.post(
            f"/api/v1/carriers/{carrier.id}/roles",
            json={"name": "ViewerCannotEdit", "permission_keys": ["drivers.read"]},
            headers={"Authorization": f"Bearer {owner_token}"},
        )
        assert create_resp.status_code == 201
        role_id = create_resp.json()["id"]

        # Viewer tries to update
        resp = await client.put(
            f"/api/v1/carriers/{carrier.id}/roles/{role_id}",
            json={"permission_keys": ["vehicles.read"]},
            headers={"Authorization": f"Bearer {viewer_token}"},
        )
        assert resp.status_code == 403

    @pytest.mark.asyncio
    async def test_update_builtin_role_returns_403(
        self,
        client: AsyncClient,
        db: AsyncSession,
    ):
        """Attempting to update a built-in role returns 403."""
        carrier = await _make_carrier(db, name="Update Builtin Carrier")
        owner, token = await _setup_owner(
            db, email="ur_builtinowner@example.com", carrier=carrier
        )

        # Get the built-in viewer role id from list
        list_resp = await client.get(
            f"/api/v1/carriers/{carrier.id}/roles",
            headers={"Authorization": f"Bearer {token}"},
        )
        assert list_resp.status_code == 200
        viewer_role = next(r for r in list_resp.json() if r["name"] == "viewer")
        viewer_id = viewer_role["id"]

        resp = await client.put(
            f"/api/v1/carriers/{carrier.id}/roles/{viewer_id}",
            json={"permission_keys": ["drivers.read"]},
            headers={"Authorization": f"Bearer {token}"},
        )
        assert resp.status_code == 403

    @pytest.mark.asyncio
    async def test_update_nonexistent_role_returns_404(
        self,
        client: AsyncClient,
        db: AsyncSession,
    ):
        """Updating a non-existent role id returns 404."""
        carrier = await _make_carrier(db, name="Update 404 Carrier")
        owner, token = await _setup_owner(
            db, email="ur_404owner@example.com", carrier=carrier
        )

        resp = await client.put(
            f"/api/v1/carriers/{carrier.id}/roles/9999999",
            json={"permission_keys": ["drivers.read"]},
            headers={"Authorization": f"Bearer {token}"},
        )
        assert resp.status_code == 404


# ---------------------------------------------------------------------------
# Class: DELETE /carriers/{id}/roles/{role_id} — delete custom role
# ---------------------------------------------------------------------------


class TestDeleteCustomRole:
    """DELETE /{carrier_id}/roles/{role_id} — gate: roles.manage."""

    @pytest.mark.asyncio
    async def test_owner_can_delete_custom_role_returns_204(
        self,
        client: AsyncClient,
        db: AsyncSession,
    ):
        """carrier_owner deletes a custom role with no assignments, gets 204."""
        carrier = await _make_carrier(db, name="Delete Role Carrier")
        owner, token = await _setup_owner(
            db, email="dr_owner@example.com", carrier=carrier
        )

        # Create the role
        create_resp = await client.post(
            f"/api/v1/carriers/{carrier.id}/roles",
            json={"name": "ToDelete", "permission_keys": ["drivers.read"]},
            headers={"Authorization": f"Bearer {token}"},
        )
        assert create_resp.status_code == 201
        role_id = create_resp.json()["id"]

        # Delete it
        del_resp = await client.delete(
            f"/api/v1/carriers/{carrier.id}/roles/{role_id}",
            headers={"Authorization": f"Bearer {token}"},
        )
        assert del_resp.status_code == 204

        # Should no longer appear in list
        list_resp = await client.get(
            f"/api/v1/carriers/{carrier.id}/roles",
            headers={"Authorization": f"Bearer {token}"},
        )
        assert list_resp.status_code == 200
        names = [r["name"] for r in list_resp.json()]
        assert "ToDelete" not in names

    @pytest.mark.asyncio
    async def test_viewer_cannot_delete_custom_role_returns_403(
        self,
        client: AsyncClient,
        db: AsyncSession,
    ):
        """viewer lacks roles.manage → DELETE /roles/{id} returns 403."""
        carrier = await _make_carrier(db, name="Delete Viewer Carrier")
        owner, owner_token = await _setup_owner(
            db, email="dr_viewowner@example.com", carrier=carrier
        )
        _viewer, viewer_token = await _setup_member_with_role(
            db,
            email="dr_viewer@example.com",
            carrier=carrier,
            role_name="viewer",
            actor=owner,
        )

        # Owner creates the role
        create_resp = await client.post(
            f"/api/v1/carriers/{carrier.id}/roles",
            json={"name": "ViewerCannotDelete", "permission_keys": ["drivers.read"]},
            headers={"Authorization": f"Bearer {owner_token}"},
        )
        assert create_resp.status_code == 201
        role_id = create_resp.json()["id"]

        resp = await client.delete(
            f"/api/v1/carriers/{carrier.id}/roles/{role_id}",
            headers={"Authorization": f"Bearer {viewer_token}"},
        )
        assert resp.status_code == 403

    @pytest.mark.asyncio
    async def test_delete_builtin_role_returns_403(
        self,
        client: AsyncClient,
        db: AsyncSession,
    ):
        """Attempting to delete a built-in role returns 403."""
        carrier = await _make_carrier(db, name="Delete Builtin Carrier")
        owner, token = await _setup_owner(
            db, email="dr_builtinowner@example.com", carrier=carrier
        )

        # Get the built-in viewer role id
        list_resp = await client.get(
            f"/api/v1/carriers/{carrier.id}/roles",
            headers={"Authorization": f"Bearer {token}"},
        )
        assert list_resp.status_code == 200
        viewer_role = next(r for r in list_resp.json() if r["name"] == "viewer")
        viewer_id = viewer_role["id"]

        resp = await client.delete(
            f"/api/v1/carriers/{carrier.id}/roles/{viewer_id}",
            headers={"Authorization": f"Bearer {token}"},
        )
        assert resp.status_code == 403

    @pytest.mark.asyncio
    async def test_delete_role_with_active_assignment_returns_409(
        self,
        client: AsyncClient,
        db: AsyncSession,
    ):
        """Deleting a custom role with active member assignments returns 409."""
        carrier = await _make_carrier(db, name="Delete InUse Carrier")
        owner, token = await _setup_owner(
            db, email="dr_inuseowner@example.com", carrier=carrier
        )

        # Create the custom role
        create_resp = await client.post(
            f"/api/v1/carriers/{carrier.id}/roles",
            json={"name": "InUseRole", "permission_keys": ["drivers.read"]},
            headers={"Authorization": f"Bearer {token}"},
        )
        assert create_resp.status_code == 201
        role_id = create_resp.json()["id"]
        role_name = create_resp.json()["name"]

        # Assign the custom role to a member via existing assign endpoint
        member = await _make_user(db, email="dr_member@example.com")
        await _give_membership(db, member, carrier)
        await db.commit()

        assign_resp = await client.post(
            f"/api/v1/carriers/{carrier.id}/members/{member.id}/roles",
            json={"carrier_role_name": role_name},
            headers={"Authorization": f"Bearer {token}"},
        )
        assert assign_resp.status_code == 200

        # Now try to delete — should 409
        del_resp = await client.delete(
            f"/api/v1/carriers/{carrier.id}/roles/{role_id}",
            headers={"Authorization": f"Bearer {token}"},
        )
        assert del_resp.status_code == 409

    @pytest.mark.asyncio
    async def test_delete_nonexistent_role_returns_404(
        self,
        client: AsyncClient,
        db: AsyncSession,
    ):
        """Deleting a non-existent role returns 404."""
        carrier = await _make_carrier(db, name="Delete 404 Carrier")
        owner, token = await _setup_owner(
            db, email="dr_404owner@example.com", carrier=carrier
        )

        resp = await client.delete(
            f"/api/v1/carriers/{carrier.id}/roles/9999998",
            headers={"Authorization": f"Bearer {token}"},
        )
        assert resp.status_code == 404


# ---------------------------------------------------------------------------
# Class: Custom role assignability (member integration)
# ---------------------------------------------------------------------------


class TestCustomRoleAssignability:
    """Verify custom roles can be assigned to members via existing endpoint."""

    @pytest.mark.asyncio
    async def test_custom_role_assignable_to_member_and_visible(
        self,
        client: AsyncClient,
        db: AsyncSession,
    ):
        """A custom role can be assigned to a member via POST /members/{id}/roles."""
        carrier = await _make_carrier(db, name="Assignable Custom Role Carrier")
        owner, token = await _setup_owner(
            db, email="assign_owner@example.com", carrier=carrier
        )

        # Create a custom role
        create_resp = await client.post(
            f"/api/v1/carriers/{carrier.id}/roles",
            json={
                "name": "FleetCoordinator",
                "permission_keys": ["fleet.view", "drivers.read"],
            },
            headers={"Authorization": f"Bearer {token}"},
        )
        assert create_resp.status_code == 201
        role_name = create_resp.json()["name"]

        # Create a member
        member = await _make_user(db, email="assign_member@example.com")
        await _give_membership(db, member, carrier)
        await db.commit()

        # Assign the custom role via the standard member-roles endpoint
        assign_resp = await client.post(
            f"/api/v1/carriers/{carrier.id}/members/{member.id}/roles",
            json={"carrier_role_name": role_name},
            headers={"Authorization": f"Bearer {token}"},
        )
        assert assign_resp.status_code == 200
        data = assign_resp.json()
        assert role_name in data["roles"]


# ---------------------------------------------------------------------------
# Class: Cross-tenant isolation
# ---------------------------------------------------------------------------


class TestCrossTenantRoleIsolation:
    """Carrier B's owner cannot access or modify carrier A's custom roles."""

    @pytest.mark.asyncio
    async def test_carrier_b_owner_cannot_edit_carrier_a_custom_role(
        self,
        client: AsyncClient,
        db: AsyncSession,
    ):
        """Owner of carrier B trying to PUT carrier A's role gets 403 or 404."""
        carrier_a = await _make_carrier(db, name="Cross Tenant A")
        carrier_b = await _make_carrier(db, name="Cross Tenant B")

        owner_a, token_a = await _setup_owner(
            db, email="ct_ownera@example.com", carrier=carrier_a
        )
        _owner_b, token_b = await _setup_owner(
            db, email="ct_ownerb@example.com", carrier=carrier_b
        )

        # carrier A's owner creates a custom role
        create_resp = await client.post(
            f"/api/v1/carriers/{carrier_a.id}/roles",
            json={"name": "CarrierARole", "permission_keys": ["drivers.read"]},
            headers={"Authorization": f"Bearer {token_a}"},
        )
        assert create_resp.status_code == 201
        role_id = create_resp.json()["id"]

        # carrier B's owner tries to update carrier A's role — should fail
        resp = await client.put(
            f"/api/v1/carriers/{carrier_a.id}/roles/{role_id}",
            json={"permission_keys": ["vehicles.read"]},
            headers={"Authorization": f"Bearer {token_b}"},
        )
        # 403 (no carrier permission for A) or 404 (carrier not found for B)
        assert resp.status_code in (403, 404)

    @pytest.mark.asyncio
    async def test_carrier_b_owner_cannot_delete_carrier_a_custom_role(
        self,
        client: AsyncClient,
        db: AsyncSession,
    ):
        """Owner of carrier B cannot delete carrier A's custom role."""
        carrier_a = await _make_carrier(db, name="Cross Tenant Del A")
        carrier_b = await _make_carrier(db, name="Cross Tenant Del B")

        owner_a, token_a = await _setup_owner(
            db, email="ctd_ownera@example.com", carrier=carrier_a
        )
        _owner_b, token_b = await _setup_owner(
            db, email="ctd_ownerb@example.com", carrier=carrier_b
        )

        # carrier A's owner creates a custom role
        create_resp = await client.post(
            f"/api/v1/carriers/{carrier_a.id}/roles",
            json={"name": "CarrierADelRole", "permission_keys": ["drivers.read"]},
            headers={"Authorization": f"Bearer {token_a}"},
        )
        assert create_resp.status_code == 201
        role_id = create_resp.json()["id"]

        # carrier B's owner tries to delete carrier A's role — should fail
        resp = await client.delete(
            f"/api/v1/carriers/{carrier_a.id}/roles/{role_id}",
            headers={"Authorization": f"Bearer {token_b}"},
        )
        assert resp.status_code in (403, 404)

    @pytest.mark.asyncio
    async def test_carrier_b_role_id_not_editable_via_carrier_a_url(
        self,
        client: AsyncClient,
        db: AsyncSession,
    ):
        """Using carrier A's URL with carrier B's role_id returns 403 or 404."""
        carrier_a = await _make_carrier(db, name="Cross URL A")
        carrier_b = await _make_carrier(db, name="Cross URL B")

        owner_a, token_a = await _setup_owner(
            db, email="cu_ownera@example.com", carrier=carrier_a
        )
        owner_b, token_b = await _setup_owner(
            db, email="cu_ownerb@example.com", carrier=carrier_b
        )

        # Create a role in carrier B
        create_b = await client.post(
            f"/api/v1/carriers/{carrier_b.id}/roles",
            json={"name": "BOnlyRole", "permission_keys": ["drivers.read"]},
            headers={"Authorization": f"Bearer {token_b}"},
        )
        assert create_b.status_code == 201
        role_b_id = create_b.json()["id"]

        # carrier A's owner tries to PUT using carrier A's URL but carrier B's role_id
        resp = await client.put(
            f"/api/v1/carriers/{carrier_a.id}/roles/{role_b_id}",
            json={"permission_keys": ["vehicles.read"]},
            headers={"Authorization": f"Bearer {token_a}"},
        )
        # Service raises PermissionDenied (cross-carrier) → 403, or RoleNotFound → 404
        assert resp.status_code in (403, 404)


class TestCustomRolesCannotExceedTheActor:
    """roles.manage plus members.assign_role let a carrier_admin write a role
    with keys their own role withholds and take it themselves (ENG-993)."""

    @pytest.mark.asyncio
    @pytest.mark.parametrize(
        ("actor_role", "keys", "expected"),
        [
            ("carrier_admin", ["billing.view"], 403),
            ("carrier_admin", ["drivers.view", "members.remove"], 403),
            ("carrier_admin", ["drivers.view"], 201),
            ("carrier_owner", ["billing.view", "members.remove"], 201),
        ],
    )
    async def test_create_refuses_keys_the_actor_lacks(
        self,
        client: AsyncClient,
        db: AsyncSession,
        actor_role: str,
        keys: list[str],
        expected: int,
    ):
        carrier = await _make_carrier(db, name="Escalation Carrier")
        owner, token = await _setup_owner(
            db, email=f"esc-owner-{actor_role}-{len(keys)}@example.com", carrier=carrier
        )
        if actor_role == "carrier_admin":
            _, token = await _setup_member_with_role(
                db,
                email=f"esc-admin-{len(keys)}-{keys[0]}@example.com",
                carrier=carrier,
                role_name="carrier_admin",
                actor=owner,
            )

        resp = await client.post(
            f"/api/v1/carriers/{carrier.id}/roles",
            json={"name": f"Ops {expected} {len(keys)}", "permission_keys": keys},
            headers={"Authorization": f"Bearer {token}"},
        )

        assert resp.status_code == expected, resp.text
        if expected == 403:
            assert "billing.view" in resp.text or "members.remove" in resp.text

    @pytest.mark.asyncio
    async def test_update_refuses_keys_the_actor_lacks(
        self, client: AsyncClient, db: AsyncSession
    ):
        carrier = await _make_carrier(db, name="Escalation Update Carrier")
        owner, _ = await _setup_owner(
            db, email="esc-up-owner@example.com", carrier=carrier
        )
        _, admin_token = await _setup_member_with_role(
            db,
            email="esc-up-admin@example.com",
            carrier=carrier,
            role_name="carrier_admin",
            actor=owner,
        )
        created = await client.post(
            f"/api/v1/carriers/{carrier.id}/roles",
            json={"name": "Dispatch", "permission_keys": ["drivers.view"]},
            headers={"Authorization": f"Bearer {admin_token}"},
        )
        assert created.status_code == 201, created.text

        resp = await client.put(
            f"/api/v1/carriers/{carrier.id}/roles/{created.json()['id']}",
            json={"permission_keys": ["drivers.view", "usage.view"]},
            headers={"Authorization": f"Bearer {admin_token}"},
        )

        assert resp.status_code == 403, resp.text
        assert "usage.view" in resp.json()["detail"]

    async def _owner_made_role_edited_by_admin(
        self, client: AsyncClient, db: AsyncSession, tag: str, keys: list[str]
    ):
        carrier = await _make_carrier(db, name=f"Delta Carrier {tag}")
        owner, owner_token = await _setup_owner(
            db, email=f"delta-owner-{tag}@example.com", carrier=carrier
        )
        _, admin_token = await _setup_member_with_role(
            db,
            email=f"delta-admin-{tag}@example.com",
            carrier=carrier,
            role_name="carrier_admin",
            actor=owner,
        )
        created = await client.post(
            f"/api/v1/carriers/{carrier.id}/roles",
            json={"name": f"Owner made {tag}", "permission_keys": keys},
            headers={"Authorization": f"Bearer {owner_token}"},
        )
        assert created.status_code == 201, created.text
        url = f"/api/v1/carriers/{carrier.id}/roles/{created.json()['id']}"
        return url, {"Authorization": f"Bearer {admin_token}"}

    @pytest.mark.asyncio
    async def test_update_keeps_keys_the_role_already_holds(
        self, client: AsyncClient, db: AsyncSession
    ):
        """A carrier_admin may edit the description of an owner-made role that
        carries a key they lack: the key is not being added."""
        keys = ["drivers.view", "billing.view"]
        url, headers = await self._owner_made_role_edited_by_admin(
            client, db, "keep", keys
        )

        resp = await client.put(
            url,
            json={"description": "Now described", "permission_keys": keys},
            headers=headers,
        )

        assert resp.status_code == 200, resp.text
        assert sorted(resp.json()["permissions"]) == sorted(keys)

    @pytest.mark.asyncio
    async def test_update_may_drop_a_key_the_actor_lacks(
        self, client: AsyncClient, db: AsyncSession
    ):
        url, headers = await self._owner_made_role_edited_by_admin(
            client, db, "drop", ["drivers.view", "billing.view"]
        )

        resp = await client.put(
            url, json={"permission_keys": ["drivers.view"]}, headers=headers
        )

        assert resp.status_code == 200, resp.text
        assert resp.json()["permissions"] == ["drivers.view"]

    @pytest.mark.asyncio
    async def test_update_names_only_the_keys_being_added(
        self, client: AsyncClient, db: AsyncSession
    ):
        """Keeping billing.view is fine; adding usage.view is not, and the
        refusal names only the one added."""
        url, headers = await self._owner_made_role_edited_by_admin(
            client, db, "add", ["drivers.view", "billing.view"]
        )

        resp = await client.put(
            url,
            json={"permission_keys": ["drivers.view", "billing.view", "usage.view"]},
            headers=headers,
        )

        assert resp.status_code == 403, resp.text
        detail = resp.json()["detail"]
        assert "usage.view" in detail
        assert "billing.view" not in detail
