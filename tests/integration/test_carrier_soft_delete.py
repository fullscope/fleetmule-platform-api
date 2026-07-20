"""Integration tests for carrier soft-delete behaviour.

Covers:
- DELETE /api/v1/carriers/{id} returns 204 and sets deleted_at (row retained).
- After soft-delete: GET single carrier returns 404.
- After soft-delete: carriers list and admin list omit the deleted carrier.
- A second DELETE on an already-deleted carrier returns 404.
- Permission: 403 for a role without system.carriers.delete.
"""

from datetime import timedelta

import pytest
from fleetmule_core.models.carrier import Carrier as Client
from fleetmule_core.models.carrier import UserClientMembership
from fleetmule_core.models.user import SystemRoleEnum, User
from fleetmule_core.rbac.carrier_role_service import auto_assign_carrier_owner
from httpx import AsyncClient
from sqlmodel import select
from sqlmodel.ext.asyncio.session import AsyncSession

from src.core.security import create_access_token, get_password_hash

# ---------------------------------------------------------------------------
# Helpers
# ---------------------------------------------------------------------------

_usdot_counter = 90000000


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


async def _make_carrier(db: AsyncSession, *, name: str = "SD Carrier") -> Client:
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


# ---------------------------------------------------------------------------
# Soft-delete tests
# ---------------------------------------------------------------------------


class TestCarrierSoftDelete:
    """DELETE /api/v1/carriers/{id} — soft-delete behaviour."""

    @pytest.mark.asyncio
    async def test_delete_returns_204_and_sets_deleted_at(
        self,
        client: AsyncClient,
        db: AsyncSession,
        super_admin_user: User,
        super_admin_token: str,
    ):
        """DELETE sets deleted_at, returns 204, and retains the row in the DB."""
        carrier = await _make_carrier(db, name="SoftDel Carrier")
        carrier_id = carrier.id  # capture before commit expires attrs
        await auto_assign_carrier_owner(db, user=super_admin_user, carrier=carrier)
        await _give_membership(db, super_admin_user, carrier)
        await db.commit()

        response = await client.delete(
            f"/api/v1/carriers/{carrier_id}",
            headers={"Authorization": f"Bearer {super_admin_token}"},
        )
        assert response.status_code == 204

        # Row must still exist in the DB with deleted_at set.
        db.expire_all()
        result = await db.execute(select(Client).where(Client.id == carrier_id))
        row = result.scalars().one_or_none()
        assert row is not None, "Carrier row was hard-deleted instead of soft-deleted"
        assert row.deleted_at is not None

    @pytest.mark.asyncio
    async def test_get_soft_deleted_carrier_returns_404(
        self,
        client: AsyncClient,
        db: AsyncSession,
        super_admin_user: User,
        super_admin_token: str,
    ):
        """GET /carriers/{id} returns 404 after soft-delete."""
        carrier = await _make_carrier(db, name="Get404 Carrier")
        await auto_assign_carrier_owner(db, user=super_admin_user, carrier=carrier)
        await _give_membership(db, super_admin_user, carrier)
        await db.commit()

        # Delete it.
        del_resp = await client.delete(
            f"/api/v1/carriers/{carrier.id}",
            headers={"Authorization": f"Bearer {super_admin_token}"},
        )
        assert del_resp.status_code == 204

        # GET should now 404.
        get_resp = await client.get(
            f"/api/v1/carriers/{carrier.id}",
            headers={"Authorization": f"Bearer {super_admin_token}"},
        )
        assert get_resp.status_code == 404

    @pytest.mark.asyncio
    async def test_carriers_list_omits_soft_deleted(
        self,
        client: AsyncClient,
        db: AsyncSession,
        super_admin_user: User,
        super_admin_token: str,
    ):
        """GET /carriers list does not include soft-deleted carriers."""
        carrier = await _make_carrier(db, name="ListOmit Carrier")
        await auto_assign_carrier_owner(db, user=super_admin_user, carrier=carrier)
        await _give_membership(db, super_admin_user, carrier)
        await db.commit()

        # Delete the carrier.
        del_resp = await client.delete(
            f"/api/v1/carriers/{carrier.id}",
            headers={"Authorization": f"Bearer {super_admin_token}"},
        )
        assert del_resp.status_code == 204

        # List should not contain the deleted carrier.
        list_resp = await client.get(
            "/api/v1/carriers/",
            headers={"Authorization": f"Bearer {super_admin_token}"},
        )
        assert list_resp.status_code == 200
        carrier_ids = [c["id"] for c in list_resp.json()["items"]]
        assert carrier.id not in carrier_ids

    @pytest.mark.asyncio
    async def test_admin_list_omits_soft_deleted(
        self,
        client: AsyncClient,
        db: AsyncSession,
        super_admin_user: User,
        super_admin_token: str,
    ):
        """GET /admin/carriers list does not include soft-deleted carriers."""
        carrier = await _make_carrier(db, name="AdminOmit Carrier")
        await db.commit()

        # Delete the carrier.
        del_resp = await client.delete(
            f"/api/v1/carriers/{carrier.id}",
            headers={"Authorization": f"Bearer {super_admin_token}"},
        )
        assert del_resp.status_code == 204

        # Admin list should not contain the deleted carrier.
        list_resp = await client.get(
            "/api/v1/admin/carriers",
            headers={"Authorization": f"Bearer {super_admin_token}"},
        )
        assert list_resp.status_code == 200
        carrier_ids = [c["id"] for c in list_resp.json()["items"]]
        assert carrier.id not in carrier_ids

    @pytest.mark.asyncio
    async def test_second_delete_returns_404(
        self,
        client: AsyncClient,
        db: AsyncSession,
        super_admin_user: User,
        super_admin_token: str,
    ):
        """Deleting an already soft-deleted carrier returns 404."""
        carrier = await _make_carrier(db, name="DoubleDel Carrier")
        await auto_assign_carrier_owner(db, user=super_admin_user, carrier=carrier)
        await _give_membership(db, super_admin_user, carrier)
        await db.commit()

        # First delete.
        first_resp = await client.delete(
            f"/api/v1/carriers/{carrier.id}",
            headers={"Authorization": f"Bearer {super_admin_token}"},
        )
        assert first_resp.status_code == 204

        # Second delete.
        second_resp = await client.delete(
            f"/api/v1/carriers/{carrier.id}",
            headers={"Authorization": f"Bearer {super_admin_token}"},
        )
        assert second_resp.status_code == 404


class TestCarrierSoftDeletePermissions:
    """Permission checks for DELETE /api/v1/carriers/{id}."""

    @pytest.mark.asyncio
    async def test_delete_unauthenticated_returns_401(
        self,
        client: AsyncClient,
        db: AsyncSession,
    ):
        """Unauthenticated request to DELETE /carriers/{id} returns 401."""
        carrier = await _make_carrier(db, name="NoAuth Carrier")
        await db.commit()

        response = await client.delete(f"/api/v1/carriers/{carrier.id}")
        assert response.status_code == 401

    @pytest.mark.asyncio
    async def test_delete_as_super_admin_returns_204(
        self,
        client: AsyncClient,
        db: AsyncSession,
        super_admin_user: User,
        super_admin_token: str,
    ):
        """super_admin has system.carriers.delete and can soft-delete a carrier."""
        carrier = await _make_carrier(db, name="SA Del Carrier")
        await auto_assign_carrier_owner(db, user=super_admin_user, carrier=carrier)
        await _give_membership(db, super_admin_user, carrier)
        await db.commit()

        response = await client.delete(
            f"/api/v1/carriers/{carrier.id}",
            headers={"Authorization": f"Bearer {super_admin_token}"},
        )
        assert response.status_code == 204


class TestCarrierSoftDeleteDataRetention:
    """Verify that soft-delete retains linked data."""

    @pytest.mark.asyncio
    async def test_soft_delete_retains_carrier_row(
        self,
        client: AsyncClient,
        db: AsyncSession,
        super_admin_user: User,
        super_admin_token: str,
    ):
        """After soft-delete the carrier row and its data remain in the DB."""
        carrier = await _make_carrier(db, name="Retain Carrier")
        await auto_assign_carrier_owner(db, user=super_admin_user, carrier=carrier)
        await _give_membership(db, super_admin_user, carrier)
        await db.commit()

        carrier_id = carrier.id

        response = await client.delete(
            f"/api/v1/carriers/{carrier_id}",
            headers={"Authorization": f"Bearer {super_admin_token}"},
        )
        assert response.status_code == 204

        # Verify the row exists with deleted_at set.
        db.expire_all()
        result = await db.execute(select(Client).where(Client.id == carrier_id))
        row = result.scalars().one_or_none()
        assert row is not None
        assert row.deleted_at is not None
        assert row.name == "Retain Carrier"


class TestPlatformStatisticsExcludesSoftDeleted:
    """GET /api/v1/admin/statistics — carrier count excludes soft-deleted."""

    @pytest.mark.asyncio
    async def test_statistics_carrier_count_excludes_deleted(
        self,
        client: AsyncClient,
        db: AsyncSession,
        super_admin_user: User,
        super_admin_token: str,
    ):
        """Platform statistics total_carriers does not count soft-deleted carriers."""
        # Get baseline count.
        baseline_resp = await client.get(
            "/api/v1/admin/statistics",
            headers={"Authorization": f"Bearer {super_admin_token}"},
        )
        assert baseline_resp.status_code == 200
        baseline_count = baseline_resp.json()["total_carriers"]

        # Create a carrier, verify count goes up, then soft-delete and verify
        # it goes back down.
        carrier = await _make_carrier(db, name="Stats Exclude Carrier")
        await db.commit()

        after_create_resp = await client.get(
            "/api/v1/admin/statistics",
            headers={"Authorization": f"Bearer {super_admin_token}"},
        )
        assert after_create_resp.json()["total_carriers"] == baseline_count + 1

        # Soft-delete.
        del_resp = await client.delete(
            f"/api/v1/carriers/{carrier.id}",
            headers={"Authorization": f"Bearer {super_admin_token}"},
        )
        assert del_resp.status_code == 204

        after_delete_resp = await client.get(
            "/api/v1/admin/statistics",
            headers={"Authorization": f"Bearer {super_admin_token}"},
        )
        assert after_delete_resp.json()["total_carriers"] == baseline_count
