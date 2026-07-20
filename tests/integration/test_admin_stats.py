"""Integration tests for admin stats endpoints.

Covers:
  GET /api/v1/admin/stats/hierarchy         — full users<->carriers hierarchy
  GET /api/v1/admin/stats/carrier-activity  — slim carrier-activity list

Both endpoints are super_admin-only.
"""

import pytest
from fleetmule_core.models.billing import UserBillingAccount
from fleetmule_core.models.carrier import Carrier as Client
from fleetmule_core.models.driver import Driver, DriverStatus, LifecycleStage, Vehicle
from fleetmule_core.models.user import SystemRoleEnum, User
from httpx import AsyncClient
from sqlalchemy.ext.asyncio import AsyncSession

from src.core.security import get_password_hash
from tests.conftest import give_carrier_access

# ---------------------------------------------------------------------------
# Helpers
# ---------------------------------------------------------------------------


async def _make_user(
    db: AsyncSession,
    email: str,
    role: SystemRoleEnum = SystemRoleEnum.manager,
) -> User:
    user = User(
        email=email,
        first_name="Test",
        last_name="User",
        hashed_password=get_password_hash("password123"),
        role=role,
        is_active=True,
    )
    await user.save(db)
    return user


async def _make_carrier(
    db: AsyncSession, *, usdot: str, name: str = "Test Co"
) -> Client:
    carrier = Client(
        name=name,
        usdot_number=usdot,
        driver_count=0,
        vehicle_count=0,
    )
    await carrier.save(db)
    return carrier


async def _make_driver(db: AsyncSession, client_id: int, **kwargs) -> Driver:
    defaults = {
        "client_id": client_id,
        "first_name": "John",
        "last_name": "Doe",
        "lifecycle_stage": LifecycleStage.active,
        "status": DriverStatus.active,
    }
    defaults.update(kwargs)
    d = Driver(**defaults)
    await d.save(db)
    return d


async def _make_vehicle(db: AsyncSession, client_id: int, **kwargs) -> Vehicle:
    defaults = {
        "client_id": client_id,
        "unit_number": "UNIT-001",
    }
    defaults.update(kwargs)
    v = Vehicle(**defaults)
    await v.save(db)
    return v


async def _make_billing_account(
    db: AsyncSession, user_id: int, balance_cents: int
) -> UserBillingAccount:
    account = UserBillingAccount(user_id=user_id, balance_cents=balance_cents)
    await account.save(db)
    return account


# ---------------------------------------------------------------------------
# Hierarchy endpoint
# ---------------------------------------------------------------------------


class TestAdminHierarchyEndpoint:
    """GET /api/v1/admin/stats/hierarchy"""

    @pytest.mark.asyncio
    async def test_hierarchy_unauthenticated_returns_401(
        self, client: AsyncClient, db: AsyncSession
    ):
        response = await client.get("/api/v1/admin/stats/hierarchy")
        assert response.status_code == 401

    @pytest.mark.asyncio
    async def test_hierarchy_as_regular_user_returns_403(
        self,
        client: AsyncClient,
        db: AsyncSession,
        test_user: User,
        test_token: str,
    ):
        response = await client.get(
            "/api/v1/admin/stats/hierarchy",
            headers={"Authorization": f"Bearer {test_token}"},
        )
        assert response.status_code == 403

    @pytest.mark.asyncio
    async def test_hierarchy_as_admin_returns_403(
        self,
        client: AsyncClient,
        db: AsyncSession,
        admin_user: User,
        admin_token: str,
    ):
        """Non-super-admin admins are also excluded — balance is billing-sensitive."""
        response = await client.get(
            "/api/v1/admin/stats/hierarchy",
            headers={"Authorization": f"Bearer {admin_token}"},
        )
        assert response.status_code == 403

    @pytest.mark.asyncio
    async def test_hierarchy_as_super_admin_returns_200_with_full_graph(
        self,
        client: AsyncClient,
        db: AsyncSession,
        super_admin_user: User,
        super_admin_token: str,
    ):
        owner = await _make_user(db, "owner@example.com")
        carrier = await _make_carrier(db, usdot="HRC00001", name="Hierarchy Co")
        await give_carrier_access(db, owner, carrier)
        await _make_driver(db, carrier.id)
        await _make_vehicle(db, carrier.id)
        await _make_billing_account(db, owner.id, balance_cents=5000)

        response = await client.get(
            "/api/v1/admin/stats/hierarchy",
            headers={"Authorization": f"Bearer {super_admin_token}"},
        )
        assert response.status_code == 200
        data = response.json()

        user_ids = [u["id"] for u in data["users"]]
        assert owner.id in user_ids
        owner_entry = next(u for u in data["users"] if u["id"] == owner.id)
        assert owner_entry["balance_cents"] == 5000

        carrier_ids = [c["id"] for c in data["carriers"]]
        assert carrier.id in carrier_ids
        carrier_entry = next(c for c in data["carriers"] if c["id"] == carrier.id)
        assert carrier_entry["owner_id"] == owner.id
        assert carrier_entry["active_driver_count"] == 1
        assert carrier_entry["active_vehicle_count"] == 1
        assert carrier_entry["member_count"] == 1
        assert carrier_entry["owner_balance_cents"] == 5000

        membership = next(
            (
                m
                for m in data["memberships"]
                if m["user_id"] == owner.id and m["carrier_id"] == carrier.id
            ),
            None,
        )
        assert membership is not None
        assert "carrier_owner" in membership["roles"]

    @pytest.mark.asyncio
    async def test_hierarchy_user_without_billing_account_has_null_balance(
        self,
        client: AsyncClient,
        db: AsyncSession,
        super_admin_user: User,
        super_admin_token: str,
    ):
        plain_user = await _make_user(db, "no_billing@example.com")

        response = await client.get(
            "/api/v1/admin/stats/hierarchy",
            headers={"Authorization": f"Bearer {super_admin_token}"},
        )
        assert response.status_code == 200
        data = response.json()
        entry = next(u for u in data["users"] if u["id"] == plain_user.id)
        assert entry["balance_cents"] is None

    @pytest.mark.asyncio
    async def test_hierarchy_excludes_soft_deleted_carriers(
        self,
        client: AsyncClient,
        db: AsyncSession,
        super_admin_user: User,
        super_admin_token: str,
    ):
        from datetime import UTC, datetime

        carrier = await _make_carrier(db, usdot="HRC00002", name="Deleted Co")
        carrier.deleted_at = datetime.now(UTC)
        await carrier.save(db)

        response = await client.get(
            "/api/v1/admin/stats/hierarchy",
            headers={"Authorization": f"Bearer {super_admin_token}"},
        )
        assert response.status_code == 200
        data = response.json()
        carrier_ids = [c["id"] for c in data["carriers"]]
        assert carrier.id not in carrier_ids

    @pytest.mark.asyncio
    async def test_hierarchy_excludes_membership_for_soft_deleted_carrier(
        self,
        client: AsyncClient,
        db: AsyncSession,
        super_admin_user: User,
        super_admin_token: str,
    ):
        """A UserCarrierRole row on a soft-deleted carrier must not leak into
        ``memberships`` even though the carrier itself is correctly excluded
        from ``carriers`` — regression guard for the role_rows query needing
        to filter by the surviving carrier_ids set."""
        from datetime import UTC, datetime

        member = await _make_user(db, "member_of_deleted@example.com")
        carrier = await _make_carrier(db, usdot="HRC00003", name="Soon Deleted Co")
        await give_carrier_access(db, member, carrier)

        carrier.deleted_at = datetime.now(UTC)
        await carrier.save(db)

        response = await client.get(
            "/api/v1/admin/stats/hierarchy",
            headers={"Authorization": f"Bearer {super_admin_token}"},
        )
        assert response.status_code == 200
        data = response.json()

        carrier_ids = [c["id"] for c in data["carriers"]]
        assert carrier.id not in carrier_ids

        leaked = [
            m
            for m in data["memberships"]
            if m["user_id"] == member.id and m["carrier_id"] == carrier.id
        ]
        assert leaked == []


# ---------------------------------------------------------------------------
# Carrier-activity endpoint
# ---------------------------------------------------------------------------


class TestCarrierActivityEndpoint:
    """GET /api/v1/admin/stats/carrier-activity"""

    @pytest.mark.asyncio
    async def test_carrier_activity_unauthenticated_returns_401(
        self, client: AsyncClient, db: AsyncSession
    ):
        response = await client.get("/api/v1/admin/stats/carrier-activity")
        assert response.status_code == 401

    @pytest.mark.asyncio
    async def test_carrier_activity_as_regular_user_returns_403(
        self,
        client: AsyncClient,
        db: AsyncSession,
        test_user: User,
        test_token: str,
    ):
        response = await client.get(
            "/api/v1/admin/stats/carrier-activity",
            headers={"Authorization": f"Bearer {test_token}"},
        )
        assert response.status_code == 403

    @pytest.mark.asyncio
    async def test_carrier_activity_as_admin_returns_403(
        self,
        client: AsyncClient,
        db: AsyncSession,
        admin_user: User,
        admin_token: str,
    ):
        response = await client.get(
            "/api/v1/admin/stats/carrier-activity",
            headers={"Authorization": f"Bearer {admin_token}"},
        )
        assert response.status_code == 403

    @pytest.mark.asyncio
    async def test_carrier_activity_as_super_admin_returns_200_with_counts(
        self,
        client: AsyncClient,
        db: AsyncSession,
        super_admin_user: User,
        super_admin_token: str,
    ):
        owner = await _make_user(db, "activity_owner@example.com")
        carrier = await _make_carrier(db, usdot="CAC00001", name="Activity Co")
        await give_carrier_access(db, owner, carrier)
        await _make_driver(db, carrier.id)
        await _make_driver(db, carrier.id, first_name="Jane")
        await _make_vehicle(db, carrier.id)

        response = await client.get(
            "/api/v1/admin/stats/carrier-activity",
            headers={"Authorization": f"Bearer {super_admin_token}"},
        )
        assert response.status_code == 200
        data = response.json()
        item = next(c for c in data["carriers"] if c["id"] == carrier.id)
        assert item["active_driver_count"] == 2
        assert item["active_vehicle_count"] == 1
        assert item["member_count"] == 1
        # No balance fields on the slim response.
        assert "owner_balance_cents" not in item
        assert "owner_id" not in item

    @pytest.mark.asyncio
    async def test_carrier_activity_excludes_soft_deleted_carriers(
        self,
        client: AsyncClient,
        db: AsyncSession,
        super_admin_user: User,
        super_admin_token: str,
    ):
        from datetime import UTC, datetime

        carrier = await _make_carrier(db, usdot="CAC00002", name="Gone Co")
        carrier.deleted_at = datetime.now(UTC)
        await carrier.save(db)

        response = await client.get(
            "/api/v1/admin/stats/carrier-activity",
            headers={"Authorization": f"Bearer {super_admin_token}"},
        )
        assert response.status_code == 200
        data = response.json()
        carrier_ids = [c["id"] for c in data["carriers"]]
        assert carrier.id not in carrier_ids
