"""Integration tests for the billing_manager carrier role.

Verifies that a user assigned the ``billing_manager`` carrier role:
  - Can call GET /api/v1/carriers/{id}/usage/summary  (usage.view)    → 200
  - Can call GET /api/v1/carriers/{id}/settings       (settings.view) → 200
  - Is denied  PATCH /api/v1/carriers/{id}/settings   (settings.manage) → 403

The billing_manager role has exactly 3 permissions: usage.view, settings.view,
clients.view.  It must NOT hold settings.manage, which guards the PATCH endpoint.

Note on the seed fixture
------------------------
The installed ``fleetmule_core`` package may be an older build that seeds only
the original 6 carrier roles.  ``seed_billing_manager_role`` is a
session-scoped fixture that idempotently inserts the ``billing_manager`` role
and its 3 permissions (usage.view, settings.view, clients.view) into the
in-memory SQLite database used by the test session.  It is marked ``autouse``
so every test in this module benefits automatically.
"""

from datetime import timedelta

import pytest
import pytest_asyncio
from fleetmule_core.models.carrier import Carrier as Client
from fleetmule_core.models.carrier import UserClientMembership
from fleetmule_core.models.carrier_permission import CarrierPermission
from fleetmule_core.models.carrier_role import CarrierRole
from fleetmule_core.models.carrier_role_permission import CarrierRolePermission
from fleetmule_core.models.user import SystemRoleEnum, User
from fleetmule_core.rbac.carrier_role_service import assign_carrier_role
from httpx import AsyncClient
from sqlalchemy.ext.asyncio import AsyncEngine
from sqlmodel import select
from sqlmodel.ext.asyncio.session import AsyncSession

from src.core.security import create_access_token, get_password_hash

# ---------------------------------------------------------------------------
# Session-scoped seed fixture
# ---------------------------------------------------------------------------

_BILLING_MANAGER_PERMISSIONS = ["usage.view", "settings.view", "clients.view"]


@pytest_asyncio.fixture(scope="session", autouse=True)
async def seed_billing_manager_role(engine: AsyncEngine) -> None:
    """Idempotently seed billing_manager role + permissions into the test DB.

    Runs once per test session, OUTSIDE per-test transactions, so the data
    persists for the lifetime of the in-memory SQLite engine.
    """
    async with AsyncSession(bind=engine, expire_on_commit=False) as session:
        # Check whether billing_manager already exists (seeded by newer core).
        result = await session.exec(
            select(CarrierRole).where(CarrierRole.name == "billing_manager")
        )
        role = result.one_or_none()
        if role is None:
            role = CarrierRole(
                name="billing_manager",
                description="View billing, usage data and carrier info",
            )
            session.add(role)
            await session.flush()

        # Ensure each permission exists and is linked to the role.
        for perm_key in _BILLING_MANAGER_PERMISSIONS:
            perm_result = await session.exec(
                select(CarrierPermission).where(CarrierPermission.key == perm_key)
            )
            perm = perm_result.one_or_none()
            if perm is None:
                perm = CarrierPermission(key=perm_key, description=perm_key)
                session.add(perm)
                await session.flush()

            # Link role → permission if not already present.
            link_result = await session.exec(
                select(CarrierRolePermission).where(
                    CarrierRolePermission.carrier_role_id == role.id,
                    CarrierRolePermission.carrier_permission_id == perm.id,
                )
            )
            if link_result.one_or_none() is None:
                session.add(
                    CarrierRolePermission(
                        carrier_role_id=role.id,
                        carrier_permission_id=perm.id,
                    )
                )

        await session.commit()


# ---------------------------------------------------------------------------
# Per-test helpers
# ---------------------------------------------------------------------------


async def _make_carrier(
    db: AsyncSession,
    *,
    usdot: str,
    name: str = "Billing Test Co",
) -> Client:
    """Create and persist a minimal carrier."""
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
    """Create an active user and return (user, jwt_token)."""
    user = User(
        email=email,
        first_name="Billing",
        last_name="Manager",
        hashed_password=get_password_hash("password123"),
        role=role,
        is_active=True,
    )
    await user.save(db)
    token = create_access_token(
        token_version=0, subject=user.id, expires_delta=timedelta(hours=24)
    )
    return user, token


async def _give_billing_manager_role(
    db: AsyncSession,
    actor: User,
    user: User,
    carrier: Client,
) -> None:
    """Assign billing_manager carrier role to *user* on *carrier*.

    Creates the required UserClientMembership row first, then calls
    assign_carrier_role.  *actor* must hold system.users.manage
    (admin / super_admin) so the role-assignment permission gate passes.
    """
    membership = UserClientMembership(
        user_id=user.id,
        client_id=carrier.id,
        access_scope="full",
    )
    await membership.save(db)
    await assign_carrier_role(
        db,
        user=user,
        carrier_id=carrier.id,
        role_name="billing_manager",
        actor=actor,
    )


# ---------------------------------------------------------------------------
# TestBillingManagerUsageSummary
# ---------------------------------------------------------------------------


class TestBillingManagerUsageSummary:
    """GET /api/v1/carriers/{client_id}/usage/summary — billing_manager role."""

    @pytest.mark.asyncio
    async def test_billing_manager_can_get_usage_summary(
        self,
        client: AsyncClient,
        db: AsyncSession,
        admin_user: User,
    ):
        """billing_manager holds usage.view and receives 200 on usage/summary."""
        carrier = await _make_carrier(db, usdot="9940001")
        bm_user, bm_token = await _make_user(db, "bm_usage@example.com")
        await _give_billing_manager_role(db, admin_user, bm_user, carrier)

        response = await client.get(
            f"/api/v1/carriers/{carrier.id}/usage/summary",
            headers={"Authorization": f"Bearer {bm_token}"},
        )

        assert response.status_code == 200

    @pytest.mark.asyncio
    async def test_user_without_billing_manager_role_cannot_get_usage_summary(
        self,
        client: AsyncClient,
        db: AsyncSession,
        admin_user: User,
    ):
        """A user without usage.view (e.g. recruiter) is denied usage/summary."""
        carrier = await _make_carrier(db, usdot="9940002")
        recruiter, recruiter_token = await _make_user(db, "recruiter_usage@example.com")
        membership = UserClientMembership(
            user_id=recruiter.id,
            client_id=carrier.id,
            access_scope="full",
        )
        await membership.save(db)
        await assign_carrier_role(
            db,
            user=recruiter,
            carrier_id=carrier.id,
            role_name="recruiter",
            actor=admin_user,
        )

        response = await client.get(
            f"/api/v1/carriers/{carrier.id}/usage/summary",
            headers={"Authorization": f"Bearer {recruiter_token}"},
        )

        assert response.status_code == 403


# ---------------------------------------------------------------------------
# TestBillingManagerSettingsGet
# ---------------------------------------------------------------------------


class TestBillingManagerSettingsGet:
    """GET /api/v1/carriers/{client_id}/settings — billing_manager role."""

    @pytest.mark.asyncio
    async def test_billing_manager_can_get_settings(
        self,
        client: AsyncClient,
        db: AsyncSession,
        admin_user: User,
    ):
        """billing_manager holds settings.view and receives 200 on GET settings."""
        carrier = await _make_carrier(db, usdot="9940010")
        bm_user, bm_token = await _make_user(db, "bm_settings_get@example.com")
        await _give_billing_manager_role(db, admin_user, bm_user, carrier)

        response = await client.get(
            f"/api/v1/carriers/{carrier.id}/settings",
            headers={"Authorization": f"Bearer {bm_token}"},
        )

        assert response.status_code == 200

    @pytest.mark.asyncio
    async def test_billing_manager_settings_response_has_expected_shape(
        self,
        client: AsyncClient,
        db: AsyncSession,
        admin_user: User,
    ):
        """GET settings response for billing_manager contains hiring_pipeline key."""
        carrier = await _make_carrier(db, usdot="9940011")
        bm_user, bm_token = await _make_user(db, "bm_settings_shape@example.com")
        await _give_billing_manager_role(db, admin_user, bm_user, carrier)

        response = await client.get(
            f"/api/v1/carriers/{carrier.id}/settings",
            headers={"Authorization": f"Bearer {bm_token}"},
        )

        assert response.status_code == 200
        data = response.json()
        assert "hiring_pipeline" in data


# ---------------------------------------------------------------------------
# TestBillingManagerSettingsPatch
# ---------------------------------------------------------------------------


class TestBillingManagerSettingsPatch:
    """PATCH /api/v1/carriers/{client_id}/settings — billing_manager role."""

    @pytest.mark.asyncio
    async def test_billing_manager_cannot_patch_settings(
        self,
        client: AsyncClient,
        db: AsyncSession,
        admin_user: User,
    ):
        """billing_manager lacks settings.manage and is denied PATCH settings."""
        carrier = await _make_carrier(db, usdot="9940020")
        bm_user, bm_token = await _make_user(db, "bm_settings_patch@example.com")
        await _give_billing_manager_role(db, admin_user, bm_user, carrier)

        response = await client.patch(
            f"/api/v1/carriers/{carrier.id}/settings",
            headers={"Authorization": f"Bearer {bm_token}"},
            json={"hiring_pipeline": None},
        )

        assert response.status_code == 403

    @pytest.mark.asyncio
    async def test_billing_manager_cannot_patch_settings_with_pipeline_payload(
        self,
        client: AsyncClient,
        db: AsyncSession,
        admin_user: User,
    ):
        """billing_manager gets 403 even with a structurally valid PATCH payload."""
        carrier = await _make_carrier(db, usdot="9940021")
        bm_user, bm_token = await _make_user(db, "bm_settings_patch2@example.com")
        await _give_billing_manager_role(db, admin_user, bm_user, carrier)

        response = await client.patch(
            f"/api/v1/carriers/{carrier.id}/settings",
            headers={"Authorization": f"Bearer {bm_token}"},
            json={
                "hiring_pipeline": {
                    "steps": [{"id": "cdl_review", "enabled": True, "position": 0}],
                    "enforce_order": False,
                }
            },
        )

        assert response.status_code == 403
