"""Integration tests for admin carrier and statistics endpoints.

Covers:
  GET /api/v1/admin/carriers          — list all carriers (super_admin only)
  GET /api/v1/admin/statistics        — platform statistics (super_admin only)
  GET /api/v1/admin/carriers/{id}/usage/summary  — admin usage summary
  GET /api/v1/admin/carriers/{id}/usage/daily    — admin usage daily
  GET /api/v1/admin/carriers/{id}/usage/members  — admin usage members
"""

import pytest
from fleetmule_core.models.carrier import Carrier as Client
from fleetmule_core.models.user import User
from fleetmule_core.rbac.carrier_role_service import auto_assign_carrier_owner
from httpx import AsyncClient
from sqlalchemy.ext.asyncio import AsyncSession

# Guard: detect whether the usage service is available in the installed core.
try:
    from fleetmule_core.models.carrier_usage_limit import (
        CarrierUsageLimit,  # noqa: F401
    )
    from fleetmule_core.models.usage_record import UsageRecord  # noqa: F401
    from fleetmule_core.services.usage import usage_service as _usage_svc  # noqa: F401

    _USAGE_AVAILABLE = True
except ImportError:
    _USAGE_AVAILABLE = False

_skip_if_no_usage = pytest.mark.skipif(
    not _USAGE_AVAILABLE,
    reason="fleetmule_core.services.usage not available in installed core version",
)


# ---------------------------------------------------------------------------
# Helpers
# ---------------------------------------------------------------------------


async def _make_carrier(
    db: AsyncSession, *, usdot: str, name: str = "Test Co"
) -> Client:
    """Create and persist a minimal carrier for a single test."""
    carrier = Client(
        name=name,
        usdot_number=usdot,
        driver_count=0,
        vehicle_count=0,
    )
    await carrier.save(db)
    return carrier


async def _give_carrier_access(db: AsyncSession, user: User, carrier: Client) -> None:
    """Assign carrier_owner role to user on carrier."""
    await auto_assign_carrier_owner(db, user=user, carrier=carrier)


# ---------------------------------------------------------------------------
# List carriers endpoint
# ---------------------------------------------------------------------------


class TestAdminListCarriersEndpoint:
    """GET /api/v1/admin/carriers"""

    @pytest.mark.asyncio
    async def test_list_carriers_unauthenticated_returns_401(
        self,
        client: AsyncClient,
        db: AsyncSession,
    ):
        """List without a Bearer token returns 401."""
        response = await client.get("/api/v1/admin/carriers")
        assert response.status_code == 401

    @pytest.mark.asyncio
    async def test_list_carriers_as_regular_user_returns_403(
        self,
        client: AsyncClient,
        db: AsyncSession,
        test_user: User,
        test_token: str,
    ):
        """Regular user (manager role) cannot list all carriers."""
        response = await client.get(
            "/api/v1/admin/carriers",
            headers={"Authorization": f"Bearer {test_token}"},
        )
        assert response.status_code == 403

    @pytest.mark.asyncio
    async def test_list_carriers_as_admin_returns_403(
        self,
        client: AsyncClient,
        db: AsyncSession,
        admin_user: User,
        admin_token: str,
    ):
        """Admin (non-super_admin) cannot list all carriers."""
        response = await client.get(
            "/api/v1/admin/carriers",
            headers={"Authorization": f"Bearer {admin_token}"},
        )
        assert response.status_code == 403

    @pytest.mark.asyncio
    async def test_list_carriers_as_super_admin_returns_200(
        self,
        client: AsyncClient,
        db: AsyncSession,
        super_admin_user: User,
        super_admin_token: str,
    ):
        """Super admin can list all carriers."""
        carrier = await _make_carrier(db, usdot="ADMC0001")
        response = await client.get(
            "/api/v1/admin/carriers",
            headers={"Authorization": f"Bearer {super_admin_token}"},
        )
        assert response.status_code == 200
        data = response.json()
        assert "items" in data
        assert "total" in data
        carrier_ids = [c["id"] for c in data["items"]]
        assert carrier.id in carrier_ids

    @pytest.mark.asyncio
    async def test_list_carriers_sees_all_carriers_without_membership(
        self,
        client: AsyncClient,
        db: AsyncSession,
        super_admin_user: User,
        super_admin_token: str,
    ):
        """Super admin can see carriers they are NOT a member of."""
        carrier_a = await _make_carrier(db, usdot="ADMC0002", name="Carrier A")
        carrier_b = await _make_carrier(db, usdot="ADMC0003", name="Carrier B")
        # super_admin_user has no membership in either carrier

        response = await client.get(
            "/api/v1/admin/carriers",
            headers={"Authorization": f"Bearer {super_admin_token}"},
        )
        assert response.status_code == 200
        data = response.json()
        carrier_ids = [c["id"] for c in data["items"]]
        assert carrier_a.id in carrier_ids
        assert carrier_b.id in carrier_ids

    @pytest.mark.asyncio
    async def test_list_carriers_search_by_name(
        self,
        client: AsyncClient,
        db: AsyncSession,
        super_admin_user: User,
        super_admin_token: str,
    ):
        """Search filters carriers by name (case-insensitive)."""
        await _make_carrier(db, usdot="ADMC0004", name="AlphaTrans")
        await _make_carrier(db, usdot="ADMC0005", name="BetaLogistics")

        response = await client.get(
            "/api/v1/admin/carriers?search=alpha",
            headers={"Authorization": f"Bearer {super_admin_token}"},
        )
        assert response.status_code == 200
        data = response.json()
        names = [c["name"] for c in data["items"]]
        assert any("AlphaTrans" in n for n in names)
        assert all("BetaLogistics" not in n for n in names)

    @pytest.mark.asyncio
    async def test_list_carriers_search_by_usdot(
        self,
        client: AsyncClient,
        db: AsyncSession,
        super_admin_user: User,
        super_admin_token: str,
    ):
        """Search filters carriers by USDOT number."""
        await _make_carrier(db, usdot="ADMC9988", name="DOT Carrier")
        await _make_carrier(db, usdot="ADMC7777", name="Other Carrier")

        response = await client.get(
            "/api/v1/admin/carriers?search=ADMC9988",
            headers={"Authorization": f"Bearer {super_admin_token}"},
        )
        assert response.status_code == 200
        data = response.json()
        usdots = [c["usdot_number"] for c in data["items"]]
        assert "ADMC9988" in usdots

    @pytest.mark.asyncio
    async def test_list_carriers_response_includes_member_count(
        self,
        client: AsyncClient,
        db: AsyncSession,
        super_admin_user: User,
        super_admin_token: str,
        admin_user: User,
    ):
        """Response items include member_count field."""
        carrier = await _make_carrier(db, usdot="ADMC0006", name="Member Test Carrier")
        await _give_carrier_access(db, admin_user, carrier)

        response = await client.get(
            "/api/v1/admin/carriers",
            headers={"Authorization": f"Bearer {super_admin_token}"},
        )
        assert response.status_code == 200
        data = response.json()
        item = next((c for c in data["items"] if c["id"] == carrier.id), None)
        assert item is not None
        assert "member_count" in item
        assert item["member_count"] >= 1

    @pytest.mark.asyncio
    async def test_list_carriers_reflects_system_automations_pausable_flag(
        self,
        client: AsyncClient,
        db: AsyncSession,
        super_admin_user: User,
        super_admin_token: str,
    ):
        """Response items must reflect the carrier's actual
        system_automations_pausable setting, not always default to False."""
        pausable_carrier = await _make_carrier(
            db, usdot="ADMC0007", name="Pausable Carrier"
        )
        pausable_carrier.settings = {"system_automations_pausable": True}
        await pausable_carrier.save(db)

        non_pausable_carrier = await _make_carrier(
            db, usdot="ADMC0008", name="Non Pausable Carrier"
        )

        response = await client.get(
            "/api/v1/admin/carriers",
            headers={"Authorization": f"Bearer {super_admin_token}"},
        )
        assert response.status_code == 200
        data = response.json()
        items_by_id = {c["id"]: c for c in data["items"]}

        assert items_by_id[pausable_carrier.id]["system_automations_pausable"] is True
        assert (
            items_by_id[non_pausable_carrier.id]["system_automations_pausable"] is False
        )


# ---------------------------------------------------------------------------
# Platform statistics endpoint
# ---------------------------------------------------------------------------


class TestAdminStatisticsEndpoint:
    """GET /api/v1/admin/statistics"""

    @pytest.mark.asyncio
    async def test_statistics_unauthenticated_returns_401(
        self,
        client: AsyncClient,
        db: AsyncSession,
    ):
        """Statistics without a Bearer token returns 401."""
        response = await client.get("/api/v1/admin/statistics")
        assert response.status_code == 401

    @pytest.mark.asyncio
    async def test_statistics_as_regular_user_returns_403(
        self,
        client: AsyncClient,
        db: AsyncSession,
        test_user: User,
        test_token: str,
    ):
        """Regular user cannot access statistics."""
        response = await client.get(
            "/api/v1/admin/statistics",
            headers={"Authorization": f"Bearer {test_token}"},
        )
        assert response.status_code == 403

    @pytest.mark.asyncio
    async def test_statistics_as_admin_returns_403(
        self,
        client: AsyncClient,
        db: AsyncSession,
        admin_user: User,
        admin_token: str,
    ):
        """Admin (non-super_admin) cannot access statistics."""
        response = await client.get(
            "/api/v1/admin/statistics",
            headers={"Authorization": f"Bearer {admin_token}"},
        )
        assert response.status_code == 403

    @pytest.mark.asyncio
    async def test_statistics_as_super_admin_returns_200(
        self,
        client: AsyncClient,
        db: AsyncSession,
        super_admin_user: User,
        super_admin_token: str,
    ):
        """Super admin can access platform statistics."""
        response = await client.get(
            "/api/v1/admin/statistics",
            headers={"Authorization": f"Bearer {super_admin_token}"},
        )
        assert response.status_code == 200
        data = response.json()
        assert "total_carriers" in data
        assert "total_users" in data
        assert "total_active_drivers" in data
        assert "total_active_vehicles" in data

    @pytest.mark.asyncio
    async def test_statistics_counts_are_non_negative(
        self,
        client: AsyncClient,
        db: AsyncSession,
        super_admin_user: User,
        super_admin_token: str,
    ):
        """All statistics counts are non-negative integers."""
        await _make_carrier(db, usdot="ADMC0010", name="Stats Carrier")

        response = await client.get(
            "/api/v1/admin/statistics",
            headers={"Authorization": f"Bearer {super_admin_token}"},
        )
        assert response.status_code == 200
        data = response.json()
        assert data["total_carriers"] >= 1
        assert data["total_users"] >= 1  # super_admin_user itself
        assert data["total_active_drivers"] >= 0
        assert data["total_active_vehicles"] >= 0


# ---------------------------------------------------------------------------
# Admin usage summary endpoint
# ---------------------------------------------------------------------------


class TestAdminUsageSummaryEndpoint:
    """GET /api/v1/admin/carriers/{carrier_id}/usage/summary"""

    @pytest.mark.asyncio
    async def test_admin_usage_summary_unauthenticated_returns_401(
        self,
        client: AsyncClient,
        db: AsyncSession,
    ):
        """Usage summary without a Bearer token returns 401."""
        carrier = await _make_carrier(db, usdot="ADMU0001")
        response = await client.get(
            f"/api/v1/admin/carriers/{carrier.id}/usage/summary"
        )
        assert response.status_code == 401

    @pytest.mark.asyncio
    async def test_admin_usage_summary_as_regular_user_returns_403(
        self,
        client: AsyncClient,
        db: AsyncSession,
        test_user: User,
        test_token: str,
    ):
        """Regular user cannot access admin usage summary."""
        carrier = await _make_carrier(db, usdot="ADMU0002")
        response = await client.get(
            f"/api/v1/admin/carriers/{carrier.id}/usage/summary",
            headers={"Authorization": f"Bearer {test_token}"},
        )
        assert response.status_code == 403

    @pytest.mark.asyncio
    async def test_admin_usage_summary_as_admin_returns_403(
        self,
        client: AsyncClient,
        db: AsyncSession,
        admin_user: User,
        admin_token: str,
    ):
        """Admin (non-super_admin) cannot access admin usage summary."""
        carrier = await _make_carrier(db, usdot="ADMU0003")
        response = await client.get(
            f"/api/v1/admin/carriers/{carrier.id}/usage/summary",
            headers={"Authorization": f"Bearer {admin_token}"},
        )
        assert response.status_code == 403

    @pytest.mark.asyncio
    async def test_admin_usage_summary_not_found_returns_404(
        self,
        client: AsyncClient,
        db: AsyncSession,
        super_admin_user: User,
        super_admin_token: str,
    ):
        """Non-existent carrier returns 404."""
        response = await client.get(
            "/api/v1/admin/carriers/999999/usage/summary",
            headers={"Authorization": f"Bearer {super_admin_token}"},
        )
        assert response.status_code == 404

    @_skip_if_no_usage
    @pytest.mark.asyncio
    async def test_admin_usage_summary_as_super_admin_returns_200(
        self,
        client: AsyncClient,
        db: AsyncSession,
        super_admin_user: User,
        super_admin_token: str,
    ):
        """Super admin can access usage summary for any carrier without membership."""
        carrier = await _make_carrier(db, usdot="ADMU0004")
        # super_admin_user has NO membership in this carrier

        response = await client.get(
            f"/api/v1/admin/carriers/{carrier.id}/usage/summary",
            headers={"Authorization": f"Bearer {super_admin_token}"},
        )
        assert response.status_code == 200
        data = response.json()
        assert data["carrier_id"] == carrier.id
        assert "billing_period_start" in data
        assert "billing_period_end" in data
        assert "categories" in data

    @pytest.mark.asyncio
    async def test_admin_usage_summary_invalid_month_returns_400(
        self,
        client: AsyncClient,
        db: AsyncSession,
        super_admin_user: User,
        super_admin_token: str,
    ):
        """Invalid month format returns 400."""
        carrier = await _make_carrier(db, usdot="ADMU0005")
        response = await client.get(
            f"/api/v1/admin/carriers/{carrier.id}/usage/summary?month=bad-format",
            headers={"Authorization": f"Bearer {super_admin_token}"},
        )
        assert response.status_code == 400


# ---------------------------------------------------------------------------
# Admin usage daily endpoint
# ---------------------------------------------------------------------------


class TestAdminUsageDailyEndpoint:
    """GET /api/v1/admin/carriers/{carrier_id}/usage/daily"""

    @pytest.mark.asyncio
    async def test_admin_usage_daily_unauthenticated_returns_401(
        self,
        client: AsyncClient,
        db: AsyncSession,
    ):
        """Daily without a Bearer token returns 401."""
        carrier = await _make_carrier(db, usdot="ADMD0001")
        response = await client.get(f"/api/v1/admin/carriers/{carrier.id}/usage/daily")
        assert response.status_code == 401

    @pytest.mark.asyncio
    async def test_admin_usage_daily_as_regular_user_returns_403(
        self,
        client: AsyncClient,
        db: AsyncSession,
        test_user: User,
        test_token: str,
    ):
        """Regular user cannot access admin usage daily."""
        carrier = await _make_carrier(db, usdot="ADMD0002")
        response = await client.get(
            f"/api/v1/admin/carriers/{carrier.id}/usage/daily",
            headers={"Authorization": f"Bearer {test_token}"},
        )
        assert response.status_code == 403

    @pytest.mark.asyncio
    async def test_admin_usage_daily_as_admin_returns_403(
        self,
        client: AsyncClient,
        db: AsyncSession,
        admin_user: User,
        admin_token: str,
    ):
        """Admin (non-super_admin) cannot access admin usage daily."""
        carrier = await _make_carrier(db, usdot="ADMD0005")
        response = await client.get(
            f"/api/v1/admin/carriers/{carrier.id}/usage/daily",
            headers={"Authorization": f"Bearer {admin_token}"},
        )
        assert response.status_code == 403

    @pytest.mark.asyncio
    async def test_admin_usage_daily_not_found_returns_404(
        self,
        client: AsyncClient,
        db: AsyncSession,
        super_admin_user: User,
        super_admin_token: str,
    ):
        """Non-existent carrier returns 404."""
        response = await client.get(
            "/api/v1/admin/carriers/999999/usage/daily",
            headers={"Authorization": f"Bearer {super_admin_token}"},
        )
        assert response.status_code == 404

    @pytest.mark.asyncio
    async def test_admin_usage_daily_invalid_category_returns_400(
        self,
        client: AsyncClient,
        db: AsyncSession,
        super_admin_user: User,
        super_admin_token: str,
    ):
        """Invalid category returns 400."""
        carrier = await _make_carrier(db, usdot="ADMD0003")
        response = await client.get(
            f"/api/v1/admin/carriers/{carrier.id}/usage/daily?category=invalid_cat",
            headers={"Authorization": f"Bearer {super_admin_token}"},
        )
        assert response.status_code == 400

    @_skip_if_no_usage
    @pytest.mark.asyncio
    async def test_admin_usage_daily_as_super_admin_returns_200(
        self,
        client: AsyncClient,
        db: AsyncSession,
        super_admin_user: User,
        super_admin_token: str,
    ):
        """Super admin can access daily breakdown for any carrier without membership."""
        carrier = await _make_carrier(db, usdot="ADMD0004")

        response = await client.get(
            f"/api/v1/admin/carriers/{carrier.id}/usage/daily",
            headers={"Authorization": f"Bearer {super_admin_token}"},
        )
        assert response.status_code == 200
        data = response.json()
        assert data["category"] == "molly_agent"
        assert "month" in data
        assert "daily" in data
        assert isinstance(data["daily"], list)


# ---------------------------------------------------------------------------
# Admin usage members endpoint
# ---------------------------------------------------------------------------


class TestAdminUsageMembersEndpoint:
    """GET /api/v1/admin/carriers/{carrier_id}/usage/members"""

    @pytest.mark.asyncio
    async def test_admin_usage_members_unauthenticated_returns_401(
        self,
        client: AsyncClient,
        db: AsyncSession,
    ):
        """Members without a Bearer token returns 401."""
        carrier = await _make_carrier(db, usdot="ADMM0001")
        response = await client.get(
            f"/api/v1/admin/carriers/{carrier.id}/usage/members"
        )
        assert response.status_code == 401

    @pytest.mark.asyncio
    async def test_admin_usage_members_as_regular_user_returns_403(
        self,
        client: AsyncClient,
        db: AsyncSession,
        test_user: User,
        test_token: str,
    ):
        """Regular user cannot access admin usage members."""
        carrier = await _make_carrier(db, usdot="ADMM0002")
        response = await client.get(
            f"/api/v1/admin/carriers/{carrier.id}/usage/members",
            headers={"Authorization": f"Bearer {test_token}"},
        )
        assert response.status_code == 403

    @pytest.mark.asyncio
    async def test_admin_usage_members_as_admin_returns_403(
        self,
        client: AsyncClient,
        db: AsyncSession,
        admin_user: User,
        admin_token: str,
    ):
        """Admin (non-super_admin) cannot access admin usage members."""
        carrier = await _make_carrier(db, usdot="ADMM0005")
        response = await client.get(
            f"/api/v1/admin/carriers/{carrier.id}/usage/members",
            headers={"Authorization": f"Bearer {admin_token}"},
        )
        assert response.status_code == 403

    @pytest.mark.asyncio
    async def test_admin_usage_members_not_found_returns_404(
        self,
        client: AsyncClient,
        db: AsyncSession,
        super_admin_user: User,
        super_admin_token: str,
    ):
        """Non-existent carrier returns 404."""
        response = await client.get(
            "/api/v1/admin/carriers/999999/usage/members",
            headers={"Authorization": f"Bearer {super_admin_token}"},
        )
        assert response.status_code == 404

    @pytest.mark.asyncio
    async def test_admin_usage_members_invalid_category_returns_400(
        self,
        client: AsyncClient,
        db: AsyncSession,
        super_admin_user: User,
        super_admin_token: str,
    ):
        """Invalid category returns 400."""
        carrier = await _make_carrier(db, usdot="ADMM0003")
        response = await client.get(
            f"/api/v1/admin/carriers/{carrier.id}/usage/members?category=bad",
            headers={"Authorization": f"Bearer {super_admin_token}"},
        )
        assert response.status_code == 400

    @_skip_if_no_usage
    @pytest.mark.asyncio
    async def test_admin_usage_members_as_super_admin_returns_200(
        self,
        client: AsyncClient,
        db: AsyncSession,
        super_admin_user: User,
        super_admin_token: str,
    ):
        """Super admin can access member breakdown for any carrier without membership."""
        carrier = await _make_carrier(db, usdot="ADMM0004")

        response = await client.get(
            f"/api/v1/admin/carriers/{carrier.id}/usage/members",
            headers={"Authorization": f"Bearer {super_admin_token}"},
        )
        assert response.status_code == 200
        data = response.json()
        assert data["category"] == "molly_agent"
        assert "month" in data
        assert "members" in data
        assert isinstance(data["members"], list)


# ---------------------------------------------------------------------------
# Admin list carrier members endpoint
# ---------------------------------------------------------------------------


class TestAdminListCarrierMembersEndpoint:
    """GET /api/v1/admin/carriers/{carrier_id}/members"""

    @pytest.mark.asyncio
    async def test_members_unauthenticated_returns_401(
        self,
        client: AsyncClient,
        db: AsyncSession,
    ):
        """Requesting members without a Bearer token returns 401."""
        carrier = await _make_carrier(db, usdot="ADMCM0001")
        response = await client.get(f"/api/v1/admin/carriers/{carrier.id}/members")
        assert response.status_code == 401

    @pytest.mark.asyncio
    async def test_members_as_regular_user_returns_403(
        self,
        client: AsyncClient,
        db: AsyncSession,
        test_user: User,
        test_token: str,
    ):
        """Regular user (manager role) cannot list carrier members."""
        carrier = await _make_carrier(db, usdot="ADMCM0002")
        response = await client.get(
            f"/api/v1/admin/carriers/{carrier.id}/members",
            headers={"Authorization": f"Bearer {test_token}"},
        )
        assert response.status_code == 403

    @pytest.mark.asyncio
    async def test_members_as_admin_returns_403(
        self,
        client: AsyncClient,
        db: AsyncSession,
        admin_user: User,
        admin_token: str,
    ):
        """Admin (non-super_admin) cannot list carrier members."""
        carrier = await _make_carrier(db, usdot="ADMCM0003")
        response = await client.get(
            f"/api/v1/admin/carriers/{carrier.id}/members",
            headers={"Authorization": f"Bearer {admin_token}"},
        )
        assert response.status_code == 403

    @pytest.mark.asyncio
    async def test_members_as_super_admin_returns_200(
        self,
        client: AsyncClient,
        db: AsyncSession,
        super_admin_user: User,
        super_admin_token: str,
        admin_user: User,
    ):
        """Super admin can list members of any carrier without holding membership."""
        carrier = await _make_carrier(
            db, usdot="ADMCM0004", name="Members Test Carrier"
        )
        await _give_carrier_access(db, admin_user, carrier)

        response = await client.get(
            f"/api/v1/admin/carriers/{carrier.id}/members",
            headers={"Authorization": f"Bearer {super_admin_token}"},
        )
        assert response.status_code == 200
        data = response.json()
        assert isinstance(data, list)
        assert len(data) >= 1
        member = data[0]
        assert "user_id" in member
        assert "email" in member
        assert "first_name" in member
        assert "roles" in member
        assert "has_telegram" in member

    @pytest.mark.asyncio
    async def test_members_not_found_returns_404(
        self,
        client: AsyncClient,
        db: AsyncSession,
        super_admin_user: User,
        super_admin_token: str,
    ):
        """Non-existent carrier ID returns 404."""
        response = await client.get(
            "/api/v1/admin/carriers/99999/members",
            headers={"Authorization": f"Bearer {super_admin_token}"},
        )
        assert response.status_code == 404

    @pytest.mark.asyncio
    async def test_members_returns_correct_roles(
        self,
        client: AsyncClient,
        db: AsyncSession,
        super_admin_user: User,
        super_admin_token: str,
        test_user: User,
    ):
        """Member entries include the carrier role name assigned to each user."""
        carrier = await _make_carrier(db, usdot="ADMCM0005", name="Role Check Carrier")
        await _give_carrier_access(db, test_user, carrier)

        response = await client.get(
            f"/api/v1/admin/carriers/{carrier.id}/members",
            headers={"Authorization": f"Bearer {super_admin_token}"},
        )
        assert response.status_code == 200
        data = response.json()

        member = next((m for m in data if m["user_id"] == test_user.id), None)
        assert member is not None, "test_user should appear in the member list"
        assert isinstance(member["roles"], list)
        assert len(member["roles"]) >= 1
        # _give_carrier_access assigns carrier_owner via auto_assign_carrier_owner
        assert "carrier_owner" in member["roles"]
