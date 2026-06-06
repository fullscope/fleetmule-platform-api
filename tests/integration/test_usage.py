"""Integration tests for usage API endpoints.

Covers:
  GET /api/v1/carriers/{client_id}/usage/summary
  GET /api/v1/carriers/{client_id}/usage/daily
  GET /api/v1/carriers/{client_id}/usage/members

Tests that exercise the actual usage service are skipped when the installed
fleetmule_core does not yet include the usage service module (i.e., before
the feat/usage-limits core branch is merged).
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
    """Assign carrier_owner role (which has settings.view) to user on carrier."""
    await auto_assign_carrier_owner(db, user=user, carrier=carrier)


# ---------------------------------------------------------------------------
# Summary endpoint
# ---------------------------------------------------------------------------


class TestUsageSummaryEndpoint:
    """GET /api/v1/carriers/{client_id}/usage/summary"""

    @pytest.mark.asyncio
    async def test_summary_unauthenticated_returns_401(
        self,
        client: AsyncClient,
        db: AsyncSession,
    ):
        """Summary without a Bearer token returns 401."""
        carrier = await _make_carrier(db, usdot="9910001")
        response = await client.get(f"/api/v1/carriers/{carrier.id}/usage/summary")
        assert response.status_code == 401

    @pytest.mark.asyncio
    async def test_summary_no_carrier_role_returns_403(
        self,
        client: AsyncClient,
        db: AsyncSession,
        test_user: User,
        test_token: str,
    ):
        """Summary without carrier membership returns 403."""
        carrier = await _make_carrier(db, usdot="9910002")
        # test_user has no carrier role — should be denied.
        response = await client.get(
            f"/api/v1/carriers/{carrier.id}/usage/summary",
            headers={"Authorization": f"Bearer {test_token}"},
        )
        assert response.status_code == 403

    @pytest.mark.asyncio
    async def test_summary_cross_tenant_returns_403(
        self,
        client: AsyncClient,
        db: AsyncSession,
        admin_user: User,
        admin_token: str,
    ):
        """User with access to Carrier A cannot view Carrier B's summary."""
        carrier_a = await _make_carrier(db, usdot="9910010", name="Carrier A")
        carrier_b = await _make_carrier(db, usdot="9910011", name="Carrier B")
        await _give_carrier_access(db, admin_user, carrier_a)

        response = await client.get(
            f"/api/v1/carriers/{carrier_b.id}/usage/summary",
            headers={"Authorization": f"Bearer {admin_token}"},
        )
        assert response.status_code == 403

    @_skip_if_no_usage
    @pytest.mark.asyncio
    async def test_summary_returns_200_with_empty_usage(
        self,
        client: AsyncClient,
        db: AsyncSession,
        admin_user: User,
        admin_token: str,
    ):
        """Summary with no usage records returns zeros and default limits."""
        carrier = await _make_carrier(db, usdot="9910003")
        await _give_carrier_access(db, admin_user, carrier)

        response = await client.get(
            f"/api/v1/carriers/{carrier.id}/usage/summary",
            headers={"Authorization": f"Bearer {admin_token}"},
        )
        assert response.status_code == 200
        data = response.json()

        assert data["carrier_id"] == carrier.id
        assert "billing_period_start" in data
        assert "billing_period_end" in data

        # Sixteen categories: molly_agent, document_ai, bulk_intake;
        # UnifiedChat: uc_email_{incoming,outgoing}, uc_sms_{incoming,outgoing},
        # uc_call_{incoming,outgoing,transcription,summary},
        # uc_conversation_analysis;
        # domain stats: mvr_checks, clearinghouse_queries, psp_checks,
        # agreements_signed.
        assert len(data["categories"]) == 16
        cat_keys = {c["category"] for c in data["categories"]}
        assert "molly_agent" in cat_keys
        assert "document_ai" in cat_keys
        assert "bulk_intake" in cat_keys
        assert "uc_email_incoming" in cat_keys
        assert "uc_email_outgoing" in cat_keys
        assert "uc_sms_incoming" in cat_keys
        assert "uc_sms_outgoing" in cat_keys
        assert "uc_call_incoming" in cat_keys
        assert "uc_call_outgoing" in cat_keys
        assert "uc_call_transcription" in cat_keys
        assert "uc_call_summary" in cat_keys
        assert "mvr_checks" in cat_keys
        assert "clearinghouse_queries" in cat_keys
        assert "psp_checks" in cat_keys
        assert "agreements_signed" in cat_keys

        # Credit-based categories should have zero usage and a positive limit.
        for cat in data["categories"]:
            if cat["category"] in ("molly_agent", "document_ai"):
                assert cat["used_credits"] == 0
                assert cat["used_count"] == 0
                assert cat["usage_percent"] == 0.0
                assert cat["credit_limit"] is not None
                assert cat["credit_limit"] > 0

        # Bulk intake is count-based: zero usage, count_limit set.
        bulk = next(c for c in data["categories"] if c["category"] == "bulk_intake")
        assert bulk["used_count"] == 0
        assert bulk["count_limit"] is not None
        assert bulk["count_limit"] > 0
        assert bulk["used_credits"] == 0
        assert bulk["credit_limit"] is None

        # Domain stats are count-based with zero usage and positive limits.
        for stat_key in (
            "mvr_checks",
            "clearinghouse_queries",
            "psp_checks",
            "agreements_signed",
        ):
            stat = next(c for c in data["categories"] if c["category"] == stat_key)
            assert stat["used_count"] == 0
            assert stat["count_limit"] is not None
            assert stat["count_limit"] > 0
            assert stat["used_credits"] == 0
            assert stat["credit_limit"] is None

        # Team members: one member (admin_user who was just given access).
        assert data["team_members"]["used"] >= 1
        assert data["team_members"]["limit"] > 0

        # Storage: cumulative metrics (current month).
        assert data["storage"] is not None
        assert data["storage"]["total_bytes"] >= 0
        assert data["storage"]["total_count"] >= 0
        assert data["storage"]["storage_limit_bytes"] is not None
        assert data["storage"]["storage_limit_bytes"] > 0
        assert data["storage"]["count_limit"] is not None
        assert data["storage"]["count_limit"] > 0

        # Entity counts: live snapshot (current month).
        assert data["entity_counts"] is not None
        assert data["entity_counts"]["active_drivers"] is not None
        assert data["entity_counts"]["active_drivers"]["used"] >= 0
        assert data["entity_counts"]["active_drivers"]["limit"] > 0
        assert data["entity_counts"]["active_vehicles"] is not None
        assert data["entity_counts"]["active_vehicles"]["used"] >= 0
        assert data["entity_counts"]["active_vehicles"]["limit"] > 0
        assert data["entity_counts"]["driver_applications"] is not None
        assert data["entity_counts"]["driver_applications"]["used"] >= 0
        assert data["entity_counts"]["driver_applications"]["limit"] > 0

    @_skip_if_no_usage
    @pytest.mark.asyncio
    async def test_summary_with_month_param(
        self,
        client: AsyncClient,
        db: AsyncSession,
        admin_user: User,
        admin_token: str,
    ):
        """Summary accepts a month query param and returns a matching period."""
        carrier = await _make_carrier(db, usdot="9910004")
        await _give_carrier_access(db, admin_user, carrier)

        response = await client.get(
            f"/api/v1/carriers/{carrier.id}/usage/summary",
            params={"month": "2026-01"},
            headers={"Authorization": f"Bearer {admin_token}"},
        )
        assert response.status_code == 200
        data = response.json()
        assert data["billing_period_start"] == "2026-01-01"
        assert data["billing_period_end"] == "2026-02-01"

    @_skip_if_no_usage
    @pytest.mark.asyncio
    async def test_summary_past_month_returns_null_snapshots(
        self,
        client: AsyncClient,
        db: AsyncSession,
        admin_user: User,
        admin_token: str,
    ):
        """Summary for a past month returns null for snapshot fields.

        team_members, storage, and entity_counts are live snapshots and are
        only meaningful for the current billing month.
        """
        carrier = await _make_carrier(db, usdot="9910006")
        await _give_carrier_access(db, admin_user, carrier)

        response = await client.get(
            f"/api/v1/carriers/{carrier.id}/usage/summary",
            params={"month": "2024-10"},
            headers={"Authorization": f"Bearer {admin_token}"},
        )
        assert response.status_code == 200
        data = response.json()
        assert data["team_members"] is None
        assert data["storage"] is None
        assert data["entity_counts"] is None

    @_skip_if_no_usage
    @pytest.mark.asyncio
    async def test_summary_invalid_month_returns_400(
        self,
        client: AsyncClient,
        db: AsyncSession,
        admin_user: User,
        admin_token: str,
    ):
        """Summary with a badly formatted month returns 400."""
        carrier = await _make_carrier(db, usdot="9910005")
        await _give_carrier_access(db, admin_user, carrier)

        response = await client.get(
            f"/api/v1/carriers/{carrier.id}/usage/summary",
            params={"month": "not-a-date"},
            headers={"Authorization": f"Bearer {admin_token}"},
        )
        assert response.status_code == 400


# ---------------------------------------------------------------------------
# Daily breakdown endpoint
# ---------------------------------------------------------------------------


class TestUsageDailyEndpoint:
    """GET /api/v1/carriers/{client_id}/usage/daily"""

    @pytest.mark.asyncio
    async def test_daily_unauthenticated_returns_401(
        self,
        client: AsyncClient,
        db: AsyncSession,
    ):
        """Daily breakdown without a Bearer token returns 401."""
        carrier = await _make_carrier(db, usdot="9920001")
        response = await client.get(f"/api/v1/carriers/{carrier.id}/usage/daily")
        assert response.status_code == 401

    @pytest.mark.asyncio
    async def test_daily_no_carrier_role_returns_403(
        self,
        client: AsyncClient,
        db: AsyncSession,
        test_user: User,
        test_token: str,
    ):
        """Daily breakdown without carrier membership returns 403."""
        carrier = await _make_carrier(db, usdot="9920002")
        response = await client.get(
            f"/api/v1/carriers/{carrier.id}/usage/daily",
            headers={"Authorization": f"Bearer {test_token}"},
        )
        assert response.status_code == 403

    @pytest.mark.asyncio
    async def test_daily_cross_tenant_returns_403(
        self,
        client: AsyncClient,
        db: AsyncSession,
        admin_user: User,
        admin_token: str,
    ):
        """User with access to Carrier A cannot view Carrier B's daily breakdown."""
        carrier_a = await _make_carrier(db, usdot="9920010", name="Carrier A")
        carrier_b = await _make_carrier(db, usdot="9920011", name="Carrier B")
        await _give_carrier_access(db, admin_user, carrier_a)

        response = await client.get(
            f"/api/v1/carriers/{carrier_b.id}/usage/daily",
            params={"category": "molly_agent"},
            headers={"Authorization": f"Bearer {admin_token}"},
        )
        assert response.status_code == 403

    @_skip_if_no_usage
    @pytest.mark.asyncio
    async def test_daily_returns_empty_list_when_no_usage(
        self,
        client: AsyncClient,
        db: AsyncSession,
        admin_user: User,
        admin_token: str,
    ):
        """Daily breakdown with no usage records returns an empty daily list."""
        carrier = await _make_carrier(db, usdot="9920003")
        await _give_carrier_access(db, admin_user, carrier)

        response = await client.get(
            f"/api/v1/carriers/{carrier.id}/usage/daily",
            params={"category": "molly_agent", "month": "2026-01"},
            headers={"Authorization": f"Bearer {admin_token}"},
        )
        assert response.status_code == 200
        data = response.json()
        assert data["category"] == "molly_agent"
        assert data["month"] == "2026-01"
        assert data["daily"] == []

    @_skip_if_no_usage
    @pytest.mark.asyncio
    async def test_daily_invalid_category_returns_400(
        self,
        client: AsyncClient,
        db: AsyncSession,
        admin_user: User,
        admin_token: str,
    ):
        """Daily breakdown with an unknown category returns 400."""
        carrier = await _make_carrier(db, usdot="9920004")
        await _give_carrier_access(db, admin_user, carrier)

        response = await client.get(
            f"/api/v1/carriers/{carrier.id}/usage/daily",
            params={"category": "unknown_category"},
            headers={"Authorization": f"Bearer {admin_token}"},
        )
        assert response.status_code == 400

    @_skip_if_no_usage
    @pytest.mark.asyncio
    async def test_daily_invalid_month_returns_400(
        self,
        client: AsyncClient,
        db: AsyncSession,
        admin_user: User,
        admin_token: str,
    ):
        """Daily breakdown with a bad month string returns 400."""
        carrier = await _make_carrier(db, usdot="9920005")
        await _give_carrier_access(db, admin_user, carrier)

        response = await client.get(
            f"/api/v1/carriers/{carrier.id}/usage/daily",
            params={"month": "2026/01"},
            headers={"Authorization": f"Bearer {admin_token}"},
        )
        assert response.status_code == 400

    @_skip_if_no_usage
    @pytest.mark.asyncio
    async def test_daily_defaults_to_current_month(
        self,
        client: AsyncClient,
        db: AsyncSession,
        admin_user: User,
        admin_token: str,
    ):
        """Daily breakdown with no month param defaults to current month."""
        carrier = await _make_carrier(db, usdot="9920006")
        await _give_carrier_access(db, admin_user, carrier)

        response = await client.get(
            f"/api/v1/carriers/{carrier.id}/usage/daily",
            headers={"Authorization": f"Bearer {admin_token}"},
        )
        assert response.status_code == 200
        data = response.json()
        # Month key should be in YYYY-MM format.
        assert len(data["month"]) == 7
        assert data["month"][4] == "-"


# ---------------------------------------------------------------------------
# Member breakdown endpoint
# ---------------------------------------------------------------------------


class TestUsageMembersEndpoint:
    """GET /api/v1/carriers/{client_id}/usage/members"""

    @pytest.mark.asyncio
    async def test_members_unauthenticated_returns_401(
        self,
        client: AsyncClient,
        db: AsyncSession,
    ):
        """Member breakdown without a Bearer token returns 401."""
        carrier = await _make_carrier(db, usdot="9930001")
        response = await client.get(f"/api/v1/carriers/{carrier.id}/usage/members")
        assert response.status_code == 401

    @pytest.mark.asyncio
    async def test_members_no_carrier_role_returns_403(
        self,
        client: AsyncClient,
        db: AsyncSession,
        test_user: User,
        test_token: str,
    ):
        """Member breakdown without carrier membership returns 403."""
        carrier = await _make_carrier(db, usdot="9930002")
        response = await client.get(
            f"/api/v1/carriers/{carrier.id}/usage/members",
            headers={"Authorization": f"Bearer {test_token}"},
        )
        assert response.status_code == 403

    @_skip_if_no_usage
    @pytest.mark.asyncio
    async def test_members_returns_empty_list_when_no_usage(
        self,
        client: AsyncClient,
        db: AsyncSession,
        admin_user: User,
        admin_token: str,
    ):
        """Member breakdown with no usage records returns an empty members list."""
        carrier = await _make_carrier(db, usdot="9930003")
        await _give_carrier_access(db, admin_user, carrier)

        response = await client.get(
            f"/api/v1/carriers/{carrier.id}/usage/members",
            params={"category": "molly_agent", "month": "2026-01"},
            headers={"Authorization": f"Bearer {admin_token}"},
        )
        assert response.status_code == 200
        data = response.json()
        assert data["category"] == "molly_agent"
        assert data["month"] == "2026-01"
        assert data["members"] == []

    @_skip_if_no_usage
    @pytest.mark.asyncio
    async def test_members_invalid_category_returns_400(
        self,
        client: AsyncClient,
        db: AsyncSession,
        admin_user: User,
        admin_token: str,
    ):
        """Member breakdown with an unknown category returns 400."""
        carrier = await _make_carrier(db, usdot="9930004")
        await _give_carrier_access(db, admin_user, carrier)

        response = await client.get(
            f"/api/v1/carriers/{carrier.id}/usage/members",
            params={"category": "bogus"},
            headers={"Authorization": f"Bearer {admin_token}"},
        )
        assert response.status_code == 400

    @pytest.mark.asyncio
    async def test_members_cross_tenant_returns_403(
        self,
        client: AsyncClient,
        db: AsyncSession,
        admin_user: User,
        admin_token: str,
    ):
        """User with access to Carrier A cannot view Carrier B's usage."""
        carrier_a = await _make_carrier(db, usdot="9930010", name="Carrier A")
        carrier_b = await _make_carrier(db, usdot="9930011", name="Carrier B")
        # admin_user gets access to Carrier A only.
        await _give_carrier_access(db, admin_user, carrier_a)

        response = await client.get(
            f"/api/v1/carriers/{carrier_b.id}/usage/members",
            params={"category": "molly_agent"},
            headers={"Authorization": f"Bearer {admin_token}"},
        )
        assert response.status_code == 403

    @_skip_if_no_usage
    @pytest.mark.asyncio
    async def test_members_with_usage_records_returns_aggregated_data(
        self,
        client: AsyncClient,
        db: AsyncSession,
        admin_user: User,
        admin_token: str,
    ):
        """Member breakdown aggregates multiple source rows into one entry per user."""
        from fleetmule_core.models.usage_record import UsageRecord  # noqa: PLC0415

        carrier = await _make_carrier(db, usdot="9930005")
        await _give_carrier_access(db, admin_user, carrier)

        # Seed two UsageRecord rows for admin_user with different sources.
        r1 = UsageRecord(
            carrier_id=carrier.id,
            user_id=admin_user.id,
            category="molly_agent",
            source="web_chat",
            input_tokens=100,
            output_tokens=50,
            credits=250,  # 100 + 50*3
        )
        await r1.save(db)

        r2 = UsageRecord(
            carrier_id=carrier.id,
            user_id=admin_user.id,
            category="molly_agent",
            source="telegram",
            input_tokens=200,
            output_tokens=100,
            credits=500,  # 200 + 100*3
        )
        await r2.save(db)

        response = await client.get(
            f"/api/v1/carriers/{carrier.id}/usage/members",
            params={"category": "molly_agent"},
            headers={"Authorization": f"Bearer {admin_token}"},
        )
        assert response.status_code == 200
        data = response.json()

        assert len(data["members"]) == 1
        member = data["members"][0]
        assert member["user_id"] == admin_user.id
        assert member["user_email"] == admin_user.email
        # Credits are summed across sources.
        assert member["credits"] == 750
        assert member["count"] == 2
        # Both sources appear in the breakdown.
        assert "web_chat" in member["sources"]
        assert "telegram" in member["sources"]
