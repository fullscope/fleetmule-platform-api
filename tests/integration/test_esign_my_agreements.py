"""Integration tests for cross-carrier eSign endpoints.

Covers:
  GET /api/v1/esign/my-agreements
  GET /api/v1/esign/my-stats

These are the most security-sensitive new endpoints because they aggregate data
across ALL carriers a user belongs to.  The core invariant is that membership
in carrier A must NEVER expose data from carrier B.
"""

from datetime import UTC, datetime, timedelta

import pytest
from fleetmule_core.models.carrier import Carrier as Client
from fleetmule_core.models.carrier import UserClientMembership
from fleetmule_core.models.driver import Driver, LifecycleStage
from fleetmule_core.models.esign import (
    EsignAgreement,
    EsignTemplate,
)
from fleetmule_core.models.user import SystemRoleEnum, User
from fleetmule_core.rbac.carrier_role_service import auto_assign_carrier_owner
from httpx import AsyncClient
from sqlalchemy.ext.asyncio import AsyncSession

from src.core.security import create_access_token, get_password_hash

# ---------------------------------------------------------------------------
# Test helpers
# ---------------------------------------------------------------------------


async def _make_carrier(db: AsyncSession, *, name: str, usdot: str) -> Client:
    c = Client(name=name, usdot_number=usdot)
    await c.save(db)
    return c


async def _make_user(
    db: AsyncSession,
    *,
    email: str,
    role: SystemRoleEnum = SystemRoleEnum.manager,
) -> tuple[User, str]:
    """Return (user, jwt_token) with NO carrier membership yet."""
    user = User(
        email=email,
        first_name="Test",
        last_name="User",
        hashed_password=get_password_hash("password123"),
        role=role,
        is_active=True,
    )
    await user.save(db)
    token = create_access_token(subject=user.id, expires_delta=timedelta(hours=24))
    return user, token


async def _give_carrier_access(db: AsyncSession, user: User, carrier: Client) -> None:
    """Add UserClientMembership + carrier_owner role for *user* on *carrier*."""
    m = UserClientMembership(
        user_id=user.id,
        client_id=carrier.id,
        access_scope="full",
    )
    await m.save(db)
    await auto_assign_carrier_owner(db, user=user, carrier=carrier)


async def _make_template(
    db: AsyncSession, carrier_id: int, *, name: str
) -> EsignTemplate:
    t = EsignTemplate(
        client_id=carrier_id,
        name=name,
        category="contract",
        s3_key=f"templates/{name.lower().replace(' ', '_')}.pdf",
        fields_definition={},
    )
    await t.save(db)
    return t


async def _make_agreement(
    db: AsyncSession,
    carrier_id: int,
    template_id: int,
    *,
    status: str = "pending",
    archived_at: datetime | None = None,
) -> EsignAgreement:
    a = EsignAgreement(
        client_id=carrier_id,
        template_id=template_id,
        entity_type="driver",
        entity_id=1,
        status=status,
        archived_at=archived_at,
    )
    await a.save(db)
    return a


# ---------------------------------------------------------------------------
# TestMyAgreementsEndpoint — GET /api/v1/esign/my-agreements
# ---------------------------------------------------------------------------


class TestMyAgreementsEndpoint:
    """Tests for GET /api/v1/esign/my-agreements"""

    # ------------------------------------------------------------------
    # 401 — unauthenticated
    # ------------------------------------------------------------------

    @pytest.mark.asyncio
    async def test_unauthenticated_returns_401(self, client: AsyncClient):
        """No JWT → 401 Unauthorized."""
        resp = await client.get("/api/v1/esign/my-agreements")
        assert resp.status_code == 401

    # ------------------------------------------------------------------
    # Empty result — user with no carrier memberships
    # ------------------------------------------------------------------

    @pytest.mark.asyncio
    async def test_user_with_no_memberships_returns_empty_list(
        self,
        client: AsyncClient,
        db: AsyncSession,
    ):
        """A user who belongs to zero carriers gets an empty page, not an error."""
        _, token = await _make_user(db, email="nomember@example.com")

        resp = await client.get(
            "/api/v1/esign/my-agreements",
            headers={"Authorization": f"Bearer {token}"},
        )

        assert resp.status_code == 200
        data = resp.json()
        assert data["total"] == 0
        assert data["items"] == []

    # ------------------------------------------------------------------
    # Tenant isolation — user sees ONLY their own carriers' agreements
    # ------------------------------------------------------------------

    @pytest.mark.asyncio
    async def test_user_sees_only_own_carrier_agreements(
        self,
        client: AsyncClient,
        db: AsyncSession,
    ):
        """A user in carrier A must NOT see agreements from carrier B."""
        carrier_a = await _make_carrier(db, name="Carrier Alpha", usdot="MA1001")
        carrier_b = await _make_carrier(db, name="Carrier Beta", usdot="MA1002")

        user_a, token_a = await _make_user(db, email="user_a@example.com")
        await _give_carrier_access(db, user_a, carrier_a)
        # user_a has NO membership in carrier_b

        tmpl_a = await _make_template(db, carrier_a.id, name="Template A")
        tmpl_b = await _make_template(db, carrier_b.id, name="Template B")

        agr_a = await _make_agreement(db, carrier_a.id, tmpl_a.id)
        agr_b = await _make_agreement(db, carrier_b.id, tmpl_b.id)

        resp = await client.get(
            "/api/v1/esign/my-agreements",
            headers={"Authorization": f"Bearer {token_a}"},
        )

        assert resp.status_code == 200
        data = resp.json()
        returned_ids = {item["id"] for item in data["items"]}

        # Must see carrier A's agreement
        assert agr_a.id in returned_ids
        # Must NOT see carrier B's agreement
        assert agr_b.id not in returned_ids

    @pytest.mark.asyncio
    async def test_user_in_both_carriers_sees_both_agreements(
        self,
        client: AsyncClient,
        db: AsyncSession,
    ):
        """A user who belongs to both carriers sees agreements from both."""
        carrier_a = await _make_carrier(db, name="Both Alpha", usdot="MA2001")
        carrier_b = await _make_carrier(db, name="Both Beta", usdot="MA2002")

        user, token = await _make_user(db, email="both_user@example.com")
        await _give_carrier_access(db, user, carrier_a)
        await _give_carrier_access(db, user, carrier_b)

        tmpl_a = await _make_template(db, carrier_a.id, name="Tmpl A")
        tmpl_b = await _make_template(db, carrier_b.id, name="Tmpl B")

        agr_a = await _make_agreement(db, carrier_a.id, tmpl_a.id)
        agr_b = await _make_agreement(db, carrier_b.id, tmpl_b.id)

        resp = await client.get(
            "/api/v1/esign/my-agreements",
            headers={"Authorization": f"Bearer {token}"},
        )

        assert resp.status_code == 200
        data = resp.json()
        returned_ids = {item["id"] for item in data["items"]}
        assert agr_a.id in returned_ids
        assert agr_b.id in returned_ids

    # ------------------------------------------------------------------
    # Response shape — includes carrier_name
    # ------------------------------------------------------------------

    @pytest.mark.asyncio
    async def test_response_includes_carrier_name(
        self,
        client: AsyncClient,
        db: AsyncSession,
    ):
        """Each agreement item must include carrier_name for context."""
        carrier = await _make_carrier(db, name="Named Carrier LLC", usdot="MA3001")
        user, token = await _make_user(db, email="named_user@example.com")
        await _give_carrier_access(db, user, carrier)

        tmpl = await _make_template(db, carrier.id, name="Named Tmpl")
        await _make_agreement(db, carrier.id, tmpl.id)

        resp = await client.get(
            "/api/v1/esign/my-agreements",
            headers={"Authorization": f"Bearer {token}"},
        )

        assert resp.status_code == 200
        data = resp.json()
        assert data["total"] == 1
        item = data["items"][0]
        assert item["carrier_name"] == "Named Carrier LLC"
        assert item["carrier_id"] == carrier.id

    # ------------------------------------------------------------------
    # Status filter — agreement_status param
    # ------------------------------------------------------------------

    @pytest.mark.asyncio
    async def test_agreement_status_filter_works(
        self,
        client: AsyncClient,
        db: AsyncSession,
    ):
        """Filtering by agreement_status returns only matching agreements."""
        carrier = await _make_carrier(db, name="Status Filter Co", usdot="MA4001")
        user, token = await _make_user(db, email="status_filter@example.com")
        await _give_carrier_access(db, user, carrier)

        tmpl = await _make_template(db, carrier.id, name="Status Tmpl")
        pending_agr = await _make_agreement(db, carrier.id, tmpl.id, status="pending")
        completed_agr = await _make_agreement(
            db, carrier.id, tmpl.id, status="completed"
        )

        resp = await client.get(
            "/api/v1/esign/my-agreements?agreement_status=pending",
            headers={"Authorization": f"Bearer {token}"},
        )

        assert resp.status_code == 200
        data = resp.json()
        returned_ids = {item["id"] for item in data["items"]}
        assert pending_agr.id in returned_ids
        assert completed_agr.id not in returned_ids

    # ------------------------------------------------------------------
    # Archived filter — default excludes archived
    # ------------------------------------------------------------------

    @pytest.mark.asyncio
    async def test_archived_agreements_excluded_by_default(
        self,
        client: AsyncClient,
        db: AsyncSession,
    ):
        """By default, archived agreements are excluded from results."""
        carrier = await _make_carrier(db, name="Archived Filter Co", usdot="MA5001")
        user, token = await _make_user(db, email="archived_filter@example.com")
        await _give_carrier_access(db, user, carrier)

        tmpl = await _make_template(db, carrier.id, name="Archive Tmpl")
        active_agr = await _make_agreement(db, carrier.id, tmpl.id, status="pending")
        archived_agr = await _make_agreement(
            db,
            carrier.id,
            tmpl.id,
            status="pending",
            archived_at=datetime.now(UTC),
        )

        resp = await client.get(
            "/api/v1/esign/my-agreements",
            headers={"Authorization": f"Bearer {token}"},
        )

        assert resp.status_code == 200
        data = resp.json()
        returned_ids = {item["id"] for item in data["items"]}
        assert active_agr.id in returned_ids
        assert archived_agr.id not in returned_ids

    # ------------------------------------------------------------------
    # Pagination fields
    # ------------------------------------------------------------------

    @pytest.mark.asyncio
    async def test_response_has_pagination_fields(
        self,
        client: AsyncClient,
        db: AsyncSession,
    ):
        """Response includes page, size, total, pages fields."""
        _, token = await _make_user(db, email="paginate_ma@example.com")

        resp = await client.get(
            "/api/v1/esign/my-agreements",
            headers={"Authorization": f"Bearer {token}"},
        )

        assert resp.status_code == 200
        data = resp.json()
        for key in ("total", "items", "page", "size", "pages"):
            assert key in data, f"Missing key: {key}"

    @pytest.mark.asyncio
    async def test_custom_page_size_respected_when_empty(
        self,
        client: AsyncClient,
        db: AsyncSession,
    ):
        """When user has no carriers, the size param from the request is reflected."""
        _, token = await _make_user(db, email="custom_size@example.com")

        resp = await client.get(
            "/api/v1/esign/my-agreements?size=25",
            headers={"Authorization": f"Bearer {token}"},
        )

        assert resp.status_code == 200
        data = resp.json()
        # size should reflect the requested value, not a hardcoded 50
        assert data["size"] == 25


# ---------------------------------------------------------------------------
# TestMyAgreementStatsEndpoint — GET /api/v1/esign/my-stats
# ---------------------------------------------------------------------------


class TestMyAgreementStatsEndpoint:
    """Tests for GET /api/v1/esign/my-stats"""

    # ------------------------------------------------------------------
    # 401 — unauthenticated
    # ------------------------------------------------------------------

    @pytest.mark.asyncio
    async def test_unauthenticated_returns_401(self, client: AsyncClient):
        """No JWT → 401 Unauthorized."""
        resp = await client.get("/api/v1/esign/my-stats")
        assert resp.status_code == 401

    # ------------------------------------------------------------------
    # Empty result — user with no carrier memberships
    # ------------------------------------------------------------------

    @pytest.mark.asyncio
    async def test_user_with_no_memberships_returns_zero_stats(
        self,
        client: AsyncClient,
        db: AsyncSession,
    ):
        """A user who belongs to zero carriers gets all-zero counts, not an error."""
        _, token = await _make_user(db, email="stats_nomember@example.com")

        resp = await client.get(
            "/api/v1/esign/my-stats",
            headers={"Authorization": f"Bearer {token}"},
        )

        assert resp.status_code == 200
        data = resp.json()
        assert data["pending"] == 0
        assert data["partially_signed"] == 0
        assert data["completed"] == 0
        assert data["voided"] == 0
        assert data["total"] == 0

    # ------------------------------------------------------------------
    # Correct aggregation across user's carriers
    # ------------------------------------------------------------------

    @pytest.mark.asyncio
    async def test_stats_aggregated_across_own_carriers(
        self,
        client: AsyncClient,
        db: AsyncSession,
    ):
        """Stats aggregate counts from all the user's carriers."""
        carrier_a = await _make_carrier(db, name="Stats Alpha", usdot="MS1001")
        carrier_b = await _make_carrier(db, name="Stats Beta", usdot="MS1002")

        user, token = await _make_user(db, email="stats_agg@example.com")
        await _give_carrier_access(db, user, carrier_a)
        await _give_carrier_access(db, user, carrier_b)

        tmpl_a = await _make_template(db, carrier_a.id, name="Stats Tmpl A")
        tmpl_b = await _make_template(db, carrier_b.id, name="Stats Tmpl B")

        # carrier A: 1 pending, 1 completed
        await _make_agreement(db, carrier_a.id, tmpl_a.id, status="pending")
        await _make_agreement(db, carrier_a.id, tmpl_a.id, status="completed")

        # carrier B: 1 voided
        await _make_agreement(db, carrier_b.id, tmpl_b.id, status="voided")

        resp = await client.get(
            "/api/v1/esign/my-stats",
            headers={"Authorization": f"Bearer {token}"},
        )

        assert resp.status_code == 200
        data = resp.json()
        assert data["pending"] == 1
        assert data["completed"] == 1
        assert data["voided"] == 1
        assert data["total"] == 3

    # ------------------------------------------------------------------
    # Tenant isolation — stats exclude other carriers' data
    # ------------------------------------------------------------------

    @pytest.mark.asyncio
    async def test_stats_exclude_other_carriers_data(
        self,
        client: AsyncClient,
        db: AsyncSession,
    ):
        """Agreements from a carrier the user does NOT belong to are excluded."""
        carrier_a = await _make_carrier(db, name="Isolation Alpha", usdot="MS2001")
        carrier_b = await _make_carrier(db, name="Isolation Beta", usdot="MS2002")

        user_a, token_a = await _make_user(db, email="isolation_a@example.com")
        await _give_carrier_access(db, user_a, carrier_a)
        # user_a has NO membership in carrier_b

        tmpl_a = await _make_template(db, carrier_a.id, name="Iso Tmpl A")
        tmpl_b = await _make_template(db, carrier_b.id, name="Iso Tmpl B")

        # carrier A (visible to user_a): 1 pending
        await _make_agreement(db, carrier_a.id, tmpl_a.id, status="pending")

        # carrier B (NOT visible to user_a): 5 completed — must not be counted
        for _ in range(5):
            await _make_agreement(db, carrier_b.id, tmpl_b.id, status="completed")

        resp = await client.get(
            "/api/v1/esign/my-stats",
            headers={"Authorization": f"Bearer {token_a}"},
        )

        assert resp.status_code == 200
        data = resp.json()
        assert data["pending"] == 1
        assert data["completed"] == 0
        assert data["total"] == 1

    # ------------------------------------------------------------------
    # Archived agreements excluded from stats
    # ------------------------------------------------------------------

    @pytest.mark.asyncio
    async def test_stats_exclude_archived_agreements(
        self,
        client: AsyncClient,
        db: AsyncSession,
    ):
        """Archived agreements are excluded from stats counts."""
        carrier = await _make_carrier(db, name="Archived Stats Co", usdot="MS3001")
        user, token = await _make_user(db, email="archived_stats@example.com")
        await _give_carrier_access(db, user, carrier)

        tmpl = await _make_template(db, carrier.id, name="Archived Stats Tmpl")

        # Active agreement
        await _make_agreement(db, carrier.id, tmpl.id, status="pending")

        # Archived agreement — should NOT count
        await _make_agreement(
            db,
            carrier.id,
            tmpl.id,
            status="completed",
            archived_at=datetime.now(UTC),
        )

        resp = await client.get(
            "/api/v1/esign/my-stats",
            headers={"Authorization": f"Bearer {token}"},
        )

        assert resp.status_code == 200
        data = resp.json()
        assert data["pending"] == 1
        assert data["completed"] == 0
        assert data["total"] == 1

    # ------------------------------------------------------------------
    # Response shape — legacy + new KPI fields
    # ------------------------------------------------------------------

    @pytest.mark.asyncio
    async def test_stats_response_has_expected_fields(
        self,
        client: AsyncClient,
        db: AsyncSession,
    ):
        """Stats response includes all required legacy and new KPI fields."""
        _, token = await _make_user(db, email="stats_shape@example.com")

        resp = await client.get(
            "/api/v1/esign/my-stats",
            headers={"Authorization": f"Bearer {token}"},
        )

        assert resp.status_code == 200
        data = resp.json()
        # Legacy fields (backward compat)
        for key in ("pending", "partially_signed", "completed", "voided", "total"):
            assert key in data, f"Missing legacy key: {key}"
        # New KPI card fields (Pencil frame 11.1)
        for key in ("out_for_signature", "completed", "drafts", "dismissed"):
            assert key in data, f"Missing KPI key: {key}"

    # ------------------------------------------------------------------
    # New KPI stat card values
    # ------------------------------------------------------------------

    @pytest.mark.asyncio
    async def test_stats_kpi_out_for_signature_combines_pending_and_partially_signed(
        self,
        client: AsyncClient,
        db: AsyncSession,
    ):
        """out_for_signature = pending + partially_signed."""
        carrier = await _make_carrier(db, name="KPI Carrier", usdot="KPI001")
        user, token = await _make_user(db, email="kpi_ofs@example.com")
        await _give_carrier_access(db, user, carrier)

        tmpl = await _make_template(db, carrier.id, name="KPI Tmpl")
        await _make_agreement(db, carrier.id, tmpl.id, status="pending")
        await _make_agreement(db, carrier.id, tmpl.id, status="partially_signed")
        await _make_agreement(db, carrier.id, tmpl.id, status="completed")
        await _make_agreement(db, carrier.id, tmpl.id, status="voided")

        resp = await client.get(
            "/api/v1/esign/my-stats",
            headers={"Authorization": f"Bearer {token}"},
        )

        assert resp.status_code == 200
        data = resp.json()
        assert data["out_for_signature"] == 2  # pending + partially_signed
        assert data["completed"] == 1
        assert data["dismissed"] == 1  # voided
        assert data["drafts"] == 0  # no draft state
        assert data["total"] == 4

    @pytest.mark.asyncio
    async def test_stats_kpi_dismissed_equals_voided(
        self,
        client: AsyncClient,
        db: AsyncSession,
    ):
        """dismissed count mirrors the voided count."""
        carrier = await _make_carrier(db, name="Dismissed Carrier", usdot="DM001")
        user, token = await _make_user(db, email="kpi_dismissed@example.com")
        await _give_carrier_access(db, user, carrier)

        tmpl = await _make_template(db, carrier.id, name="Dismissed Tmpl")
        await _make_agreement(db, carrier.id, tmpl.id, status="voided")
        await _make_agreement(db, carrier.id, tmpl.id, status="voided")

        resp = await client.get(
            "/api/v1/esign/my-stats",
            headers={"Authorization": f"Bearer {token}"},
        )

        assert resp.status_code == 200
        data = resp.json()
        assert data["dismissed"] == 2
        assert data["voided"] == 2  # legacy field unchanged

    @pytest.mark.asyncio
    async def test_stats_kpi_drafts_always_zero(
        self,
        client: AsyncClient,
        db: AsyncSession,
    ):
        """drafts is always 0 — no draft/unsent state exists in the model."""
        carrier = await _make_carrier(db, name="Drafts Carrier", usdot="DR001")
        user, token = await _make_user(db, email="kpi_drafts@example.com")
        await _give_carrier_access(db, user, carrier)

        tmpl = await _make_template(db, carrier.id, name="Drafts Tmpl")
        await _make_agreement(db, carrier.id, tmpl.id, status="pending")

        resp = await client.get(
            "/api/v1/esign/my-stats",
            headers={"Authorization": f"Bearer {token}"},
        )

        assert resp.status_code == 200
        assert resp.json()["drafts"] == 0


# ---------------------------------------------------------------------------
# TestMyAgreementsTableShape — response row fields for the design table
# ---------------------------------------------------------------------------


class TestMyAgreementsTableShape:
    """Verifies MyAgreementRead carries all fields the design table needs.

    Pencil frame 11.1 table columns:
      Document   → name
      Agreement  → template_name (agreement/document type)
      Status     → status
      Updated    → updated_at
    """

    @pytest.mark.asyncio
    async def test_list_row_includes_template_name(
        self,
        client: AsyncClient,
        db: AsyncSession,
    ):
        """Each list row must include template_name for the Agreement column."""
        carrier = await _make_carrier(db, name="Shape Carrier", usdot="SH001")
        user, token = await _make_user(db, email="shape_user@example.com")
        await _give_carrier_access(db, user, carrier)

        tmpl = await _make_template(db, carrier.id, name="Employment Contract")
        await _make_agreement(db, carrier.id, tmpl.id)

        resp = await client.get(
            "/api/v1/esign/my-agreements",
            headers={"Authorization": f"Bearer {token}"},
        )

        assert resp.status_code == 200
        data = resp.json()
        assert data["total"] == 1
        item = data["items"][0]
        # Design table fields
        assert "name" in item
        assert item["template_name"] == "Employment Contract"
        assert "status" in item
        assert "updated_at" in item
        # Carrier context
        assert "carrier_id" in item
        assert "carrier_name" in item

    @pytest.mark.asyncio
    async def test_list_row_table_column_fields_all_present(
        self,
        client: AsyncClient,
        db: AsyncSession,
    ):
        """All design-required columns are present in every row."""
        carrier = await _make_carrier(db, name="Columns Carrier", usdot="CO001")
        user, token = await _make_user(db, email="columns_user@example.com")
        await _give_carrier_access(db, user, carrier)

        tmpl = await _make_template(db, carrier.id, name="Safety Agreement")
        await _make_agreement(db, carrier.id, tmpl.id, status="completed")

        resp = await client.get(
            "/api/v1/esign/my-agreements",
            headers={"Authorization": f"Bearer {token}"},
        )

        assert resp.status_code == 200
        items = resp.json()["items"]
        assert len(items) == 1
        row = items[0]
        required_fields = [
            "id",
            "carrier_id",
            "carrier_name",
            "name",
            "template_name",
            "status",
            "entity_type",
            "entity_id",
            "updated_at",
            "created_at",
        ]
        for f in required_fields:
            assert f in row, f"Missing field: {f}"
