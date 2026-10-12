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
from fleetmule_core.models.driver import Driver, DriverStatus
from fleetmule_core.models.esign import (
    EsignAgreement,
    EsignSigner,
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
    token = create_access_token(
        token_version=0, subject=user.id, expires_delta=timedelta(hours=24)
    )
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
    name: str | None = None,
    package_id: int | None = None,
) -> EsignAgreement:
    kwargs: dict = {
        "client_id": carrier_id,
        "template_id": template_id,
        "entity_type": "driver",
        "entity_id": 1,
        "status": status,
        "archived_at": archived_at,
        "package_id": package_id,
    }
    if name is not None:
        kwargs["name"] = name
    a = EsignAgreement(**kwargs)
    await a.save(db)
    return a


async def _make_signer(
    db: AsyncSession,
    agreement_id: int,
    *,
    name: str,
    email: str,
    status: str = "pending",
    order: int = 1,
) -> EsignSigner:
    s = EsignSigner(
        agreement_id=agreement_id,
        name=name,
        email=email,
        status=status,
        order=order,
    )
    await s.save(db)
    return s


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
            "package_id",
            "updated_at",
            "created_at",
        ]
        for f in required_fields:
            assert f in row, f"Missing field: {f}"

    @pytest.mark.asyncio
    async def test_list_row_package_id_null_for_standalone_agreement(
        self,
        client: AsyncClient,
        db: AsyncSession,
    ):
        """A standalone agreement (not part of a package) reports package_id=None."""
        carrier = await _make_carrier(db, name="Standalone Carrier", usdot="ST001")
        user, token = await _make_user(db, email="standalone_user@example.com")
        await _give_carrier_access(db, user, carrier)

        tmpl = await _make_template(db, carrier.id, name="Standalone Agreement")
        await _make_agreement(db, carrier.id, tmpl.id)

        resp = await client.get(
            "/api/v1/esign/my-agreements",
            headers={"Authorization": f"Bearer {token}"},
        )

        assert resp.status_code == 200
        items = resp.json()["items"]
        assert len(items) == 1
        assert items[0]["package_id"] is None

    @pytest.mark.asyncio
    async def test_list_row_package_id_set_for_package_child_agreement(
        self,
        client: AsyncClient,
        db: AsyncSession,
    ):
        """An agreement that belongs to a package exposes its parent package_id.

        The frontend uses this to hide the "Notify Again" action on package
        children, since the agreement-level notify endpoint rejects those
        (400) — notify must be triggered at the package level instead.
        """
        from fleetmule_core.models.esign import EsignPackage

        carrier = await _make_carrier(db, name="Package Carrier", usdot="PK001")
        user, token = await _make_user(db, email="package_user@example.com")
        await _give_carrier_access(db, user, carrier)

        pkg = EsignPackage(
            client_id=carrier.id,
            name="Onboarding Package",
            entity_type="driver",
            entity_id=1,
            signer_name="John Driver",
            signer_email="john@example.com",
            status="pending",
        )
        await pkg.save(db)

        tmpl = await _make_template(db, carrier.id, name="Package Item Template")
        await _make_agreement(db, carrier.id, tmpl.id, package_id=pkg.id)

        resp = await client.get(
            "/api/v1/esign/my-agreements",
            headers={"Authorization": f"Bearer {token}"},
        )

        assert resp.status_code == 200
        items = resp.json()["items"]
        assert len(items) == 1
        assert items[0]["package_id"] == pkg.id


# ---------------------------------------------------------------------------
# TestMyAgreementsSearch — GET /api/v1/esign/my-agreements?search=
# ---------------------------------------------------------------------------


class TestMyAgreementsSearch:
    """Tests for the search param on GET /api/v1/esign/my-agreements.

    The search filter must match against:
      - agreement name
      - template name
      - carrier name
      - signer name
      - signer email
    and must respect tenant isolation (carrier_ids scope).
    """

    # ------------------------------------------------------------------
    # Match by agreement name
    # ------------------------------------------------------------------

    @pytest.mark.asyncio
    async def test_search_matches_agreement_name(
        self,
        client: AsyncClient,
        db: AsyncSession,
    ):
        """search=<term> returns agreements whose name contains the term."""
        carrier = await _make_carrier(db, name="Agr Name Co", usdot="SR1001")
        user, token = await _make_user(db, email="search_agrname@example.com")
        await _give_carrier_access(db, user, carrier)

        tmpl = await _make_template(db, carrier.id, name="Generic Template")
        matching = await _make_agreement(
            db, carrier.id, tmpl.id, name="Hamza Employment Contract"
        )
        non_matching = await _make_agreement(
            db, carrier.id, tmpl.id, name="Other Driver Agreement"
        )

        resp = await client.get(
            "/api/v1/esign/my-agreements?search=hamza",
            headers={"Authorization": f"Bearer {token}"},
        )

        assert resp.status_code == 200
        data = resp.json()
        returned_ids = {item["id"] for item in data["items"]}
        assert matching.id in returned_ids
        assert non_matching.id not in returned_ids

    # ------------------------------------------------------------------
    # Match by template name
    # ------------------------------------------------------------------

    @pytest.mark.asyncio
    async def test_search_matches_template_name(
        self,
        client: AsyncClient,
        db: AsyncSession,
    ):
        """search=<term> returns agreements whose template name contains the term."""
        carrier = await _make_carrier(db, name="Tmpl Search Co", usdot="SR2001")
        user, token = await _make_user(db, email="search_tmplname@example.com")
        await _give_carrier_access(db, user, carrier)

        matching_tmpl = await _make_template(
            db, carrier.id, name="Hamza Safety Checklist"
        )
        other_tmpl = await _make_template(
            db, carrier.id, name="Standard Employment Form"
        )
        matching = await _make_agreement(db, carrier.id, matching_tmpl.id)
        non_matching = await _make_agreement(db, carrier.id, other_tmpl.id)

        resp = await client.get(
            "/api/v1/esign/my-agreements?search=safety+checklist",
            headers={"Authorization": f"Bearer {token}"},
        )

        assert resp.status_code == 200
        data = resp.json()
        returned_ids = {item["id"] for item in data["items"]}
        assert matching.id in returned_ids
        assert non_matching.id not in returned_ids

    # ------------------------------------------------------------------
    # Match by carrier name
    # ------------------------------------------------------------------

    @pytest.mark.asyncio
    async def test_search_matches_carrier_name(
        self,
        client: AsyncClient,
        db: AsyncSession,
    ):
        """search=<term> returns agreements whose carrier name contains the term."""
        carrier_match = await _make_carrier(
            db, name="Hamza Trucking LLC", usdot="SR3001"
        )
        carrier_other = await _make_carrier(
            db, name="Other Logistics Inc", usdot="SR3002"
        )

        user, token = await _make_user(db, email="search_carriername@example.com")
        await _give_carrier_access(db, user, carrier_match)
        await _give_carrier_access(db, user, carrier_other)

        tmpl_match = await _make_template(db, carrier_match.id, name="Match Tmpl")
        tmpl_other = await _make_template(db, carrier_other.id, name="Other Tmpl")
        matching = await _make_agreement(db, carrier_match.id, tmpl_match.id)
        non_matching = await _make_agreement(db, carrier_other.id, tmpl_other.id)

        resp = await client.get(
            "/api/v1/esign/my-agreements?search=hamza+trucking",
            headers={"Authorization": f"Bearer {token}"},
        )

        assert resp.status_code == 200
        data = resp.json()
        returned_ids = {item["id"] for item in data["items"]}
        assert matching.id in returned_ids
        assert non_matching.id not in returned_ids

    # ------------------------------------------------------------------
    # Match by signer name
    # ------------------------------------------------------------------

    @pytest.mark.asyncio
    async def test_search_matches_signer_name(
        self,
        client: AsyncClient,
        db: AsyncSession,
    ):
        """search=<signer_name> returns agreements where ANY signer name matches."""
        carrier = await _make_carrier(db, name="Signer Name Co", usdot="SR4001")
        user, token = await _make_user(db, email="search_signername@example.com")
        await _give_carrier_access(db, user, carrier)

        tmpl = await _make_template(db, carrier.id, name="Signer Tmpl")
        matching_agr = await _make_agreement(db, carrier.id, tmpl.id)
        non_matching_agr = await _make_agreement(db, carrier.id, tmpl.id)

        await _make_signer(
            db,
            matching_agr.id,
            name="Hamza Al-Rashid",
            email="hamza@example.com",
        )
        await _make_signer(
            db,
            non_matching_agr.id,
            name="John Smith",
            email="john@example.com",
        )

        resp = await client.get(
            "/api/v1/esign/my-agreements?search=hamza",
            headers={"Authorization": f"Bearer {token}"},
        )

        assert resp.status_code == 200
        data = resp.json()
        returned_ids = {item["id"] for item in data["items"]}
        assert matching_agr.id in returned_ids
        assert non_matching_agr.id not in returned_ids

    # ------------------------------------------------------------------
    # Match by signer email
    # ------------------------------------------------------------------

    @pytest.mark.asyncio
    async def test_search_matches_signer_email(
        self,
        client: AsyncClient,
        db: AsyncSession,
    ):
        """search=<email> returns agreements where ANY signer email matches."""
        carrier = await _make_carrier(db, name="Signer Email Co", usdot="SR5001")
        user, token = await _make_user(db, email="search_signeremail@example.com")
        await _give_carrier_access(db, user, carrier)

        tmpl = await _make_template(db, carrier.id, name="Email Signer Tmpl")
        matching_agr = await _make_agreement(db, carrier.id, tmpl.id)
        non_matching_agr = await _make_agreement(db, carrier.id, tmpl.id)

        await _make_signer(
            db,
            matching_agr.id,
            name="Some Driver",
            email="hamza.driver@truckingco.com",
        )
        await _make_signer(
            db,
            non_matching_agr.id,
            name="Other Driver",
            email="other.driver@example.com",
        )

        resp = await client.get(
            "/api/v1/esign/my-agreements?search=hamza.driver",
            headers={"Authorization": f"Bearer {token}"},
        )

        assert resp.status_code == 200
        data = resp.json()
        returned_ids = {item["id"] for item in data["items"]}
        assert matching_agr.id in returned_ids
        assert non_matching_agr.id not in returned_ids

    # ------------------------------------------------------------------
    # Non-matching search returns empty
    # ------------------------------------------------------------------

    @pytest.mark.asyncio
    async def test_search_no_match_returns_empty(
        self,
        client: AsyncClient,
        db: AsyncSession,
    ):
        """A search term that matches nothing returns an empty result set."""
        carrier = await _make_carrier(db, name="No Match Co", usdot="SR6001")
        user, token = await _make_user(db, email="search_nomatch@example.com")
        await _give_carrier_access(db, user, carrier)

        tmpl = await _make_template(db, carrier.id, name="Regular Template")
        await _make_agreement(db, carrier.id, tmpl.id, name="Standard Agreement")

        resp = await client.get(
            "/api/v1/esign/my-agreements?search=xyzzynosuchterm999",
            headers={"Authorization": f"Bearer {token}"},
        )

        assert resp.status_code == 200
        data = resp.json()
        assert data["total"] == 0
        assert data["items"] == []

    # ------------------------------------------------------------------
    # Search is case-insensitive
    # ------------------------------------------------------------------

    @pytest.mark.asyncio
    async def test_search_is_case_insensitive(
        self,
        client: AsyncClient,
        db: AsyncSession,
    ):
        """search is case-insensitive (ILIKE): 'HAMZA' matches 'hamza'."""
        carrier = await _make_carrier(db, name="Case Insensitive Co", usdot="SR7001")
        user, token = await _make_user(db, email="search_case@example.com")
        await _give_carrier_access(db, user, carrier)

        tmpl = await _make_template(db, carrier.id, name="Case Tmpl")
        matching_agr = await _make_agreement(db, carrier.id, tmpl.id)
        await _make_signer(
            db,
            matching_agr.id,
            name="hamza lowercase",
            email="hamza@example.com",
        )

        resp = await client.get(
            "/api/v1/esign/my-agreements?search=HAMZA",
            headers={"Authorization": f"Bearer {token}"},
        )

        assert resp.status_code == 200
        data = resp.json()
        returned_ids = {item["id"] for item in data["items"]}
        assert matching_agr.id in returned_ids

    # ------------------------------------------------------------------
    # Search combined with agreement_status filter
    # ------------------------------------------------------------------

    @pytest.mark.asyncio
    async def test_search_combined_with_agreement_status(
        self,
        client: AsyncClient,
        db: AsyncSession,
    ):
        """search + agreement_status must both apply (intersection, not union)."""
        carrier = await _make_carrier(db, name="Combined Filter Co", usdot="SR8001")
        user, token = await _make_user(db, email="search_combined@example.com")
        await _give_carrier_access(db, user, carrier)

        tmpl = await _make_template(db, carrier.id, name="Combined Tmpl")

        # Agreement that matches search but NOT status
        pending_agr = await _make_agreement(
            db, carrier.id, tmpl.id, name="Hamza Pending Doc", status="pending"
        )
        # Agreement that matches BOTH search and status
        completed_agr = await _make_agreement(
            db, carrier.id, tmpl.id, name="Hamza Completed Doc", status="completed"
        )
        # Agreement that matches status but NOT search
        other_agr = await _make_agreement(
            db, carrier.id, tmpl.id, name="Other Completed Doc", status="completed"
        )

        resp = await client.get(
            "/api/v1/esign/my-agreements?search=hamza&agreement_status=completed",
            headers={"Authorization": f"Bearer {token}"},
        )

        assert resp.status_code == 200
        data = resp.json()
        returned_ids = {item["id"] for item in data["items"]}
        assert completed_agr.id in returned_ids
        assert pending_agr.id not in returned_ids
        assert other_agr.id not in returned_ids

    # ------------------------------------------------------------------
    # Tenant isolation preserved under search
    # ------------------------------------------------------------------

    @pytest.mark.asyncio
    async def test_search_respects_tenant_isolation(
        self,
        client: AsyncClient,
        db: AsyncSession,
    ):
        """search must not leak agreements from carriers the user doesn't belong to."""
        carrier_a = await _make_carrier(db, name="Tenant A Trucking", usdot="SR9001")
        carrier_b = await _make_carrier(db, name="Tenant B Logistics", usdot="SR9002")

        user_a, token_a = await _make_user(db, email="tenant_a_search@example.com")
        await _give_carrier_access(db, user_a, carrier_a)
        # user_a has NO membership in carrier_b

        tmpl_a = await _make_template(db, carrier_a.id, name="Tenant A Tmpl")
        tmpl_b = await _make_template(db, carrier_b.id, name="Tenant B Tmpl")

        agr_a = await _make_agreement(
            db, carrier_a.id, tmpl_a.id, name="Hamza Contract A"
        )
        agr_b = await _make_agreement(
            db, carrier_b.id, tmpl_b.id, name="Hamza Contract B"
        )

        resp = await client.get(
            "/api/v1/esign/my-agreements?search=hamza",
            headers={"Authorization": f"Bearer {token_a}"},
        )

        assert resp.status_code == 200
        data = resp.json()
        returned_ids = {item["id"] for item in data["items"]}
        assert agr_a.id in returned_ids
        assert agr_b.id not in returned_ids

    # ------------------------------------------------------------------
    # No search param — original behavior unchanged
    # ------------------------------------------------------------------

    @pytest.mark.asyncio
    async def test_no_search_param_returns_all_agreements(
        self,
        client: AsyncClient,
        db: AsyncSession,
    ):
        """Omitting search returns all agreements (no filtering by name/signer)."""
        carrier = await _make_carrier(db, name="No Search Co", usdot="SR10001")
        user, token = await _make_user(db, email="search_absent@example.com")
        await _give_carrier_access(db, user, carrier)

        tmpl = await _make_template(db, carrier.id, name="No Search Tmpl")
        agr1 = await _make_agreement(db, carrier.id, tmpl.id, name="First Agreement")
        agr2 = await _make_agreement(db, carrier.id, tmpl.id, name="Second Agreement")

        resp = await client.get(
            "/api/v1/esign/my-agreements",
            headers={"Authorization": f"Bearer {token}"},
        )

        assert resp.status_code == 200
        data = resp.json()
        returned_ids = {item["id"] for item in data["items"]}
        assert agr1.id in returned_ids
        assert agr2.id in returned_ids

    # ------------------------------------------------------------------
    # Agreement matches if ANY signer matches (not requiring all signers)
    # ------------------------------------------------------------------

    @pytest.mark.asyncio
    async def test_search_matches_if_any_signer_matches(
        self,
        client: AsyncClient,
        db: AsyncSession,
    ):
        """An agreement with multiple signers must appear if ANY signer matches."""
        carrier = await _make_carrier(db, name="Multi Signer Co", usdot="SR11001")
        user, token = await _make_user(db, email="search_anysigner@example.com")
        await _give_carrier_access(db, user, carrier)

        tmpl = await _make_template(db, carrier.id, name="Multi Signer Tmpl")
        agr = await _make_agreement(db, carrier.id, tmpl.id)

        # Two signers — only one matches the search term
        await _make_signer(
            db,
            agr.id,
            name="Hamza Al-Rashid",
            email="hamza@example.com",
            status="signed",
        )
        await _make_signer(
            db,
            agr.id,
            name="Jane Doe",
            email="jane@example.com",
            status="pending",
        )

        resp = await client.get(
            "/api/v1/esign/my-agreements?search=hamza",
            headers={"Authorization": f"Bearer {token}"},
        )

        assert resp.status_code == 200
        data = resp.json()
        returned_ids = {item["id"] for item in data["items"]}
        assert agr.id in returned_ids

    # ------------------------------------------------------------------
    # Tolerant search — terms, not one literal substring
    # ------------------------------------------------------------------

    @pytest.mark.asyncio
    async def test_search_ignores_stray_punctuation(
        self,
        client: AsyncClient,
        db: AsyncSession,
    ):
        """A mistyped "hamza[" still finds what "hamza" finds."""
        carrier = await _make_carrier(db, name="Stray Punct Co", usdot="SR12001")
        user, token = await _make_user(db, email="search_punct@example.com")
        await _give_carrier_access(db, user, carrier)

        tmpl = await _make_template(db, carrier.id, name="Generic Template")
        matching = await _make_agreement(
            db, carrier.id, tmpl.id, name="Hamza Employment Contract"
        )
        non_matching = await _make_agreement(
            db, carrier.id, tmpl.id, name="Other Driver Agreement"
        )

        resp = await client.get(
            "/api/v1/esign/my-agreements",
            params={"search": "hamza["},
            headers={"Authorization": f"Bearer {token}"},
        )

        assert resp.status_code == 200
        returned_ids = {item["id"] for item in resp.json()["items"]}
        assert matching.id in returned_ids
        assert non_matching.id not in returned_ids

    @pytest.mark.asyncio
    async def test_search_requires_every_term_across_fields(
        self,
        client: AsyncClient,
        db: AsyncSession,
    ):
        """Each term may match a different field, but every term must match."""
        carrier = await _make_carrier(db, name="Multi Term Co", usdot="SR13001")
        user, token = await _make_user(db, email="search_terms@example.com")
        await _give_carrier_access(db, user, carrier)

        tmpl = await _make_template(db, carrier.id, name="Generic Template")
        matching = await _make_agreement(
            db, carrier.id, tmpl.id, name="Employment Contract"
        )
        partial = await _make_agreement(
            db, carrier.id, tmpl.id, name="Employment Contract"
        )
        await _make_signer(db, matching.id, name="Hamza Driver", email="h@x.com")
        await _make_signer(db, partial.id, name="Jane Doe", email="j@x.com")

        resp = await client.get(
            "/api/v1/esign/my-agreements",
            params={"search": "contract, hamza"},
            headers={"Authorization": f"Bearer {token}"},
        )

        assert resp.status_code == 200
        returned_ids = {item["id"] for item in resp.json()["items"]}
        assert matching.id in returned_ids
        assert partial.id not in returned_ids

    @pytest.mark.asyncio
    async def test_search_of_only_punctuation_returns_all_agreements(
        self,
        client: AsyncClient,
        db: AsyncSession,
    ):
        """A search with no terms in it filters nothing, like an empty one."""
        carrier = await _make_carrier(db, name="No Terms Co", usdot="SR14001")
        user, token = await _make_user(db, email="search_noterms@example.com")
        await _give_carrier_access(db, user, carrier)

        tmpl = await _make_template(db, carrier.id, name="Generic Template")
        agr_a = await _make_agreement(db, carrier.id, tmpl.id, name="Alpha")
        agr_b = await _make_agreement(db, carrier.id, tmpl.id, name="Beta")

        resp = await client.get(
            "/api/v1/esign/my-agreements",
            params={"search": "[ ]"},
            headers={"Authorization": f"Bearer {token}"},
        )

        assert resp.status_code == 200
        returned_ids = {item["id"] for item in resp.json()["items"]}
        assert {agr_a.id, agr_b.id} <= returned_ids


# ---------------------------------------------------------------------------
# TestMyAgreementsSignerFields — signer_name / signer_email in response
# ---------------------------------------------------------------------------


class TestMyAgreementsSignerFields:
    """Verifies that MyAgreementRead exposes signer_name and signer_email.

    Design requirement (Pencil frame 11.1): the SIGNER column shows the
    primary signer's avatar + name.  The primary signer is the one with the
    lowest ``order`` value among the agreement's signers.
    """

    # ------------------------------------------------------------------
    # Agreement WITH a signer — fields are populated
    # ------------------------------------------------------------------

    @pytest.mark.asyncio
    async def test_signer_fields_populated_when_signer_exists(
        self,
        client: AsyncClient,
        db: AsyncSession,
    ):
        """signer_name and signer_email are non-null when the agreement has a signer."""
        carrier = await _make_carrier(db, name="Signer Field Co", usdot="SF1001")
        user, token = await _make_user(db, email="signer_field@example.com")
        await _give_carrier_access(db, user, carrier)

        tmpl = await _make_template(db, carrier.id, name="Signer Field Tmpl")
        agr = await _make_agreement(db, carrier.id, tmpl.id)
        await _make_signer(
            db,
            agr.id,
            name="Alice Driver",
            email="alice@trucking.com",
            order=1,
        )

        resp = await client.get(
            "/api/v1/esign/my-agreements",
            headers={"Authorization": f"Bearer {token}"},
        )

        assert resp.status_code == 200
        items = resp.json()["items"]
        assert len(items) == 1
        row = items[0]
        assert row["signer_name"] == "Alice Driver"
        assert row["signer_email"] == "alice@trucking.com"

    # ------------------------------------------------------------------
    # Agreement WITHOUT signers — fields are null
    # ------------------------------------------------------------------

    @pytest.mark.asyncio
    async def test_signer_fields_null_when_no_signers(
        self,
        client: AsyncClient,
        db: AsyncSession,
    ):
        """signer_name and signer_email are null when the agreement has no signers."""
        carrier = await _make_carrier(db, name="No Signer Co", usdot="SF2001")
        user, token = await _make_user(db, email="no_signer_field@example.com")
        await _give_carrier_access(db, user, carrier)

        tmpl = await _make_template(db, carrier.id, name="No Signer Tmpl")
        await _make_agreement(db, carrier.id, tmpl.id)
        # No signer created for this agreement

        resp = await client.get(
            "/api/v1/esign/my-agreements",
            headers={"Authorization": f"Bearer {token}"},
        )

        assert resp.status_code == 200
        items = resp.json()["items"]
        assert len(items) == 1
        row = items[0]
        assert row["signer_name"] is None
        assert row["signer_email"] is None

    # ------------------------------------------------------------------
    # Multiple signers — primary is the one with the lowest order
    # ------------------------------------------------------------------

    @pytest.mark.asyncio
    async def test_primary_signer_is_lowest_order_when_multiple_signers(
        self,
        client: AsyncClient,
        db: AsyncSession,
    ):
        """With multiple signers, signer_name/signer_email come from the lowest-order signer."""
        carrier = await _make_carrier(db, name="Multi Order Co", usdot="SF3001")
        user, token = await _make_user(db, email="multi_order_signer@example.com")
        await _give_carrier_access(db, user, carrier)

        tmpl = await _make_template(db, carrier.id, name="Multi Order Tmpl")
        agr = await _make_agreement(db, carrier.id, tmpl.id)

        # Create signers with different orders — order=2 first to confirm we
        # pick by value, not insertion sequence.
        await _make_signer(
            db,
            agr.id,
            name="Bob Second",
            email="bob@trucking.com",
            order=2,
        )
        await _make_signer(
            db,
            agr.id,
            name="Alice Primary",
            email="alice.primary@trucking.com",
            order=1,
        )

        resp = await client.get(
            "/api/v1/esign/my-agreements",
            headers={"Authorization": f"Bearer {token}"},
        )

        assert resp.status_code == 200
        items = resp.json()["items"]
        assert len(items) == 1
        row = items[0]
        # Primary signer is order=1 (Alice), NOT order=2 (Bob)
        assert row["signer_name"] == "Alice Primary"
        assert row["signer_email"] == "alice.primary@trucking.com"

    # ------------------------------------------------------------------
    # signer_name / signer_email present in response schema
    # ------------------------------------------------------------------

    @pytest.mark.asyncio
    async def test_signer_fields_present_in_response_schema(
        self,
        client: AsyncClient,
        db: AsyncSession,
    ):
        """signer_name and signer_email keys are always present in every row."""
        carrier = await _make_carrier(db, name="Schema Check Co", usdot="SF4001")
        user, token = await _make_user(db, email="schema_check_signer@example.com")
        await _give_carrier_access(db, user, carrier)

        tmpl = await _make_template(db, carrier.id, name="Schema Check Tmpl")
        await _make_agreement(db, carrier.id, tmpl.id)

        resp = await client.get(
            "/api/v1/esign/my-agreements",
            headers={"Authorization": f"Bearer {token}"},
        )

        assert resp.status_code == 200
        items = resp.json()["items"]
        assert len(items) == 1
        row = items[0]
        assert "signer_name" in row
        assert "signer_email" in row

    # ------------------------------------------------------------------
    # N+1 regression — multiple agreements load correctly in one request
    # ------------------------------------------------------------------

    @pytest.mark.asyncio
    async def test_no_n_plus_1_multiple_agreements_with_signers(
        self,
        client: AsyncClient,
        db: AsyncSession,
    ):
        """Multiple agreements with signers all have signer fields populated correctly."""
        carrier = await _make_carrier(db, name="N+1 Check Co", usdot="SF5001")
        user, token = await _make_user(db, email="n_plus_1_signer@example.com")
        await _give_carrier_access(db, user, carrier)

        tmpl = await _make_template(db, carrier.id, name="N+1 Tmpl")

        # Create 3 agreements each with a distinct signer
        agr1 = await _make_agreement(db, carrier.id, tmpl.id)
        agr2 = await _make_agreement(db, carrier.id, tmpl.id)
        agr3 = await _make_agreement(db, carrier.id, tmpl.id)

        signer1 = await _make_signer(db, agr1.id, name="Driver One", email="one@co.com")
        signer2 = await _make_signer(db, agr2.id, name="Driver Two", email="two@co.com")
        # agr3 intentionally has no signer

        resp = await client.get(
            "/api/v1/esign/my-agreements",
            headers={"Authorization": f"Bearer {token}"},
        )

        assert resp.status_code == 200
        data = resp.json()
        assert data["total"] == 3

        by_id = {item["id"]: item for item in data["items"]}
        assert by_id[agr1.id]["signer_name"] == signer1.name
        assert by_id[agr1.id]["signer_email"] == signer1.email
        assert by_id[agr2.id]["signer_name"] == signer2.name
        assert by_id[agr2.id]["signer_email"] == signer2.email
        assert by_id[agr3.id]["signer_name"] is None
        assert by_id[agr3.id]["signer_email"] is None


# ---------------------------------------------------------------------------
# Server-side scoping — MuleSign fetches one page at a time and reads its KPI
# cards from /my-stats, so the carrier chip and the tabs must filter on the
# server rather than over rows the browser already holds.
# ---------------------------------------------------------------------------


class TestMyAgreementsServerSideScope:
    """carrier_id, repeated agreement_status, and stable paging on /my-agreements."""

    @pytest.mark.asyncio
    async def test_carrier_id_returns_only_that_carriers_agreements(
        self,
        client: AsyncClient,
        db: AsyncSession,
    ):
        carrier_a = await _make_carrier(db, name="Scope Alpha", usdot="MF1001")
        carrier_b = await _make_carrier(db, name="Scope Beta", usdot="MF1002")
        user, token = await _make_user(db, email="scope_carrier@example.com")
        await _give_carrier_access(db, user, carrier_a)
        await _give_carrier_access(db, user, carrier_b)

        tmpl_a = await _make_template(db, carrier_a.id, name="Scope Tmpl A")
        tmpl_b = await _make_template(db, carrier_b.id, name="Scope Tmpl B")
        agr_a = await _make_agreement(db, carrier_a.id, tmpl_a.id)
        await _make_agreement(db, carrier_b.id, tmpl_b.id)

        resp = await client.get(
            f"/api/v1/esign/my-agreements?carrier_id={carrier_a.id}",
            headers={"Authorization": f"Bearer {token}"},
        )

        assert resp.status_code == 200
        data = resp.json()
        assert data["total"] == 1
        assert [item["id"] for item in data["items"]] == [agr_a.id]

    @pytest.mark.asyncio
    async def test_carrier_id_outside_memberships_returns_empty_page(
        self,
        client: AsyncClient,
        db: AsyncSession,
    ):
        """Naming another tenant's carrier narrows to nothing — no leak, no error."""
        own = await _make_carrier(db, name="Scope Own", usdot="MF2001")
        other = await _make_carrier(db, name="Scope Other", usdot="MF2002")
        user, token = await _make_user(db, email="scope_outside@example.com")
        await _give_carrier_access(db, user, own)

        tmpl = await _make_template(db, other.id, name="Other Tmpl")
        await _make_agreement(db, other.id, tmpl.id)

        resp = await client.get(
            f"/api/v1/esign/my-agreements?carrier_id={other.id}",
            headers={"Authorization": f"Bearer {token}"},
        )

        assert resp.status_code == 200
        data = resp.json()
        assert data["total"] == 0
        assert data["items"] == []

    @pytest.mark.asyncio
    async def test_repeated_agreement_status_returns_each_named_status(
        self,
        client: AsyncClient,
        db: AsyncSession,
    ):
        """pending + partially_signed is the 'Out for signature' tab."""
        carrier = await _make_carrier(db, name="Scope Status", usdot="MF3001")
        user, token = await _make_user(db, email="scope_status@example.com")
        await _give_carrier_access(db, user, carrier)

        tmpl = await _make_template(db, carrier.id, name="Status Scope Tmpl")
        pending = await _make_agreement(db, carrier.id, tmpl.id, status="pending")
        partial = await _make_agreement(
            db, carrier.id, tmpl.id, status="partially_signed"
        )
        await _make_agreement(db, carrier.id, tmpl.id, status="completed")
        await _make_agreement(db, carrier.id, tmpl.id, status="voided")

        resp = await client.get(
            "/api/v1/esign/my-agreements"
            "?agreement_status=pending&agreement_status=partially_signed",
            headers={"Authorization": f"Bearer {token}"},
        )

        assert resp.status_code == 200
        data = resp.json()
        assert data["total"] == 2
        assert {item["id"] for item in data["items"]} == {pending.id, partial.id}

    @pytest.mark.asyncio
    async def test_pages_cover_every_agreement_once_when_created_at_ties(
        self,
        client: AsyncClient,
        db: AsyncSession,
    ):
        """Agreements sent together share created_at; paging must still be exact."""
        carrier = await _make_carrier(db, name="Scope Paging", usdot="MF4001")
        user, token = await _make_user(db, email="scope_paging@example.com")
        await _give_carrier_access(db, user, carrier)

        tmpl = await _make_template(db, carrier.id, name="Paging Tmpl")
        sent_at = datetime(2026, 9, 1, 12, 0, tzinfo=UTC)
        created_ids = set()
        for _ in range(5):
            a = await _make_agreement(db, carrier.id, tmpl.id)
            a.created_at = sent_at
            await a.save(db)
            created_ids.add(a.id)

        seen: list[int] = []
        for page in (1, 2, 3):
            resp = await client.get(
                f"/api/v1/esign/my-agreements?page={page}&size=2",
                headers={"Authorization": f"Bearer {token}"},
            )
            assert resp.status_code == 200
            data = resp.json()
            assert data["total"] == 5
            assert data["pages"] == 3
            seen.extend(item["id"] for item in data["items"])

        assert len(seen) == 5
        assert set(seen) == created_ids


class TestMyAgreementStatsServerSideScope:
    """carrier_id and search on /my-stats count what /my-agreements lists."""

    @pytest.mark.asyncio
    async def test_stats_carrier_id_counts_only_that_carrier(
        self,
        client: AsyncClient,
        db: AsyncSession,
    ):
        carrier_a = await _make_carrier(db, name="Stats Scope A", usdot="MF5001")
        carrier_b = await _make_carrier(db, name="Stats Scope B", usdot="MF5002")
        user, token = await _make_user(db, email="stats_scope@example.com")
        await _give_carrier_access(db, user, carrier_a)
        await _give_carrier_access(db, user, carrier_b)

        tmpl_a = await _make_template(db, carrier_a.id, name="Stats Scope Tmpl A")
        tmpl_b = await _make_template(db, carrier_b.id, name="Stats Scope Tmpl B")
        await _make_agreement(db, carrier_a.id, tmpl_a.id, status="pending")
        await _make_agreement(db, carrier_a.id, tmpl_a.id, status="completed")
        await _make_agreement(db, carrier_b.id, tmpl_b.id, status="pending")
        await _make_agreement(db, carrier_b.id, tmpl_b.id, status="voided")

        resp = await client.get(
            f"/api/v1/esign/my-stats?carrier_id={carrier_a.id}",
            headers={"Authorization": f"Bearer {token}"},
        )

        assert resp.status_code == 200
        data = resp.json()
        assert data["out_for_signature"] == 1
        assert data["completed"] == 1
        assert data["dismissed"] == 0
        assert data["total"] == 2

    @pytest.mark.asyncio
    async def test_stats_carrier_id_outside_memberships_counts_zero(
        self,
        client: AsyncClient,
        db: AsyncSession,
    ):
        own = await _make_carrier(db, name="Stats Own", usdot="MF6001")
        other = await _make_carrier(db, name="Stats Other", usdot="MF6002")
        user, token = await _make_user(db, email="stats_outside@example.com")
        await _give_carrier_access(db, user, own)

        tmpl = await _make_template(db, other.id, name="Stats Other Tmpl")
        await _make_agreement(db, other.id, tmpl.id, status="pending")

        resp = await client.get(
            f"/api/v1/esign/my-stats?carrier_id={other.id}",
            headers={"Authorization": f"Bearer {token}"},
        )

        assert resp.status_code == 200
        assert resp.json()["total"] == 0

    @pytest.mark.asyncio
    async def test_stats_search_counts_what_the_list_returns(
        self,
        client: AsyncClient,
        db: AsyncSession,
    ):
        carrier = await _make_carrier(db, name="Stats Search Co", usdot="MF7001")
        user, token = await _make_user(db, email="stats_search@example.com")
        await _give_carrier_access(db, user, carrier)

        tmpl = await _make_template(db, carrier.id, name="Stats Search Tmpl")
        await _make_agreement(
            db, carrier.id, tmpl.id, status="pending", name="Lease Zephyr"
        )
        await _make_agreement(
            db, carrier.id, tmpl.id, status="completed", name="W-9 Zephyr"
        )
        await _make_agreement(
            db, carrier.id, tmpl.id, status="pending", name="Unrelated Doc"
        )

        headers = {"Authorization": f"Bearer {token}"}
        stats = (
            await client.get("/api/v1/esign/my-stats?search=zephyr", headers=headers)
        ).json()
        listed = (
            await client.get(
                "/api/v1/esign/my-agreements?search=zephyr", headers=headers
            )
        ).json()

        assert stats["out_for_signature"] == 1
        assert stats["completed"] == 1
        assert stats["total"] == listed["total"] == 2
