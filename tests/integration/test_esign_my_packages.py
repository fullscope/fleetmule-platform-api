"""Integration tests for the cross-carrier GET /api/v1/esign/my-packages endpoint.

The core invariant: membership in carrier A must NEVER expose packages from
carrier B.  Each returned package must include its agreements with
per-agreement status.
"""

from datetime import UTC, datetime, timedelta

import pytest
from fleetmule_core.models.carrier import Carrier as Client
from fleetmule_core.models.carrier import UserClientMembership
from fleetmule_core.models.esign import (
    EsignAgreement,
    EsignPackage,
    EsignTemplate,
)
from fleetmule_core.models.user import SystemRoleEnum, User
from fleetmule_core.rbac.carrier_role_service import auto_assign_carrier_owner
from httpx import AsyncClient
from sqlalchemy.ext.asyncio import AsyncSession

from src.core.security import create_access_token, get_password_hash

# ---------------------------------------------------------------------------
# Shared helpers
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
        first_name="Pkg",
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


async def _make_package(
    db: AsyncSession,
    carrier_id: int,
    *,
    name: str = "Test Package",
    signer_name: str = "John Driver",
    signer_email: str = "john@example.com",
    status: str = "pending",
    archived_at: datetime | None = None,
) -> EsignPackage:
    pkg = EsignPackage(
        client_id=carrier_id,
        name=name,
        entity_type="driver",
        entity_id=1,
        signer_name=signer_name,
        signer_email=signer_email,
        status=status,
        archived_at=archived_at,
    )
    await pkg.save(db)
    return pkg


async def _make_agreement_in_package(
    db: AsyncSession,
    carrier_id: int,
    template_id: int,
    package_id: int,
    *,
    status: str = "pending",
    package_order: int = 1,
) -> EsignAgreement:
    a = EsignAgreement(
        client_id=carrier_id,
        template_id=template_id,
        entity_type="driver",
        entity_id=1,
        status=status,
        package_id=package_id,
        package_order=package_order,
    )
    await a.save(db)
    return a


# ---------------------------------------------------------------------------
# TestMyPackagesEndpoint — GET /api/v1/esign/my-packages
# ---------------------------------------------------------------------------


class TestMyPackagesEndpoint:
    """Tests for GET /api/v1/esign/my-packages"""

    # ------------------------------------------------------------------
    # 401 — unauthenticated
    # ------------------------------------------------------------------

    @pytest.mark.asyncio
    async def test_unauthenticated_returns_401(self, client: AsyncClient):
        """No JWT → 401 Unauthorized."""
        resp = await client.get("/api/v1/esign/my-packages")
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
        _, token = await _make_user(db, email="pkg_nomember@example.com")

        resp = await client.get(
            "/api/v1/esign/my-packages",
            headers={"Authorization": f"Bearer {token}"},
        )

        assert resp.status_code == 200
        data = resp.json()
        assert data["total"] == 0
        assert data["items"] == []

    # ------------------------------------------------------------------
    # Tenant isolation — user sees ONLY their own carriers' packages
    # ------------------------------------------------------------------

    @pytest.mark.asyncio
    async def test_user_sees_only_own_carrier_packages(
        self,
        client: AsyncClient,
        db: AsyncSession,
    ):
        """A user in carrier A must NOT see packages from carrier B."""
        carrier_a = await _make_carrier(db, name="Pkg Alpha", usdot="PKG1001")
        carrier_b = await _make_carrier(db, name="Pkg Beta", usdot="PKG1002")

        user_a, token_a = await _make_user(db, email="pkg_user_a@example.com")
        await _give_carrier_access(db, user_a, carrier_a)
        # user_a has NO membership in carrier_b

        pkg_a = await _make_package(db, carrier_a.id, name="Package A")
        pkg_b = await _make_package(db, carrier_b.id, name="Package B")

        resp = await client.get(
            "/api/v1/esign/my-packages",
            headers={"Authorization": f"Bearer {token_a}"},
        )

        assert resp.status_code == 200
        data = resp.json()
        returned_ids = {item["id"] for item in data["items"]}

        assert pkg_a.id in returned_ids
        assert pkg_b.id not in returned_ids

    @pytest.mark.asyncio
    async def test_user_in_both_carriers_sees_both_packages(
        self,
        client: AsyncClient,
        db: AsyncSession,
    ):
        """A user who belongs to both carriers sees packages from both."""
        carrier_a = await _make_carrier(db, name="Both Pkg Alpha", usdot="PKG2001")
        carrier_b = await _make_carrier(db, name="Both Pkg Beta", usdot="PKG2002")

        user, token = await _make_user(db, email="pkg_both_user@example.com")
        await _give_carrier_access(db, user, carrier_a)
        await _give_carrier_access(db, user, carrier_b)

        pkg_a = await _make_package(db, carrier_a.id, name="Both Package A")
        pkg_b = await _make_package(db, carrier_b.id, name="Both Package B")

        resp = await client.get(
            "/api/v1/esign/my-packages",
            headers={"Authorization": f"Bearer {token}"},
        )

        assert resp.status_code == 200
        data = resp.json()
        returned_ids = {item["id"] for item in data["items"]}
        assert pkg_a.id in returned_ids
        assert pkg_b.id in returned_ids

    # ------------------------------------------------------------------
    # Response shape — includes carrier_name and agreements array
    # ------------------------------------------------------------------

    @pytest.mark.asyncio
    async def test_response_includes_carrier_name(
        self,
        client: AsyncClient,
        db: AsyncSession,
    ):
        """Each package item must include carrier_name and carrier_id."""
        carrier = await _make_carrier(db, name="Named Pkg Carrier LLC", usdot="PKG3001")
        user, token = await _make_user(db, email="pkg_named@example.com")
        await _give_carrier_access(db, user, carrier)

        await _make_package(db, carrier.id, name="Named Package")

        resp = await client.get(
            "/api/v1/esign/my-packages",
            headers={"Authorization": f"Bearer {token}"},
        )

        assert resp.status_code == 200
        data = resp.json()
        assert data["total"] == 1
        item = data["items"][0]
        assert item["carrier_name"] == "Named Pkg Carrier LLC"
        assert item["carrier_id"] == carrier.id

    @pytest.mark.asyncio
    async def test_package_includes_agreements_with_status(
        self,
        client: AsyncClient,
        db: AsyncSession,
    ):
        """Each package must include its agreements with per-agreement status."""
        carrier = await _make_carrier(db, name="Agreements Carrier", usdot="PKG4001")
        user, token = await _make_user(db, email="pkg_agreements@example.com")
        await _give_carrier_access(db, user, carrier)

        tmpl_a = await _make_template(db, carrier.id, name="Contract A")
        tmpl_b = await _make_template(db, carrier.id, name="Contract B")

        pkg = await _make_package(db, carrier.id, name="Multi-doc Package")
        agr1 = await _make_agreement_in_package(
            db, carrier.id, tmpl_a.id, pkg.id, status="pending", package_order=1
        )
        agr2 = await _make_agreement_in_package(
            db, carrier.id, tmpl_b.id, pkg.id, status="completed", package_order=2
        )

        resp = await client.get(
            "/api/v1/esign/my-packages",
            headers={"Authorization": f"Bearer {token}"},
        )

        assert resp.status_code == 200
        data = resp.json()
        assert data["total"] == 1
        pkg_item = data["items"][0]

        assert len(pkg_item["agreements"]) == 2
        agreements_by_id = {a["id"]: a for a in pkg_item["agreements"]}

        # Check per-agreement status fields
        assert agreements_by_id[agr1.id]["status"] == "pending"
        assert agreements_by_id[agr2.id]["status"] == "completed"

        # Check template_name is present
        assert agreements_by_id[agr1.id]["template_name"] == "Contract A"
        assert agreements_by_id[agr2.id]["template_name"] == "Contract B"

    @pytest.mark.asyncio
    async def test_agreements_sorted_by_package_order(
        self,
        client: AsyncClient,
        db: AsyncSession,
    ):
        """Agreements within a package are sorted by package_order ascending."""
        carrier = await _make_carrier(db, name="Order Carrier", usdot="PKG5001")
        user, token = await _make_user(db, email="pkg_order@example.com")
        await _give_carrier_access(db, user, carrier)

        tmpl = await _make_template(db, carrier.id, name="Order Template")
        pkg = await _make_package(db, carrier.id, name="Ordered Package")

        # Create in reverse order to confirm sorting works
        await _make_agreement_in_package(
            db, carrier.id, tmpl.id, pkg.id, package_order=3
        )
        await _make_agreement_in_package(
            db, carrier.id, tmpl.id, pkg.id, package_order=1
        )
        await _make_agreement_in_package(
            db, carrier.id, tmpl.id, pkg.id, package_order=2
        )

        resp = await client.get(
            "/api/v1/esign/my-packages",
            headers={"Authorization": f"Bearer {token}"},
        )

        assert resp.status_code == 200
        pkg_item = resp.json()["items"][0]
        order_seq = [a["package_order"] for a in pkg_item["agreements"]]
        assert order_seq == [1, 2, 3]

    @pytest.mark.asyncio
    async def test_response_shape_has_all_required_fields(
        self,
        client: AsyncClient,
        db: AsyncSession,
    ):
        """Package response must include all fields required by MuleSign UI."""
        carrier = await _make_carrier(db, name="Shape Carrier", usdot="PKG6001")
        user, token = await _make_user(db, email="pkg_shape@example.com")
        await _give_carrier_access(db, user, carrier)

        tmpl = await _make_template(db, carrier.id, name="Shape Tmpl")
        pkg = await _make_package(
            db,
            carrier.id,
            name="Shape Package",
            signer_name="Shape Signer",
            signer_email="shape@example.com",
        )
        await _make_agreement_in_package(
            db, carrier.id, tmpl.id, pkg.id, status="completed"
        )

        resp = await client.get(
            "/api/v1/esign/my-packages",
            headers={"Authorization": f"Bearer {token}"},
        )

        assert resp.status_code == 200
        data = resp.json()
        item = data["items"][0]

        # Package-level fields
        for field in (
            "id",
            "uuid",
            "carrier_id",
            "carrier_name",
            "name",
            "entity_type",
            "entity_id",
            "signer_name",
            "signer_email",
            "status",
            "completed_at",
            "archived_at",
            "created_at",
            "updated_at",
            "agreements",
        ):
            assert field in item, f"Missing package field: {field}"

        # Per-agreement fields
        agr_item = item["agreements"][0]
        for field in (
            "id",
            "uuid",
            "template_id",
            "template_name",
            "name",
            "status",
            "package_order",
            "completed_at",
        ):
            assert field in agr_item, f"Missing agreement field: {field}"

    # ------------------------------------------------------------------
    # Archived filter
    # ------------------------------------------------------------------

    @pytest.mark.asyncio
    async def test_archived_packages_excluded_by_default(
        self,
        client: AsyncClient,
        db: AsyncSession,
    ):
        """By default, archived packages are excluded from results."""
        carrier = await _make_carrier(db, name="Archived Pkg Co", usdot="PKG7001")
        user, token = await _make_user(db, email="pkg_archived@example.com")
        await _give_carrier_access(db, user, carrier)

        active_pkg = await _make_package(db, carrier.id, name="Active Package")
        archived_pkg = await _make_package(
            db,
            carrier.id,
            name="Archived Package",
            archived_at=datetime.now(UTC),
        )

        resp = await client.get(
            "/api/v1/esign/my-packages",
            headers={"Authorization": f"Bearer {token}"},
        )

        assert resp.status_code == 200
        data = resp.json()
        returned_ids = {item["id"] for item in data["items"]}
        assert active_pkg.id in returned_ids
        assert archived_pkg.id not in returned_ids

    @pytest.mark.asyncio
    async def test_archived_true_returns_only_archived(
        self,
        client: AsyncClient,
        db: AsyncSession,
    ):
        """archived=true returns only archived packages."""
        carrier = await _make_carrier(db, name="Archived True Co", usdot="PKG8001")
        user, token = await _make_user(db, email="pkg_archived_true@example.com")
        await _give_carrier_access(db, user, carrier)

        active_pkg = await _make_package(db, carrier.id, name="Active Pkg")
        archived_pkg = await _make_package(
            db,
            carrier.id,
            name="Archived Pkg",
            archived_at=datetime.now(UTC),
        )

        resp = await client.get(
            "/api/v1/esign/my-packages?archived=true",
            headers={"Authorization": f"Bearer {token}"},
        )

        assert resp.status_code == 200
        data = resp.json()
        returned_ids = {item["id"] for item in data["items"]}
        assert archived_pkg.id in returned_ids
        assert active_pkg.id not in returned_ids

    # ------------------------------------------------------------------
    # Pagination
    # ------------------------------------------------------------------

    @pytest.mark.asyncio
    async def test_response_has_pagination_fields(
        self,
        client: AsyncClient,
        db: AsyncSession,
    ):
        """Response includes total, items, page, size, pages fields."""
        _, token = await _make_user(db, email="pkg_paginate@example.com")

        resp = await client.get(
            "/api/v1/esign/my-packages",
            headers={"Authorization": f"Bearer {token}"},
        )

        assert resp.status_code == 200
        data = resp.json()
        for key in ("total", "items", "page", "size", "pages"):
            assert key in data, f"Missing pagination key: {key}"

    @pytest.mark.asyncio
    async def test_pagination_limits_results(
        self,
        client: AsyncClient,
        db: AsyncSession,
    ):
        """page/size params work: size=2 returns at most 2 items."""
        carrier = await _make_carrier(db, name="Paginate Carrier", usdot="PKG9001")
        user, token = await _make_user(db, email="pkg_page_limit@example.com")
        await _give_carrier_access(db, user, carrier)

        for i in range(5):
            await _make_package(db, carrier.id, name=f"Package {i}")

        resp = await client.get(
            "/api/v1/esign/my-packages?size=2&page=1",
            headers={"Authorization": f"Bearer {token}"},
        )

        assert resp.status_code == 200
        data = resp.json()
        assert len(data["items"]) == 2
        assert data["total"] == 5
        assert data["size"] == 2

    # ------------------------------------------------------------------
    # Search filter
    # ------------------------------------------------------------------

    @pytest.mark.asyncio
    async def test_search_matches_package_name(
        self,
        client: AsyncClient,
        db: AsyncSession,
    ):
        """search=<term> filters packages by name."""
        carrier = await _make_carrier(db, name="Search Name Co", usdot="PKG10001")
        user, token = await _make_user(db, email="pkg_search_name@example.com")
        await _give_carrier_access(db, user, carrier)

        matching = await _make_package(db, carrier.id, name="Hamza Employment Package")
        non_matching = await _make_package(db, carrier.id, name="Other Package")

        resp = await client.get(
            "/api/v1/esign/my-packages?search=hamza",
            headers={"Authorization": f"Bearer {token}"},
        )

        assert resp.status_code == 200
        data = resp.json()
        returned_ids = {item["id"] for item in data["items"]}
        assert matching.id in returned_ids
        assert non_matching.id not in returned_ids

    @pytest.mark.asyncio
    async def test_search_matches_signer_name(
        self,
        client: AsyncClient,
        db: AsyncSession,
    ):
        """search=<term> filters packages by signer_name."""
        carrier = await _make_carrier(db, name="Search Signer Co", usdot="PKG11001")
        user, token = await _make_user(db, email="pkg_search_signer@example.com")
        await _give_carrier_access(db, user, carrier)

        matching = await _make_package(
            db,
            carrier.id,
            name="Driver Package",
            signer_name="Hamza Al-Rashid",
            signer_email="hamza@example.com",
        )
        non_matching = await _make_package(
            db,
            carrier.id,
            name="Other Package",
            signer_name="John Smith",
            signer_email="john@example.com",
        )

        resp = await client.get(
            "/api/v1/esign/my-packages?search=hamza",
            headers={"Authorization": f"Bearer {token}"},
        )

        assert resp.status_code == 200
        data = resp.json()
        returned_ids = {item["id"] for item in data["items"]}
        assert matching.id in returned_ids
        assert non_matching.id not in returned_ids

    @pytest.mark.asyncio
    async def test_search_matches_signer_email(
        self,
        client: AsyncClient,
        db: AsyncSession,
    ):
        """search=<term> filters packages by signer_email."""
        carrier = await _make_carrier(db, name="Search Email Co", usdot="PKG12001")
        user, token = await _make_user(db, email="pkg_search_email@example.com")
        await _give_carrier_access(db, user, carrier)

        matching = await _make_package(
            db,
            carrier.id,
            name="Email Package",
            signer_name="Driver One",
            signer_email="hamza.driver@trucking.com",
        )
        non_matching = await _make_package(
            db,
            carrier.id,
            name="Other Package",
            signer_name="Driver Two",
            signer_email="other@example.com",
        )

        resp = await client.get(
            "/api/v1/esign/my-packages?search=hamza.driver",
            headers={"Authorization": f"Bearer {token}"},
        )

        assert resp.status_code == 200
        data = resp.json()
        returned_ids = {item["id"] for item in data["items"]}
        assert matching.id in returned_ids
        assert non_matching.id not in returned_ids

    @pytest.mark.asyncio
    async def test_search_no_match_returns_empty(
        self,
        client: AsyncClient,
        db: AsyncSession,
    ):
        """A search term that matches nothing returns an empty result set."""
        carrier = await _make_carrier(db, name="No Match Pkg Co", usdot="PKG13001")
        user, token = await _make_user(db, email="pkg_search_nomatch@example.com")
        await _give_carrier_access(db, user, carrier)

        await _make_package(db, carrier.id, name="Regular Package")

        resp = await client.get(
            "/api/v1/esign/my-packages?search=xyzzynosuchterm999",
            headers={"Authorization": f"Bearer {token}"},
        )

        assert resp.status_code == 200
        data = resp.json()
        assert data["total"] == 0
        assert data["items"] == []

    @pytest.mark.asyncio
    async def test_search_is_case_insensitive(
        self,
        client: AsyncClient,
        db: AsyncSession,
    ):
        """search is case-insensitive: 'HAMZA' matches 'hamza'."""
        carrier = await _make_carrier(db, name="Case Pkg Co", usdot="PKG14001")
        user, token = await _make_user(db, email="pkg_search_case@example.com")
        await _give_carrier_access(db, user, carrier)

        matching = await _make_package(db, carrier.id, name="hamza lowercase package")

        resp = await client.get(
            "/api/v1/esign/my-packages?search=HAMZA",
            headers={"Authorization": f"Bearer {token}"},
        )

        assert resp.status_code == 200
        data = resp.json()
        returned_ids = {item["id"] for item in data["items"]}
        assert matching.id in returned_ids

    @pytest.mark.asyncio
    async def test_search_respects_tenant_isolation(
        self,
        client: AsyncClient,
        db: AsyncSession,
    ):
        """search must not leak packages from carriers the user does not belong to."""
        carrier_a = await _make_carrier(db, name="Tenant A Pkg", usdot="PKG15001")
        carrier_b = await _make_carrier(db, name="Tenant B Pkg", usdot="PKG15002")

        user_a, token_a = await _make_user(db, email="pkg_tenant_a@example.com")
        await _give_carrier_access(db, user_a, carrier_a)
        # user_a has NO membership in carrier_b

        pkg_a = await _make_package(db, carrier_a.id, name="Hamza Package Carrier A")
        pkg_b = await _make_package(db, carrier_b.id, name="Hamza Package Carrier B")

        resp = await client.get(
            "/api/v1/esign/my-packages?search=hamza",
            headers={"Authorization": f"Bearer {token_a}"},
        )

        assert resp.status_code == 200
        data = resp.json()
        returned_ids = {item["id"] for item in data["items"]}
        assert pkg_a.id in returned_ids
        assert pkg_b.id not in returned_ids

    @pytest.mark.asyncio
    async def test_search_ignores_stray_punctuation(
        self,
        client: AsyncClient,
        db: AsyncSession,
    ):
        """A mistyped "hamza[" still finds what "hamza" finds."""
        carrier = await _make_carrier(db, name="Punct Pkg Co", usdot="PKG16001")
        user, token = await _make_user(db, email="pkg_search_punct@example.com")
        await _give_carrier_access(db, user, carrier)

        matching = await _make_package(db, carrier.id, name="Hamza Onboarding")
        non_matching = await _make_package(db, carrier.id, name="Regular Package")

        resp = await client.get(
            "/api/v1/esign/my-packages",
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
        carrier = await _make_carrier(db, name="Terms Pkg Co", usdot="PKG17001")
        user, token = await _make_user(db, email="pkg_search_terms@example.com")
        await _give_carrier_access(db, user, carrier)

        matching = await _make_package(
            db, carrier.id, name="Onboarding", signer_name="Hamza Driver"
        )
        partial = await _make_package(
            db, carrier.id, name="Onboarding", signer_name="Jane Doe"
        )

        resp = await client.get(
            "/api/v1/esign/my-packages",
            params={"search": "onboarding hamza"},
            headers={"Authorization": f"Bearer {token}"},
        )

        assert resp.status_code == 200
        returned_ids = {item["id"] for item in resp.json()["items"]}
        assert matching.id in returned_ids
        assert partial.id not in returned_ids

    # ------------------------------------------------------------------
    # signer_token must NOT appear in response
    # ------------------------------------------------------------------

    @pytest.mark.asyncio
    async def test_signer_token_not_exposed(
        self,
        client: AsyncClient,
        db: AsyncSession,
    ):
        """signer_token must not be present in any item — it's a secret."""
        carrier = await _make_carrier(db, name="Token Carrier", usdot="PKG16001")
        user, token = await _make_user(db, email="pkg_token@example.com")
        await _give_carrier_access(db, user, carrier)

        await _make_package(db, carrier.id, name="Token Test Package")

        resp = await client.get(
            "/api/v1/esign/my-packages",
            headers={"Authorization": f"Bearer {token}"},
        )

        assert resp.status_code == 200
        for item in resp.json()["items"]:
            assert "signer_token" not in item, "signer_token must not be exposed"


class TestMyPackagesCarrierScope:
    """carrier_id on /my-packages — the MuleSign carrier chip filters server-side."""

    @pytest.mark.asyncio
    async def test_carrier_id_returns_only_that_carriers_packages(
        self,
        client: AsyncClient,
        db: AsyncSession,
    ):
        carrier_a = await _make_carrier(db, name="Pkg Scope A", usdot="PKGC1001")
        carrier_b = await _make_carrier(db, name="Pkg Scope B", usdot="PKGC1002")
        user, token = await _make_user(db, email="pkg_scope@example.com")
        await _give_carrier_access(db, user, carrier_a)
        await _give_carrier_access(db, user, carrier_b)

        pkg_a = await _make_package(db, carrier_a.id, name="Scope Package A")
        await _make_package(db, carrier_b.id, name="Scope Package B")

        resp = await client.get(
            f"/api/v1/esign/my-packages?carrier_id={carrier_a.id}",
            headers={"Authorization": f"Bearer {token}"},
        )

        assert resp.status_code == 200
        data = resp.json()
        assert data["total"] == 1
        assert [item["id"] for item in data["items"]] == [pkg_a.id]

    @pytest.mark.asyncio
    async def test_carrier_id_outside_memberships_returns_empty_page(
        self,
        client: AsyncClient,
        db: AsyncSession,
    ):
        own = await _make_carrier(db, name="Pkg Scope Own", usdot="PKGC2001")
        other = await _make_carrier(db, name="Pkg Scope Other", usdot="PKGC2002")
        user, token = await _make_user(db, email="pkg_scope_outside@example.com")
        await _give_carrier_access(db, user, own)

        await _make_package(db, other.id, name="Other Tenant Package")

        resp = await client.get(
            f"/api/v1/esign/my-packages?carrier_id={other.id}",
            headers={"Authorization": f"Bearer {token}"},
        )

        assert resp.status_code == 200
        data = resp.json()
        assert data["total"] == 0
        assert data["items"] == []
