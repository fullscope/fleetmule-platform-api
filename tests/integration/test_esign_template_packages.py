"""
Integration tests for the eSign template-package feature (PR #45).

Covers the happy path and edge cases of the new send-via-`template_package_id`
flow on `POST /api/v1/carriers/{client_id}/esign/packages`:

- Happy path: a stored template package is expanded into agreements in the
  exact order defined when the template package was created.
- Archived template packages cannot be used to send.
- Providing both `template_ids` and `template_package_id` is rejected with 400.
- Cross-tenant access via `template_package_id` returns 404.
"""

import pytest
from fleetmule_core.models.carrier import Carrier as Client
from fleetmule_core.models.esign import (
    EsignAgreement,
    EsignStatus,
    EsignTemplate,
    EsignTemplatePackage,
    EsignTemplatePackageItem,
)
from fleetmule_core.models.user import User
from fleetmule_core.rbac.carrier_role_service import auto_assign_carrier_owner
from httpx import AsyncClient
from sqlalchemy.ext.asyncio import AsyncSession
from sqlmodel import select


async def _make_template(
    db,
    *,
    client_id: int,
    name: str,
    s3_key: str,
) -> EsignTemplate:
    template = EsignTemplate(
        client_id=client_id,
        name=name,
        category="contract",
        s3_key=s3_key,
        fields_definition={},
        status=EsignStatus.active,
    )
    await template.save(db)
    return template


async def _make_template_package(
    db,
    *,
    client_id: int,
    name: str,
    template_ids_in_order: list[int],
    status: EsignStatus = EsignStatus.active,
) -> EsignTemplatePackage:
    pkg = EsignTemplatePackage(
        client_id=client_id,
        name=name,
        description="test package",
        status=status,
    )
    await pkg.save(db)
    for order_idx, template_id in enumerate(template_ids_in_order, start=1):
        item = EsignTemplatePackageItem(
            package_id=pkg.id,
            template_id=template_id,
            order=order_idx,
        )
        db.add(item)
    await db.commit()
    await db.refresh(pkg)
    return pkg


class TestSendPackageViaTemplatePackageId:
    """POST /esign/packages with `template_package_id` instead of `template_ids`."""

    @pytest.mark.asyncio
    async def test_send_package_with_template_package_id_expands_in_order(
        self, client: AsyncClient, db: AsyncSession, admin_user: User, admin_token: str
    ):
        """The template package's items must be expanded into agreements in the
        order defined on the template package, NOT the natural id order.
        """
        test_client = Client(
            name="Tpl Pkg Send Co",
            usdot_number="9000001",
            driver_count=5,
            vehicle_count=5,
        )
        await test_client.save(db)
        await auto_assign_carrier_owner(db, user=admin_user, carrier=test_client)

        # Create three templates. We'll add them to the package in a NON-ascending
        # order so we can prove the package's `order` column drives expansion.
        tpl_a = await _make_template(
            db, client_id=test_client.id, name="Template A", s3_key="docs/a.pdf"
        )
        tpl_b = await _make_template(
            db, client_id=test_client.id, name="Template B", s3_key="docs/b.pdf"
        )
        tpl_c = await _make_template(
            db, client_id=test_client.id, name="Template C", s3_key="docs/c.pdf"
        )

        # Defined order: B (1), A (2), C (3)
        pkg = await _make_template_package(
            db,
            client_id=test_client.id,
            name="Onboarding Pack",
            template_ids_in_order=[tpl_b.id, tpl_a.id, tpl_c.id],
        )

        response = await client.post(
            f"/api/v1/carriers/{test_client.id}/esign/packages",
            json={
                "template_package_id": pkg.id,
                "entity_type": "driver",
                "entity_id": 0,
                "signers": [
                    {"name": "Test Signer", "email": "signer@example.com", "order": 1}
                ],
            },
            headers={"Authorization": f"Bearer {admin_token}"},
        )

        assert response.status_code == 201, response.text
        body = response.json()
        package_id = body["id"]

        # Re-load agreements from the DB ordered by package_order to verify the
        # template ids landed in the package's defined order.
        result = await db.exec(
            select(EsignAgreement)
            .where(EsignAgreement.package_id == package_id)
            .order_by(EsignAgreement.package_order)
        )
        agreements = result.all()
        assert [a.template_id for a in agreements] == [tpl_b.id, tpl_a.id, tpl_c.id]
        assert [a.package_order for a in agreements] == [1, 2, 3]

    @pytest.mark.asyncio
    async def test_send_package_with_archived_template_package_returns_404(
        self, client: AsyncClient, db: AsyncSession, admin_user: User, admin_token: str
    ):
        """An archived template package must not be usable as a send source."""
        test_client = Client(
            name="Tpl Pkg Archived Co",
            usdot_number="9000002",
            driver_count=5,
            vehicle_count=5,
        )
        await test_client.save(db)
        await auto_assign_carrier_owner(db, user=admin_user, carrier=test_client)

        tpl = await _make_template(
            db,
            client_id=test_client.id,
            name="Lone Template",
            s3_key="docs/lone.pdf",
        )
        pkg = await _make_template_package(
            db,
            client_id=test_client.id,
            name="Archived Pack",
            template_ids_in_order=[tpl.id],
            status=EsignStatus.archived,
        )

        response = await client.post(
            f"/api/v1/carriers/{test_client.id}/esign/packages",
            json={
                "template_package_id": pkg.id,
                "entity_type": "driver",
                "entity_id": 0,
                "signers": [
                    {"name": "Test Signer", "email": "signer@example.com", "order": 1}
                ],
            },
            headers={"Authorization": f"Bearer {admin_token}"},
        )

        assert response.status_code == 404
        assert "template package not found" in response.json()["detail"].lower()

    @pytest.mark.asyncio
    async def test_send_package_with_both_template_ids_and_package_id_returns_400(
        self, client: AsyncClient, db: AsyncSession, admin_user: User, admin_token: str
    ):
        """Caller must pick exactly one input mode — providing both is ambiguous
        and must be rejected with 400 to avoid silent precedence rules.
        """
        test_client = Client(
            name="Tpl Pkg Ambiguous Co",
            usdot_number="9000003",
            driver_count=5,
            vehicle_count=5,
        )
        await test_client.save(db)
        await auto_assign_carrier_owner(db, user=admin_user, carrier=test_client)

        tpl_in_pkg = await _make_template(
            db,
            client_id=test_client.id,
            name="In Package",
            s3_key="docs/in.pdf",
        )
        tpl_loose = await _make_template(
            db,
            client_id=test_client.id,
            name="Loose Template",
            s3_key="docs/loose.pdf",
        )
        pkg = await _make_template_package(
            db,
            client_id=test_client.id,
            name="Conflict Pack",
            template_ids_in_order=[tpl_in_pkg.id],
        )

        response = await client.post(
            f"/api/v1/carriers/{test_client.id}/esign/packages",
            json={
                "template_ids": [tpl_loose.id],
                "template_package_id": pkg.id,
                "entity_type": "driver",
                "entity_id": 0,
                "signers": [
                    {"name": "Test Signer", "email": "signer@example.com", "order": 1}
                ],
            },
            headers={"Authorization": f"Bearer {admin_token}"},
        )

        assert response.status_code == 400
        assert "exactly one" in response.json()["detail"].lower()

    @pytest.mark.asyncio
    async def test_send_package_with_other_tenants_template_package_returns_404(
        self, client: AsyncClient, db: AsyncSession, admin_user: User, admin_token: str
    ):
        """A `template_package_id` belonging to another tenant must surface as
        404, not as a successful expansion. Locks the cross-tenant boundary.
        """
        client_a = Client(
            name="Tpl Pkg Tenant A Co",
            usdot_number="9000004",
            driver_count=5,
            vehicle_count=5,
        )
        await client_a.save(db)

        client_b = Client(
            name="Tpl Pkg Tenant B Co",
            usdot_number="9000005",
            driver_count=5,
            vehicle_count=5,
        )
        await client_b.save(db)
        # Admin needs access to client_b (the routing client for the request)
        await auto_assign_carrier_owner(db, user=admin_user, carrier=client_b)

        tpl_a = await _make_template(
            db,
            client_id=client_a.id,
            name="Tenant A Template",
            s3_key="docs/a-only.pdf",
        )
        pkg_a = await _make_template_package(
            db,
            client_id=client_a.id,
            name="Tenant A Pack",
            template_ids_in_order=[tpl_a.id],
        )

        # Tenant B tries to send using Tenant A's template package.
        response = await client.post(
            f"/api/v1/carriers/{client_b.id}/esign/packages",
            json={
                "template_package_id": pkg_a.id,
                "entity_type": "driver",
                "entity_id": 0,
                "signers": [
                    {"name": "Test Signer", "email": "signer@example.com", "order": 1}
                ],
            },
            headers={"Authorization": f"Bearer {admin_token}"},
        )

        assert response.status_code == 404
        assert "template package not found" in response.json()["detail"].lower()


class TestTemplatePackageCrudResponseShape:
    """Regression guards for the template-package CRUD endpoints themselves.

    The create / update / archive handlers build `EsignTemplatePackageRead`
    from the in-memory SQLModel instance, which requires walking
    `pkg.items[*].template` — a nested relationship that is NOT loaded by a
    bare `db.refresh(pkg, attribute_names=["items"])` and will raise
    `sqlalchemy.exc.MissingGreenlet` if a lazy-load is attempted inside an
    async request. These tests exercise the full POST/PATCH/DELETE response
    serialization so that a future refactor that drops the eager-load will
    fail here instead of in production.
    """

    @pytest.mark.asyncio
    async def test_create_template_package_response_includes_templates_in_order(
        self, client: AsyncClient, db: AsyncSession, admin_user: User, admin_token: str
    ):
        """POST must return `templates[]` populated with name/category/order —
        this forces `items.template` to be loaded. Serializing with a
        lazy-load would raise MissingGreenlet under async.
        """
        test_client = Client(
            name="Tpl Pkg Create Co",
            usdot_number="9100001",
            driver_count=5,
            vehicle_count=5,
        )
        await test_client.save(db)
        await auto_assign_carrier_owner(db, user=admin_user, carrier=test_client)

        tpl_a = await _make_template(
            db, client_id=test_client.id, name="Create A", s3_key="docs/cr-a.pdf"
        )
        tpl_b = await _make_template(
            db, client_id=test_client.id, name="Create B", s3_key="docs/cr-b.pdf"
        )
        tpl_c = await _make_template(
            db, client_id=test_client.id, name="Create C", s3_key="docs/cr-c.pdf"
        )

        response = await client.post(
            f"/api/v1/carriers/{test_client.id}/esign/template-packages",
            json={
                "name": "New Pack",
                "description": "A reusable pack",
                # Intentionally out of ascending id order so `order` is meaningful.
                "template_ids": [tpl_c.id, tpl_a.id, tpl_b.id],
            },
            headers={"Authorization": f"Bearer {admin_token}"},
        )

        assert response.status_code == 201, response.text
        body = response.json()
        assert body["name"] == "New Pack"
        assert body["description"] == "A reusable pack"
        assert body["status"] == "active"

        templates = body["templates"]
        assert len(templates) == 3
        assert [t["id"] for t in templates] == [tpl_c.id, tpl_a.id, tpl_b.id]
        assert [t["order"] for t in templates] == [1, 2, 3]
        assert [t["name"] for t in templates] == ["Create C", "Create A", "Create B"]

    @pytest.mark.asyncio
    async def test_update_template_package_response_reflects_reordered_templates(
        self, client: AsyncClient, db: AsyncSession, admin_user: User, admin_token: str
    ):
        """PATCH that replaces `template_ids` must return the new templates in
        the submitted order, with the response shape fully serializable.
        """
        test_client = Client(
            name="Tpl Pkg Update Co",
            usdot_number="9100002",
            driver_count=5,
            vehicle_count=5,
        )
        await test_client.save(db)
        await auto_assign_carrier_owner(db, user=admin_user, carrier=test_client)

        tpl_x = await _make_template(
            db, client_id=test_client.id, name="Update X", s3_key="docs/up-x.pdf"
        )
        tpl_y = await _make_template(
            db, client_id=test_client.id, name="Update Y", s3_key="docs/up-y.pdf"
        )
        tpl_z = await _make_template(
            db, client_id=test_client.id, name="Update Z", s3_key="docs/up-z.pdf"
        )

        pkg = await _make_template_package(
            db,
            client_id=test_client.id,
            name="Original",
            template_ids_in_order=[tpl_x.id, tpl_y.id],
        )

        response = await client.patch(
            f"/api/v1/carriers/{test_client.id}/esign/template-packages/{pkg.id}",
            json={
                "name": "Renamed",
                "template_ids": [tpl_z.id, tpl_x.id, tpl_y.id],
            },
            headers={"Authorization": f"Bearer {admin_token}"},
        )

        assert response.status_code == 200, response.text
        body = response.json()
        assert body["name"] == "Renamed"

        templates = body["templates"]
        assert len(templates) == 3
        assert [t["id"] for t in templates] == [tpl_z.id, tpl_x.id, tpl_y.id]
        assert [t["order"] for t in templates] == [1, 2, 3]

    @pytest.mark.asyncio
    async def test_update_template_package_without_template_ids_keeps_templates(
        self, client: AsyncClient, db: AsyncSession, admin_user: User, admin_token: str
    ):
        """PATCH that only changes name/description must still return the
        existing templates serialized correctly (regression for the lazy-load
        bug: this path re-uses the already-loaded `pkg.items`).
        """
        test_client = Client(
            name="Tpl Pkg Meta Update Co",
            usdot_number="9100003",
            driver_count=5,
            vehicle_count=5,
        )
        await test_client.save(db)
        await auto_assign_carrier_owner(db, user=admin_user, carrier=test_client)

        tpl_1 = await _make_template(
            db, client_id=test_client.id, name="Meta 1", s3_key="docs/m1.pdf"
        )
        tpl_2 = await _make_template(
            db, client_id=test_client.id, name="Meta 2", s3_key="docs/m2.pdf"
        )

        pkg = await _make_template_package(
            db,
            client_id=test_client.id,
            name="Meta Pack",
            template_ids_in_order=[tpl_1.id, tpl_2.id],
        )

        response = await client.patch(
            f"/api/v1/carriers/{test_client.id}/esign/template-packages/{pkg.id}",
            json={"description": "Updated description only"},
            headers={"Authorization": f"Bearer {admin_token}"},
        )

        assert response.status_code == 200, response.text
        body = response.json()
        assert body["description"] == "Updated description only"

        templates = body["templates"]
        assert len(templates) == 2
        assert [t["id"] for t in templates] == [tpl_1.id, tpl_2.id]

    @pytest.mark.asyncio
    async def test_archive_template_package_response_still_includes_templates(
        self, client: AsyncClient, db: AsyncSession, admin_user: User, admin_token: str
    ):
        """DELETE (soft archive) must still serialize `templates[]`. This is
        the exact code path that failed on main with MissingGreenlet when the
        handler called `db.refresh(pkg)` — the refresh expired the `items`
        relationship and the subsequent response serialization lazy-loaded.
        """
        test_client = Client(
            name="Tpl Pkg Archive Co",
            usdot_number="9100004",
            driver_count=5,
            vehicle_count=5,
        )
        await test_client.save(db)
        await auto_assign_carrier_owner(db, user=admin_user, carrier=test_client)

        tpl_one = await _make_template(
            db, client_id=test_client.id, name="Archive One", s3_key="docs/ar1.pdf"
        )
        tpl_two = await _make_template(
            db, client_id=test_client.id, name="Archive Two", s3_key="docs/ar2.pdf"
        )

        pkg = await _make_template_package(
            db,
            client_id=test_client.id,
            name="To Archive",
            template_ids_in_order=[tpl_one.id, tpl_two.id],
        )

        response = await client.delete(
            f"/api/v1/carriers/{test_client.id}/esign/template-packages/{pkg.id}",
            headers={"Authorization": f"Bearer {admin_token}"},
        )

        assert response.status_code == 200, response.text
        body = response.json()
        assert body["status"] == "archived"

        templates = body["templates"]
        assert len(templates) == 2
        assert [t["id"] for t in templates] == [tpl_one.id, tpl_two.id]
        assert [t["order"] for t in templates] == [1, 2]

    @pytest.mark.asyncio
    async def test_get_template_package_response_includes_templates(
        self, client: AsyncClient, db: AsyncSession, admin_user: User, admin_token: str
    ):
        """GET detail serialization must include templates — already the case
        today; pinned here so a future simplification does not regress.
        """
        test_client = Client(
            name="Tpl Pkg Get Co",
            usdot_number="9100005",
            driver_count=5,
            vehicle_count=5,
        )
        await test_client.save(db)
        await auto_assign_carrier_owner(db, user=admin_user, carrier=test_client)

        tpl_first = await _make_template(
            db, client_id=test_client.id, name="Get First", s3_key="docs/gf.pdf"
        )
        tpl_second = await _make_template(
            db, client_id=test_client.id, name="Get Second", s3_key="docs/gs.pdf"
        )

        pkg = await _make_template_package(
            db,
            client_id=test_client.id,
            name="Get Pack",
            template_ids_in_order=[tpl_first.id, tpl_second.id],
        )

        response = await client.get(
            f"/api/v1/carriers/{test_client.id}/esign/template-packages/{pkg.id}",
            headers={"Authorization": f"Bearer {admin_token}"},
        )

        assert response.status_code == 200, response.text
        body = response.json()
        templates = body["templates"]
        assert [t["id"] for t in templates] == [tpl_first.id, tpl_second.id]
        assert [t["order"] for t in templates] == [1, 2]
