"""
Integration tests for the eSign template-package feature (PR #45).

Covers the happy path and edge cases of the new send-via-`template_package_id`
flow on `POST /api/v1/clients/{client_id}/esign/packages`:

- Happy path: a stored template package is expanded into agreements in the
  exact order defined when the template package was created.
- Archived template packages cannot be used to send.
- Providing both `template_ids` and `template_package_id` is rejected with 400.
- Cross-tenant access via `template_package_id` returns 404.
"""

import pytest
from httpx import AsyncClient
from sqlmodel import select

from src.db.models.client import Client
from src.db.models.esign import (
    EsignAgreement,
    EsignStatus,
    EsignTemplate,
    EsignTemplatePackage,
    EsignTemplatePackageItem,
)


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
        self, client: AsyncClient, db, admin_token: str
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
            f"/api/v1/clients/{test_client.id}/esign/packages",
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
        result = await db.execute(
            select(EsignAgreement)
            .where(EsignAgreement.package_id == package_id)
            .order_by(EsignAgreement.package_order)
        )
        agreements = result.scalars().all()
        assert [a.template_id for a in agreements] == [tpl_b.id, tpl_a.id, tpl_c.id]
        assert [a.package_order for a in agreements] == [1, 2, 3]

    @pytest.mark.asyncio
    async def test_send_package_with_archived_template_package_returns_404(
        self, client: AsyncClient, db, admin_token: str
    ):
        """An archived template package must not be usable as a send source."""
        test_client = Client(
            name="Tpl Pkg Archived Co",
            usdot_number="9000002",
            driver_count=5,
            vehicle_count=5,
        )
        await test_client.save(db)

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
            f"/api/v1/clients/{test_client.id}/esign/packages",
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
        self, client: AsyncClient, db, admin_token: str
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
            f"/api/v1/clients/{test_client.id}/esign/packages",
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
        self, client: AsyncClient, db, admin_token: str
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
            f"/api/v1/clients/{client_b.id}/esign/packages",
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
