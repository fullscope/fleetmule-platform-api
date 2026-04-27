"""
Integration tests for the dedicated signing-link endpoint.

`GET /api/v1/carriers/{client_id}/esign/packages/{package_id}/signing-link`
exists so authenticated managers can fetch the signer URL for an existing
package on demand. The token is intentionally absent from the package list
and detail responses to keep the secret out of generic read flows, so this
endpoint is the only post-creation way to retrieve it.

Covers:
- Happy path: returns signer_token, package_uuid, and a fully-formed
  signing URL using FRONTEND_BASE_URL.
- Cross-tenant: a client cannot retrieve another tenant's signing link
  (returns 404, not 403, to avoid leaking package existence).
- 404 for unknown package id.
- The token returned matches what's stored on the package row.
"""

import pytest
from fleetmule_core.models.carrier import Carrier as Client
from fleetmule_core.models.esign import (
    EsignAgreement,
    EsignPackage,
    EsignStatus,
    EsignTemplate,
)
from fleetmule_core.models.user import User
from fleetmule_core.rbac.carrier_role_service import auto_assign_carrier_owner
from httpx import AsyncClient
from sqlalchemy.ext.asyncio import AsyncSession

from src.settings import settings


async def _make_package_with_agreement(db, *, client_id: int, suffix: str):
    template = EsignTemplate(
        client_id=client_id,
        name=f"Signing Link Tpl {suffix}",
        category="contract",
        s3_key=f"docs/signing-link-{suffix}.pdf",
        fields_definition={},
        status=EsignStatus.active,
    )
    await template.save(db)

    package = EsignPackage(
        client_id=client_id,
        name=f"Signing Link Pkg {suffix}",
        entity_type="driver",
        entity_id=1,
        signer_name="Link Signer",
        signer_email="link-signer@example.com",
        status="pending",
    )
    await package.save(db)

    agreement = EsignAgreement(
        client_id=client_id,
        template_id=template.id,
        entity_type="driver",
        entity_id=1,
        status="pending",
        package_id=package.id,
        package_order=1,
    )
    await agreement.save(db)
    return package


class TestGetPackageSigningLink:
    """GET /packages/{id}/signing-link"""

    @pytest.mark.asyncio
    async def test_returns_signing_link_components_on_happy_path(
        self,
        client: AsyncClient,
        db: AsyncSession,
        admin_user: User,
        admin_token: str,
    ):
        """Manager fetches the signing link → response has package_uuid,
        signer_token, and a fully-formed signing_url built from
        FRONTEND_BASE_URL. The returned signer_token must match what's
        stored on the package row.
        """
        test_client = Client(
            name="Signing Link Happy Co",
            usdot_number="7000001",
            driver_count=5,
            vehicle_count=5,
        )
        await test_client.save(db)
        await auto_assign_carrier_owner(db, user=admin_user, carrier=test_client)

        package = await _make_package_with_agreement(
            db, client_id=test_client.id, suffix="happy"
        )

        response = await client.get(
            f"/api/v1/carriers/{test_client.id}/esign/packages/{package.id}/signing-link",
            headers={"Authorization": f"Bearer {admin_token}"},
        )

        assert response.status_code == 200, response.text
        body = response.json()

        assert body["package_uuid"] == str(package.uuid)
        assert body["signer_token"] == str(package.signer_token)

        expected_base = settings.FRONTEND_BASE_URL.rstrip("/")
        expected_url = (
            f"{expected_base}/sign/package/{package.uuid}/{package.signer_token}"
        )
        assert body["signing_url"] == expected_url

    @pytest.mark.asyncio
    async def test_returns_404_for_other_tenants_package(
        self,
        client: AsyncClient,
        db: AsyncSession,
        admin_user: User,
        admin_token: str,
    ):
        """A signing-link request scoped to client B for a package belonging
        to client A must return 404 (not silently succeed). Locks the
        cross-tenant boundary on this endpoint specifically.
        """
        client_a = Client(
            name="Signing Link Tenant A Co",
            usdot_number="7000002",
            driver_count=5,
            vehicle_count=5,
        )
        await client_a.save(db)

        client_b = Client(
            name="Signing Link Tenant B Co",
            usdot_number="7000003",
            driver_count=5,
            vehicle_count=5,
        )
        await client_b.save(db)
        # Admin must have access to client_b (the routing client)
        await auto_assign_carrier_owner(db, user=admin_user, carrier=client_b)

        package_a = await _make_package_with_agreement(
            db, client_id=client_a.id, suffix="tenant-a"
        )

        # Tenant B tries to fetch tenant A's signing link.
        response = await client.get(
            f"/api/v1/carriers/{client_b.id}/esign/packages/{package_a.id}/signing-link",
            headers={"Authorization": f"Bearer {admin_token}"},
        )

        assert response.status_code == 404
        assert "not found" in response.json()["detail"].lower()

    @pytest.mark.asyncio
    async def test_returns_404_for_unknown_package_id(
        self,
        client: AsyncClient,
        db: AsyncSession,
        admin_user: User,
        admin_token: str,
    ):
        """Unknown package id under a valid client must 404 cleanly."""
        test_client = Client(
            name="Signing Link 404 Co",
            usdot_number="7000004",
            driver_count=5,
            vehicle_count=5,
        )
        await test_client.save(db)
        await auto_assign_carrier_owner(db, user=admin_user, carrier=test_client)

        response = await client.get(
            f"/api/v1/carriers/{test_client.id}/esign/packages/999999/signing-link",
            headers={"Authorization": f"Bearer {admin_token}"},
        )

        assert response.status_code == 404
        assert "not found" in response.json()["detail"].lower()

    @pytest.mark.asyncio
    async def test_signing_url_has_no_trailing_slash_artifacts(
        self,
        client: AsyncClient,
        db: AsyncSession,
        admin_user: User,
        admin_token: str,
    ):
        """If FRONTEND_BASE_URL ever ends with a trailing slash, the
        endpoint should still produce a clean URL with exactly one slash
        between the base and `/sign/package/...`.
        """
        test_client = Client(
            name="Signing Link Slash Co",
            usdot_number="7000005",
            driver_count=5,
            vehicle_count=5,
        )
        await test_client.save(db)
        await auto_assign_carrier_owner(db, user=admin_user, carrier=test_client)

        package = await _make_package_with_agreement(
            db, client_id=test_client.id, suffix="slash"
        )

        response = await client.get(
            f"/api/v1/carriers/{test_client.id}/esign/packages/{package.id}/signing-link",
            headers={"Authorization": f"Bearer {admin_token}"},
        )

        assert response.status_code == 200
        signing_url = response.json()["signing_url"]
        # Must not contain a double slash anywhere after the scheme.
        _, _, rest = signing_url.partition("://")
        assert "//" not in rest, (
            f"signing_url has double slashes outside scheme: {signing_url}"
        )
