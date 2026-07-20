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

Also covers ESIGN-M1-2 public payload signing_mode tests:
- GET /public/sign/{uuid}/{token} returns signing_mode and overlay_config.
- preview-pdf with empty body returns application/pdf.
"""

from unittest.mock import MagicMock, patch

import pytest
from fleetmule_core.models.carrier import Carrier as Client
from fleetmule_core.models.esign import (
    EsignAgreement,
    EsignPackage,
    EsignSigner,
    EsignStatus,
    EsignTemplate,
    RendererType,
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


# ---------------------------------------------------------------------------
# Minimal PDF bytes for mocking pdf_service responses.
# ---------------------------------------------------------------------------

_MINIMAL_PDF = (
    b"%PDF-1.4\n"
    b"1 0 obj<</Type/Catalog/Pages 2 0 R>>endobj\n"
    b"2 0 obj<</Type/Pages/Kids[3 0 R]/Count 1>>endobj\n"
    b"3 0 obj<</Type/Page/MediaBox[0 0 612 792]/Parent 2 0 R>>endobj\n"
    b"xref\n0 4\n"
    b"0000000000 65535 f\r\n"
    b"0000000009 00000 n\r\n"
    b"0000000058 00000 n\r\n"
    b"0000000115 00000 n\r\n"
    b"trailer<</Size 4/Root 1 0 R>>\n"
    b"startxref\n190\n%%EOF\n"
)


def _mock_s3():
    """Minimal S3 mock satisfying presigned-URL calls in get_esign_document."""
    s3 = MagicMock()
    s3.object_exists.return_value = False
    s3.upload_file.return_value = True
    s3.get_presigned_download_url.return_value = "https://s3.example.com/signed"
    s3.download_file.return_value = _MINIMAL_PDF
    return s3


def _mock_pdf():
    """Minimal pdf_service mock returning dummy PDF bytes."""
    pdf = MagicMock()
    pdf.generate_esign_pdf.return_value = _MINIMAL_PDF
    pdf.generate_preview_pdf.return_value = _MINIMAL_PDF
    pdf.generate_overlay_pdf.return_value = _MINIMAL_PDF
    pdf.generate_signed_document_pdf.return_value = _MINIMAL_PDF
    pdf.generate_weasyprint_pdf.return_value = _MINIMAL_PDF
    return pdf


async def _make_agreement_and_signer(
    db,
    *,
    client_id: int,
    template: EsignTemplate,
    suffix: str,
):
    """Create an EsignAgreement + EsignSigner for the given template."""
    agreement = EsignAgreement(
        client_id=client_id,
        template_id=template.id,
        entity_type="driver",
        entity_id=1,
        status="pending",
    )
    await agreement.save(db)

    signer = EsignSigner(
        agreement_id=agreement.id,
        name=f"Test Signer {suffix}",
        email=f"signer-{suffix}@example.com",
        status="pending",
        order=1,
    )
    await signer.save(db)
    return agreement, signer


class TestPublicSigningPayloadSigningMode:
    """GET /public/sign/{uuid}/{token} returns signing_mode and overlay_config
    fields in the payload (ESIGN-M1-2).
    """

    @pytest.mark.asyncio
    async def test_pdf_overlay_template_returns_signing_mode_and_overlay_config(
        self, client: AsyncClient, db: AsyncSession
    ):
        """A pdf_overlay template with overlay_config set must return
        signing_mode (string) and a non-null overlay_config dict.
        """
        test_client = Client(
            name="Overlay Payload Co",
            usdot_number="7001001",
            driver_count=1,
            vehicle_count=1,
        )
        await test_client.save(db)

        overlay_cfg = {
            "fields": [
                {
                    "id": "signature_1",
                    "type": "signature",
                    "page": 1,
                    "x": 100,
                    "y": 200,
                }
            ]
        }
        template = EsignTemplate(
            client_id=test_client.id,
            name="Overlay Payload Tpl",
            category="contract",
            s3_key="docs/overlay-payload.pdf",
            fields_definition={},
            renderer_type=RendererType.pdf_overlay,
            overlay_config=overlay_cfg,
            signing_mode="inline",
            status=EsignStatus.active,
        )
        await template.save(db)

        agreement, signer = await _make_agreement_and_signer(
            db, client_id=test_client.id, template=template, suffix="overlay"
        )

        with patch(
            "fleetmule_core.integrations.s3.get_s3_service", return_value=_mock_s3()
        ):
            response = await client.get(
                f"/api/v1/public/sign/{agreement.uuid}/{signer.token}"
            )

        assert response.status_code == 200, response.text
        data = response.json()

        assert "signing_mode" in data
        assert data["signing_mode"] == "inline"
        assert "overlay_config" in data
        assert data["overlay_config"] is not None
        assert isinstance(data["overlay_config"], dict)

    @pytest.mark.asyncio
    async def test_html_template_returns_signing_mode_and_null_overlay_config(
        self, client: AsyncClient, db: AsyncSession
    ):
        """An html (non-pdf_overlay) template must return signing_mode as a
        string and overlay_config as null regardless of what is stored.
        """
        test_client = Client(
            name="HTML Payload Co",
            usdot_number="7001002",
            driver_count=1,
            vehicle_count=1,
        )
        await test_client.save(db)

        template = EsignTemplate(
            client_id=test_client.id,
            name="HTML Payload Tpl",
            category="contract",
            s3_key="docs/html-payload.pdf",
            fields_definition={},
            renderer_type=RendererType.html,
            # overlay_config is intentionally absent (defaults to None)
            signing_mode="guided",
            status=EsignStatus.active,
        )
        await template.save(db)

        agreement, signer = await _make_agreement_and_signer(
            db, client_id=test_client.id, template=template, suffix="html"
        )

        with patch(
            "fleetmule_core.integrations.s3.get_s3_service", return_value=_mock_s3()
        ):
            response = await client.get(
                f"/api/v1/public/sign/{agreement.uuid}/{signer.token}"
            )

        assert response.status_code == 200, response.text
        data = response.json()

        assert "signing_mode" in data
        assert data["signing_mode"] == "guided"
        assert "overlay_config" in data
        assert data["overlay_config"] is None

    @pytest.mark.asyncio
    async def test_weasyprint_template_returns_signing_mode_and_null_overlay_config(
        self, client: AsyncClient, db: AsyncSession
    ):
        """A weasyprint template must return signing_mode and null overlay_config."""
        test_client = Client(
            name="WeasyPrint Payload Co",
            usdot_number="7001003",
            driver_count=1,
            vehicle_count=1,
        )
        await test_client.save(db)

        template = EsignTemplate(
            client_id=test_client.id,
            name="WeasyPrint Payload Tpl",
            category="contract",
            content_html="<p>Hello {{name}}</p>",
            fields_definition={},
            renderer_type=RendererType.weasyprint,
            signing_mode="guided",
            status=EsignStatus.active,
        )
        await template.save(db)

        agreement, signer = await _make_agreement_and_signer(
            db, client_id=test_client.id, template=template, suffix="weasyprint"
        )

        with patch(
            "fleetmule_core.integrations.s3.get_s3_service", return_value=_mock_s3()
        ):
            response = await client.get(
                f"/api/v1/public/sign/{agreement.uuid}/{signer.token}"
            )

        assert response.status_code == 200, response.text
        data = response.json()

        assert "signing_mode" in data
        assert data["signing_mode"] == "guided"
        assert "overlay_config" in data
        assert data["overlay_config"] is None


class TestPreviewPdfEmptyBody:
    """POST /public/sign/{uuid}/{token}/preview-pdf with empty body returns
    application/pdf (ESIGN-M1-2 regression guard for base-PDF reuse).
    """

    @pytest.mark.asyncio
    async def test_preview_pdf_with_empty_body_returns_application_pdf(
        self, client: AsyncClient, db: AsyncSession
    ):
        """An empty {} body must result in a 200 response with content-type
        application/pdf, using the template's stored field values as-is.
        """
        test_client = Client(
            name="Preview PDF Co",
            usdot_number="7001004",
            driver_count=1,
            vehicle_count=1,
        )
        await test_client.save(db)

        template = EsignTemplate(
            client_id=test_client.id,
            name="Preview PDF Tpl",
            category="contract",
            content_html="<p>Hello {{name}}</p>",
            fields_definition={},
            renderer_type=RendererType.html,
            status=EsignStatus.active,
        )
        await template.save(db)

        agreement, signer = await _make_agreement_and_signer(
            db, client_id=test_client.id, template=template, suffix="preview"
        )

        with (
            patch(
                "fleetmule_core.integrations.s3.get_s3_service",
                return_value=_mock_s3(),
            ),
            patch(
                "fleetmule_core.services.docs.pdf.pdf_service",
                new=_mock_pdf(),
            ),
        ):
            response = await client.post(
                f"/api/v1/public/sign/{agreement.uuid}/{signer.token}/preview-pdf",
                json={},
            )

        assert response.status_code == 200, response.text
        assert response.headers["content-type"] == "application/pdf"
        assert len(response.content) > 0
