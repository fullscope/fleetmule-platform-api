"""
Security regression tests for the eSign feature.

Covers vulnerabilities addressed in the security audit:
- Cross-tenant template access via create_agreement
- is_global privilege escalation via create_template
- Signature data size limit enforcement
- Signature data format validation
- Signer name case-insensitive matching
"""

from unittest.mock import MagicMock, patch
from uuid import uuid4

import pytest
from httpx import AsyncClient

from src.db.models.client import Client
from src.db.models.esign import (
    EsignAgreement,
    EsignPackage,
    EsignSigner,
    EsignStatus,
    EsignTemplate,
)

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
    s3 = MagicMock()
    s3.object_exists.return_value = False
    s3.upload_file.return_value = True
    s3.get_presigned_download_url.return_value = "https://s3.example.com/signed"
    s3.download_file.return_value = _MINIMAL_PDF
    return s3


def _mock_pdf():
    pdf = MagicMock()
    pdf.generate_esign_pdf.return_value = _MINIMAL_PDF
    pdf.generate_signed_document_pdf.return_value = _MINIMAL_PDF
    pdf.generate_signatures_page_pdf.return_value = _MINIMAL_PDF
    return pdf


class TestCrossTenantTemplateAccess:
    """Regression tests for cross-tenant template isolation on agreement creation."""

    @pytest.mark.asyncio
    async def test_create_agreement_with_other_clients_template_returns_404(
        self, client: AsyncClient, db, admin_token: str
    ):
        """Creating an agreement using a template owned by a different client must return 404.

        This prevents a tenant from referencing and potentially leaking another
        tenant's template content by supplying its ID in the agreement payload.
        """
        # Client A owns the template
        client_a = Client(
            name="Client A Corp",
            usdot_number="1111001",
            driver_count=5,
            vehicle_count=5,
        )
        await client_a.save(db)

        template_a = EsignTemplate(
            client_id=client_a.id,
            name="Client A Contract",
            category="contract",
            s3_key="docs/client_a_contract.pdf",
            fields_definition={},
            status=EsignStatus.active,
        )
        await template_a.save(db)

        # Client B tries to create an agreement using Client A's template
        client_b = Client(
            name="Client B Corp",
            usdot_number="1111002",
            driver_count=5,
            vehicle_count=5,
        )
        await client_b.save(db)

        agreement_data = {
            "template_id": template_a.id,
            "entity_type": "driver",
            "entity_id": 1,
            "signers": [
                {"name": "Test Signer", "email": "signer@example.com", "order": 1}
            ],
        }

        response = await client.post(
            f"/api/v1/clients/{client_b.id}/esign/agreements",
            json=agreement_data,
            headers={"Authorization": f"Bearer {admin_token}"},
        )

        assert response.status_code == 404
        assert "template not found" in response.json()["detail"].lower()


class TestIsGlobalPrivilegeEscalation:
    """Regression tests ensuring is_global cannot be set via the client-scoped endpoint."""

    @pytest.mark.asyncio
    async def test_create_template_with_is_global_true_is_ignored(
        self, client: AsyncClient, db, admin_token: str
    ):
        """Submitting is_global=True to the client-scoped create_template endpoint
        must be silently ignored; the resulting template must have is_global=False.
        """
        test_client = Client(
            name="Escalation Test Co",
            usdot_number="2222001",
            driver_count=5,
            vehicle_count=5,
        )
        await test_client.save(db)

        response = await client.post(
            f"/api/v1/clients/{test_client.id}/esign/templates",
            json={
                "name": "Attempted Global Template",
                "s3_key": "templates/test.pdf",
                "is_global": True,
            },
            headers={"Authorization": f"Bearer {admin_token}"},
        )

        assert response.status_code == 201
        data = response.json()
        assert data["is_global"] is False, (
            "is_global must remain False even when the caller submits True"
        )


class TestSignatureDataValidation:
    """Regression tests for signature_data field validation on the signing endpoint."""

    @pytest.fixture
    async def _signing_setup(self, db):
        """Creates the minimal DB objects needed to reach the signature-validation layer."""
        test_client = Client(
            name="Validation Test Co",
            usdot_number="3333001",
            driver_count=5,
            vehicle_count=5,
        )
        await test_client.save(db)

        template = EsignTemplate(
            client_id=test_client.id,
            name="Validation Doc",
            category="contract",
            s3_key="docs/validation.pdf",
            fields_definition={},
            status=EsignStatus.active,
        )
        await template.save(db)

        agreement = EsignAgreement(
            client_id=test_client.id,
            template_id=template.id,
            entity_type="driver",
            entity_id=1,
            status="pending",
        )
        await agreement.save(db)

        signer = EsignSigner(
            agreement_id=agreement.id,
            name="Validation Signer",
            email="validation@example.com",
            status="pending",
            order=1,
        )
        await signer.save(db)

        return agreement, signer

    @pytest.mark.asyncio
    async def test_sign_document_oversized_signature_data_returns_422(
        self, client: AsyncClient, db, _signing_setup
    ):
        """A signature_data value exceeding 500,000 characters must be rejected with 422."""
        agreement, signer = _signing_setup

        oversized_signature = "data:image/png;base64," + ("A" * 500_001)

        payload = {
            "signer_name": "Validation Signer",
            "signature_data": oversized_signature,
            "user_agent": "Mozilla/5.0",
        }

        response = await client.post(
            f"/api/v1/public/sign/{agreement.uuid}/{signer.token}",
            json=payload,
        )

        assert response.status_code == 422

    @pytest.mark.asyncio
    async def test_sign_document_invalid_signature_format_returns_422(
        self, client: AsyncClient, db, _signing_setup
    ):
        """A signature_data value not starting with 'data:image/' must be rejected with 422."""
        agreement, signer = _signing_setup

        payload = {
            "signer_name": "Validation Signer",
            "signature_data": "not-a-data-uri",
            "user_agent": "Mozilla/5.0",
        }

        response = await client.post(
            f"/api/v1/public/sign/{agreement.uuid}/{signer.token}",
            json=payload,
        )

        assert response.status_code == 422


class TestSignerNameCaseInsensitiveMatching:
    """Regression tests confirming signer name comparison is case-insensitive."""

    @pytest.mark.asyncio
    async def test_sign_document_lowercase_name_does_not_trigger_name_mismatch(
        self, client: AsyncClient, db
    ):
        """Submitting signer_name in lowercase when the stored name is title-case
        must NOT produce a name-mismatch rejection (the comparison is case-insensitive).
        """
        test_client = Client(
            name="Case Insensitive Co",
            usdot_number="4444001",
            driver_count=5,
            vehicle_count=5,
        )
        await test_client.save(db)

        template = EsignTemplate(
            client_id=test_client.id,
            name="Case Test Doc",
            category="contract",
            s3_key="docs/case_test.pdf",
            fields_definition={},
            status=EsignStatus.active,
        )
        await template.save(db)

        agreement = EsignAgreement(
            client_id=test_client.id,
            template_id=template.id,
            entity_type="driver",
            entity_id=1,
            status="pending",
        )
        await agreement.save(db)

        # Stored name uses title-case
        signer = EsignSigner(
            agreement_id=agreement.id,
            name="John Doe",
            email="john@example.com",
            status="pending",
            order=1,
        )
        await signer.save(db)

        # Submit with fully lowercase name
        payload = {
            "signer_name": "john doe",
            "signature_data": "data:image/png;base64,iVBORw0KGgoAAAANSUhEUgAAAAUA",
            "user_agent": "Mozilla/5.0",
        }

        with (
            patch("src.services.s3_service.get_s3_service", return_value=_mock_s3()),
            patch("src.services.pdf_service.pdf_service", new=_mock_pdf()),
            patch(
                "src.services.email_service.get_email_service",
                return_value=MagicMock(),
            ),
        ):
            response = await client.post(
                f"/api/v1/public/sign/{agreement.uuid}/{signer.token}",
                json=payload,
            )

        # Must not be rejected with "mismatch" — either succeeds or fails for
        # another reason (e.g. S3/PDF), but name mismatch (400 + "mismatch") must
        # not occur.
        if response.status_code == 400:
            detail = response.json().get("detail", "")
            assert "mismatch" not in detail.lower(), (
                f"Expected no name-mismatch rejection for case-insensitive name, "
                f"but got: {detail}"
            )


class TestAgreementListTokenLeak:
    """Regression tests ensuring signer token is not exposed in agreement list responses."""

    @pytest.mark.asyncio
    async def test_list_agreements_signers_do_not_expose_token(
        self, client: AsyncClient, db, admin_token: str
    ):
        """GET /agreements must NOT include the secret signing token in any signer object."""
        test_client = Client(
            name="Token Leak Test Co",
            usdot_number="5555001",
            driver_count=5,
            vehicle_count=5,
        )
        await test_client.save(db)

        template = EsignTemplate(
            client_id=test_client.id,
            name="Token Leak Doc",
            category="contract",
            s3_key="docs/token-leak.pdf",
            fields_definition={},
            status=EsignStatus.active,
        )
        await template.save(db)

        agreement = EsignAgreement(
            client_id=test_client.id,
            template_id=template.id,
            entity_type="driver",
            entity_id=1,
            status="pending",
        )
        await agreement.save(db)

        signer = EsignSigner(
            agreement_id=agreement.id,
            name="Token Leak Signer",
            email="tokenleak@example.com",
            status="pending",
            order=1,
        )
        await signer.save(db)

        response = await client.get(
            f"/api/v1/clients/{test_client.id}/esign/agreements",
            headers={"Authorization": f"Bearer {admin_token}"},
        )

        assert response.status_code == 200
        page = response.json()
        agreements = page["items"]
        assert len(agreements) >= 1

        for agreement_data in agreements:
            for signer_data in agreement_data.get("signers", []):
                assert "token" not in signer_data, (
                    "Signer token must not appear in agreement list response"
                )


class TestPackageListTokenLeak:
    """Regression tests ensuring signer_token is not exposed in package list/detail responses."""

    @pytest.mark.asyncio
    async def test_list_packages_does_not_expose_signer_token(
        self, client: AsyncClient, db, admin_token: str
    ):
        """GET /packages must NOT include signer_token in any package object."""
        test_client = Client(
            name="Package Token Leak Co",
            usdot_number="6666001",
            driver_count=5,
            vehicle_count=5,
        )
        await test_client.save(db)

        template = EsignTemplate(
            client_id=test_client.id,
            name="Pkg Token Leak Doc",
            category="contract",
            s3_key="docs/pkg-token-leak.pdf",
            fields_definition={},
            status=EsignStatus.active,
        )
        await template.save(db)

        package = EsignPackage(
            client_id=test_client.id,
            name="Token Leak Package",
            entity_type="driver",
            entity_id=1,
            signer_name="Pkg Signer",
            signer_email="pkgsigner@example.com",
            status="pending",
        )
        await package.save(db)

        agreement = EsignAgreement(
            client_id=test_client.id,
            template_id=template.id,
            entity_type="driver",
            entity_id=1,
            status="pending",
            package_id=package.id,
            package_order=1,
        )
        await agreement.save(db)

        response = await client.get(
            f"/api/v1/clients/{test_client.id}/esign/packages",
            headers={"Authorization": f"Bearer {admin_token}"},
        )

        assert response.status_code == 200
        page = response.json()
        packages = page["items"]
        assert len(packages) >= 1

        for package_data in packages:
            assert "signer_token" not in package_data, (
                "signer_token must not appear in package list response"
            )

    @pytest.mark.asyncio
    async def test_get_package_does_not_expose_signer_token(
        self, client: AsyncClient, db, admin_token: str
    ):
        """GET /packages/{package_id} must NOT include signer_token in the response."""
        test_client = Client(
            name="Package Detail Token Leak Co",
            usdot_number="6666002",
            driver_count=5,
            vehicle_count=5,
        )
        await test_client.save(db)

        template = EsignTemplate(
            client_id=test_client.id,
            name="Pkg Detail Token Leak Doc",
            category="contract",
            s3_key="docs/pkg-detail-token-leak.pdf",
            fields_definition={},
            status=EsignStatus.active,
        )
        await template.save(db)

        package = EsignPackage(
            client_id=test_client.id,
            name="Detail Token Leak Package",
            entity_type="driver",
            entity_id=1,
            signer_name="Detail Pkg Signer",
            signer_email="detailpkg@example.com",
            status="pending",
        )
        await package.save(db)

        response = await client.get(
            f"/api/v1/clients/{test_client.id}/esign/packages/{package.id}",
            headers={"Authorization": f"Bearer {admin_token}"},
        )

        assert response.status_code == 200
        package_data = response.json()
        assert "signer_token" not in package_data, (
            "signer_token must not appear in package detail response"
        )
