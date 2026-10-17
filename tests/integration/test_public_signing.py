"""
Integration tests for public signing workflows
"""

from unittest.mock import AsyncMock, MagicMock, patch
from uuid import uuid4

import pytest
from fleetmule_core.models.carrier import Carrier as Client
from fleetmule_core.models.driver import Driver
from fleetmule_core.models.esign import (
    EsignAgreement,
    EsignAgreementStatus,
    EsignArtifact,
    EsignArtifactType,
    EsignCategory,
    EsignSigner,
    EsignStatus,
    EsignTemplate,
    RendererType,
)
from fleetmule_core.models.pev import PevRequest
from httpx import AsyncClient
from sqlmodel import select


class TestPublicSigningDocument:
    """Test public document signing endpoints"""

    @pytest.mark.asyncio
    async def test_get_esign_document_success(self, client: AsyncClient, db, mock_s3):
        """Test fetching document info for signing"""
        # Create test data
        test_client = Client(
            name="Signing Test Co",
            usdot_number="8888888",
            driver_count=5,
            vehicle_count=5,
        )
        await test_client.save(db)

        template = EsignTemplate(
            client_id=test_client.id,
            name="Signing Document",
            category="contract",
            s3_key="docs/signing.pdf",
            fields_definition={},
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
            name="Test Signer",
            email="signer@example.com",
            status="pending",
            order=1,
        )
        await signer.save(db)

        with patch(
            "fleetmule_core.integrations.s3.get_s3_service", return_value=_mock_s3()
        ):
            response = await client.get(
                f"/api/v1/public/sign/{agreement.uuid}/{signer.token}"
            )

        assert response.status_code == 200
        data = response.json()
        assert data["agreement_title"] == "Signing Document"
        assert data["signer_name"] == "Test Signer"

    @pytest.mark.asyncio
    async def test_get_esign_document_invalid_uuid(self, client: AsyncClient):
        """Test getting document with invalid UUID"""
        invalid_uuid = uuid4()
        token = uuid4()

        response = await client.get(f"/api/v1/public/sign/{invalid_uuid}/{token}")

        assert response.status_code == 404
        assert "not found" in response.json()["detail"].lower()

    @pytest.mark.asyncio
    async def test_get_esign_document_invalid_signer_token(
        self, client: AsyncClient, db
    ):
        """Test getting document with invalid signer token"""
        test_client = Client(
            name="Invalid Signer Co",
            usdot_number="9999999",
            driver_count=5,
            vehicle_count=5,
        )
        await test_client.save(db)

        template = EsignTemplate(
            client_id=test_client.id,
            name="Doc",
            category="contract",
            s3_key="docs/test.pdf",
            fields_definition={},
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

        invalid_token = uuid4()

        response = await client.get(
            f"/api/v1/public/sign/{agreement.uuid}/{invalid_token}"
        )

        assert response.status_code == 404
        assert "not found" in response.json()["detail"].lower()

    @pytest.mark.asyncio
    async def test_get_esign_document_already_signed(self, client: AsyncClient, db):
        """Test getting already signed document"""
        test_client = Client(
            name="Signed Doc Co",
            usdot_number="3333333",
            driver_count=5,
            vehicle_count=5,
        )
        await test_client.save(db)

        template = EsignTemplate(
            client_id=test_client.id,
            name="Document",
            category="contract",
            s3_key="docs/signed.pdf",
            fields_definition={},
        )
        await template.save(db)

        agreement = EsignAgreement(
            client_id=test_client.id,
            template_id=template.id,
            entity_type="driver",
            entity_id=1,
            status="completed",
        )
        await agreement.save(db)

        signer = EsignSigner(
            agreement_id=agreement.id,
            name="Signed Signer",
            email="signed@example.com",
            status="signed",
            order=1,
        )
        await signer.save(db)

        response = await client.get(
            f"/api/v1/public/sign/{agreement.uuid}/{signer.token}"
        )

        assert response.status_code == 400
        assert "already signed" in response.json()["detail"].lower()

    @pytest.mark.asyncio
    async def test_get_esign_document_voided_agreement(self, client: AsyncClient, db):
        """Test getting document from voided agreement"""
        test_client = Client(
            name="Voided Co",
            usdot_number="4444444",
            driver_count=5,
            vehicle_count=5,
        )
        await test_client.save(db)

        template = EsignTemplate(
            client_id=test_client.id,
            name="Voided Doc",
            category="contract",
            s3_key="docs/voided.pdf",
            fields_definition={},
        )
        await template.save(db)

        agreement = EsignAgreement(
            client_id=test_client.id,
            template_id=template.id,
            entity_type="driver",
            entity_id=1,
            status="voided",
        )
        await agreement.save(db)

        signer = EsignSigner(
            agreement_id=agreement.id,
            name="Voided Signer",
            email="voided@example.com",
            status="pending",
            order=1,
        )
        await signer.save(db)

        response = await client.get(
            f"/api/v1/public/sign/{agreement.uuid}/{signer.token}"
        )

        assert response.status_code == 400
        assert "voided" in response.json()["detail"].lower()

    @pytest.mark.asyncio
    async def test_sign_document_success(self, client: AsyncClient, db):
        """Test signing a PDF-type document successfully (mocks S3 and pdf_service)."""
        test_client = Client(
            name="Sign Success Co",
            usdot_number="2222222",
            driver_count=5,
            vehicle_count=5,
        )
        await test_client.save(db)

        template = EsignTemplate(
            client_id=test_client.id,
            name="Sign Doc",
            category="contract",
            s3_key="docs/sign.pdf",
            fields_definition={},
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
            name="John Signer",
            email="john@example.com",
            status="pending",
            order=1,
        )
        await signer.save(db)

        signature_data = {
            "signer_name": "John Signer",
            "signature_data": "data:image/png;base64,iVBORw0KGgoAAAANSUhEUgAAAAUA",
            "user_agent": "Mozilla/5.0",
        }

        with (
            patch(
                "fleetmule_core.integrations.s3.get_s3_service", return_value=_mock_s3()
            ),
            patch("fleetmule_core.services.docs.pdf.pdf_service", new=_mock_pdf()),
            patch(
                "fleetmule_core.integrations.email.get_email_service",
                return_value=MagicMock(),
            ),
        ):
            response = await client.post(
                f"/api/v1/public/sign/{agreement.uuid}/{signer.token}",
                json=signature_data,
            )

        assert response.status_code == 200

    @pytest.mark.asyncio
    async def test_sign_document_signer_name_mismatch(
        self, client: AsyncClient, db, mock_s3
    ):
        """Test signing with wrong signer name"""
        test_client = Client(
            name="Mismatch Co",
            usdot_number="1100000",
            driver_count=5,
            vehicle_count=5,
        )
        await test_client.save(db)

        template = EsignTemplate(
            client_id=test_client.id,
            name="Mismatch Doc",
            category="contract",
            s3_key="docs/mismatch.pdf",
            fields_definition={},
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
            name="Correct Name",
            email="correct@example.com",
            status="pending",
            order=1,
        )
        await signer.save(db)

        signature_data = {
            "signer_name": "Wrong Name",
            "signature_data": "data:image/png;base64,iVBORw0KGgoAAAANSUhEUgAAAAUA",
            "user_agent": "Mozilla/5.0",
        }

        with patch(
            "fleetmule_core.integrations.s3.get_s3_service", return_value=_mock_s3()
        ):
            response = await client.post(
                f"/api/v1/public/sign/{agreement.uuid}/{signer.token}",
                json=signature_data,
            )

        assert response.status_code == 400
        assert "mismatch" in response.json()["detail"].lower()

    @pytest.mark.asyncio
    async def test_sign_document_out_of_order(self, client: AsyncClient, db, mock_s3):
        """Test signing out of order"""
        test_client = Client(
            name="Order Co",
            usdot_number="2200000",
            driver_count=5,
            vehicle_count=5,
        )
        await test_client.save(db)

        template = EsignTemplate(
            client_id=test_client.id,
            name="Order Doc",
            category="contract",
            s3_key="docs/order.pdf",
            fields_definition={},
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

        # Create two signers in order
        signer1 = EsignSigner(
            agreement_id=agreement.id,
            name="First Signer",
            email="first@example.com",
            status="pending",
            order=1,
        )
        await signer1.save(db)

        signer2 = EsignSigner(
            agreement_id=agreement.id,
            name="Second Signer",
            email="second@example.com",
            status="pending",
            order=2,
        )
        await signer2.save(db)

        # Try to sign second signer first
        signature_data = {
            "signer_name": "Second Signer",
            "signature_data": "data:image/png;base64,iVBORw0KGgoAAAANSUhEUgAAAAUA",
            "user_agent": "Mozilla/5.0",
        }

        with patch(
            "fleetmule_core.integrations.s3.get_s3_service", return_value=_mock_s3()
        ):
            response = await client.post(
                f"/api/v1/public/sign/{agreement.uuid}/{signer2.token}",
                json=signature_data,
            )

        assert response.status_code == 400
        assert "not your turn" in response.json()["detail"].lower()


# ---------------------------------------------------------------------------
# Helpers shared by TestFormBasedSigning
# ---------------------------------------------------------------------------

_FORM_TEMPLATE_HTML = (
    "<h1>Agreement</h1><p>Driver: {{driver_name}}</p><p>Date: {{sign_date}}</p>"
)

_FORM_FIELDS_SINGLE_SIGNER = {
    "sections": [
        {
            "id": "driver_info",
            "title": "Driver Information",
            "order": 1,
            "fields": [
                {
                    "id": "driver_name",
                    "label": "Full Name",
                    "type": "text",
                    "required": True,
                    "signer_role": "driver",
                    "order": 1,
                },
                {
                    "id": "sign_date",
                    "label": "Date",
                    "type": "date",
                    "required": True,
                    "signer_role": "driver",
                    "order": 2,
                },
            ],
        },
    ],
    "signer_roles": [
        {"role": "driver", "label": "Driver", "order": 1},
    ],
}

_FORM_FIELDS_TWO_SIGNERS = {
    "sections": [
        {
            "id": "driver_section",
            "title": "Driver Information",
            "order": 1,
            "fields": [
                {
                    "id": "driver_name",
                    "label": "Driver Name",
                    "type": "text",
                    "required": True,
                    "signer_role": "driver",
                    "order": 1,
                },
            ],
        },
        {
            "id": "rep_section",
            "title": "Company Representative",
            "order": 2,
            "fields": [
                {
                    "id": "rep_name",
                    "label": "Representative Name",
                    "type": "text",
                    "required": True,
                    "signer_role": "company_rep",
                    "order": 1,
                },
            ],
        },
    ],
    "signer_roles": [
        {"role": "driver", "label": "Driver", "order": 1},
        {"role": "company_rep", "label": "Company Rep", "order": 2},
    ],
}

_SIGNATURE_B64 = "data:image/png;base64,iVBORw0KGgoAAAANSUhEUgAAAAUA"


# Minimal valid single-page PDF used by tests that exercise pypdf merging.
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


def _blank_letter_pdf() -> bytes:
    """Letter-size blank PDF so overlay text is extractable after merge."""
    from io import BytesIO

    from reportlab.lib.pagesizes import letter
    from reportlab.pdfgen import canvas as rl_canvas

    buf = BytesIO()
    c = rl_canvas.Canvas(buf, pagesize=letter)
    c.showPage()
    c.save()
    return buf.getvalue()


def _extract_pdf_text(pdf_bytes: bytes) -> str:
    from io import BytesIO

    from pypdf import PdfReader

    reader = PdfReader(BytesIO(pdf_bytes))
    return "\n".join(page.extract_text() or "" for page in reader.pages)


def _mock_s3():
    """Return a MagicMock that satisfies all S3 calls made by the signing endpoint."""
    s3 = MagicMock()
    s3.object_exists.return_value = False
    s3.upload_file.return_value = True
    s3.get_presigned_download_url.return_value = "https://s3.example.com/signed"
    s3.download_file.return_value = _MINIMAL_PDF
    return s3


def _mock_pdf():
    """Return a MagicMock for pdf_service with generate_esign_pdf returning dummy bytes."""
    pdf = MagicMock()
    pdf.generate_esign_pdf.return_value = _MINIMAL_PDF
    pdf.generate_signed_document_pdf.return_value = _MINIMAL_PDF
    pdf.generate_signatures_page_pdf.return_value = _MINIMAL_PDF
    pdf.generate_weasyprint_pdf.return_value = _MINIMAL_PDF
    return pdf


def _mock_pdf_service_with_signed_doc():
    """Return a MagicMock for pdf_service that covers both esign and signed-document methods."""
    pdf = MagicMock()
    pdf.generate_esign_pdf.return_value = _MINIMAL_PDF
    pdf.generate_signed_document_pdf.return_value = _MINIMAL_PDF
    pdf.generate_signatures_page_pdf.return_value = _MINIMAL_PDF
    pdf.generate_weasyprint_pdf.return_value = _MINIMAL_PDF
    return pdf


class TestFormBasedSigning:
    """Tests for the form-based eSign flow (content_html templates)."""

    @pytest.mark.asyncio
    async def test_get_form_based_document(self, client: AsyncClient, db):
        """GET returns is_form_based=True, filtered sections and signer_role for form templates."""
        test_client = Client(
            name="Form Based Co",
            usdot_number="5511111",
            driver_count=5,
            vehicle_count=5,
        )
        await test_client.save(db)

        template = EsignTemplate(
            client_id=test_client.id,
            name="Test Form Agreement",
            content_html=_FORM_TEMPLATE_HTML,
            fields_definition=_FORM_FIELDS_SINGLE_SIGNER,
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
            name="Jane Driver",
            email="jane@example.com",
            status="pending",
            order=1,
        )
        await signer.save(db)

        with patch(
            "fleetmule_core.integrations.s3.get_s3_service", return_value=_mock_s3()
        ):
            response = await client.get(
                f"/api/v1/public/sign/{agreement.uuid}/{signer.token}"
            )

        assert response.status_code == 200
        data = response.json()
        assert data["is_form_based"] is True
        assert data["signer_role"] == "driver"
        assert isinstance(data["sections"], list)
        assert len(data["sections"]) > 0
        # All returned fields should belong to the driver role
        for section in data["sections"]:
            for field in section["fields"]:
                assert field.get("signer_role") == "driver"
        assert data["existing_values"] == {}
        assert data["content_html"] is not None

    @pytest.mark.asyncio
    async def test_get_legacy_document(self, client: AsyncClient, db):
        """GET returns is_form_based=False and empty sections for legacy (s3_key only) templates."""
        test_client = Client(
            name="Legacy Sign Co",
            usdot_number="5522222",
            driver_count=5,
            vehicle_count=5,
        )
        await test_client.save(db)

        template = EsignTemplate(
            client_id=test_client.id,
            name="Legacy Document",
            s3_key="docs/legacy.pdf",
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
            name="Legacy Signer",
            email="legacy@example.com",
            status="pending",
            order=1,
        )
        await signer.save(db)

        with patch(
            "fleetmule_core.integrations.s3.get_s3_service", return_value=_mock_s3()
        ):
            response = await client.get(
                f"/api/v1/public/sign/{agreement.uuid}/{signer.token}"
            )

        assert response.status_code == 200
        data = response.json()
        assert data["is_form_based"] is False
        assert data["sections"] == []
        assert data["content_html"] is None

    @pytest.mark.asyncio
    async def test_submit_field_values(self, client: AsyncClient, db):
        """POST with field_values stores values on agreement and signer."""
        test_client = Client(
            name="Submit Fields Co",
            usdot_number="5533333",
            driver_count=5,
            vehicle_count=5,
        )
        await test_client.save(db)

        template = EsignTemplate(
            client_id=test_client.id,
            name="Field Submit Agreement",
            content_html=_FORM_TEMPLATE_HTML,
            fields_definition=_FORM_FIELDS_SINGLE_SIGNER,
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
            name="Submit Signer",
            email="submit@example.com",
            status="pending",
            order=1,
        )
        await signer.save(db)

        payload = {
            "signer_name": "Submit Signer",
            "signature_data": _SIGNATURE_B64,
            "user_agent": "Mozilla/5.0",
            "field_values": {
                "driver_name": "John Doe",
                "sign_date": "03/07/2026",
            },
        }

        with (
            patch(
                "fleetmule_core.integrations.s3.get_s3_service", return_value=_mock_s3()
            ),
            patch(
                "fleetmule_core.services.docs.pdf.pdf_service",
                new=_mock_pdf_service_with_signed_doc(),
            ),
            patch(
                "fleetmule_core.integrations.email.get_email_service",
                return_value=MagicMock(),
            ),
        ):
            response = await client.post(
                f"/api/v1/public/sign/{agreement.uuid}/{signer.token}",
                json=payload,
            )

        assert response.status_code == 200
        assert response.json()["status"] == "success"

        # Reload agreement and signer to verify persistence
        await db.refresh(agreement)
        await db.refresh(signer)
        from datetime import UTC, datetime

        today = datetime.now(UTC).strftime("%m/%d/%Y")
        assert agreement.field_values is not None
        assert agreement.field_values.get("driver_name") == "John Doe"
        # sign_date is stamped from signed_at; the client value is ignored
        assert agreement.field_values.get("sign_date") == today
        assert signer.filled_fields is not None
        assert signer.filled_fields.get("driver_name") == "John Doe"

    @pytest.mark.asyncio
    async def test_signer_cannot_overwrite_sender_filled_values(
        self, client: AsyncClient, db
    ):
        """Sender-filled values (incl. a captured signature) survive a signer's POST."""
        test_client = Client(
            name="Sender Values Co",
            usdot_number="5533391",
            driver_count=5,
            vehicle_count=5,
        )
        await test_client.save(db)

        fields_def = {
            "sections": [
                {
                    "id": "s1",
                    "title": "S1",
                    "fields": [
                        {
                            "id": "rep_sig",
                            "label": "Company Representative Signature",
                            "type": "signature",
                            "filled_by": "sender",
                        },
                        {
                            "id": "opt_sig",
                            "label": "Witness Signature",
                            "type": "signature",
                            "filled_by": "sender",
                        },
                        {
                            "id": "pay_rate",
                            "label": "Pay Rate",
                            "type": "text",
                            "filled_by": "sender",
                        },
                        {
                            "id": "driver_name",
                            "label": "Driver Name",
                            "type": "text",
                            "filled_by": "signer",
                        },
                    ],
                }
            ]
        }
        template = EsignTemplate(
            client_id=test_client.id,
            name="Sender Values Agreement",
            content_html="<p>{{rep_sig}} {{opt_sig}} {{pay_rate}} {{driver_name}}</p>",
            fields_definition=fields_def,
            status=EsignStatus.active,
        )
        await template.save(db)

        sender_sig = "data:image/png;base64,U0VOREVS"
        agreement = EsignAgreement(
            client_id=test_client.id,
            template_id=template.id,
            entity_type="driver",
            entity_id=1,
            status="pending",
            field_values={"rep_sig": sender_sig, "pay_rate": "25.00"},
        )
        await agreement.save(db)

        signer = EsignSigner(
            agreement_id=agreement.id,
            name="Forging Signer",
            email="forger@example.com",
            status="pending",
            order=1,
        )
        await signer.save(db)

        forged = "data:image/png;base64,Rk9SR0VE"
        payload = {
            "signer_name": "Forging Signer",
            "signature_data": _SIGNATURE_B64,
            "user_agent": "Mozilla/5.0",
            "field_values": {
                "rep_sig": forged,
                "opt_sig": forged,
                "pay_rate": "99.00",
                "driver_name": "John Doe",
            },
        }

        with (
            patch(
                "fleetmule_core.integrations.s3.get_s3_service", return_value=_mock_s3()
            ),
            patch(
                "fleetmule_core.services.docs.pdf.pdf_service",
                new=_mock_pdf_service_with_signed_doc(),
            ),
            patch(
                "fleetmule_core.integrations.email.get_email_service",
                return_value=MagicMock(),
            ),
        ):
            response = await client.post(
                f"/api/v1/public/sign/{agreement.uuid}/{signer.token}",
                json=payload,
            )

        assert response.status_code == 200
        await db.refresh(agreement)
        await db.refresh(signer)
        assert agreement.field_values["rep_sig"] == sender_sig
        assert agreement.field_values["pay_rate"] == "25.00"
        assert "opt_sig" not in agreement.field_values
        assert agreement.field_values["driver_name"] == "John Doe"
        assert set(signer.filled_fields) == {"driver_name"}

    @pytest.mark.asyncio
    async def test_required_field_validation(self, client: AsyncClient, db):
        """POST without a required field returns 400 with descriptive error."""
        test_client = Client(
            name="Required Field Co",
            usdot_number="5544444",
            driver_count=5,
            vehicle_count=5,
        )
        await test_client.save(db)

        template = EsignTemplate(
            client_id=test_client.id,
            name="Required Field Agreement",
            content_html=_FORM_TEMPLATE_HTML,
            fields_definition=_FORM_FIELDS_SINGLE_SIGNER,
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
            name="Required Signer",
            email="required@example.com",
            status="pending",
            order=1,
        )
        await signer.save(db)

        # Submit with field_values but omit the required "driver_name" field
        payload = {
            "signer_name": "Required Signer",
            "signature_data": _SIGNATURE_B64,
            "user_agent": "Mozilla/5.0",
            "field_values": {
                "sign_date": "03/07/2026",
                # driver_name intentionally omitted
            },
        }

        with patch(
            "fleetmule_core.integrations.s3.get_s3_service", return_value=_mock_s3()
        ):
            response = await client.post(
                f"/api/v1/public/sign/{agreement.uuid}/{signer.token}",
                json=payload,
            )

        assert response.status_code == 400
        detail = response.json()["detail"]
        # Error message should reference the missing field label or id
        assert "Full Name" in detail or "driver_name" in detail

    @pytest.mark.asyncio
    async def test_multi_signer_field_values(self, client: AsyncClient, db):
        """Second signer's GET includes first signer's values in existing_values and only shows own sections."""
        test_client = Client(
            name="Multi Signer Co",
            usdot_number="5555555",
            driver_count=5,
            vehicle_count=5,
        )
        await test_client.save(db)

        template = EsignTemplate(
            client_id=test_client.id,
            name="Multi Signer Agreement",
            content_html=(
                "<h1>Agreement</h1>"
                "<p>Driver: {{driver_name}}</p>"
                "<p>Rep: {{rep_name}}</p>"
            ),
            fields_definition=_FORM_FIELDS_TWO_SIGNERS,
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

        signer1 = EsignSigner(
            agreement_id=agreement.id,
            name="First Driver",
            email="driver@example.com",
            status="pending",
            order=1,
        )
        await signer1.save(db)

        signer2 = EsignSigner(
            agreement_id=agreement.id,
            name="Company Rep",
            email="rep@example.com",
            status="pending",
            order=2,
        )
        await signer2.save(db)

        # First signer submits their fields
        first_payload = {
            "signer_name": "First Driver",
            "signature_data": _SIGNATURE_B64,
            "user_agent": "Mozilla/5.0",
            "field_values": {"driver_name": "First Driver Full Name"},
        }

        with (
            patch(
                "fleetmule_core.integrations.s3.get_s3_service", return_value=_mock_s3()
            ),
            patch(
                "fleetmule_core.services.docs.pdf.pdf_service",
                new=_mock_pdf_service_with_signed_doc(),
            ),
            patch(
                "fleetmule_core.integrations.email.get_email_service",
                return_value=MagicMock(),
            ),
        ):
            sign_response = await client.post(
                f"/api/v1/public/sign/{agreement.uuid}/{signer1.token}",
                json=first_payload,
            )

        assert sign_response.status_code == 200

        # Now GET as second signer
        with patch(
            "fleetmule_core.integrations.s3.get_s3_service", return_value=_mock_s3()
        ):
            get_response = await client.get(
                f"/api/v1/public/sign/{agreement.uuid}/{signer2.token}"
            )

        assert get_response.status_code == 200
        data = get_response.json()

        # existing_values should carry the first signer's submission
        assert data["existing_values"].get("driver_name") == "First Driver Full Name"

        # sections should only contain fields for the company_rep role
        assert data["signer_role"] == "company_rep"
        all_field_roles = [
            field.get("signer_role")
            for section in data["sections"]
            for field in section["fields"]
        ]
        assert all(role == "company_rep" for role in all_field_roles)

    @pytest.mark.asyncio
    async def test_form_based_backward_compat(self, client: AsyncClient, db):
        """Legacy template (s3_key only) still works with signature-only POST."""
        test_client = Client(
            name="Backward Compat Co",
            usdot_number="5566666",
            driver_count=5,
            vehicle_count=5,
        )
        await test_client.save(db)

        template = EsignTemplate(
            client_id=test_client.id,
            name="Legacy Compat Doc",
            s3_key="docs/compat.pdf",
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
            name="Compat Signer",
            email="compat@example.com",
            status="pending",
            order=1,
        )
        await signer.save(db)

        # Submit without field_values — pure legacy path
        payload = {
            "signer_name": "Compat Signer",
            "signature_data": _SIGNATURE_B64,
            "user_agent": "Mozilla/5.0",
        }

        with (
            patch(
                "fleetmule_core.integrations.s3.get_s3_service", return_value=_mock_s3()
            ),
            patch("fleetmule_core.services.docs.pdf.pdf_service", new=_mock_pdf()),
            patch(
                "fleetmule_core.integrations.email.get_email_service",
                return_value=MagicMock(),
            ),
        ):
            response = await client.post(
                f"/api/v1/public/sign/{agreement.uuid}/{signer.token}",
                json=payload,
            )

        assert response.status_code == 200
        assert response.json()["status"] == "success"

        # Verify the agreement completed normally
        await db.refresh(agreement)
        assert agreement.status.value == "completed"


# ---------------------------------------------------------------------------
# Helpers for repeatable group tests
# ---------------------------------------------------------------------------

_REPEAT_TEMPLATE_HTML = (
    "<h1>Agreement</h1>"
    "<!-- REPEAT:accidents -->"
    "<p>{{accidents__INDEX__date}}</p>"
    "<!-- END:accidents -->"
)

_REPEAT_FIELDS_DEF = {
    "sections": [
        {
            "id": "accidents_section",
            "title": "Accident Records",
            "order": 1,
            "fields": [
                {
                    "id": "accidents",
                    "type": "repeatable_group",
                    "label": "Accident Records",
                    "signer_role": "driver",
                    "min_rows": 0,
                    "max_rows": 5,
                    "default_rows": 0,
                    "fields": [
                        {
                            "id": "date",
                            "label": "Accident Date",
                            "type": "date",
                            "required": True,
                        },
                        {
                            "id": "location",
                            "label": "Location",
                            "type": "text",
                            "required": False,
                        },
                    ],
                },
            ],
        },
    ],
    "signer_roles": [{"role": "driver", "label": "Driver", "order": 1}],
}

_REPEAT_FIELDS_WITH_MIN = {
    "sections": [
        {
            "id": "accidents_section",
            "title": "Accident Records",
            "order": 1,
            "fields": [
                {
                    "id": "accidents",
                    "type": "repeatable_group",
                    "label": "Accident Records",
                    "signer_role": "driver",
                    "min_rows": 1,
                    "max_rows": 5,
                    "default_rows": 0,
                    "fields": [
                        {
                            "id": "date",
                            "label": "Accident Date",
                            "type": "date",
                            "required": True,
                        },
                    ],
                },
            ],
        },
    ],
    "signer_roles": [{"role": "driver", "label": "Driver", "order": 1}],
}


async def _make_repeatable_group_fixtures(db, *, usdot: str, fields_def: dict):
    """Create client, template, agreement, and signer for repeatable group tests."""
    test_client = Client(
        name=f"Repeat Group Co {usdot}",
        usdot_number=usdot,
        driver_count=5,
        vehicle_count=5,
    )
    await test_client.save(db)

    template = EsignTemplate(
        client_id=test_client.id,
        name="Repeat Group Agreement",
        content_html=_REPEAT_TEMPLATE_HTML,
        fields_definition=fields_def,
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
        name="Repeat Signer",
        email="repeat@example.com",
        status="pending",
        order=1,
    )
    await signer.save(db)

    return agreement, signer


class TestRepeatableGroupSigning:
    """Tests for repeatable field group validation in the signing flow."""

    @pytest.mark.asyncio
    async def test_get_document_includes_repeatable_group(
        self, client: AsyncClient, db
    ):
        """GET returns repeatable group field in sections for the matching signer role."""
        agreement, signer = await _make_repeatable_group_fixtures(
            db, usdot="7710001", fields_def=_REPEAT_FIELDS_DEF
        )

        with patch(
            "fleetmule_core.integrations.s3.get_s3_service", return_value=_mock_s3()
        ):
            response = await client.get(
                f"/api/v1/public/sign/{agreement.uuid}/{signer.token}"
            )

        assert response.status_code == 200
        data = response.json()
        assert data["signer_role"] == "driver"

        # The accidents repeatable_group field must be present in sections
        all_fields = [
            field for section in data["sections"] for field in section["fields"]
        ]
        group_fields = [f for f in all_fields if f.get("type") == "repeatable_group"]
        assert len(group_fields) == 1
        group = group_fields[0]
        assert group["id"] == "accidents"
        assert group["label"] == "Accident Records"
        # Nested sub-fields must be passed through
        assert isinstance(group["fields"], list)
        assert len(group["fields"]) == 2

    @pytest.mark.asyncio
    async def test_repeatable_group_excluded_for_other_signer_role(
        self, client: AsyncClient, db
    ):
        """Repeatable group assigned to 'driver' role is not shown to 'company_rep' signer."""
        test_client = Client(
            name="Rep Exclusion Co",
            usdot_number="7710002",
            driver_count=5,
            vehicle_count=5,
        )
        await test_client.save(db)

        # Template with accident group for driver + a regular rep field
        fields_def = {
            "sections": [
                {
                    "id": "s1",
                    "title": "Section 1",
                    "order": 1,
                    "fields": [
                        {
                            "id": "accidents",
                            "type": "repeatable_group",
                            "label": "Accident Records",
                            "signer_role": "driver",
                            "min_rows": 0,
                            "max_rows": 5,
                            "fields": [],
                        },
                        {
                            "id": "rep_name",
                            "label": "Rep Name",
                            "type": "text",
                            "required": True,
                            "signer_role": "company_rep",
                        },
                    ],
                }
            ],
            "signer_roles": [
                {"role": "driver", "label": "Driver", "order": 1},
                {"role": "company_rep", "label": "Company Rep", "order": 2},
            ],
        }

        template = EsignTemplate(
            client_id=test_client.id,
            name="Two Role Repeat Agreement",
            content_html="<p>test</p>",
            fields_definition=fields_def,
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

        rep_signer = EsignSigner(
            agreement_id=agreement.id,
            name="Company Rep",
            email="rep@example.com",
            status="pending",
            order=2,
        )
        await rep_signer.save(db)

        with patch(
            "fleetmule_core.integrations.s3.get_s3_service", return_value=_mock_s3()
        ):
            response = await client.get(
                f"/api/v1/public/sign/{agreement.uuid}/{rep_signer.token}"
            )

        assert response.status_code == 200
        data = response.json()
        all_fields = [
            field for section in data["sections"] for field in section["fields"]
        ]
        group_ids = [f["id"] for f in all_fields if f.get("type") == "repeatable_group"]
        # accidents group is for driver role — must NOT appear for company_rep
        assert "accidents" not in group_ids

    @pytest.mark.asyncio
    async def test_sign_with_zero_repeatable_rows_succeeds(
        self, client: AsyncClient, db
    ):
        """Signing with count=0 is accepted when min_rows=0."""
        agreement, signer = await _make_repeatable_group_fixtures(
            db, usdot="7710003", fields_def=_REPEAT_FIELDS_DEF
        )

        payload = {
            "signer_name": "Repeat Signer",
            "signature_data": _SIGNATURE_B64,
            "user_agent": "Mozilla/5.0",
            "field_values": {
                "accidents__count": "0",
            },
        }

        with (
            patch(
                "fleetmule_core.integrations.s3.get_s3_service", return_value=_mock_s3()
            ),
            patch(
                "fleetmule_core.services.docs.pdf.pdf_service",
                new=_mock_pdf_service_with_signed_doc(),
            ),
            patch(
                "fleetmule_core.integrations.email.get_email_service",
                return_value=MagicMock(),
            ),
        ):
            response = await client.post(
                f"/api/v1/public/sign/{agreement.uuid}/{signer.token}",
                json=payload,
            )

        assert response.status_code == 200
        assert response.json()["status"] == "success"

    @pytest.mark.asyncio
    async def test_sign_with_valid_repeatable_rows_succeeds(
        self, client: AsyncClient, db
    ):
        """Signing with two rows that satisfy required sub-fields succeeds."""
        agreement, signer = await _make_repeatable_group_fixtures(
            db, usdot="7710004", fields_def=_REPEAT_FIELDS_DEF
        )

        payload = {
            "signer_name": "Repeat Signer",
            "signature_data": _SIGNATURE_B64,
            "user_agent": "Mozilla/5.0",
            "field_values": {
                "accidents__count": "2",
                "accidents__0__date": "2024-01-15",
                "accidents__0__location": "I-95",
                "accidents__1__date": "2024-06-01",
                "accidents__1__location": "Hwy 40",
            },
        }

        with (
            patch(
                "fleetmule_core.integrations.s3.get_s3_service", return_value=_mock_s3()
            ),
            patch(
                "fleetmule_core.services.docs.pdf.pdf_service",
                new=_mock_pdf_service_with_signed_doc(),
            ),
            patch(
                "fleetmule_core.integrations.email.get_email_service",
                return_value=MagicMock(),
            ),
        ):
            response = await client.post(
                f"/api/v1/public/sign/{agreement.uuid}/{signer.token}",
                json=payload,
            )

        assert response.status_code == 200
        assert response.json()["status"] == "success"

    @pytest.mark.asyncio
    async def test_sign_below_min_rows_returns_400(self, client: AsyncClient, db):
        """Signing with fewer rows than min_rows returns 400."""
        agreement, signer = await _make_repeatable_group_fixtures(
            db, usdot="7710005", fields_def=_REPEAT_FIELDS_WITH_MIN
        )

        payload = {
            "signer_name": "Repeat Signer",
            "signature_data": _SIGNATURE_B64,
            "user_agent": "Mozilla/5.0",
            "field_values": {
                "accidents__count": "0",  # min_rows is 1
            },
        }

        with patch(
            "fleetmule_core.integrations.s3.get_s3_service", return_value=_mock_s3()
        ):
            response = await client.post(
                f"/api/v1/public/sign/{agreement.uuid}/{signer.token}",
                json=payload,
            )

        assert response.status_code == 400
        detail = response.json()["detail"]
        assert "1" in detail
        assert "Accident Records" in detail

    @pytest.mark.asyncio
    async def test_sign_above_max_rows_returns_400(self, client: AsyncClient, db):
        """Signing with more rows than max_rows returns 400."""
        agreement, signer = await _make_repeatable_group_fixtures(
            db, usdot="7710006", fields_def=_REPEAT_FIELDS_DEF
        )

        payload = {
            "signer_name": "Repeat Signer",
            "signature_data": _SIGNATURE_B64,
            "user_agent": "Mozilla/5.0",
            "field_values": {
                "accidents__count": "10",  # max_rows is 5
            },
        }

        with patch(
            "fleetmule_core.integrations.s3.get_s3_service", return_value=_mock_s3()
        ):
            response = await client.post(
                f"/api/v1/public/sign/{agreement.uuid}/{signer.token}",
                json=payload,
            )

        assert response.status_code == 400
        detail = response.json()["detail"]
        assert "5" in detail
        assert "Accident Records" in detail

    @pytest.mark.asyncio
    async def test_sign_missing_required_subfield_returns_400(
        self, client: AsyncClient, db
    ):
        """Signing with count=1 but missing required sub-field returns 400."""
        agreement, signer = await _make_repeatable_group_fixtures(
            db, usdot="7710007", fields_def=_REPEAT_FIELDS_DEF
        )

        payload = {
            "signer_name": "Repeat Signer",
            "signature_data": _SIGNATURE_B64,
            "user_agent": "Mozilla/5.0",
            "field_values": {
                "accidents__count": "1",
                # accidents__0__date intentionally omitted (required)
                "accidents__0__location": "I-95",
            },
        }

        with patch(
            "fleetmule_core.integrations.s3.get_s3_service", return_value=_mock_s3()
        ):
            response = await client.post(
                f"/api/v1/public/sign/{agreement.uuid}/{signer.token}",
                json=payload,
            )

        assert response.status_code == 400
        detail = response.json()["detail"]
        assert "Accident Date" in detail
        assert "row 1" in detail

    @pytest.mark.asyncio
    async def test_sign_invalid_count_string_treated_as_zero(
        self, client: AsyncClient, db
    ):
        """Non-numeric count is treated as 0 — succeeds when min_rows=0."""
        agreement, signer = await _make_repeatable_group_fixtures(
            db, usdot="7710008", fields_def=_REPEAT_FIELDS_DEF
        )

        payload = {
            "signer_name": "Repeat Signer",
            "signature_data": _SIGNATURE_B64,
            "user_agent": "Mozilla/5.0",
            "field_values": {
                "accidents__count": "abc",
            },
        }

        with (
            patch(
                "fleetmule_core.integrations.s3.get_s3_service", return_value=_mock_s3()
            ),
            patch(
                "fleetmule_core.services.docs.pdf.pdf_service",
                new=_mock_pdf_service_with_signed_doc(),
            ),
            patch(
                "fleetmule_core.integrations.email.get_email_service",
                return_value=MagicMock(),
            ),
        ):
            response = await client.post(
                f"/api/v1/public/sign/{agreement.uuid}/{signer.token}",
                json=payload,
            )

        assert response.status_code == 200


class TestPartiallySignedStatus:
    """Tests that a multi-signer agreement transitions to partially_signed after first signer."""

    @pytest.mark.asyncio
    async def test_first_signer_sets_partially_signed_status(
        self, client: AsyncClient, db
    ):
        """After the first of two signers signs, agreement status becomes partially_signed."""
        test_client = Client(
            name="Partial Sign Co",
            usdot_number="8800001",
            driver_count=5,
            vehicle_count=5,
        )
        await test_client.save(db)

        template = EsignTemplate(
            client_id=test_client.id,
            name="Two Signer Doc",
            content_html="<p>Agreement</p>",
            fields_definition=_FORM_FIELDS_TWO_SIGNERS,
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

        signer1 = EsignSigner(
            agreement_id=agreement.id,
            name="Driver One",
            email="driver1@example.com",
            status="pending",
            order=1,
        )
        await signer1.save(db)

        signer2 = EsignSigner(
            agreement_id=agreement.id,
            name="Rep One",
            email="rep1@example.com",
            status="pending",
            order=2,
        )
        await signer2.save(db)

        payload = {
            "signer_name": "Driver One",
            "signature_data": _SIGNATURE_B64,
            "user_agent": "Mozilla/5.0",
            "field_values": {"driver_name": "Driver One"},
        }

        with (
            patch(
                "fleetmule_core.integrations.s3.get_s3_service", return_value=_mock_s3()
            ),
            patch(
                "fleetmule_core.services.docs.pdf.pdf_service",
                new=_mock_pdf_service_with_signed_doc(),
            ),
            patch(
                "fleetmule_core.integrations.email.get_email_service",
                return_value=MagicMock(),
            ),
        ):
            response = await client.post(
                f"/api/v1/public/sign/{agreement.uuid}/{signer1.token}",
                json=payload,
            )

        assert response.status_code == 200

        await db.refresh(agreement)
        assert agreement.status == EsignAgreementStatus.partially_signed

    @pytest.mark.asyncio
    async def test_last_signer_sets_completed_status(self, client: AsyncClient, db):
        """After all signers sign, agreement status becomes completed."""
        test_client = Client(
            name="Complete Sign Co",
            usdot_number="8800002",
            driver_count=5,
            vehicle_count=5,
        )
        await test_client.save(db)

        template = EsignTemplate(
            client_id=test_client.id,
            name="Complete Two Signer Doc",
            content_html="<p>Agreement</p>",
            fields_definition=_FORM_FIELDS_TWO_SIGNERS,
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

        signer1 = EsignSigner(
            agreement_id=agreement.id,
            name="Driver Two",
            email="driver2@example.com",
            status="pending",
            order=1,
        )
        await signer1.save(db)

        signer2 = EsignSigner(
            agreement_id=agreement.id,
            name="Rep Two",
            email="rep2@example.com",
            status="pending",
            order=2,
        )
        await signer2.save(db)

        # First signer signs
        payload1 = {
            "signer_name": "Driver Two",
            "signature_data": _SIGNATURE_B64,
            "user_agent": "Mozilla/5.0",
            "field_values": {"driver_name": "Driver Two"},
        }
        with (
            patch(
                "fleetmule_core.integrations.s3.get_s3_service", return_value=_mock_s3()
            ),
            patch(
                "fleetmule_core.services.docs.pdf.pdf_service",
                new=_mock_pdf_service_with_signed_doc(),
            ),
            patch(
                "fleetmule_core.integrations.email.get_email_service",
                return_value=MagicMock(),
            ),
        ):
            r1 = await client.post(
                f"/api/v1/public/sign/{agreement.uuid}/{signer1.token}",
                json=payload1,
            )
        assert r1.status_code == 200

        # Second signer signs
        payload2 = {
            "signer_name": "Rep Two",
            "signature_data": _SIGNATURE_B64,
            "user_agent": "Mozilla/5.0",
            "field_values": {"rep_name": "Rep Two"},
        }
        with (
            patch(
                "fleetmule_core.integrations.s3.get_s3_service", return_value=_mock_s3()
            ),
            patch(
                "fleetmule_core.services.docs.pdf.pdf_service",
                new=_mock_pdf_service_with_signed_doc(),
            ),
            patch(
                "fleetmule_core.integrations.email.get_email_service",
                return_value=MagicMock(),
            ),
        ):
            r2 = await client.post(
                f"/api/v1/public/sign/{agreement.uuid}/{signer2.token}",
                json=payload2,
            )
        assert r2.status_code == 200

        await db.refresh(agreement)
        assert agreement.status == EsignAgreementStatus.completed


class TestS3UploadFailure:
    """Tests that S3 upload failures are handled correctly during signing completion."""

    def _mock_s3_failing(self):
        """Return a MagicMock where upload_file always returns False."""
        s3 = MagicMock()
        s3.object_exists.return_value = False
        s3.upload_file.return_value = False
        s3.get_presigned_download_url.return_value = "https://s3.example.com/signed"
        s3.download_file.return_value = _MINIMAL_PDF
        return s3

    @pytest.mark.asyncio
    async def test_s3_failure_returns_500_legacy_flow(self, client: AsyncClient, db):
        """When S3 upload fails on legacy flow, endpoint returns 500."""
        test_client = Client(
            name="S3 Fail Legacy Co",
            usdot_number="9900001",
            driver_count=5,
            vehicle_count=5,
        )
        await test_client.save(db)

        template = EsignTemplate(
            client_id=test_client.id,
            name="S3 Fail Legacy Doc",
            s3_key="docs/fail.pdf",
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
            name="Fail Signer",
            email="fail@example.com",
            status="pending",
            order=1,
        )
        await signer.save(db)

        payload = {
            "signer_name": "Fail Signer",
            "signature_data": _SIGNATURE_B64,
            "user_agent": "Mozilla/5.0",
        }

        with (
            patch(
                "fleetmule_core.integrations.s3.get_s3_service",
                return_value=self._mock_s3_failing(),
            ),
            patch("fleetmule_core.services.docs.pdf.pdf_service", new=_mock_pdf()),
            patch(
                "fleetmule_core.integrations.email.get_email_service",
                return_value=MagicMock(),
            ),
        ):
            response = await client.post(
                f"/api/v1/public/sign/{agreement.uuid}/{signer.token}",
                json=payload,
            )

        assert response.status_code == 500
        assert "Failed to store signed document" in response.json()["detail"]

    @pytest.mark.asyncio
    async def test_s3_failure_returns_500_html_flow(self, client: AsyncClient, db):
        """When S3 upload fails on content_html flow, endpoint returns 500."""
        test_client = Client(
            name="S3 Fail HTML Co",
            usdot_number="9900002",
            driver_count=5,
            vehicle_count=5,
        )
        await test_client.save(db)

        template = EsignTemplate(
            client_id=test_client.id,
            name="S3 Fail HTML Doc",
            content_html="<p>Agreement</p>",
            fields_definition=_FORM_FIELDS_SINGLE_SIGNER,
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
            name="HTML Fail Signer",
            email="htmlfail@example.com",
            status="pending",
            order=1,
        )
        await signer.save(db)

        payload = {
            "signer_name": "HTML Fail Signer",
            "signature_data": _SIGNATURE_B64,
            "user_agent": "Mozilla/5.0",
            "field_values": {
                "driver_name": "HTML Fail Signer",
                "sign_date": "03/26/2026",
            },
        }

        with (
            patch(
                "fleetmule_core.integrations.s3.get_s3_service",
                return_value=self._mock_s3_failing(),
            ),
            patch(
                "fleetmule_core.services.docs.pdf.pdf_service",
                new=_mock_pdf_service_with_signed_doc(),
            ),
            patch(
                "fleetmule_core.integrations.email.get_email_service",
                return_value=MagicMock(),
            ),
        ):
            response = await client.post(
                f"/api/v1/public/sign/{agreement.uuid}/{signer.token}",
                json=payload,
            )

        assert response.status_code == 500
        assert "Failed to store signed document" in response.json()["detail"]

    @pytest.mark.asyncio
    async def test_s3_success_does_not_return_500(self, client: AsyncClient, db):
        """Confirm that with a successful S3 upload the endpoint returns 200."""
        test_client = Client(
            name="S3 OK Co",
            usdot_number="9900003",
            driver_count=5,
            vehicle_count=5,
        )
        await test_client.save(db)

        template = EsignTemplate(
            client_id=test_client.id,
            name="S3 OK Doc",
            s3_key="docs/ok.pdf",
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
            name="OK Signer",
            email="ok@example.com",
            status="pending",
            order=1,
        )
        await signer.save(db)

        payload = {
            "signer_name": "OK Signer",
            "signature_data": _SIGNATURE_B64,
            "user_agent": "Mozilla/5.0",
        }

        with (
            patch(
                "fleetmule_core.integrations.s3.get_s3_service", return_value=_mock_s3()
            ),
            patch("fleetmule_core.services.docs.pdf.pdf_service", new=_mock_pdf()),
            patch(
                "fleetmule_core.integrations.email.get_email_service",
                return_value=MagicMock(),
            ),
        ):
            response = await client.post(
                f"/api/v1/public/sign/{agreement.uuid}/{signer.token}",
                json=payload,
            )

        assert response.status_code == 200
        assert response.json()["status"] == "success"


class TestSigningAtomicity:
    """Tests that signing is atomic: commit only happens after S3 upload succeeds.

    NOTE on test-environment constraints: The test DB fixture uses a single shared
    session with an outer transaction for isolation. Because the endpoint calls
    db.flush() before the S3 upload, the in-session state reflects the flushed
    writes even when no commit() was issued. We therefore verify atomicity through
    observable side effects: the HTTP response code, the absence of a db.commit()
    call, and the presence/absence of EsignArtifact records (which are only flushed
    AFTER a successful S3 upload).
    """

    def _mock_s3_failing(self):
        """Return a MagicMock where upload_file always returns False."""
        s3 = MagicMock()
        s3.object_exists.return_value = False
        s3.upload_file.return_value = False
        s3.get_presigned_download_url.return_value = "https://s3.example.com/signed"
        s3.download_file.return_value = _MINIMAL_PDF
        return s3

    def _mock_s3_succeeding(self):
        """Return a MagicMock where upload_file always returns True."""
        return _mock_s3()

    @pytest.mark.asyncio
    async def test_s3_failure_does_not_commit_transaction(
        self, client: AsyncClient, db
    ):
        """When S3 upload fails, db.commit() is never called (the transaction is not persisted)."""
        from unittest.mock import AsyncMock

        test_client = Client(
            name="Atomicity Fail Co",
            usdot_number="9910001",
            driver_count=5,
            vehicle_count=5,
        )
        await test_client.save(db)

        template = EsignTemplate(
            client_id=test_client.id,
            name="Atomicity Fail Doc",
            content_html="<p>Agreement</p>",
            fields_definition=_FORM_FIELDS_SINGLE_SIGNER,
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
            name="Atomic Signer",
            email="atomic@example.com",
            status="pending",
            order=1,
        )
        await signer.save(db)

        payload = {
            "signer_name": "Atomic Signer",
            "signature_data": _SIGNATURE_B64,
            "user_agent": "Mozilla/5.0",
            "field_values": {
                "driver_name": "Atomic Signer",
                "sign_date": "04/05/2026",
            },
        }

        # Spy on db.commit to assert it was NOT called when S3 fails
        original_commit = db.commit
        commit_spy = AsyncMock(side_effect=original_commit)
        db.commit = commit_spy

        try:
            with (
                patch(
                    "fleetmule_core.integrations.s3.get_s3_service",
                    return_value=self._mock_s3_failing(),
                ),
                patch(
                    "fleetmule_core.services.docs.pdf.pdf_service",
                    new=_mock_pdf_service_with_signed_doc(),
                ),
                patch(
                    "fleetmule_core.integrations.email.get_email_service",
                    return_value=MagicMock(),
                ),
            ):
                response = await client.post(
                    f"/api/v1/public/sign/{agreement.uuid}/{signer.token}",
                    json=payload,
                )
        finally:
            db.commit = original_commit

        assert response.status_code == 500
        assert "Failed to store signed document" in response.json()["detail"]

        # KEY ASSERTION: commit was never called — no data was persisted
        commit_spy.assert_not_called()

    @pytest.mark.asyncio
    async def test_s3_failure_no_artifact_created(self, client: AsyncClient, db):
        """When S3 upload fails, no EsignArtifact record is flushed (upload happens before artifact flush)."""
        from sqlmodel import select

        test_client = Client(
            name="Atomicity No Artifact Co",
            usdot_number="9910002",
            driver_count=5,
            vehicle_count=5,
        )
        await test_client.save(db)

        template = EsignTemplate(
            client_id=test_client.id,
            name="Atomicity No Artifact Doc",
            content_html="<p>Agreement</p>",
            fields_definition=_FORM_FIELDS_SINGLE_SIGNER,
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
            name="No Artifact Signer",
            email="noartifact@example.com",
            status="pending",
            order=1,
        )
        await signer.save(db)

        payload = {
            "signer_name": "No Artifact Signer",
            "signature_data": _SIGNATURE_B64,
            "user_agent": "Mozilla/5.0",
            "field_values": {
                "driver_name": "No Artifact Signer",
                "sign_date": "04/05/2026",
            },
        }

        with (
            patch(
                "fleetmule_core.integrations.s3.get_s3_service",
                return_value=self._mock_s3_failing(),
            ),
            patch(
                "fleetmule_core.services.docs.pdf.pdf_service",
                new=_mock_pdf_service_with_signed_doc(),
            ),
            patch(
                "fleetmule_core.integrations.email.get_email_service",
                return_value=MagicMock(),
            ),
        ):
            response = await client.post(
                f"/api/v1/public/sign/{agreement.uuid}/{signer.token}",
                json=payload,
            )

        assert response.status_code == 500

        # S3 upload fails BEFORE the artifact is flushed, so no artifact should exist
        result = await db.exec(
            select(EsignArtifact).where(EsignArtifact.agreement_id == agreement.id)
        )
        artifacts = result.all()
        assert len(artifacts) == 0, (
            "No EsignArtifact records should exist when S3 upload fails "
            "(artifact is flushed only after successful upload)"
        )

    @pytest.mark.asyncio
    async def test_s3_success_commits_transaction(self, client: AsyncClient, db):
        """When S3 upload succeeds, db.commit() is called exactly once (all data is persisted atomically)."""
        from unittest.mock import AsyncMock

        from sqlmodel import select

        test_client = Client(
            name="Atomicity Success Co",
            usdot_number="9910003",
            driver_count=5,
            vehicle_count=5,
        )
        await test_client.save(db)

        template = EsignTemplate(
            client_id=test_client.id,
            name="Atomicity Success Doc",
            content_html="<p>Agreement</p>",
            fields_definition=_FORM_FIELDS_SINGLE_SIGNER,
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
            name="Success Signer",
            email="success@example.com",
            status="pending",
            order=1,
        )
        await signer.save(db)

        payload = {
            "signer_name": "Success Signer",
            "signature_data": _SIGNATURE_B64,
            "user_agent": "Mozilla/5.0",
            "field_values": {
                "driver_name": "Success Signer",
                "sign_date": "04/05/2026",
            },
        }

        original_commit = db.commit
        commit_spy = AsyncMock(side_effect=original_commit)
        db.commit = commit_spy

        try:
            with (
                patch(
                    "fleetmule_core.integrations.s3.get_s3_service",
                    return_value=self._mock_s3_succeeding(),
                ),
                patch(
                    "fleetmule_core.services.docs.pdf.pdf_service",
                    new=_mock_pdf_service_with_signed_doc(),
                ),
                patch(
                    "fleetmule_core.integrations.email.get_email_service",
                    return_value=MagicMock(),
                ),
            ):
                response = await client.post(
                    f"/api/v1/public/sign/{agreement.uuid}/{signer.token}",
                    json=payload,
                )
        finally:
            db.commit = original_commit

        assert response.status_code == 200

        # KEY ASSERTION: commit was called exactly once — all state flushed atomically
        commit_spy.assert_called_once()

        # The artifact should also be present (flushed before commit)
        result = await db.exec(
            select(EsignArtifact).where(EsignArtifact.agreement_id == agreement.id)
        )
        artifacts = result.all()
        assert len(artifacts) > 0, (
            "EsignArtifact records should exist after successful signing"
        )


class TestPostSignAlreadySigned:
    """Tests that POSTing to an already-signed signer's token returns 400."""

    @pytest.mark.asyncio
    async def test_post_already_signed_signer_returns_400(
        self, client: AsyncClient, db
    ):
        """POST to sign endpoint for an already-signed signer returns 400 with 'Already signed'."""
        from datetime import UTC, datetime

        test_client = Client(
            name="Already Signed Co",
            usdot_number="9910004",
            driver_count=5,
            vehicle_count=5,
        )
        await test_client.save(db)

        template = EsignTemplate(
            client_id=test_client.id,
            name="Already Signed Doc",
            s3_key="docs/already_signed.pdf",
            fields_definition={},
            status=EsignStatus.active,
        )
        await template.save(db)

        agreement = EsignAgreement(
            client_id=test_client.id,
            template_id=template.id,
            entity_type="driver",
            entity_id=1,
            status="completed",
        )
        await agreement.save(db)

        signer = EsignSigner(
            agreement_id=agreement.id,
            name="Done Signer",
            email="done@example.com",
            status="signed",
            signed_at=datetime.now(UTC),
            order=1,
        )
        await signer.save(db)

        payload = {
            "signer_name": "Done Signer",
            "signature_data": _SIGNATURE_B64,
            "user_agent": "Mozilla/5.0",
        }

        with patch(
            "fleetmule_core.integrations.s3.get_s3_service", return_value=_mock_s3()
        ):
            response = await client.post(
                f"/api/v1/public/sign/{agreement.uuid}/{signer.token}",
                json=payload,
            )

        assert response.status_code == 400
        assert response.json()["detail"] == "Already signed"


class TestLinkDocumentOnSigning:
    """Tests for auto-uploading signed PEV document to driver's documents tab."""

    async def _create_signing_fixtures(self, db):
        """Create common test data: client, driver, template, agreement, signer."""
        test_client = Client(
            name="PEV Link Co",
            usdot_number="7700001",
            driver_count=5,
            vehicle_count=5,
        )
        await test_client.save(db)

        driver = Driver(
            client_id=test_client.id,
            first_name="Jane",
            last_name="Doe",
            email="jane@example.com",
        )
        await driver.save(db)

        template = EsignTemplate(
            client_id=test_client.id,
            name="PEV Document",
            category="pev",
            s3_key="docs/pev.pdf",
            fields_definition={},
        )
        await template.save(db)

        agreement = EsignAgreement(
            client_id=test_client.id,
            template_id=template.id,
            entity_type="driver",
            entity_id=driver.id,
            status="pending",
        )
        await agreement.save(db)

        signer = EsignSigner(
            agreement_id=agreement.id,
            name="Jane Doe",
            email="jane@example.com",
            status="pending",
            order=1,
        )
        await signer.save(db)

        return test_client, driver, template, agreement, signer

    @pytest.mark.asyncio
    async def test_pev_document_auto_uploaded_on_completion(
        self, client: AsyncClient, db
    ):
        """When a PEV-linked agreement completes, the signed PDF is uploaded as a candidate document."""
        (
            test_client,
            driver,
            template,
            agreement,
            signer,
        ) = await self._create_signing_fixtures(db)

        pev_request = PevRequest(
            driver_id=driver.id,
            client_id=test_client.id,
            esign_agreement_id=agreement.id,
            employer_name="ACME Trucking",
            status="sent",
        )
        await pev_request.save(db)

        payload = {
            "signer_name": "Jane Doe",
            "signature_data": _SIGNATURE_B64,
            "user_agent": "Mozilla/5.0",
        }

        mock_upload = MagicMock(return_value=None)
        with (
            patch(
                "fleetmule_core.integrations.s3.get_s3_service", return_value=_mock_s3()
            ),
            patch("fleetmule_core.services.docs.pdf.pdf_service", new=_mock_pdf()),
            patch(
                "fleetmule_core.integrations.email.get_email_service",
                return_value=MagicMock(),
            ),
            patch(
                "fleetmule_core.services.docs.documents.upload_system_document",
                new=mock_upload,
            ),
        ):
            response = await client.post(
                f"/api/v1/public/sign/{agreement.uuid}/{signer.token}",
                json=payload,
            )

        assert response.status_code == 200

        mock_upload.assert_called_once()
        call_kwargs = mock_upload.call_args
        # Positional arg[0] is db session
        assert call_kwargs.kwargs["client_id"] == test_client.id
        assert call_kwargs.kwargs["entity_id"] == driver.id
        assert call_kwargs.kwargs["document_type"] == "Pre-employment verification"
        assert call_kwargs.kwargs["filename"] == f"PEV_ACME_Trucking_{agreement.id}.pdf"
        assert "entity_type" in call_kwargs.kwargs

    @pytest.mark.asyncio
    @pytest.mark.parametrize("owner", ["same", "other"])
    async def test_signed_notification_names_only_the_carriers_own_driver(
        self, client: AsyncClient, db, owner: str
    ):
        """An agreement stored before create checked its entity can point at
        another carrier's driver; signing must not name them (ENG-993)."""
        test_client, driver, _, agreement, signer = await self._create_signing_fixtures(
            db
        )
        if owner == "other":
            other = Client(name="Other Co", usdot_number="7700099")
            await other.save(db)
            driver.client_id = other.id
            await driver.save(db)

        notify = AsyncMock()
        with (
            patch(
                "fleetmule_core.integrations.s3.get_s3_service", return_value=_mock_s3()
            ),
            patch("fleetmule_core.services.docs.pdf.pdf_service", new=_mock_pdf()),
            patch(
                "fleetmule_core.integrations.email.get_email_service",
                return_value=MagicMock(),
            ),
            patch(
                "fleetmule_core.services.notification_service.notify_agreement_signed",
                new=notify,
            ),
        ):
            response = await client.post(
                f"/api/v1/public/sign/{agreement.uuid}/{signer.token}",
                json={
                    "signer_name": "Jane Doe",
                    "signature_data": _SIGNATURE_B64,
                    "user_agent": "Mozilla/5.0",
                },
            )

        assert response.status_code == 200, response.text
        notify.assert_awaited_once()
        expected = "Jane Doe" if owner == "same" else None
        assert notify.await_args.kwargs["candidate_name"] == expected

    @pytest.mark.asyncio
    async def test_two_forms_from_one_employer_get_their_own_files(
        self, client: AsyncClient, db
    ):
        """The S3 key is built from the filename, so it must differ per form.

        A driver who worked for the same company twice has two PEVs to one
        employer name. Named after the employer alone, both signed PDFs landed
        on one key and the second overwrote the first (B5-14).
        """
        (
            test_client,
            driver,
            template,
            agreement,
            signer,
        ) = await self._create_signing_fixtures(db)
        second_agreement = EsignAgreement(
            client_id=test_client.id,
            template_id=template.id,
            entity_type="driver",
            entity_id=driver.id,
            status="pending",
        )
        await second_agreement.save(db)
        second_signer = EsignSigner(
            agreement_id=second_agreement.id,
            name="Jane Doe",
            email="jane@example.com",
            status="pending",
            order=1,
        )
        await second_signer.save(db)
        for linked in (agreement, second_agreement):
            await PevRequest(
                driver_id=driver.id,
                client_id=test_client.id,
                esign_agreement_id=linked.id,
                employer_name="ACME Trucking",
                status="sent",
            ).save(db)

        payload = {
            "signer_name": "Jane Doe",
            "signature_data": _SIGNATURE_B64,
            "user_agent": "Mozilla/5.0",
        }
        mock_upload = MagicMock(return_value=None)
        with (
            patch(
                "fleetmule_core.integrations.s3.get_s3_service", return_value=_mock_s3()
            ),
            patch("fleetmule_core.services.docs.pdf.pdf_service", new=_mock_pdf()),
            patch(
                "fleetmule_core.integrations.email.get_email_service",
                return_value=MagicMock(),
            ),
            patch(
                "fleetmule_core.services.docs.documents.upload_system_document",
                new=mock_upload,
            ),
        ):
            for linked, linked_signer in (
                (agreement, signer),
                (second_agreement, second_signer),
            ):
                response = await client.post(
                    f"/api/v1/public/sign/{linked.uuid}/{linked_signer.token}",
                    json=payload,
                )
                assert response.status_code == 200

        filenames = [c.kwargs["filename"] for c in mock_upload.call_args_list]
        assert filenames == [
            f"PEV_ACME_Trucking_{agreement.id}.pdf",
            f"PEV_ACME_Trucking_{second_agreement.id}.pdf",
        ]

    @pytest.mark.asyncio
    async def test_no_pev_request_skips_document_upload(self, client: AsyncClient, db):
        """When there is no PEV request linked, upload_system_document is not called."""
        _, _, _, agreement, signer = await self._create_signing_fixtures(db)

        payload = {
            "signer_name": "Jane Doe",
            "signature_data": _SIGNATURE_B64,
            "user_agent": "Mozilla/5.0",
        }

        mock_upload = MagicMock(return_value=None)
        with (
            patch(
                "fleetmule_core.integrations.s3.get_s3_service", return_value=_mock_s3()
            ),
            patch("fleetmule_core.services.docs.pdf.pdf_service", new=_mock_pdf()),
            patch(
                "fleetmule_core.integrations.email.get_email_service",
                return_value=MagicMock(),
            ),
            patch(
                "fleetmule_core.services.docs.documents.upload_system_document",
                new=mock_upload,
            ),
        ):
            response = await client.post(
                f"/api/v1/public/sign/{agreement.uuid}/{signer.token}",
                json=payload,
            )

        assert response.status_code == 200
        mock_upload.assert_not_called()

    @pytest.mark.asyncio
    async def test_pev_upload_failure_does_not_break_signing(
        self, client: AsyncClient, db
    ):
        """If the PEV auto-upload raises an exception, signing still succeeds."""
        (
            test_client,
            driver,
            template,
            agreement,
            signer,
        ) = await self._create_signing_fixtures(db)

        pev_request = PevRequest(
            driver_id=driver.id,
            client_id=test_client.id,
            esign_agreement_id=agreement.id,
            employer_name="Broken Upload Inc",
            status="sent",
        )
        await pev_request.save(db)

        payload = {
            "signer_name": "Jane Doe",
            "signature_data": _SIGNATURE_B64,
            "user_agent": "Mozilla/5.0",
        }

        mock_upload = MagicMock(side_effect=Exception("S3 exploded"))
        with (
            patch(
                "fleetmule_core.integrations.s3.get_s3_service", return_value=_mock_s3()
            ),
            patch("fleetmule_core.services.docs.pdf.pdf_service", new=_mock_pdf()),
            patch(
                "fleetmule_core.integrations.email.get_email_service",
                return_value=MagicMock(),
            ),
            patch(
                "fleetmule_core.services.docs.documents.upload_system_document",
                new=mock_upload,
            ),
        ):
            response = await client.post(
                f"/api/v1/public/sign/{agreement.uuid}/{signer.token}",
                json=payload,
            )

        assert response.status_code == 200
        assert response.json()["status"] == "success"

    @pytest.mark.asyncio
    async def test_pev_upload_is_filed_as_the_driver_s(self, client: AsyncClient, db):
        """PEV document is filed as the driver's (ENG-947)."""
        from fleetmule_core.models.document import EntityType as DocEntityType

        (
            test_client,
            driver,
            template,
            agreement,
            signer,
        ) = await self._create_signing_fixtures(db)

        pev_request = PevRequest(
            driver_id=driver.id,
            client_id=test_client.id,
            esign_agreement_id=agreement.id,
            employer_name="Entity Type Co",
            status="sent",
        )
        await pev_request.save(db)

        payload = {
            "signer_name": "Jane Doe",
            "signature_data": _SIGNATURE_B64,
            "user_agent": "Mozilla/5.0",
        }

        mock_upload = MagicMock(return_value=None)
        with (
            patch(
                "fleetmule_core.integrations.s3.get_s3_service", return_value=_mock_s3()
            ),
            patch("fleetmule_core.services.docs.pdf.pdf_service", new=_mock_pdf()),
            patch(
                "fleetmule_core.integrations.email.get_email_service",
                return_value=MagicMock(),
            ),
            patch(
                "fleetmule_core.services.docs.documents.upload_system_document",
                new=mock_upload,
            ),
        ):
            response = await client.post(
                f"/api/v1/public/sign/{agreement.uuid}/{signer.token}",
                json=payload,
            )

        assert response.status_code == 200
        call_kwargs = mock_upload.call_args.kwargs
        assert call_kwargs["entity_type"] == DocEntityType.driver


class TestSendCopyEmailOnSigning:
    """Tests for sending signed document copy email to signers who requested it."""

    async def _create_signing_fixtures(self, db, send_copy_email=None):
        """Create common test data with optional send_copy_email on signer."""
        test_client = Client(
            name="Email Copy Co",
            usdot_number="7700002",
            driver_count=5,
            vehicle_count=5,
        )
        await test_client.save(db)

        template = EsignTemplate(
            client_id=test_client.id,
            name="Email Copy Doc",
            category="contract",
            s3_key="docs/email_copy.pdf",
            fields_definition={},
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
            name="Bob Smith",
            email="bob@example.com",
            status="pending",
            order=1,
            send_copy_email=send_copy_email,
        )
        await signer.save(db)

        return test_client, template, agreement, signer

    @pytest.mark.asyncio
    async def test_send_copy_email_when_signer_requests_it(
        self, client: AsyncClient, db
    ):
        """Signed document copy is emailed when signer provides send_copy_email."""
        _, _, agreement, signer = await self._create_signing_fixtures(db)

        payload = {
            "signer_name": "Bob Smith",
            "signature_data": _SIGNATURE_B64,
            "user_agent": "Mozilla/5.0",
            "send_copy_email": "bob-personal@example.com",
        }

        mock_email = MagicMock()
        with (
            patch(
                "fleetmule_core.integrations.s3.get_s3_service", return_value=_mock_s3()
            ),
            patch("fleetmule_core.services.docs.pdf.pdf_service", new=_mock_pdf()),
            patch(
                "fleetmule_core.integrations.email.get_email_service",
                return_value=mock_email,
            ),
        ):
            response = await client.post(
                f"/api/v1/public/sign/{agreement.uuid}/{signer.token}",
                json=payload,
            )

        assert response.status_code == 200
        mock_email.send_signed_document_copy.assert_called_once()
        call_kwargs = mock_email.send_signed_document_copy.call_args.kwargs
        assert call_kwargs["to_email"] == "bob-personal@example.com"
        assert call_kwargs["signer_name"] == "Bob Smith"
        assert call_kwargs["agreement_title"] == "Email Copy Doc"

    @pytest.mark.asyncio
    async def test_no_copy_email_when_not_requested(self, client: AsyncClient, db):
        """No signed document email is sent when signer does not provide send_copy_email."""
        _, _, agreement, signer = await self._create_signing_fixtures(db)

        payload = {
            "signer_name": "Bob Smith",
            "signature_data": _SIGNATURE_B64,
            "user_agent": "Mozilla/5.0",
        }

        mock_email = MagicMock()
        with (
            patch(
                "fleetmule_core.integrations.s3.get_s3_service", return_value=_mock_s3()
            ),
            patch("fleetmule_core.services.docs.pdf.pdf_service", new=_mock_pdf()),
            patch(
                "fleetmule_core.integrations.email.get_email_service",
                return_value=mock_email,
            ),
        ):
            response = await client.post(
                f"/api/v1/public/sign/{agreement.uuid}/{signer.token}",
                json=payload,
            )

        assert response.status_code == 200
        mock_email.send_signed_document_copy.assert_not_called()

    @pytest.mark.asyncio
    async def test_copy_email_failure_does_not_break_signing(
        self, client: AsyncClient, db
    ):
        """If send_signed_document_copy raises, signing still succeeds."""
        _, _, agreement, signer = await self._create_signing_fixtures(db)

        payload = {
            "signer_name": "Bob Smith",
            "signature_data": _SIGNATURE_B64,
            "user_agent": "Mozilla/5.0",
            "send_copy_email": "bob@example.com",
        }

        mock_email = MagicMock()
        mock_email.send_signed_document_copy.side_effect = Exception("SMTP down")
        with (
            patch(
                "fleetmule_core.integrations.s3.get_s3_service", return_value=_mock_s3()
            ),
            patch("fleetmule_core.services.docs.pdf.pdf_service", new=_mock_pdf()),
            patch(
                "fleetmule_core.integrations.email.get_email_service",
                return_value=mock_email,
            ),
        ):
            response = await client.post(
                f"/api/v1/public/sign/{agreement.uuid}/{signer.token}",
                json=payload,
            )

        assert response.status_code == 200
        assert response.json()["status"] == "success"

    @pytest.mark.asyncio
    async def test_copy_email_sent_to_multiple_signers(self, client: AsyncClient, db):
        """When multiple signers request copies, each gets an email after all sign."""
        test_client = Client(
            name="Multi Copy Co",
            usdot_number="7700003",
            driver_count=5,
            vehicle_count=5,
        )
        await test_client.save(db)

        template = EsignTemplate(
            client_id=test_client.id,
            name="Multi Signer Doc",
            category="contract",
            s3_key="docs/multi.pdf",
            fields_definition={},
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

        signer1 = EsignSigner(
            agreement_id=agreement.id,
            name="Signer One",
            email="one@example.com",
            status="pending",
            order=1,
            send_copy_email="one-copy@example.com",
        )
        await signer1.save(db)

        signer2 = EsignSigner(
            agreement_id=agreement.id,
            name="Signer Two",
            email="two@example.com",
            status="pending",
            order=2,
            send_copy_email="two-copy@example.com",
        )
        await signer2.save(db)

        # Sign first signer
        payload1 = {
            "signer_name": "Signer One",
            "signature_data": _SIGNATURE_B64,
            "user_agent": "Mozilla/5.0",
        }

        mock_email = MagicMock()
        with (
            patch(
                "fleetmule_core.integrations.s3.get_s3_service", return_value=_mock_s3()
            ),
            patch("fleetmule_core.services.docs.pdf.pdf_service", new=_mock_pdf()),
            patch(
                "fleetmule_core.integrations.email.get_email_service",
                return_value=mock_email,
            ),
        ):
            response1 = await client.post(
                f"/api/v1/public/sign/{agreement.uuid}/{signer1.token}",
                json=payload1,
            )

        assert response1.status_code == 200
        # Not completed yet — no copy emails sent
        mock_email.send_signed_document_copy.assert_not_called()

        # Sign second signer (completes the agreement)
        payload2 = {
            "signer_name": "Signer Two",
            "signature_data": _SIGNATURE_B64,
            "user_agent": "Mozilla/5.0",
        }

        mock_email2 = MagicMock()
        with (
            patch(
                "fleetmule_core.integrations.s3.get_s3_service", return_value=_mock_s3()
            ),
            patch("fleetmule_core.services.docs.pdf.pdf_service", new=_mock_pdf()),
            patch(
                "fleetmule_core.integrations.email.get_email_service",
                return_value=mock_email2,
            ),
        ):
            response2 = await client.post(
                f"/api/v1/public/sign/{agreement.uuid}/{signer2.token}",
                json=payload2,
            )

        assert response2.status_code == 200
        assert mock_email2.send_signed_document_copy.call_count == 2

        # Verify both signers received their copy
        email_calls = mock_email2.send_signed_document_copy.call_args_list
        to_emails = {call.kwargs["to_email"] for call in email_calls}
        assert to_emails == {"one-copy@example.com", "two-copy@example.com"}

    @pytest.mark.asyncio
    async def test_send_copy_email_stored_on_signer(self, client: AsyncClient, db):
        """The send_copy_email value from the request is persisted on the signer record."""
        from sqlmodel import select

        _, _, agreement, signer = await self._create_signing_fixtures(db)

        payload = {
            "signer_name": "Bob Smith",
            "signature_data": _SIGNATURE_B64,
            "user_agent": "Mozilla/5.0",
            "send_copy_email": "bob-stored@example.com",
        }

        with (
            patch(
                "fleetmule_core.integrations.s3.get_s3_service", return_value=_mock_s3()
            ),
            patch("fleetmule_core.services.docs.pdf.pdf_service", new=_mock_pdf()),
            patch(
                "fleetmule_core.integrations.email.get_email_service",
                return_value=MagicMock(),
            ),
        ):
            response = await client.post(
                f"/api/v1/public/sign/{agreement.uuid}/{signer.token}",
                json=payload,
            )

        assert response.status_code == 200

        result = await db.exec(select(EsignSigner).where(EsignSigner.id == signer.id))
        updated_signer = result.one()
        assert updated_signer.send_copy_email == "bob-stored@example.com"


class TestDateSignedAutofillScope:
    """Signature-date fields are filled from signed_at for every template category."""

    _FIELDS_WITH_DATE_SIGNED = {
        "sections": [
            {
                "id": "main",
                "title": "Main",
                "order": 1,
                "fields": [
                    {
                        "id": "driver_name",
                        "label": "Full Name",
                        "type": "text",
                        "required": True,
                        "signer_role": "driver",
                        "order": 1,
                    },
                    {
                        "id": "date_signed",
                        "label": "Date Signed",
                        "type": "date",
                        "required": False,
                        "signer_role": "driver",
                        "order": 2,
                    },
                ],
            }
        ],
        "signer_roles": [{"role": "driver", "label": "Driver", "order": 1}],
    }

    async def _create_template_agreement_signer(
        self, db, *, category: EsignCategory, usdot: str
    ):
        test_client = Client(
            name=f"DateSigned {usdot}",
            usdot_number=usdot,
            driver_count=1,
            vehicle_count=1,
        )
        await test_client.save(db)
        template = EsignTemplate(
            client_id=test_client.id,
            name="Date Signed Test",
            content_html="<p>{{driver_name}} — {{date_signed}}</p>",
            fields_definition=self._FIELDS_WITH_DATE_SIGNED,
            category=category,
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
            name="Test Signer",
            email="signer@example.com",
            status="pending",
            order=1,
        )
        await signer.save(db)
        return agreement, signer

    @pytest.mark.asyncio
    async def test_non_pev_template_autofills_date_signed(
        self, client: AsyncClient, db
    ):
        """Server injects date_signed for non-PEV templates from signed_at."""
        agreement, signer = await self._create_template_agreement_signer(
            db,
            category=EsignCategory.contract,
            usdot="9871001",
        )

        payload = {
            "signer_name": "Test Signer",
            "signature_data": _SIGNATURE_B64,
            "user_agent": "Mozilla/5.0",
            # date_signed intentionally omitted
            "field_values": {"driver_name": "John Doe"},
        }

        with (
            patch(
                "fleetmule_core.integrations.s3.get_s3_service", return_value=_mock_s3()
            ),
            patch("fleetmule_core.services.docs.pdf.pdf_service", new=_mock_pdf()),
            patch(
                "fleetmule_core.integrations.email.get_email_service",
                return_value=MagicMock(),
            ),
        ):
            response = await client.post(
                f"/api/v1/public/sign/{agreement.uuid}/{signer.token}",
                json=payload,
            )

        assert response.status_code == 200

        result = await db.exec(select(EsignSigner).where(EsignSigner.id == signer.id))
        updated_signer = result.one()
        stored: dict = updated_signer.filled_fields or {}
        assert "date_signed" in stored
        assert stored["date_signed"] != ""

    @pytest.mark.asyncio
    async def test_pev_template_autofills_date_signed_when_omitted(
        self, client: AsyncClient, db
    ):
        """Server MUST auto-fill date_signed for PEV templates when it is missing."""
        agreement, signer = await self._create_template_agreement_signer(
            db,
            category=EsignCategory.pev,
            usdot="9871002",
        )

        payload = {
            "signer_name": "Test Signer",
            "signature_data": _SIGNATURE_B64,
            "user_agent": "Mozilla/5.0",
            # date_signed intentionally omitted
            "field_values": {"driver_name": "John Doe"},
        }

        with (
            patch(
                "fleetmule_core.integrations.s3.get_s3_service", return_value=_mock_s3()
            ),
            patch("fleetmule_core.services.docs.pdf.pdf_service", new=_mock_pdf()),
            patch(
                "fleetmule_core.integrations.email.get_email_service",
                return_value=MagicMock(),
            ),
        ):
            response = await client.post(
                f"/api/v1/public/sign/{agreement.uuid}/{signer.token}",
                json=payload,
            )

        assert response.status_code == 200

        result = await db.exec(select(EsignSigner).where(EsignSigner.id == signer.id))
        updated_signer = result.one()
        stored: dict = updated_signer.filled_fields or {}
        # For PEV templates date_signed must be auto-injected when absent
        assert "date_signed" in stored
        assert stored["date_signed"] != ""

    @pytest.mark.asyncio
    async def test_client_supplied_date_signed_is_ignored(
        self, client: AsyncClient, db
    ):
        """POST date_signed is stripped; stored value is the server signed_at date."""
        from datetime import UTC, datetime

        agreement, signer = await self._create_template_agreement_signer(
            db,
            category=EsignCategory.contract,
            usdot="9871003",
        )
        today = datetime.now(UTC).strftime("%m/%d/%Y")
        payload = {
            "signer_name": "Test Signer",
            "signature_data": _SIGNATURE_B64,
            "user_agent": "Mozilla/5.0",
            "field_values": {
                "driver_name": "John Doe",
                "date_signed": "01/01/1999",
            },
        }

        with (
            patch(
                "fleetmule_core.integrations.s3.get_s3_service", return_value=_mock_s3()
            ),
            patch("fleetmule_core.services.docs.pdf.pdf_service", new=_mock_pdf()),
            patch(
                "fleetmule_core.integrations.email.get_email_service",
                return_value=MagicMock(),
            ),
        ):
            response = await client.post(
                f"/api/v1/public/sign/{agreement.uuid}/{signer.token}",
                json=payload,
            )

        assert response.status_code == 200
        result = await db.exec(select(EsignSigner).where(EsignSigner.id == signer.id))
        stored: dict = result.one().filled_fields or {}
        assert stored["date_signed"] == today
        assert stored["date_signed"] != "01/01/1999"

        refreshed = await db.exec(
            select(EsignAgreement).where(EsignAgreement.id == agreement.id)
        )
        assert (refreshed.one().field_values or {})["date_signed"] == today

    @pytest.mark.asyncio
    async def test_second_signer_cannot_rewrite_first_signer_date(
        self, client: AsyncClient, db
    ):
        """Signer 2 POSTing date_signed must not overwrite signer 1's stamp."""
        from datetime import UTC, datetime

        test_client = Client(
            name="Date Rewrite Co",
            usdot_number="9871004",
            driver_count=2,
            vehicle_count=1,
        )
        await test_client.save(db)
        fields_def = {
            "sections": [
                {
                    "id": "main",
                    "title": "Main",
                    "fields": [
                        {
                            "id": "driver_name",
                            "label": "Full Name",
                            "type": "text",
                            "required": True,
                            "signer_role": "driver",
                        },
                        {
                            "id": "driver_ssn",
                            "label": "SSN",
                            "type": "text",
                            "required": True,
                            "signer_role": "driver",
                        },
                        {
                            "id": "date_signed",
                            "label": "Date Signed",
                            "type": "date",
                            "required": False,
                            "signer_role": "driver",
                        },
                        {
                            "id": "rep_name",
                            "label": "Rep Name",
                            "type": "text",
                            "required": True,
                            "signer_role": "company_rep",
                        },
                        {
                            "id": "date_signed_2",
                            "label": "Date Signed",
                            "type": "date_signed",
                            "required": False,
                            "signer_role": "company_rep",
                        },
                    ],
                }
            ],
            "signer_roles": [
                {"role": "driver", "label": "Driver", "order": 1},
                {"role": "company_rep", "label": "Company Rep", "order": 2},
            ],
        }
        template = EsignTemplate(
            client_id=test_client.id,
            name="Two Signer Dates",
            content_html="<p>{{driver_name}} {{date_signed}} {{rep_name}} {{date_signed_2}}</p>",
            fields_definition=fields_def,
            category=EsignCategory.contract,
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
        signer1 = EsignSigner(
            agreement_id=agreement.id,
            name="Driver One",
            email="d1@example.com",
            status="pending",
            order=1,
        )
        await signer1.save(db)
        signer2 = EsignSigner(
            agreement_id=agreement.id,
            name="Rep One",
            email="r1@example.com",
            status="pending",
            order=2,
        )
        await signer2.save(db)

        with (
            patch(
                "fleetmule_core.integrations.s3.get_s3_service", return_value=_mock_s3()
            ),
            patch(
                "fleetmule_core.services.docs.pdf.pdf_service",
                new=_mock_pdf_service_with_signed_doc(),
            ),
            patch(
                "fleetmule_core.integrations.email.get_email_service",
                return_value=MagicMock(),
            ),
        ):
            r1 = await client.post(
                f"/api/v1/public/sign/{agreement.uuid}/{signer1.token}",
                json={
                    "signer_name": "Driver One",
                    "signature_data": _SIGNATURE_B64,
                    "user_agent": "Mozilla/5.0",
                    "field_values": {
                        "driver_name": "Driver One",
                        "driver_ssn": "123-45-6789",
                    },
                },
            )
            assert r1.status_code == 200

        refreshed = await db.exec(
            select(EsignAgreement).where(EsignAgreement.id == agreement.id)
        )
        after_first = dict(refreshed.one().field_values or {})
        first_date = after_first["date_signed"]
        assert first_date != "01/01/1999"

        with (
            patch(
                "fleetmule_core.integrations.s3.get_s3_service", return_value=_mock_s3()
            ),
            patch(
                "fleetmule_core.services.docs.pdf.pdf_service",
                new=_mock_pdf_service_with_signed_doc(),
            ),
            patch(
                "fleetmule_core.integrations.email.get_email_service",
                return_value=MagicMock(),
            ),
        ):
            empty = await client.post(
                f"/api/v1/public/sign/{agreement.uuid}/{signer2.token}",
                json={
                    "signer_name": "Rep One",
                    "signature_data": _SIGNATURE_B64,
                    "user_agent": "Mozilla/5.0",
                    "field_values": {},
                },
            )
            assert empty.status_code == 400

        with (
            patch(
                "fleetmule_core.integrations.s3.get_s3_service", return_value=_mock_s3()
            ),
            patch(
                "fleetmule_core.services.docs.pdf.pdf_service",
                new=_mock_pdf_service_with_signed_doc(),
            ),
            patch(
                "fleetmule_core.integrations.email.get_email_service",
                return_value=MagicMock(),
            ),
        ):
            r2 = await client.post(
                f"/api/v1/public/sign/{agreement.uuid}/{signer2.token}",
                json={
                    "signer_name": "Rep One",
                    "signature_data": _SIGNATURE_B64,
                    "user_agent": "Mozilla/5.0",
                    "field_values": {
                        "rep_name": "Rep One",
                        "date_signed": "01/01/1999",
                    },
                },
            )
            assert r2.status_code == 200

        refreshed = await db.exec(
            select(EsignAgreement).where(EsignAgreement.id == agreement.id)
        )
        after_second = dict(refreshed.one().field_values or {})
        today = datetime.now(UTC).strftime("%m/%d/%Y")
        assert after_second["date_signed"] == first_date
        assert after_second["date_signed"] != "01/01/1999"
        assert after_second["date_signed_2"] == today
        assert after_second["driver_ssn"] == "123-45-6789"

        signer2_row = await db.exec(
            select(EsignSigner).where(EsignSigner.id == signer2.id)
        )
        signer2_fields = dict(signer2_row.one().filled_fields or {})
        assert "driver_name" not in signer2_fields
        assert "driver_ssn" not in signer2_fields
        assert "date_signed" not in signer2_fields
        assert signer2_fields.get("rep_name") == "Rep One"
        assert signer2_fields.get("date_signed_2") == today

    @pytest.mark.asyncio
    async def test_overlay_pdf_stamps_value_key_date(self, client: AsyncClient, db):
        """Completion overlay reads value_key; client-supplied dates do not win."""
        from datetime import UTC, datetime

        test_client = Client(
            name="Overlay Date Co",
            usdot_number="9871005",
            driver_count=1,
            vehicle_count=1,
        )
        await test_client.save(db)
        overlay_config = {
            "fields": {
                "date_p1": {
                    "page": 0,
                    "x": 72,
                    "y": 700,
                    "font_size": 12,
                    "value_key": "sign_date",
                },
                "sign_date_2": {
                    "page": 0,
                    "x": 72,
                    "y": 660,
                    "font_size": 12,
                    "value_key": "sign_date",
                },
            },
            "signatures": {
                "sig_1": {
                    "page": 0,
                    "x": 72,
                    "y": 200,
                    "width": 150,
                    "height": 40,
                }
            },
        }
        template = EsignTemplate(
            client_id=test_client.id,
            name="Overlay Date Template",
            category=EsignCategory.contract,
            s3_key=f"clients/{test_client.id}/overlay-date-test.pdf",
            renderer_type=RendererType.pdf_overlay,
            overlay_config=overlay_config,
            fields_definition={
                "sections": [
                    {
                        "id": "sec1",
                        "title": "Dates",
                        "fields": [
                            {
                                "id": "sign_date",
                                "label": "Date Signed",
                                "type": "date",
                                "required": False,
                            }
                        ],
                    }
                ],
                "signer_roles": [{"role": "driver", "order": 1}],
            },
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
            name="Overlay Signer",
            email="ov@example.com",
            status="pending",
            order=1,
        )
        await signer.save(db)

        base_pdf = _blank_letter_pdf()
        mock_s3 = MagicMock()
        mock_s3.object_exists.return_value = False
        mock_s3.upload_file.return_value = True
        mock_s3.get_presigned_download_url.return_value = (
            "https://s3.example.com/signed"
        )
        mock_s3.download_file.return_value = base_pdf

        today = datetime.now(UTC).strftime("%m/%d/%Y")
        with (
            patch(
                "fleetmule_core.integrations.s3.get_s3_service",
                return_value=mock_s3,
            ),
            patch(
                "fleetmule_core.services.docs.pdf.pdf_service.generate_signatures_page_pdf",
                return_value=_MINIMAL_PDF,
            ),
            patch(
                "fleetmule_core.integrations.email.get_email_service",
                return_value=MagicMock(),
            ),
        ):
            response = await client.post(
                f"/api/v1/public/sign/{agreement.uuid}/{signer.token}",
                json={
                    "signer_name": "Overlay Signer",
                    "signature_data": _SIGNATURE_B64,
                    "user_agent": "Mozilla/5.0",
                    "field_values": {
                        "sign_date": "01/01/1999",
                        "date_p1": "01/01/1999",
                    },
                },
            )

        assert response.status_code == 200
        upload_calls = mock_s3.upload_file.call_args_list
        assert upload_calls
        uploaded = upload_calls[0].kwargs.get("file_content")
        assert uploaded is not None
        text = _extract_pdf_text(uploaded)
        assert today in text
        assert "01/01/1999" not in text
        assert text.count(today) >= 2

        refreshed = await db.exec(
            select(EsignAgreement).where(EsignAgreement.id == agreement.id)
        )
        stored = dict(refreshed.one().field_values or {})
        assert stored.get("sign_date") == today
        assert stored.get("sign_date") != "01/01/1999"


class TestWeasyprintSignaturesPage:
    """Tests that the WeasyPrint renderer appends a signatures page to the signed PDF."""

    @pytest.mark.asyncio
    async def test_weasyprint_signing_calls_generate_signatures_page_pdf(
        self, client: AsyncClient, db
    ):
        """Signing a WeasyPrint template must call both generate_weasyprint_pdf
        and generate_signatures_page_pdf so the final PDF includes a signatures page."""
        test_client = Client(
            name="WeasyPrint Sig Co",
            usdot_number="9991001",
            driver_count=1,
            vehicle_count=1,
        )
        await test_client.save(db)

        template = EsignTemplate(
            client_id=test_client.id,
            name="WeasyPrint Agreement",
            content_html="<p>Driver: {{driver_name}}</p>",
            fields_definition={
                "sections": [
                    {
                        "id": "main",
                        "title": "Main",
                        "order": 1,
                        "fields": [
                            {
                                "id": "driver_name",
                                "label": "Full Name",
                                "type": "text",
                                "required": True,
                                "signer_role": "driver",
                                "order": 1,
                            },
                        ],
                    }
                ],
                "signer_roles": [
                    {"role": "driver", "label": "Driver", "order": 1},
                ],
            },
            renderer_type=RendererType.weasyprint,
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
            name="WP Signer",
            email="wp@example.com",
            status="pending",
            order=1,
        )
        await signer.save(db)

        payload = {
            "signer_name": "WP Signer",
            "signature_data": _SIGNATURE_B64,
            "user_agent": "Mozilla/5.0",
            "field_values": {"driver_name": "Jane Doe"},
        }

        pdf_mock = _mock_pdf_service_with_signed_doc()

        with (
            patch(
                "fleetmule_core.integrations.s3.get_s3_service", return_value=_mock_s3()
            ),
            patch(
                "fleetmule_core.services.docs.pdf.pdf_service",
                new=pdf_mock,
            ),
            patch(
                "fleetmule_core.integrations.email.get_email_service",
                return_value=MagicMock(),
            ),
        ):
            response = await client.post(
                f"/api/v1/public/sign/{agreement.uuid}/{signer.token}",
                json=payload,
            )

        assert response.status_code == 200
        assert response.json()["status"] == "success"

        pdf_mock.generate_weasyprint_pdf.assert_called_once()
        pdf_mock.generate_signatures_page_pdf.assert_called_once()


# ---------------------------------------------------------------------------
# Helpers for pdf_overlay signer-role-leak tests
# ---------------------------------------------------------------------------

# fields_definition whose defs intentionally LACK signer_role — the role only
# lives on overlay_config (the realistic prod-template shape).
_OVERLAY_FIELDS_DEF_NO_ROLES = {
    "sections": [
        {
            "id": "driver_section",
            "title": "Driver Info",
            "order": 1,
            "fields": [
                {
                    "id": "driver_name",
                    "label": "Driver Name",
                    "type": "text",
                    "required": True,
                    # signer_role intentionally absent — role lives on overlay_config
                    "order": 1,
                },
            ],
        },
        {
            "id": "company_section",
            "title": "Company Info",
            "order": 2,
            "fields": [
                {
                    "id": "company_rep_name",
                    "label": "Company Rep Name",
                    "type": "text",
                    "required": True,
                    # signer_role intentionally absent
                    "order": 1,
                },
            ],
        },
    ],
    "signer_roles": [
        {"role": "driver", "label": "Driver", "order": 1},
        {"role": "company_rep", "label": "Company Rep", "order": 2},
    ],
}

# overlay_config assigns the authoritative signer_role on each field placement
_OVERLAY_CONFIG_WITH_ROLES = {
    "fields": {
        "driver_name": {
            "page": 0,
            "x": 100,
            "y": 200,
            "width": 200,
            "height": 20,
            "signer_role": "driver",
        },
        "company_rep_name": {
            "page": 0,
            "x": 100,
            "y": 300,
            "width": 200,
            "height": 20,
            "signer_role": "company_rep",
        },
    },
    "signatures": {},
    "checkboxes": {},
}


class TestPdfOverlaySignerRoleLeak:
    """Regression tests for the guided-path signer-role leak in pdf_overlay templates.

    The bug: fields_definition defs lack signer_role (role lives on overlay_config),
    so _filter_sections_for_signer returned ALL fields to ALL signers.
    """

    @pytest.mark.asyncio
    async def test_get_returns_only_driver_fields_for_driver_signer(
        self, client: AsyncClient, db
    ):
        """GET /sign for the driver signer returns ONLY driver-role fields."""
        test_client = Client(
            name="Overlay Role Leak Driver Co",
            usdot_number="9992001",
            driver_count=1,
            vehicle_count=1,
        )
        await test_client.save(db)

        template = EsignTemplate(
            client_id=test_client.id,
            name="Overlay Two-Signer Agreement",
            renderer_type=RendererType.pdf_overlay,
            s3_key="docs/overlay_two_signer.pdf",
            fields_definition=_OVERLAY_FIELDS_DEF_NO_ROLES,
            overlay_config=_OVERLAY_CONFIG_WITH_ROLES,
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

        # Driver signer (order=1 → role="driver")
        driver_signer = EsignSigner(
            agreement_id=agreement.id,
            name="John Driver",
            email="driver@example.com",
            status="pending",
            order=1,
        )
        await driver_signer.save(db)

        # Company signer (order=2 → role="company_rep")
        rep_signer = EsignSigner(
            agreement_id=agreement.id,
            name="Jane Rep",
            email="rep@example.com",
            status="pending",
            order=2,
        )
        await rep_signer.save(db)

        with patch(
            "fleetmule_core.integrations.s3.get_s3_service", return_value=_mock_s3()
        ):
            response = await client.get(
                f"/api/v1/public/sign/{agreement.uuid}/{driver_signer.token}"
            )

        assert response.status_code == 200
        data = response.json()
        assert data["signer_role"] == "driver"

        all_field_ids = [
            field["id"] for section in data["sections"] for field in section["fields"]
        ]
        # driver_name belongs to driver — must appear
        assert "driver_name" in all_field_ids
        # company_rep_name belongs to company_rep — must NOT appear
        assert "company_rep_name" not in all_field_ids

    @pytest.mark.asyncio
    async def test_get_returns_only_company_rep_fields_for_rep_signer(
        self, client: AsyncClient, db
    ):
        """GET /sign for the company_rep signer returns ONLY company-rep-role fields."""
        test_client = Client(
            name="Overlay Role Leak Rep Co",
            usdot_number="9992002",
            driver_count=1,
            vehicle_count=1,
        )
        await test_client.save(db)

        template = EsignTemplate(
            client_id=test_client.id,
            name="Overlay Two-Signer Agreement Rep",
            renderer_type=RendererType.pdf_overlay,
            s3_key="docs/overlay_two_signer_rep.pdf",
            fields_definition=_OVERLAY_FIELDS_DEF_NO_ROLES,
            overlay_config=_OVERLAY_CONFIG_WITH_ROLES,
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

        # Need driver signer (order=1) to exist so order=2 rep can be resolved
        driver_signer = EsignSigner(
            agreement_id=agreement.id,
            name="Driver Placeholder",
            email="driver2@example.com",
            status="pending",
            order=1,
        )
        await driver_signer.save(db)

        rep_signer = EsignSigner(
            agreement_id=agreement.id,
            name="Jane Rep",
            email="rep2@example.com",
            status="pending",
            order=2,
        )
        await rep_signer.save(db)

        with patch(
            "fleetmule_core.integrations.s3.get_s3_service", return_value=_mock_s3()
        ):
            response = await client.get(
                f"/api/v1/public/sign/{agreement.uuid}/{rep_signer.token}"
            )

        assert response.status_code == 200
        data = response.json()
        assert data["signer_role"] == "company_rep"

        all_field_ids = [
            field["id"] for section in data["sections"] for field in section["fields"]
        ]
        # company_rep_name belongs to company_rep — must appear
        assert "company_rep_name" in all_field_ids
        # driver_name belongs to driver — must NOT appear
        assert "driver_name" not in all_field_ids

    @pytest.mark.asyncio
    async def test_truly_roleless_field_shown_to_all_signers(
        self, client: AsyncClient, db
    ):
        """A field with no role on def AND no role in overlay_config is shown to every signer."""
        test_client = Client(
            name="Overlay Roleless Co",
            usdot_number="9992003",
            driver_count=1,
            vehicle_count=1,
        )
        await test_client.save(db)

        fields_def = {
            "sections": [
                {
                    "id": "s1",
                    "title": "Section",
                    "order": 1,
                    "fields": [
                        {
                            "id": "shared_notes",
                            "label": "Notes",
                            "type": "text",
                            "required": False,
                            # No signer_role on def
                            "order": 1,
                        },
                        {
                            "id": "driver_only",
                            "label": "Driver Only",
                            "type": "text",
                            "required": False,
                            # No signer_role on def
                            "order": 2,
                        },
                    ],
                }
            ],
            "signer_roles": [
                {"role": "driver", "label": "Driver", "order": 1},
                {"role": "company_rep", "label": "Company Rep", "order": 2},
            ],
        }
        # overlay_config assigns role only to driver_only; shared_notes has no role
        overlay_config = {
            "fields": {
                "driver_only": {
                    "page": 0,
                    "x": 50,
                    "y": 100,
                    "width": 100,
                    "height": 15,
                    "signer_role": "driver",
                },
            },
            "signatures": {},
            "checkboxes": {},
        }

        template = EsignTemplate(
            client_id=test_client.id,
            name="Roleless Field Agreement",
            renderer_type=RendererType.pdf_overlay,
            s3_key="docs/roleless.pdf",
            fields_definition=fields_def,
            overlay_config=overlay_config,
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

        driver_signer = EsignSigner(
            agreement_id=agreement.id,
            name="Driver User",
            email="driveruser@example.com",
            status="pending",
            order=1,
        )
        await driver_signer.save(db)

        rep_signer = EsignSigner(
            agreement_id=agreement.id,
            name="Rep User",
            email="repuser@example.com",
            status="pending",
            order=2,
        )
        await rep_signer.save(db)

        with patch(
            "fleetmule_core.integrations.s3.get_s3_service", return_value=_mock_s3()
        ):
            driver_resp = await client.get(
                f"/api/v1/public/sign/{agreement.uuid}/{driver_signer.token}"
            )

        assert driver_resp.status_code == 200
        driver_data = driver_resp.json()
        driver_field_ids = [
            f["id"] for sec in driver_data["sections"] for f in sec["fields"]
        ]
        # shared_notes has no role anywhere — must appear for driver
        assert "shared_notes" in driver_field_ids
        # driver_only has overlay role=driver — must appear for driver
        assert "driver_only" in driver_field_ids

        with patch(
            "fleetmule_core.integrations.s3.get_s3_service", return_value=_mock_s3()
        ):
            rep_resp = await client.get(
                f"/api/v1/public/sign/{agreement.uuid}/{rep_signer.token}"
            )

        assert rep_resp.status_code == 200
        rep_data = rep_resp.json()
        rep_field_ids = [f["id"] for sec in rep_data["sections"] for f in sec["fields"]]
        # shared_notes has no role anywhere — must appear for rep too
        assert "shared_notes" in rep_field_ids
        # driver_only has overlay role=driver — must NOT appear for rep
        assert "driver_only" not in rep_field_ids


class TestHiringChatNoticeOnApplicationSign:
    """SEC-06: signing schedules the hiring-chat notice, and what is actually
    sent to Telegram carries no applicant name, phone or email."""

    async def test_sign_posts_notice_without_applicant_pii(
        self, client: AsyncClient, db
    ):
        from unittest.mock import AsyncMock

        from fleetmule_core.models.driver import ApplicationStatus

        carrier = Client(
            name="Notice Carrier Co",
            usdot_number="9990061",
            driver_count=1,
            vehicle_count=0,
        )
        await carrier.save(db)
        driver = Driver(
            client_id=carrier.id,
            first_name="Zelda",
            last_name="Pnoticeson",
            phone="+15559876543",
            email="zelda.pnoticeson@example.com",
            application_status=ApplicationStatus.in_progress,
        )
        await driver.save(db)
        await driver.get_application(db)

        fake_settings = MagicMock()
        fake_settings.TELEGRAM_BOT_TOKEN.get_secret_value.return_value = "123:TESTTOKEN"
        fake_settings.TELEGRAM_HIRING_CHAT_ID = "-100999"
        fake_settings.FRONTEND_BASE_URL = "https://app.example.com"

        http_post = AsyncMock()
        http_instance = MagicMock()
        http_instance.post = http_post
        http_cm = MagicMock()
        http_cm.__aenter__ = AsyncMock(return_value=http_instance)
        http_cm.__aexit__ = AsyncMock(return_value=False)

        mock_pdf = MagicMock()
        mock_pdf.generate_application_pdf.return_value = b"PDFSTUB"

        with (
            patch(
                "fleetmule_core.models.driver_application.DriverApplication.get_progress",
                return_value=(100, [], []),
            ),
            patch("src.settings.settings.get_settings", return_value=fake_settings),
            patch(
                "src.api.v1.endpoints.public.httpx.AsyncClient", return_value=http_cm
            ),
            patch("fleetmule_core.integrations.email.get_email_service"),
            patch("fleetmule_core.services.docs.pdf.pdf_service", mock_pdf),
        ):
            response = await client.post(
                f"/api/v1/public/apply/{driver.application_token}/sign",
                json={"signer_name": "Zelda Pnoticeson"},
            )
        assert response.status_code == 200

        http_post.assert_awaited_once()
        url = http_post.await_args.args[0]
        body = http_post.await_args.kwargs["json"]
        assert url.endswith("/sendMessage")
        assert body["chat_id"] == "-100999"
        text = body["text"]
        assert f"Candidate #{driver.id}" in text
        assert "Notice Carrier Co" in text
        for pii in (
            "Zelda",
            "Pnoticeson",
            "5559876543",
            "zelda.pnoticeson@example.com",
        ):
            assert pii not in text
        assert "Phone:" not in text and "Email:" not in text
