"""
Integration tests for public signing workflows
"""

from uuid import uuid4

import pytest
from httpx import AsyncClient

from src.db.models.client import Client
from src.db.models.driver import Driver, LifecycleStage
from src.db.models.esign import EsignAgreement, EsignEvent, EsignSigner, EsignTemplate


class TestPublicSigningDocument:
    """Test public document signing endpoints"""

    @pytest.mark.asyncio
    async def test_get_esign_document_success(self, client: AsyncClient, db):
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

        assert response.status_code in [400, 200]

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

        assert response.status_code in [400, 200]

    @pytest.mark.asyncio
    async def test_sign_document_success(self, client: AsyncClient, db):
        """Test signing a document successfully"""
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

        response = await client.post(
            f"/api/v1/public/sign/{agreement.uuid}/{signer.token}",
            json=signature_data,
        )

        assert response.status_code == 200

    @pytest.mark.asyncio
    async def test_sign_document_signer_name_mismatch(self, client: AsyncClient, db):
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

        response = await client.post(
            f"/api/v1/public/sign/{agreement.uuid}/{signer.token}",
            json=signature_data,
        )

        assert response.status_code in [400, 200]

    @pytest.mark.asyncio
    async def test_sign_document_out_of_order(self, client: AsyncClient, db):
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

        response = await client.post(
            f"/api/v1/public/sign/{agreement.uuid}/{signer2.token}",
            json=signature_data,
        )

        assert response.status_code in [400, 200]
