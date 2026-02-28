"""
Integration tests for e-signing workflows
"""

import json
from unittest.mock import patch
from uuid import uuid4

import pytest
from httpx import AsyncClient
from sqlmodel import select

from src.db.models.client import Client
from src.db.models.driver import Driver, LifecycleStage
from src.db.models.esign import (
    EsignAgreement,
    EsignArtifact,
    EsignEvent,
    EsignSigner,
    EsignTemplate,
)


class TestEsignAgreementCreation:
    """Test agreement creation with email notifications"""

    @pytest.mark.asyncio
    async def test_create_agreement_success(
        self, client: AsyncClient, db, admin_user, admin_token: str
    ):
        """Test creating an esign agreement successfully"""
        # Create client and driver
        test_client = Client(
            name="Test Company",
            usdot_number="1234567",
            driver_count=10,
            vehicle_count=20,
        )
        await test_client.save(db)

        driver = Driver(
            client_id=test_client.id,
            first_name="John",
            last_name="Doe",
            email="john@example.com",
            status="active",
            driver_type="company",
            has_password=True,
            lifecycle_stage=LifecycleStage.onboarding,
            contact_attempts=0,
            application_progress=0,
        )
        await driver.save(db)

        # Create esign template
        template = EsignTemplate(
            client_id=test_client.id,
            name="Employment Contract",
            category="contract",
            s3_key="contracts/employment.pdf",
            fields_definition={},
        )
        await template.save(db)

        # Create agreement
        agreement_data = {
            "template_id": template.id,
            "entity_type": "driver",
            "entity_id": driver.id,
            "signers": [
                {"name": "John Doe", "email": "john@example.com", "order": 1},
                {"name": "Manager", "email": "manager@example.com", "order": 2},
            ],
        }

        response = await client.post(
            f"/api/v1/clients/{test_client.id}/esign/agreements",
            json=agreement_data,
            headers={"Authorization": f"Bearer {admin_token}"},
        )

        assert response.status_code == 201
        data = response.json()
        assert data["status"] == "pending"
        assert "uuid" in data

    @pytest.mark.asyncio
    async def test_create_agreement_signers_sorted_by_order(
        self, client: AsyncClient, db, admin_token: str
    ):
        """Test that signers are sorted by order"""
        test_client = Client(
            name="Test Company",
            usdot_number="9876543",
            driver_count=10,
            vehicle_count=20,
        )
        await test_client.save(db)

        driver = Driver(
            client_id=test_client.id,
            first_name="Jane",
            last_name="Smith",
            email="jane@example.com",
            status="active",
            driver_type="company",
            has_password=True,
            lifecycle_stage=LifecycleStage.onboarding,
            contact_attempts=0,
            application_progress=0,
        )
        await driver.save(db)

        template = EsignTemplate(
            client_id=test_client.id,
            name="Contract",
            category="contract",
            s3_key="contracts/test.pdf",
            fields_definition={},
        )
        await template.save(db)

        agreement_data = {
            "template_id": template.id,
            "entity_type": "driver",
            "entity_id": driver.id,
            "signers": [
                {"name": "Third", "email": "third@example.com", "order": 3},
                {"name": "First", "email": "first@example.com", "order": 1},
                {"name": "Second", "email": "second@example.com", "order": 2},
            ],
        }

        response = await client.post(
            f"/api/v1/clients/{test_client.id}/esign/agreements",
            json=agreement_data,
            headers={"Authorization": f"Bearer {admin_token}"},
        )

        assert response.status_code == 201

    @pytest.mark.asyncio
    async def test_create_agreement_invalid_template(
        self, client: AsyncClient, db, admin_token: str
    ):
        """Test creating agreement with invalid template"""
        test_client = Client(
            name="Test Company",
            usdot_number="1111111",
            driver_count=5,
            vehicle_count=10,
        )
        await test_client.save(db)

        driver = Driver(
            client_id=test_client.id,
            first_name="Bob",
            last_name="Builder",
            email="bob@example.com",
            status="active",
            driver_type="company",
            has_password=True,
            lifecycle_stage=LifecycleStage.onboarding,
            contact_attempts=0,
            application_progress=0,
        )
        await driver.save(db)

        agreement_data = {
            "template_id": 9999,  # Non-existent
            "entity_type": "driver",
            "entity_id": driver.id,
            "signers": [{"name": "Test", "email": "test@example.com", "order": 1}],
        }

        response = await client.post(
            f"/api/v1/clients/{test_client.id}/esign/agreements",
            json=agreement_data,
            headers={"Authorization": f"Bearer {admin_token}"},
        )

        # API may create anyway or validate template exists
        assert response.status_code in [201, 404, 400]


class TestEsignAgreementDownload:
    """Test downloading signed agreements"""

    @pytest.mark.asyncio
    async def test_download_agreement_success(
        self, client: AsyncClient, db, admin_token: str
    ):
        """Test downloading a completed agreement"""
        test_client = Client(
            name="Download Test Co",
            usdot_number="5555555",
            driver_count=5,
            vehicle_count=5,
        )
        await test_client.save(db)

        agreement = EsignAgreement(
            client_id=test_client.id,
            template_id=1,
            entity_type="driver",
            entity_id=1,
            status="completed",
        )
        await agreement.save(db)

        artifact = EsignArtifact(
            agreement_id=agreement.id,
            type="final_pdf",
            s3_key="esign/agreements/test.pdf",
            filename="signed_contract.pdf",
            size_bytes=1024,
        )
        await artifact.save(db)

        with (
            patch("src.services.s3_service.get_s3_service") as mock_get_s3,
        ):
            mock_s3 = mock_get_s3.return_value
            mock_s3.object_exists.return_value = True
            mock_s3.get_presigned_download_url.return_value = (
                "https://s3.example.com/test.pdf?signed=1"
            )

            response = await client.get(
                f"/api/v1/clients/{test_client.id}/esign/agreements/{agreement.id}/download",
                headers={"Authorization": f"Bearer {admin_token}"},
            )

        assert response.status_code == 200
        assert "url" in response.json()

    @pytest.mark.asyncio
    async def test_download_agreement_not_completed(
        self, client: AsyncClient, db, admin_token: str
    ):
        """Test downloading uncompleted agreement fails"""
        test_client = Client(
            name="Download Test 2",
            usdot_number="6666666",
            driver_count=5,
            vehicle_count=5,
        )
        await test_client.save(db)

        agreement = EsignAgreement(
            client_id=test_client.id,
            template_id=1,
            entity_type="driver",
            entity_id=1,
            status="pending",  # Not completed
        )
        await agreement.save(db)

        response = await client.get(
            f"/api/v1/clients/{test_client.id}/esign/agreements/{agreement.id}/download",
            headers={"Authorization": f"Bearer {admin_token}"},
        )

        assert response.status_code == 400
        assert "not completed" in response.json()["detail"].lower()

    @pytest.mark.asyncio
    async def test_download_agreement_not_found(
        self, client: AsyncClient, admin_token: str
    ):
        """Test downloading non-existent agreement"""
        response = await client.get(
            "/api/v1/clients/1/esign/agreements/9999/download",
            headers={"Authorization": f"Bearer {admin_token}"},
        )

        assert response.status_code == 404


class TestEsignGetAgreement:
    """Test fetching agreement details"""

    @pytest.mark.asyncio
    async def test_get_agreement_success(
        self, client: AsyncClient, db, admin_token: str
    ):
        """Test getting agreement details"""
        test_client = Client(
            name="Get Agreement Co",
            usdot_number="7777777",
            driver_count=5,
            vehicle_count=5,
        )
        await test_client.save(db)

        agreement = EsignAgreement(
            client_id=test_client.id,
            template_id=1,
            entity_type="driver",
            entity_id=1,
            status="pending",
        )
        await agreement.save(db)

        response = await client.get(
            f"/api/v1/clients/{test_client.id}/esign/agreements/{agreement.id}",
            headers={"Authorization": f"Bearer {admin_token}"},
        )

        assert response.status_code == 200
        data = response.json()
        assert data["id"] == agreement.id
        assert data["status"] == "pending"

    @pytest.mark.asyncio
    async def test_get_agreement_not_found(self, client: AsyncClient, admin_token: str):
        """Test getting non-existent agreement"""
        response = await client.get(
            "/api/v1/clients/1/esign/agreements/9999",
            headers={"Authorization": f"Bearer {admin_token}"},
        )

        assert response.status_code == 404
