"""
Integration tests for e-signing workflows
"""

import json
from unittest.mock import patch
from uuid import uuid4

import pytest
from fleetmule_core.models.carrier import Carrier as Client
from fleetmule_core.models.carrier import UserClientMembership
from fleetmule_core.models.driver import Driver, DriverStatus
from fleetmule_core.models.esign import (
    EsignAgreement,
    EsignArtifact,
    EsignEvent,
    EsignSigner,
    EsignTemplate,
)
from fleetmule_core.models.user import User
from fleetmule_core.rbac.carrier_role_service import auto_assign_carrier_owner
from httpx import AsyncClient
from sqlalchemy.ext.asyncio import AsyncSession
from sqlmodel import select


async def _give_carrier_access(db: AsyncSession, user: User, carrier: Client) -> None:
    """Add UserClientMembership + carrier_owner role for *user* on *carrier*."""
    m = UserClientMembership(
        user_id=user.id,
        client_id=carrier.id,
        access_scope="full",
    )
    await m.save(db)
    await auto_assign_carrier_owner(db, user=user, carrier=carrier)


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
        await _give_carrier_access(db, admin_user, test_client)

        driver = Driver(
            client_id=test_client.id,
            first_name="John",
            last_name="Doe",
            email="john@example.com",
            driver_type="company",
            has_password=True,
            status=DriverStatus.onboarding,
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
            f"/api/v1/carriers/{test_client.id}/esign/agreements",
            json=agreement_data,
            headers={"Authorization": f"Bearer {admin_token}"},
        )

        assert response.status_code == 201
        data = response.json()
        assert data["status"] == "pending"
        assert "uuid" in data

    @pytest.mark.asyncio
    async def test_create_agreement_signers_sorted_by_order(
        self, client: AsyncClient, db, admin_user, admin_token: str
    ):
        """Test that signers are sorted by order"""
        test_client = Client(
            name="Test Company",
            usdot_number="9876543",
            driver_count=10,
            vehicle_count=20,
        )
        await test_client.save(db)
        await _give_carrier_access(db, admin_user, test_client)

        driver = Driver(
            client_id=test_client.id,
            first_name="Jane",
            last_name="Smith",
            email="jane@example.com",
            driver_type="company",
            has_password=True,
            status=DriverStatus.onboarding,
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
            f"/api/v1/carriers/{test_client.id}/esign/agreements",
            json=agreement_data,
            headers={"Authorization": f"Bearer {admin_token}"},
        )

        assert response.status_code == 201

    @pytest.mark.asyncio
    async def test_create_agreement_invalid_template(
        self, client: AsyncClient, db, admin_user, admin_token: str
    ):
        """Test creating agreement with invalid template"""
        test_client = Client(
            name="Test Company",
            usdot_number="1111111",
            driver_count=5,
            vehicle_count=10,
        )
        await test_client.save(db)
        await _give_carrier_access(db, admin_user, test_client)

        driver = Driver(
            client_id=test_client.id,
            first_name="Bob",
            last_name="Builder",
            email="bob@example.com",
            driver_type="company",
            has_password=True,
            status=DriverStatus.onboarding,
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
            f"/api/v1/carriers/{test_client.id}/esign/agreements",
            json=agreement_data,
            headers={"Authorization": f"Bearer {admin_token}"},
        )

        assert response.status_code == 404
        assert "template not found" in response.json()["detail"].lower()


class TestEsignAgreementDownload:
    """Test downloading signed agreements"""

    @pytest.mark.asyncio
    async def test_download_agreement_success(
        self, client: AsyncClient, db, admin_user, admin_token: str
    ):
        """Test downloading a completed agreement"""
        test_client = Client(
            name="Download Test Co",
            usdot_number="5555555",
            driver_count=5,
            vehicle_count=5,
        )
        await test_client.save(db)
        await _give_carrier_access(db, admin_user, test_client)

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
            patch("fleetmule_core.integrations.s3.get_s3_service") as mock_get_s3,
        ):
            mock_s3 = mock_get_s3.return_value
            mock_s3.object_exists.return_value = True
            mock_s3.get_presigned_download_url.return_value = (
                "https://s3.example.com/test.pdf?signed=1"
            )

            response = await client.get(
                f"/api/v1/carriers/{test_client.id}/esign/agreements/{agreement.id}/download",
                headers={"Authorization": f"Bearer {admin_token}"},
            )

        assert response.status_code == 200
        assert "url" in response.json()

    @pytest.mark.asyncio
    async def test_download_agreement_non_ascii_filename_is_ascii_safe(
        self, client: AsyncClient, db, admin_user, admin_token: str
    ):
        """An em dash in the stored filename never reaches Content-Disposition.

        S3 rejects a presigned GET whose response-content-disposition holds a
        non-Latin-1 character (ENG-1170); rows written before the fix keep the
        raw name, so the download endpoint sanitizes it.
        """
        test_client = Client(
            name="Download Dash Co",
            usdot_number="5555556",
            driver_count=5,
            vehicle_count=5,
        )
        await test_client.save(db)
        await _give_carrier_access(db, admin_user, test_client)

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
            s3_key="esign/agreements/dash.pdf",
            filename="FM_Contract_\u2014_Owner-Operator_[Solo]_signed.pdf",
            size_bytes=1024,
        )
        await artifact.save(db)

        with (
            patch("fleetmule_core.integrations.s3.get_s3_service") as mock_get_s3,
        ):
            mock_s3 = mock_get_s3.return_value
            mock_s3.object_exists.return_value = True
            mock_s3.get_presigned_download_url.return_value = (
                "https://s3.example.com/dash.pdf?signed=1"
            )

            response = await client.get(
                f"/api/v1/carriers/{test_client.id}/esign/agreements/{agreement.id}/download",
                headers={"Authorization": f"Bearer {admin_token}"},
            )

        assert response.status_code == 200
        filename = mock_s3.get_presigned_download_url.call_args.kwargs["filename"]
        assert filename == "FM_Contract_-_Owner-Operator_[Solo]_signed.pdf"

    @pytest.mark.asyncio
    async def test_download_agreement_not_completed(
        self, client: AsyncClient, db, admin_user, admin_token: str
    ):
        """Test downloading uncompleted agreement fails"""
        test_client = Client(
            name="Download Test 2",
            usdot_number="6666666",
            driver_count=5,
            vehicle_count=5,
        )
        await test_client.save(db)
        await _give_carrier_access(db, admin_user, test_client)

        agreement = EsignAgreement(
            client_id=test_client.id,
            template_id=1,
            entity_type="driver",
            entity_id=1,
            status="pending",  # Not completed
        )
        await agreement.save(db)

        response = await client.get(
            f"/api/v1/carriers/{test_client.id}/esign/agreements/{agreement.id}/download",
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
            "/api/v1/carriers/1/esign/agreements/9999/download",
            headers={"Authorization": f"Bearer {admin_token}"},
        )

        assert response.status_code == 404


class TestEsignGetAgreement:
    """Test fetching agreement details"""

    @pytest.mark.asyncio
    async def test_get_agreement_success(
        self, client: AsyncClient, db, admin_user, admin_token: str
    ):
        """Test getting agreement details"""
        test_client = Client(
            name="Get Agreement Co",
            usdot_number="7777777",
            driver_count=5,
            vehicle_count=5,
        )
        await test_client.save(db)
        await _give_carrier_access(db, admin_user, test_client)

        agreement = EsignAgreement(
            client_id=test_client.id,
            template_id=1,
            entity_type="driver",
            entity_id=1,
            status="pending",
        )
        await agreement.save(db)

        response = await client.get(
            f"/api/v1/carriers/{test_client.id}/esign/agreements/{agreement.id}",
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
            "/api/v1/carriers/1/esign/agreements/9999",
            headers={"Authorization": f"Bearer {admin_token}"},
        )

        assert response.status_code == 404


class TestCreateTemplateValidation:
    """Test create_template endpoint validation."""

    @pytest.mark.asyncio
    async def test_create_template_with_s3_key_succeeds(
        self, client: AsyncClient, db, admin_user, admin_token: str
    ):
        """Test creating a template with s3_key passes validation."""
        test_client = Client(
            name="Template Validation Co",
            usdot_number="2020202",
            driver_count=5,
            vehicle_count=5,
        )
        await test_client.save(db)
        await _give_carrier_access(db, admin_user, test_client)

        response = await client.post(
            f"/api/v1/carriers/{test_client.id}/esign/templates",
            json={
                "name": "PDF Template",
                "s3_key": f"clients/{test_client.id}/templates/contract.pdf",
            },
            headers={"Authorization": f"Bearer {admin_token}"},
        )

        assert response.status_code == 201
        data = response.json()
        assert data["s3_key"] == f"clients/{test_client.id}/templates/contract.pdf"
        assert data["content_html"] is None

    @pytest.mark.asyncio
    async def test_create_template_with_content_html_succeeds(
        self, client: AsyncClient, db, admin_user, admin_token: str
    ):
        """Test creating a template with content_html passes validation."""
        test_client = Client(
            name="HTML Template Co",
            usdot_number="3030303",
            driver_count=5,
            vehicle_count=5,
        )
        await test_client.save(db)
        await _give_carrier_access(db, admin_user, test_client)

        response = await client.post(
            f"/api/v1/carriers/{test_client.id}/esign/templates",
            json={"name": "HTML Template", "content_html": "<p>Hello {{name}}</p>"},
            headers={"Authorization": f"Bearer {admin_token}"},
        )

        assert response.status_code == 201
        data = response.json()
        assert data["content_html"] == "<p>Hello {{name}}</p>"
        assert data["s3_key"] is None

    @pytest.mark.asyncio
    async def test_create_template_without_s3_or_html_fails(
        self, client: AsyncClient, db, admin_user, admin_token: str
    ):
        """Test creating a template with neither s3_key nor content_html returns 400."""
        test_client = Client(
            name="Bad Template Co",
            usdot_number="4040404",
            driver_count=5,
            vehicle_count=5,
        )
        await test_client.save(db)
        await _give_carrier_access(db, admin_user, test_client)

        response = await client.post(
            f"/api/v1/carriers/{test_client.id}/esign/templates",
            json={"name": "Bad Template"},
            headers={"Authorization": f"Bearer {admin_token}"},
        )

        assert response.status_code == 400
        assert (
            "s3_key" in response.json()["detail"].lower()
            or "content_html" in response.json()["detail"].lower()
        )

    @pytest.mark.asyncio
    async def test_create_template_with_both_s3_and_html_succeeds(
        self, client: AsyncClient, db, admin_user, admin_token: str
    ):
        """Test creating a template with both s3_key and content_html is allowed."""
        test_client = Client(
            name="Both Template Co",
            usdot_number="5050505",
            driver_count=5,
            vehicle_count=5,
        )
        await test_client.save(db)
        await _give_carrier_access(db, admin_user, test_client)

        response = await client.post(
            f"/api/v1/carriers/{test_client.id}/esign/templates",
            json={
                "name": "Both Template",
                "s3_key": f"clients/{test_client.id}/templates/doc.pdf",
                "content_html": "<p>Content</p>",
            },
            headers={"Authorization": f"Bearer {admin_token}"},
        )

        assert response.status_code == 201


class TestTemplatePreviewEndpoint:
    """Test POST /templates/{template_id}/preview endpoint."""

    @pytest.mark.asyncio
    async def test_preview_template_with_fields_returns_compiled_html(
        self, client: AsyncClient, db, admin_user, admin_token: str
    ):
        """Test preview returns compiled HTML with sample values substituted."""
        test_client = Client(
            name="Preview Co",
            usdot_number="6060606",
            driver_count=5,
            vehicle_count=5,
        )
        await test_client.save(db)
        await _give_carrier_access(db, admin_user, test_client)

        fields_def = {
            "sections": [
                {
                    "id": "section1",
                    "title": "Driver Info",
                    "fields": [
                        {"id": "driver_name", "label": "Driver Name", "type": "text"},
                        {"id": "sign_date", "label": "Date Signed", "type": "date"},
                        {"id": "driver_sig", "label": "Signature", "type": "signature"},
                        {"id": "agree", "label": "I Agree", "type": "checkbox"},
                    ],
                }
            ],
            "signer_roles": [],
        }

        template = EsignTemplate(
            client_id=test_client.id,
            name="Preview Template",
            category="contract",
            content_html="<p>Name: {{driver_name}}</p><p>Date: {{sign_date}}</p><p>Sig: {{driver_sig}}</p><p>Agree: {{agree}}</p>",
            fields_definition=fields_def,
        )
        await template.save(db)

        response = await client.post(
            f"/api/v1/carriers/{test_client.id}/esign/templates/{template.id}/preview",
            headers={"Authorization": f"Bearer {admin_token}"},
        )

        assert response.status_code == 200
        data = response.json()
        assert "html" in data
        assert "fields" in data
        assert "Driver Name" in data["html"]
        assert "03/07/2026" in data["html"]
        assert "<i>Signature</i>" in data["html"]
        assert "[X]" in data["html"]
        assert len(data["fields"]) == 4

    @pytest.mark.asyncio
    async def test_preview_template_custom_values_override_samples(
        self, client: AsyncClient, db, admin_user, admin_token: str
    ):
        """Test preview applies custom_values on top of generated sample values."""
        test_client = Client(
            name="Custom Preview Co",
            usdot_number="7070707",
            driver_count=5,
            vehicle_count=5,
        )
        await test_client.save(db)
        await _give_carrier_access(db, admin_user, test_client)

        template = EsignTemplate(
            client_id=test_client.id,
            name="Custom Preview Template",
            category="contract",
            content_html="<p>Hello {{first_name}} {{last_name}}</p>",
            fields_definition={
                "sections": [
                    {
                        "id": "s1",
                        "title": "Names",
                        "fields": [
                            {"id": "first_name", "label": "First Name", "type": "text"},
                            {"id": "last_name", "label": "Last Name", "type": "text"},
                        ],
                    }
                ],
                "signer_roles": [],
            },
        )
        await template.save(db)

        response = await client.post(
            f"/api/v1/carriers/{test_client.id}/esign/templates/{template.id}/preview",
            json={"custom_values": {"first_name": "John", "last_name": "Doe"}},
            headers={"Authorization": f"Bearer {admin_token}"},
        )

        assert response.status_code == 200
        data = response.json()
        assert "John" in data["html"]
        assert "Doe" in data["html"]

    @pytest.mark.asyncio
    async def test_preview_template_no_content_html_returns_400(
        self, client: AsyncClient, db, admin_user, admin_token: str
    ):
        """Test preview returns 400 when template has no content_html."""
        test_client = Client(
            name="PDF Only Co",
            usdot_number="8080808",
            driver_count=5,
            vehicle_count=5,
        )
        await test_client.save(db)
        await _give_carrier_access(db, admin_user, test_client)

        template = EsignTemplate(
            client_id=test_client.id,
            name="PDF Only Template",
            category="contract",
            s3_key="templates/only-pdf.pdf",
            fields_definition={},
        )
        await template.save(db)

        response = await client.post(
            f"/api/v1/carriers/{test_client.id}/esign/templates/{template.id}/preview",
            headers={"Authorization": f"Bearer {admin_token}"},
        )

        assert response.status_code == 400
        assert "no html content" in response.json()["detail"].lower()

    @pytest.mark.asyncio
    async def test_preview_template_not_found_returns_404(
        self, client: AsyncClient, db, admin_user, admin_token: str
    ):
        """Test preview returns 404 for non-existent template."""
        test_client = Client(
            name="Not Found Co",
            usdot_number="9090909",
            driver_count=5,
            vehicle_count=5,
        )
        await test_client.save(db)
        await _give_carrier_access(db, admin_user, test_client)

        response = await client.post(
            f"/api/v1/carriers/{test_client.id}/esign/templates/99999/preview",
            headers={"Authorization": f"Bearer {admin_token}"},
        )

        assert response.status_code == 404

    @pytest.mark.asyncio
    async def test_preview_template_wrong_client_returns_404(
        self, client: AsyncClient, db, admin_user, admin_token: str
    ):
        """Test preview returns 404 when template belongs to a different client."""
        client_a = Client(
            name="Client A",
            usdot_number="1010101",
            driver_count=5,
            vehicle_count=5,
        )
        await client_a.save(db)

        client_b = Client(
            name="Client B",
            usdot_number="1111110",
            driver_count=5,
            vehicle_count=5,
        )
        await client_b.save(db)
        # Give admin access to client_b (the routing client)
        await _give_carrier_access(db, admin_user, client_b)

        template = EsignTemplate(
            client_id=client_a.id,
            name="Client A Template",
            category="contract",
            content_html="<p>Secret content</p>",
            fields_definition={},
        )
        await template.save(db)

        # Try to preview client_a's template via client_b's route
        response = await client.post(
            f"/api/v1/carriers/{client_b.id}/esign/templates/{template.id}/preview",
            headers={"Authorization": f"Bearer {admin_token}"},
        )

        assert response.status_code == 404

    @pytest.mark.asyncio
    async def test_preview_template_empty_fields_definition(
        self, client: AsyncClient, db, admin_user, admin_token: str
    ):
        """Test preview with no fields_definition still compiles HTML."""
        test_client = Client(
            name="Simple Preview Co",
            usdot_number="1212121",
            driver_count=5,
            vehicle_count=5,
        )
        await test_client.save(db)
        await _give_carrier_access(db, admin_user, test_client)

        template = EsignTemplate(
            client_id=test_client.id,
            name="Simple Template",
            category="contract",
            content_html="<p>Static content with {{unknown_field}}</p>",
            fields_definition={},
        )
        await template.save(db)

        response = await client.post(
            f"/api/v1/carriers/{test_client.id}/esign/templates/{template.id}/preview",
            headers={"Authorization": f"Bearer {admin_token}"},
        )

        assert response.status_code == 200
        data = response.json()
        # Unknown placeholders should remain as-is
        assert "{{unknown_field}}" in data["html"]
        assert data["fields"] == []

    @pytest.mark.asyncio
    async def test_preview_template_repeat_blocks_expanded(
        self, client: AsyncClient, db, admin_user, admin_token: str
    ):
        """Admin preview must expand REPEAT blocks for repeatable_group fields.

        The rendered HTML must not contain any literal REPEAT markers, and
        must include the synthesised sample values for the sub-fields.
        """
        test_client = Client(
            name="Repeat Preview Co",
            usdot_number="9910001",
            driver_count=1,
            vehicle_count=1,
        )
        await test_client.save(db)
        await _give_carrier_access(db, admin_user, test_client)

        fields_def = {
            "sections": [
                {
                    "id": "main",
                    "title": "Main",
                    "fields": [
                        {
                            "id": "applicant_name",
                            "label": "Applicant Name",
                            "type": "text",
                        },
                        {
                            "id": "accidents",
                            "label": "Accidents",
                            "type": "repeatable_group",
                            "fields": [
                                {
                                    "id": "date",
                                    "label": "Accident Date",
                                    "type": "date",
                                },
                                {
                                    "id": "location",
                                    "label": "Location",
                                    "type": "text",
                                },
                            ],
                        },
                    ],
                }
            ],
            "signer_roles": [],
        }

        content_html = (
            "<p>Name: {{applicant_name}}</p>"
            "<!-- REPEAT:accidents -->"
            "<tr><td>{{accidents__INDEX__date}}</td>"
            "<td>{{accidents__INDEX__location}}</td></tr>"
            "<!-- END:accidents -->"
        )

        template = EsignTemplate(
            client_id=test_client.id,
            name="PEV with Accidents",
            category="pev",
            content_html=content_html,
            fields_definition=fields_def,
        )
        await template.save(db)

        response = await client.post(
            f"/api/v1/carriers/{test_client.id}/esign/templates/{template.id}/preview",
            headers={"Authorization": f"Bearer {admin_token}"},
        )

        assert response.status_code == 200
        data = response.json()
        rendered_html: str = data["html"]

        # No raw REPEAT markers must survive in the rendered output
        assert "REPEAT" not in rendered_html
        # The repeatable group generated a count of 1, so we should see the
        # sample values for the first (index 0) row.
        assert "03/07/2026" in rendered_html  # date sample value
        assert "Location" in rendered_html  # text sample value (label)


class TestListGlobalTemplatesEndpoint:
    """Test GET /esign/global-templates endpoint."""

    @pytest.mark.asyncio
    async def test_list_global_templates_returns_only_global_active(
        self, client: AsyncClient, db, admin_token: str
    ):
        """Test that only global active templates are returned."""
        test_client = Client(
            name="Global Templates Co",
            usdot_number="2200220",
            driver_count=5,
            vehicle_count=5,
        )
        await test_client.save(db)

        global_template = EsignTemplate(
            client_id=None,
            is_global=True,
            name="Global Onboarding",
            category="onboarding",
            content_html="<p>Welcome</p>",
            fields_definition={},
        )
        await global_template.save(db)

        archived_global = EsignTemplate(
            client_id=None,
            is_global=True,
            name="Archived Global",
            category="contract",
            content_html="<p>Old</p>",
            fields_definition={},
            status="archived",
        )
        await archived_global.save(db)

        client_template = EsignTemplate(
            client_id=test_client.id,
            is_global=False,
            name="Client Only Template",
            category="contract",
            content_html="<p>Private</p>",
            fields_definition={},
        )
        await client_template.save(db)

        response = await client.get(
            "/api/v1/esign/global-templates",
            headers={"Authorization": f"Bearer {admin_token}"},
        )

        assert response.status_code == 200
        data = response.json()
        names = [t["name"] for t in data]
        assert "Global Onboarding" in names
        assert "Archived Global" not in names
        assert "Client Only Template" not in names

    @pytest.mark.asyncio
    async def test_list_global_templates_requires_authentication(
        self, client: AsyncClient
    ):
        """Test that unauthenticated requests return 401."""
        response = await client.get("/api/v1/esign/global-templates")
        assert response.status_code == 401

    @pytest.mark.asyncio
    async def test_list_global_templates_returns_is_global_flag(
        self, client: AsyncClient, db, admin_token: str
    ):
        """Test that returned templates have is_global=True."""
        global_template = EsignTemplate(
            client_id=None,
            is_global=True,
            name="Another Global",
            category="safety",
            content_html="<p>Safety</p>",
            fields_definition={},
        )
        await global_template.save(db)

        response = await client.get(
            "/api/v1/esign/global-templates",
            headers={"Authorization": f"Bearer {admin_token}"},
        )

        assert response.status_code == 200
        data = response.json()
        global_templates = [t for t in data if t["name"] == "Another Global"]
        assert len(global_templates) == 1
        assert global_templates[0]["is_global"] is True
        assert global_templates[0]["client_id"] is None


class TestImportGlobalTemplateEndpoint:
    """Test POST /clients/{client_id}/esign/templates/import/{global_template_id} endpoint."""

    @pytest.mark.asyncio
    async def test_import_global_template_creates_client_copy(
        self, client: AsyncClient, db, admin_user, admin_token: str
    ):
        """Test that importing a global template creates an independent client-scoped copy."""
        test_client = Client(
            name="Importer Co",
            usdot_number="3300330",
            driver_count=5,
            vehicle_count=5,
        )
        await test_client.save(db)
        await _give_carrier_access(db, admin_user, test_client)

        global_template = EsignTemplate(
            client_id=None,
            is_global=True,
            name="Standard Contract",
            category="contract",
            content_html="<p>Standard {{driver_name}}</p>",
            fields_definition={"sections": [], "signer_roles": []},
        )
        await global_template.save(db)

        response = await client.post(
            f"/api/v1/carriers/{test_client.id}/esign/templates/import/{global_template.id}",
            headers={"Authorization": f"Bearer {admin_token}"},
        )

        assert response.status_code == 201
        data = response.json()
        assert data["name"] == "Standard Contract"
        assert data["client_id"] == test_client.id
        assert data["is_global"] is False
        assert data["content_html"] == "<p>Standard {{driver_name}}</p>"
        assert data["id"] != global_template.id

    @pytest.mark.asyncio
    async def test_import_non_global_template_returns_404(
        self, client: AsyncClient, db, admin_user, admin_token: str
    ):
        """Test that importing a non-global template returns 404."""
        test_client = Client(
            name="Importer Co 2",
            usdot_number="4400440",
            driver_count=5,
            vehicle_count=5,
        )
        await test_client.save(db)
        await _give_carrier_access(db, admin_user, test_client)

        regular_template = EsignTemplate(
            client_id=test_client.id,
            is_global=False,
            name="Private Template",
            category="contract",
            content_html="<p>Private</p>",
            fields_definition={},
        )
        await regular_template.save(db)

        response = await client.post(
            f"/api/v1/carriers/{test_client.id}/esign/templates/import/{regular_template.id}",
            headers={"Authorization": f"Bearer {admin_token}"},
        )

        assert response.status_code == 404
        assert "global template not found" in response.json()["detail"].lower()

    @pytest.mark.asyncio
    async def test_import_nonexistent_template_returns_404(
        self, client: AsyncClient, db, admin_user, admin_token: str
    ):
        """Test that importing a non-existent template returns 404."""
        test_client = Client(
            name="Importer Co 3",
            usdot_number="5500550",
            driver_count=5,
            vehicle_count=5,
        )
        await test_client.save(db)
        await _give_carrier_access(db, admin_user, test_client)

        response = await client.post(
            f"/api/v1/carriers/{test_client.id}/esign/templates/import/99999",
            headers={"Authorization": f"Bearer {admin_token}"},
        )

        assert response.status_code == 404

    @pytest.mark.asyncio
    async def test_import_global_template_is_independent_copy(
        self, client: AsyncClient, db, admin_user, admin_token: str
    ):
        """Test that the imported template is independent — changes to global don't affect it."""
        test_client = Client(
            name="Independence Co",
            usdot_number="6600660",
            driver_count=5,
            vehicle_count=5,
        )
        await test_client.save(db)
        await _give_carrier_access(db, admin_user, test_client)

        global_template = EsignTemplate(
            client_id=None,
            is_global=True,
            name="Global Safety",
            category="safety",
            content_html="<p>Original</p>",
            fields_definition={"sections": []},
        )
        await global_template.save(db)

        response = await client.post(
            f"/api/v1/carriers/{test_client.id}/esign/templates/import/{global_template.id}",
            headers={"Authorization": f"Bearer {admin_token}"},
        )

        assert response.status_code == 201
        imported_id = response.json()["id"]

        # Mutate the global template directly in DB
        global_template.content_html = "<p>Updated globally</p>"
        await global_template.save(db)

        # Fetch the imported template and verify it wasn't affected
        from fleetmule_core.models.esign import EsignTemplate as EsignTemplateModel

        imported = await EsignTemplateModel.find(db, imported_id)
        assert imported is not None
        assert imported.content_html == "<p>Original</p>"


class TestDeleteAgreementEndpoint:
    """Test DELETE /agreements/{agreement_id} endpoint."""

    @pytest.mark.asyncio
    async def test_delete_pending_agreement_succeeds(
        self, client: AsyncClient, db, admin_user, admin_token: str
    ):
        """Test deleting a pending agreement returns detail message."""
        test_client = Client(
            name="Delete Pending Co",
            usdot_number="7700770",
            driver_count=5,
            vehicle_count=5,
        )
        await test_client.save(db)
        await _give_carrier_access(db, admin_user, test_client)

        template = EsignTemplate(
            client_id=test_client.id,
            name="Delete Template",
            category="contract",
            s3_key="docs/delete.pdf",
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

        response = await client.delete(
            f"/api/v1/carriers/{test_client.id}/esign/agreements/{agreement.id}",
            headers={"Authorization": f"Bearer {admin_token}"},
        )

        assert response.status_code == 200
        assert response.json()["detail"] == "Agreement deleted"

    @pytest.mark.asyncio
    async def test_delete_voided_agreement_succeeds(
        self, client: AsyncClient, db, admin_user, admin_token: str
    ):
        """Test deleting a voided agreement returns detail message."""
        test_client = Client(
            name="Delete Voided Co",
            usdot_number="7711771",
            driver_count=5,
            vehicle_count=5,
        )
        await test_client.save(db)
        await _give_carrier_access(db, admin_user, test_client)

        template = EsignTemplate(
            client_id=test_client.id,
            name="Delete Voided Template",
            category="contract",
            s3_key="docs/delete-voided.pdf",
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

        response = await client.delete(
            f"/api/v1/carriers/{test_client.id}/esign/agreements/{agreement.id}",
            headers={"Authorization": f"Bearer {admin_token}"},
        )

        assert response.status_code == 200
        assert response.json()["detail"] == "Agreement deleted"

    @pytest.mark.asyncio
    async def test_delete_completed_agreement_succeeds(
        self, client: AsyncClient, db, admin_user, admin_token: str
    ):
        """Test deleting a completed agreement succeeds."""
        test_client = Client(
            name="Delete Completed Co",
            usdot_number="7722772",
            driver_count=5,
            vehicle_count=5,
        )
        await test_client.save(db)
        await _give_carrier_access(db, admin_user, test_client)

        template = EsignTemplate(
            client_id=test_client.id,
            name="Delete Completed Template",
            category="contract",
            s3_key="docs/delete-completed.pdf",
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

        response = await client.delete(
            f"/api/v1/carriers/{test_client.id}/esign/agreements/{agreement.id}",
            headers={"Authorization": f"Bearer {admin_token}"},
        )

        assert response.status_code == 200
        assert response.json()["detail"] == "Agreement deleted"

    @pytest.mark.asyncio
    async def test_delete_partially_signed_agreement_succeeds(
        self, client: AsyncClient, db, admin_user, admin_token: str
    ):
        """Test deleting a partially_signed agreement succeeds."""
        test_client = Client(
            name="Delete Partial Co",
            usdot_number="7733773",
            driver_count=5,
            vehicle_count=5,
        )
        await test_client.save(db)
        await _give_carrier_access(db, admin_user, test_client)

        template = EsignTemplate(
            client_id=test_client.id,
            name="Delete Partial Template",
            category="contract",
            s3_key="docs/delete-partial.pdf",
            fields_definition={},
        )
        await template.save(db)

        agreement = EsignAgreement(
            client_id=test_client.id,
            template_id=template.id,
            entity_type="driver",
            entity_id=1,
            status="partially_signed",
        )
        await agreement.save(db)

        response = await client.delete(
            f"/api/v1/carriers/{test_client.id}/esign/agreements/{agreement.id}",
            headers={"Authorization": f"Bearer {admin_token}"},
        )

        assert response.status_code == 200
        assert response.json()["detail"] == "Agreement deleted"

    @pytest.mark.asyncio
    async def test_delete_agreement_not_found_returns_404(
        self, client: AsyncClient, db, admin_user, admin_token: str
    ):
        """Test deleting a non-existent agreement returns 404."""
        test_client = Client(
            name="Delete Missing Co",
            usdot_number="7744774",
            driver_count=5,
            vehicle_count=5,
        )
        await test_client.save(db)
        await _give_carrier_access(db, admin_user, test_client)

        response = await client.delete(
            f"/api/v1/carriers/{test_client.id}/esign/agreements/99999",
            headers={"Authorization": f"Bearer {admin_token}"},
        )

        assert response.status_code == 404

    @pytest.mark.asyncio
    async def test_delete_agreement_wrong_client_returns_404(
        self, client: AsyncClient, db, admin_user, admin_token: str
    ):
        """Test deleting an agreement belonging to a different client returns 404."""
        client_a = Client(
            name="Delete Client A",
            usdot_number="7755775",
            driver_count=5,
            vehicle_count=5,
        )
        await client_a.save(db)

        client_b = Client(
            name="Delete Client B",
            usdot_number="7766776",
            driver_count=5,
            vehicle_count=5,
        )
        await client_b.save(db)
        # Give admin access to client_b (the routing client)
        await _give_carrier_access(db, admin_user, client_b)

        template = EsignTemplate(
            client_id=client_a.id,
            name="Client A Agreement Template",
            category="contract",
            s3_key="docs/client-a.pdf",
            fields_definition={},
        )
        await template.save(db)

        agreement = EsignAgreement(
            client_id=client_a.id,
            template_id=template.id,
            entity_type="driver",
            entity_id=1,
            status="pending",
        )
        await agreement.save(db)

        # Try to delete client_a's agreement via client_b's route
        response = await client.delete(
            f"/api/v1/carriers/{client_b.id}/esign/agreements/{agreement.id}",
            headers={"Authorization": f"Bearer {admin_token}"},
        )

        assert response.status_code == 404


class TestPatchAgreementEndpoint:
    """Test PATCH /agreements/{agreement_id} endpoint."""

    @pytest.mark.asyncio
    async def test_patch_agreement_name_succeeds(
        self, client: AsyncClient, db, admin_user, admin_token: str
    ):
        """Test patching the agreement name returns updated agreement."""
        test_client = Client(
            name="Patch Name Co",
            usdot_number="8800880",
            driver_count=5,
            vehicle_count=5,
        )
        await test_client.save(db)
        await _give_carrier_access(db, admin_user, test_client)

        template = EsignTemplate(
            client_id=test_client.id,
            name="Patch Template",
            category="contract",
            s3_key="docs/patch.pdf",
            fields_definition={},
        )
        await template.save(db)

        agreement = EsignAgreement(
            client_id=test_client.id,
            template_id=template.id,
            entity_type="driver",
            entity_id=1,
            status="pending",
            name="Original Name",
        )
        await agreement.save(db)

        response = await client.patch(
            f"/api/v1/carriers/{test_client.id}/esign/agreements/{agreement.id}",
            json={"name": "Updated Agreement Name"},
            headers={"Authorization": f"Bearer {admin_token}"},
        )

        assert response.status_code == 200
        data = response.json()
        assert data["name"] == "Updated Agreement Name"
        assert data["id"] == agreement.id

    @pytest.mark.asyncio
    async def test_patch_agreement_name_to_none_succeeds(
        self, client: AsyncClient, db, admin_user, admin_token: str
    ):
        """Test patching the agreement name to None clears it."""
        test_client = Client(
            name="Patch None Co",
            usdot_number="8811881",
            driver_count=5,
            vehicle_count=5,
        )
        await test_client.save(db)
        await _give_carrier_access(db, admin_user, test_client)

        template = EsignTemplate(
            client_id=test_client.id,
            name="Patch None Template",
            category="contract",
            s3_key="docs/patch-none.pdf",
            fields_definition={},
        )
        await template.save(db)

        agreement = EsignAgreement(
            client_id=test_client.id,
            template_id=template.id,
            entity_type="driver",
            entity_id=1,
            status="pending",
            name="Has A Name",
        )
        await agreement.save(db)

        response = await client.patch(
            f"/api/v1/carriers/{test_client.id}/esign/agreements/{agreement.id}",
            json={"name": None},
            headers={"Authorization": f"Bearer {admin_token}"},
        )

        assert response.status_code == 200
        data = response.json()
        assert data["name"] is None

    @pytest.mark.asyncio
    async def test_patch_agreement_unknown_fields_ignored(
        self, client: AsyncClient, db, admin_user, admin_token: str
    ):
        """Test patching with unknown fields ignores them silently."""
        test_client = Client(
            name="Patch Extra Co",
            usdot_number="8822882",
            driver_count=5,
            vehicle_count=5,
        )
        await test_client.save(db)
        await _give_carrier_access(db, admin_user, test_client)

        template = EsignTemplate(
            client_id=test_client.id,
            name="Patch Extra Template",
            category="contract",
            s3_key="docs/patch-extra.pdf",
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

        response = await client.patch(
            f"/api/v1/carriers/{test_client.id}/esign/agreements/{agreement.id}",
            json={
                "name": "New Name",
                "status": "voided",
                "unknown_field": "should_be_ignored",
            },
            headers={"Authorization": f"Bearer {admin_token}"},
        )

        # Should succeed — extra fields silently dropped by ConfigDict(extra="ignore")
        assert response.status_code == 200
        data = response.json()
        assert data["name"] == "New Name"
        # status should NOT have changed since it's not in EsignAgreementUpdate
        assert data["status"] == "pending"

    @pytest.mark.asyncio
    async def test_patch_agreement_not_found_returns_404(
        self, client: AsyncClient, db, admin_user, admin_token: str
    ):
        """Test patching a non-existent agreement returns 404."""
        test_client = Client(
            name="Patch Missing Co",
            usdot_number="8833883",
            driver_count=5,
            vehicle_count=5,
        )
        await test_client.save(db)
        await _give_carrier_access(db, admin_user, test_client)

        response = await client.patch(
            f"/api/v1/carriers/{test_client.id}/esign/agreements/99999",
            json={"name": "Irrelevant"},
            headers={"Authorization": f"Bearer {admin_token}"},
        )

        assert response.status_code == 404

    @pytest.mark.asyncio
    async def test_patch_agreement_wrong_client_returns_404(
        self, client: AsyncClient, db, admin_user, admin_token: str
    ):
        """Test patching an agreement belonging to a different client returns 404."""
        client_a = Client(
            name="Patch Client A",
            usdot_number="8844884",
            driver_count=5,
            vehicle_count=5,
        )
        await client_a.save(db)

        client_b = Client(
            name="Patch Client B",
            usdot_number="8855885",
            driver_count=5,
            vehicle_count=5,
        )
        await client_b.save(db)
        # Give admin access to client_b (the routing client)
        await _give_carrier_access(db, admin_user, client_b)

        template = EsignTemplate(
            client_id=client_a.id,
            name="Patch Cross Template",
            category="contract",
            s3_key="docs/patch-cross.pdf",
            fields_definition={},
        )
        await template.save(db)

        agreement = EsignAgreement(
            client_id=client_a.id,
            template_id=template.id,
            entity_type="driver",
            entity_id=1,
            status="pending",
            name="Client A Agreement",
        )
        await agreement.save(db)

        response = await client.patch(
            f"/api/v1/carriers/{client_b.id}/esign/agreements/{agreement.id}",
            json={"name": "Trying to hijack"},
            headers={"Authorization": f"Bearer {admin_token}"},
        )

        assert response.status_code == 404


class TestAgreementNameField:
    """Test name field on EsignAgreement (create and read)."""

    @pytest.mark.asyncio
    async def test_create_agreement_with_explicit_name(
        self, client: AsyncClient, db, admin_user, admin_token: str
    ):
        """Test that a custom name provided at creation is stored on the agreement."""
        test_client = Client(
            name="Named Agreement Co",
            usdot_number="9900990",
            driver_count=5,
            vehicle_count=5,
        )
        await test_client.save(db)
        await _give_carrier_access(db, admin_user, test_client)

        driver = Driver(
            client_id=test_client.id,
            first_name="Named",
            last_name="Driver",
            email="named@example.com",
            driver_type="company",
            has_password=True,
            status=DriverStatus.onboarding,
            contact_attempts=0,
            application_progress=0,
        )
        await driver.save(db)

        template = EsignTemplate(
            client_id=test_client.id,
            name="Template Default Name",
            category="contract",
            s3_key="docs/named.pdf",
            fields_definition={},
        )
        await template.save(db)

        agreement_data = {
            "template_id": template.id,
            "name": "Custom Agreement Name",
            "entity_type": "driver",
            "entity_id": driver.id,
            "signers": [
                {"name": "Named Driver", "email": "named@example.com", "order": 1},
            ],
        }

        response = await client.post(
            f"/api/v1/carriers/{test_client.id}/esign/agreements",
            json=agreement_data,
            headers={"Authorization": f"Bearer {admin_token}"},
        )

        assert response.status_code == 201
        data = response.json()
        assert data["name"] == "Custom Agreement Name"

    @pytest.mark.asyncio
    async def test_create_agreement_without_name_defaults_to_template_name(
        self, client: AsyncClient, db, admin_user, admin_token: str
    ):
        """Test that when name is not provided, it defaults to the template's name."""
        test_client = Client(
            name="Default Name Co",
            usdot_number="9911991",
            driver_count=5,
            vehicle_count=5,
        )
        await test_client.save(db)
        await _give_carrier_access(db, admin_user, test_client)

        driver = Driver(
            client_id=test_client.id,
            first_name="Default",
            last_name="Driver",
            email="default@example.com",
            driver_type="company",
            has_password=True,
            status=DriverStatus.onboarding,
            contact_attempts=0,
            application_progress=0,
        )
        await driver.save(db)

        template = EsignTemplate(
            client_id=test_client.id,
            name="My Template Name",
            category="contract",
            s3_key="docs/default-name.pdf",
            fields_definition={},
        )
        await template.save(db)

        agreement_data = {
            "template_id": template.id,
            "entity_type": "driver",
            "entity_id": driver.id,
            "signers": [
                {"name": "Default Driver", "email": "default@example.com", "order": 1},
            ],
        }

        response = await client.post(
            f"/api/v1/carriers/{test_client.id}/esign/agreements",
            json=agreement_data,
            headers={"Authorization": f"Bearer {admin_token}"},
        )

        assert response.status_code == 201
        data = response.json()
        assert data["name"] == "My Template Name"

    @pytest.mark.asyncio
    async def test_agreement_read_includes_name_field(
        self, client: AsyncClient, db, admin_user, admin_token: str
    ):
        """Test that GET agreement response includes the name field."""
        test_client = Client(
            name="Read Name Co",
            usdot_number="9922992",
            driver_count=5,
            vehicle_count=5,
        )
        await test_client.save(db)
        await _give_carrier_access(db, admin_user, test_client)

        template = EsignTemplate(
            client_id=test_client.id,
            name="Read Template",
            category="contract",
            s3_key="docs/read-name.pdf",
            fields_definition={},
        )
        await template.save(db)

        agreement = EsignAgreement(
            client_id=test_client.id,
            template_id=template.id,
            entity_type="driver",
            entity_id=1,
            status="pending",
            name="Agreement With A Name",
        )
        await agreement.save(db)

        response = await client.get(
            f"/api/v1/carriers/{test_client.id}/esign/agreements/{agreement.id}",
            headers={"Authorization": f"Bearer {admin_token}"},
        )

        assert response.status_code == 200
        data = response.json()
        assert data["name"] == "Agreement With A Name"


class TestArchiveRestoreAgreementEndpoints:
    """Test POST /agreements/{id}/archive and /agreements/{id}/restore endpoints."""

    @pytest.mark.asyncio
    async def test_archive_agreement_succeeds(
        self, client: AsyncClient, db, admin_user, admin_token: str
    ):
        """Test archiving a pending agreement sets archived_at and returns detail."""
        test_client = Client(
            name="Archive Agr Co",
            usdot_number="9900001",
            driver_count=5,
            vehicle_count=5,
        )
        await test_client.save(db)
        await _give_carrier_access(db, admin_user, test_client)

        template = EsignTemplate(
            client_id=test_client.id,
            name="Archive Template",
            category="contract",
            s3_key="docs/archive.pdf",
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

        response = await client.post(
            f"/api/v1/carriers/{test_client.id}/esign/agreements/{agreement.id}/archive",
            headers={"Authorization": f"Bearer {admin_token}"},
        )

        assert response.status_code == 200
        assert response.json()["detail"] == "Agreement archived"

    @pytest.mark.asyncio
    async def test_restore_agreement_succeeds(
        self, client: AsyncClient, db, admin_user, admin_token: str
    ):
        """Test restoring an archived agreement clears archived_at and returns detail."""
        from datetime import UTC, datetime

        test_client = Client(
            name="Restore Agr Co",
            usdot_number="9900002",
            driver_count=5,
            vehicle_count=5,
        )
        await test_client.save(db)
        await _give_carrier_access(db, admin_user, test_client)

        template = EsignTemplate(
            client_id=test_client.id,
            name="Restore Template",
            category="contract",
            s3_key="docs/restore.pdf",
            fields_definition={},
        )
        await template.save(db)

        agreement = EsignAgreement(
            client_id=test_client.id,
            template_id=template.id,
            entity_type="driver",
            entity_id=1,
            status="pending",
            archived_at=datetime.now(UTC),
        )
        await agreement.save(db)

        response = await client.post(
            f"/api/v1/carriers/{test_client.id}/esign/agreements/{agreement.id}/restore",
            headers={"Authorization": f"Bearer {admin_token}"},
        )

        assert response.status_code == 200
        assert response.json()["detail"] == "Agreement restored"

    @pytest.mark.asyncio
    async def test_archive_already_archived_returns_400(
        self, client: AsyncClient, db, admin_user, admin_token: str
    ):
        """Test archiving an already archived agreement returns 400."""
        from datetime import UTC, datetime

        test_client = Client(
            name="Archive Again Co",
            usdot_number="9900003",
            driver_count=5,
            vehicle_count=5,
        )
        await test_client.save(db)
        await _give_carrier_access(db, admin_user, test_client)

        template = EsignTemplate(
            client_id=test_client.id,
            name="Already Archived Template",
            category="contract",
            s3_key="docs/already-archived.pdf",
            fields_definition={},
        )
        await template.save(db)

        agreement = EsignAgreement(
            client_id=test_client.id,
            template_id=template.id,
            entity_type="driver",
            entity_id=1,
            status="pending",
            archived_at=datetime.now(UTC),
        )
        await agreement.save(db)

        response = await client.post(
            f"/api/v1/carriers/{test_client.id}/esign/agreements/{agreement.id}/archive",
            headers={"Authorization": f"Bearer {admin_token}"},
        )

        assert response.status_code == 400
        assert "already archived" in response.json()["detail"].lower()

    @pytest.mark.asyncio
    async def test_restore_non_archived_returns_400(
        self, client: AsyncClient, db, admin_user, admin_token: str
    ):
        """Test restoring a non-archived agreement returns 400."""
        test_client = Client(
            name="Restore Active Co",
            usdot_number="9900004",
            driver_count=5,
            vehicle_count=5,
        )
        await test_client.save(db)
        await _give_carrier_access(db, admin_user, test_client)

        template = EsignTemplate(
            client_id=test_client.id,
            name="Not Archived Template",
            category="contract",
            s3_key="docs/not-archived.pdf",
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

        response = await client.post(
            f"/api/v1/carriers/{test_client.id}/esign/agreements/{agreement.id}/restore",
            headers={"Authorization": f"Bearer {admin_token}"},
        )

        assert response.status_code == 400
        assert "not archived" in response.json()["detail"].lower()

    @pytest.mark.asyncio
    async def test_list_agreements_excludes_archived(
        self, client: AsyncClient, db, admin_user, admin_token: str
    ):
        """Test that list_agreements by default excludes archived agreements."""
        from datetime import UTC, datetime

        test_client = Client(
            name="List Exclude Archived Co",
            usdot_number="9900005",
            driver_count=5,
            vehicle_count=5,
        )
        await test_client.save(db)
        await _give_carrier_access(db, admin_user, test_client)

        template = EsignTemplate(
            client_id=test_client.id,
            name="List Template",
            category="contract",
            s3_key="docs/list.pdf",
            fields_definition={},
        )
        await template.save(db)

        active_agreement = EsignAgreement(
            client_id=test_client.id,
            template_id=template.id,
            entity_type="driver",
            entity_id=1,
            status="pending",
            name="Active Agreement",
        )
        await active_agreement.save(db)

        archived_agreement = EsignAgreement(
            client_id=test_client.id,
            template_id=template.id,
            entity_type="driver",
            entity_id=1,
            status="pending",
            name="Archived Agreement",
            archived_at=datetime.now(UTC),
        )
        await archived_agreement.save(db)

        response = await client.get(
            f"/api/v1/carriers/{test_client.id}/esign/agreements",
            headers={"Authorization": f"Bearer {admin_token}"},
        )

        assert response.status_code == 200
        data = response.json()
        names = [a["name"] for a in data["items"]]
        assert "Active Agreement" in names
        assert "Archived Agreement" not in names

    @pytest.mark.asyncio
    async def test_list_archived_agreements(
        self, client: AsyncClient, db, admin_user, admin_token: str
    ):
        """Test that list_agreements?archived=true returns only archived agreements."""
        from datetime import UTC, datetime

        test_client = Client(
            name="List Archived Only Co",
            usdot_number="9900006",
            driver_count=5,
            vehicle_count=5,
        )
        await test_client.save(db)
        await _give_carrier_access(db, admin_user, test_client)

        template = EsignTemplate(
            client_id=test_client.id,
            name="List Archived Template",
            category="contract",
            s3_key="docs/list-archived.pdf",
            fields_definition={},
        )
        await template.save(db)

        active_agreement = EsignAgreement(
            client_id=test_client.id,
            template_id=template.id,
            entity_type="driver",
            entity_id=1,
            status="pending",
            name="Active Only",
        )
        await active_agreement.save(db)

        archived_agreement = EsignAgreement(
            client_id=test_client.id,
            template_id=template.id,
            entity_type="driver",
            entity_id=1,
            status="pending",
            name="Archived Only",
            archived_at=datetime.now(UTC),
        )
        await archived_agreement.save(db)

        response = await client.get(
            f"/api/v1/carriers/{test_client.id}/esign/agreements?archived=true",
            headers={"Authorization": f"Bearer {admin_token}"},
        )

        assert response.status_code == 200
        data = response.json()
        names = [a["name"] for a in data["items"]]
        assert "Archived Only" in names
        assert "Active Only" not in names

    @pytest.mark.asyncio
    async def test_archive_package_cascades_to_agreements(
        self, client: AsyncClient, db, admin_user, admin_token: str
    ):
        """Test that archiving a package also archives all its child agreements."""
        from fleetmule_core.models.esign import EsignPackage

        test_client = Client(
            name="Archive Pkg Co",
            usdot_number="9900007",
            driver_count=5,
            vehicle_count=5,
        )
        await test_client.save(db)
        await _give_carrier_access(db, admin_user, test_client)

        template = EsignTemplate(
            client_id=test_client.id,
            name="Pkg Archive Template",
            category="contract",
            s3_key="docs/pkg-archive.pdf",
            fields_definition={},
        )
        await template.save(db)

        package = EsignPackage(
            client_id=test_client.id,
            name="Test Package",
            entity_type="driver",
            entity_id=1,
            signer_name="John Doe",
            signer_email="john@example.com",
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

        response = await client.post(
            f"/api/v1/carriers/{test_client.id}/esign/packages/{package.id}/archive",
            headers={"Authorization": f"Bearer {admin_token}"},
        )

        assert response.status_code == 200
        assert response.json()["detail"] == "Package archived"

        # Verify child agreement is also archived by fetching via API
        list_response = await client.get(
            f"/api/v1/carriers/{test_client.id}/esign/agreements?archived=true",
            headers={"Authorization": f"Bearer {admin_token}"},
        )
        assert list_response.status_code == 200
        archived_ids = [a["id"] for a in list_response.json()["items"]]
        assert agreement.id in archived_ids

    @pytest.mark.asyncio
    async def test_restore_package_cascades_to_agreements(
        self, client: AsyncClient, db, admin_user, admin_token: str
    ):
        """Test that restoring a package also restores all its child agreements."""
        from datetime import UTC, datetime

        from fleetmule_core.models.esign import EsignPackage

        test_client = Client(
            name="Restore Pkg Co",
            usdot_number="9900008",
            driver_count=5,
            vehicle_count=5,
        )
        await test_client.save(db)
        await _give_carrier_access(db, admin_user, test_client)

        template = EsignTemplate(
            client_id=test_client.id,
            name="Pkg Restore Template",
            category="contract",
            s3_key="docs/pkg-restore.pdf",
            fields_definition={},
        )
        await template.save(db)

        now = datetime.now(UTC)
        package = EsignPackage(
            client_id=test_client.id,
            name="Archived Package",
            entity_type="driver",
            entity_id=1,
            signer_name="Jane Doe",
            signer_email="jane@example.com",
            status="pending",
            archived_at=now,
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
            archived_at=now,
        )
        await agreement.save(db)

        response = await client.post(
            f"/api/v1/carriers/{test_client.id}/esign/packages/{package.id}/restore",
            headers={"Authorization": f"Bearer {admin_token}"},
        )

        assert response.status_code == 200
        assert response.json()["detail"] == "Package restored"

        # Verify child agreement is also restored — check via API (not archived)
        list_active_response = await client.get(
            f"/api/v1/carriers/{test_client.id}/esign/agreements",
            headers={"Authorization": f"Bearer {admin_token}"},
        )
        assert list_active_response.status_code == 200
        active_ids = [a["id"] for a in list_active_response.json()["items"]]
        assert agreement.id in active_ids

        list_archived_response = await client.get(
            f"/api/v1/carriers/{test_client.id}/esign/agreements?archived=true",
            headers={"Authorization": f"Bearer {admin_token}"},
        )
        assert list_archived_response.status_code == 200
        archived_ids = [a["id"] for a in list_archived_response.json()["items"]]
        assert agreement.id not in archived_ids


class TestSendPreviewEndpoint:
    """Tests for GET /templates/{template_id}/send-preview."""

    @pytest.mark.asyncio
    async def test_send_preview_returns_empty_sections_for_template_with_no_fields(
        self, client: AsyncClient, db, admin_user, admin_token: str
    ):
        """Template with empty fields_definition returns a valid preview with zero counts."""
        test_client = Client(
            name="Preview Co Empty",
            usdot_number="8800001",
            driver_count=5,
            vehicle_count=5,
        )
        await test_client.save(db)
        await _give_carrier_access(db, admin_user, test_client)

        template = EsignTemplate(
            client_id=test_client.id,
            name="Empty Template",
            category="contract",
            s3_key="docs/empty.pdf",
            fields_definition={"sections": [], "signer_roles": []},
        )
        await template.save(db)

        response = await client.get(
            f"/api/v1/carriers/{test_client.id}/esign/templates/{template.id}/send-preview",
            headers={"Authorization": f"Bearer {admin_token}"},
        )

        assert response.status_code == 200
        data = response.json()
        assert data["template_id"] == template.id
        assert data["template_name"] == "Empty Template"
        assert data["total_fields_count"] == 0
        assert data["sender_required_fields_count"] == 0
        assert data["sections"] == []

    @pytest.mark.asyncio
    async def test_send_preview_marks_sender_required_fields(
        self, client: AsyncClient, db, admin_user, admin_token: str
    ):
        """Fields with filled_by=sender and required=True appear as sender_required."""
        test_client = Client(
            name="Preview Co Sender",
            usdot_number="8800002",
            driver_count=5,
            vehicle_count=5,
        )
        await test_client.save(db)
        await _give_carrier_access(db, admin_user, test_client)

        template = EsignTemplate(
            client_id=test_client.id,
            name="Sender Fields Template",
            category="contract",
            s3_key="docs/sender.pdf",
            fields_definition={
                "sections": [
                    {
                        "id": "sec1",
                        "title": "Section 1",
                        "fields": [
                            {
                                "id": "field_sender_required",
                                "label": "Pay Rate",
                                "type": "text",
                                "required": True,
                                "filled_by": "sender",
                            },
                            {
                                "id": "field_sender_optional",
                                "label": "Notes",
                                "type": "text",
                                "required": False,
                                "filled_by": "sender",
                            },
                            {
                                "id": "field_signer",
                                "label": "Signature",
                                "type": "signature",
                                "required": True,
                                "filled_by": "signer",
                            },
                        ],
                    }
                ]
            },
        )
        await template.save(db)

        response = await client.get(
            f"/api/v1/carriers/{test_client.id}/esign/templates/{template.id}/send-preview",
            headers={"Authorization": f"Bearer {admin_token}"},
        )

        assert response.status_code == 200
        data = response.json()
        assert data["total_fields_count"] == 3
        assert data["sender_required_fields_count"] == 1

        fields = {f["id"]: f for f in data["sections"][0]["fields"]}

        assert fields["field_sender_required"]["sender_required"] is True
        assert fields["field_sender_required"]["filled_by"] == "sender"
        assert fields["field_sender_optional"]["sender_required"] is False
        assert fields["field_signer"]["sender_required"] is False
        assert fields["field_signer"]["filled_by"] == "signer"

    @pytest.mark.asyncio
    async def test_send_preview_resolves_auto_fill_values(
        self, client: AsyncClient, db, admin_user, admin_token: str
    ):
        """Auto-fill values from driver context appear in auto_fill_value."""
        test_client = Client(
            name="Preview Co AutoFill",
            usdot_number="8800003",
            driver_count=5,
            vehicle_count=5,
        )
        test_client.name = "Acme Trucking"
        await test_client.save(db)
        await _give_carrier_access(db, admin_user, test_client)

        driver = Driver(
            client_id=test_client.id,
            first_name="Alice",
            last_name="Wonder",
            email="alice@example.com",
            driver_type="company",
            has_password=True,
            status=DriverStatus.onboarding,
            contact_attempts=0,
            application_progress=0,
        )
        await driver.save(db)

        template = EsignTemplate(
            client_id=test_client.id,
            name="AutoFill Template",
            category="contract",
            s3_key="docs/autofill.pdf",
            fields_definition={
                "sections": [
                    {
                        "id": "sec1",
                        "title": "Personal Info",
                        "fields": [
                            {
                                "id": "driver_email",
                                "label": "Driver Email",
                                "type": "text",
                                "required": False,
                                "auto_fill": "driver.email",
                            },
                            {
                                "id": "no_autofill",
                                "label": "Other Field",
                                "type": "text",
                                "required": False,
                            },
                        ],
                    }
                ]
            },
        )
        await template.save(db)

        response = await client.get(
            f"/api/v1/carriers/{test_client.id}/esign/templates/{template.id}/send-preview"
            f"?entity_type=driver&entity_id={driver.id}",
            headers={"Authorization": f"Bearer {admin_token}"},
        )

        assert response.status_code == 200
        data = response.json()
        fields = {f["id"]: f for f in data["sections"][0]["fields"]}

        # Email should be auto-filled from driver context
        assert fields["driver_email"]["auto_fill_value"] == "alice@example.com"
        assert fields["driver_email"]["auto_fill_source"] == "driver.email"
        # Field without auto_fill key has no value
        assert fields["no_autofill"]["auto_fill_value"] is None

    @pytest.mark.asyncio
    async def test_send_preview_returns_404_for_unknown_template(
        self, client: AsyncClient, db, admin_user, admin_token: str
    ):
        """Unknown template ID returns 404."""
        test_client = Client(
            name="Preview 404 Co",
            usdot_number="8800004",
            driver_count=5,
            vehicle_count=5,
        )
        await test_client.save(db)
        await _give_carrier_access(db, admin_user, test_client)

        response = await client.get(
            f"/api/v1/carriers/{test_client.id}/esign/templates/99999/send-preview",
            headers={"Authorization": f"Bearer {admin_token}"},
        )

        assert response.status_code == 404

    @pytest.mark.asyncio
    async def test_send_preview_returns_404_for_other_client_template(
        self, client: AsyncClient, db, admin_user, admin_token: str
    ):
        """A template belonging to a different client returns 404."""
        owner_client = Client(
            name="Owner Co",
            usdot_number="8800005",
            driver_count=5,
            vehicle_count=5,
        )
        await owner_client.save(db)

        requester_client = Client(
            name="Requester Co",
            usdot_number="8800006",
            driver_count=5,
            vehicle_count=5,
        )
        await requester_client.save(db)
        # Give admin access to the requester client (the routing client)
        await _give_carrier_access(db, admin_user, requester_client)

        template = EsignTemplate(
            client_id=owner_client.id,
            name="Owner Template",
            category="contract",
            s3_key="docs/owner.pdf",
            fields_definition={},
        )
        await template.save(db)

        response = await client.get(
            f"/api/v1/carriers/{requester_client.id}/esign/templates/{template.id}/send-preview",
            headers={"Authorization": f"Bearer {admin_token}"},
        )

        assert response.status_code == 404


class TestCreateAgreementWithFieldValues:
    """Tests for sender-provided field_values on POST /agreements."""

    @pytest.mark.asyncio
    async def test_create_agreement_with_sender_field_values_succeeds(
        self, client: AsyncClient, db, admin_user, admin_token: str
    ):
        """Sender can provide field_values that are merged into pre_filled_values."""
        test_client = Client(
            name="Sender Values Co",
            usdot_number="8810001",
            driver_count=5,
            vehicle_count=5,
        )
        await test_client.save(db)
        await _give_carrier_access(db, admin_user, test_client)

        template = EsignTemplate(
            client_id=test_client.id,
            name="Sender Fill Template",
            category="contract",
            s3_key="docs/sender-fill.pdf",
            fields_definition={
                "sections": [
                    {
                        "id": "s1",
                        "title": "S1",
                        "fields": [
                            {
                                "id": "pay_rate",
                                "label": "Pay Rate",
                                "type": "text",
                                "required": True,
                                "filled_by": "sender",
                            }
                        ],
                    }
                ]
            },
        )
        await template.save(db)

        agreement_data = {
            "template_id": template.id,
            "entity_type": "driver",
            "entity_id": 0,
            "signers": [{"name": "Driver", "email": "driver@example.com", "order": 1}],
            "field_values": {"pay_rate": "25.00"},
        }

        response = await client.post(
            f"/api/v1/carriers/{test_client.id}/esign/agreements",
            json=agreement_data,
            headers={"Authorization": f"Bearer {admin_token}"},
        )

        assert response.status_code == 201
        data = response.json()
        assert data["field_values"]["pay_rate"] == "25.00"

    @pytest.mark.asyncio
    async def test_create_agreement_missing_sender_required_fields_returns_422(
        self, client: AsyncClient, db, admin_user, admin_token: str
    ):
        """Missing required sender fields return 422 with field details."""
        test_client = Client(
            name="Missing Fields Co",
            usdot_number="8810002",
            driver_count=5,
            vehicle_count=5,
        )
        await test_client.save(db)
        await _give_carrier_access(db, admin_user, test_client)

        template = EsignTemplate(
            client_id=test_client.id,
            name="Required Sender Template",
            category="contract",
            s3_key="docs/required-sender.pdf",
            fields_definition={
                "sections": [
                    {
                        "id": "s1",
                        "title": "S1",
                        "fields": [
                            {
                                "id": "pay_rate",
                                "label": "Pay Rate",
                                "type": "text",
                                "required": True,
                                "filled_by": "sender",
                            }
                        ],
                    }
                ]
            },
        )
        await template.save(db)

        agreement_data = {
            "template_id": template.id,
            "entity_type": "driver",
            "entity_id": 0,
            "signers": [{"name": "Driver", "email": "driver@example.com", "order": 1}],
            # No field_values provided
        }

        response = await client.post(
            f"/api/v1/carriers/{test_client.id}/esign/agreements",
            json=agreement_data,
            headers={"Authorization": f"Bearer {admin_token}"},
        )

        assert response.status_code == 422
        detail = response.json()["detail"]
        assert detail["message"] == "Required sender fields are missing"
        assert any(f["field_id"] == "pay_rate" for f in detail["missing_fields"])

    @pytest.mark.asyncio
    async def test_create_agreement_field_values_excluded_from_agreement_data(
        self, client: AsyncClient, db, admin_user, admin_token: str
    ):
        """field_values from the create payload should not leak into the agreement model."""
        test_client = Client(
            name="No Leak Co",
            usdot_number="8810003",
            driver_count=5,
            vehicle_count=5,
        )
        await test_client.save(db)
        await _give_carrier_access(db, admin_user, test_client)

        template = EsignTemplate(
            client_id=test_client.id,
            name="No Leak Template",
            category="contract",
            s3_key="docs/no-leak.pdf",
            fields_definition={},
        )
        await template.save(db)

        agreement_data = {
            "template_id": template.id,
            "entity_type": "driver",
            "entity_id": 0,
            "signers": [{"name": "Driver", "email": "driver@example.com", "order": 1}],
            "field_values": {"some_key": "some_value"},
        }

        response = await client.post(
            f"/api/v1/carriers/{test_client.id}/esign/agreements",
            json=agreement_data,
            headers={"Authorization": f"Bearer {admin_token}"},
        )

        # Should succeed (no sender-required fields defined)
        assert response.status_code == 201

    @pytest.mark.asyncio
    async def test_create_agreement_with_sender_signature_succeeds(
        self, client: AsyncClient, db, admin_user, admin_token: str
    ):
        """A sender-filled required signature is accepted and stored as a PNG data URI."""
        test_client = Client(
            name="Sender Sig Co",
            usdot_number="8810081",
            driver_count=5,
            vehicle_count=5,
        )
        await test_client.save(db)
        await _give_carrier_access(db, admin_user, test_client)

        template = EsignTemplate(
            client_id=test_client.id,
            name="Sender Sig Template",
            category="contract",
            s3_key="docs/sender-sig.pdf",
            fields_definition=_sender_signature_fields_definition(),
        )
        await template.save(db)

        response = await client.post(
            f"/api/v1/carriers/{test_client.id}/esign/agreements",
            json={
                "template_id": template.id,
                "entity_type": "driver",
                "entity_id": 0,
                "signers": [
                    {"name": "Driver", "email": "driver@example.com", "order": 1}
                ],
                "field_values": {"sig_1": _SENDER_SIG_DATA_URI},
            },
            headers={"Authorization": f"Bearer {admin_token}"},
        )

        assert response.status_code == 201
        assert response.json()["field_values"]["sig_1"].startswith(
            "data:image/png;base64,"
        )

    @pytest.mark.asyncio
    @pytest.mark.parametrize(
        "bad_value",
        [
            "<img src=x>",
            # Passes the prefix check, but normalize_signature_image would hand
            # it back unchanged rather than raise.
            "data:image/png;base64,Z2FyYmFnZQ==",
            "data:image/svg+xml;base64,PHN2Zy8+",
        ],
    )
    async def test_create_agreement_with_non_image_sender_signature_returns_422(
        self, client: AsyncClient, db, admin_user, admin_token: str, bad_value: str
    ):
        """A sender signature that does not decode as a PNG/JPEG is rejected."""
        test_client = Client(
            name="Bad Sender Sig Co",
            usdot_number="8810082",
            driver_count=5,
            vehicle_count=5,
        )
        await test_client.save(db)
        await _give_carrier_access(db, admin_user, test_client)

        template = EsignTemplate(
            client_id=test_client.id,
            name="Bad Sender Sig Template",
            category="contract",
            s3_key="docs/bad-sender-sig.pdf",
            fields_definition=_sender_signature_fields_definition(),
        )
        await template.save(db)

        response = await client.post(
            f"/api/v1/carriers/{test_client.id}/esign/agreements",
            json={
                "template_id": template.id,
                "entity_type": "driver",
                "entity_id": 0,
                "signers": [
                    {"name": "Driver", "email": "driver@example.com", "order": 1}
                ],
                "field_values": {"sig_1": bad_value},
            },
            headers={"Authorization": f"Bearer {admin_token}"},
        )

        assert response.status_code == 422
        detail = response.json()["detail"]
        assert detail["message"] == "Sender signature is not a valid image"
        assert [f["field_id"] for f in detail["invalid_fields"]] == ["sig_1"]

    @pytest.mark.asyncio
    async def test_create_agreement_drops_sender_value_for_signer_signature(
        self, client: AsyncClient, db, admin_user, admin_token: str
    ):
        """The sender cannot pre-fill a signature that belongs to a signer."""
        test_client = Client(
            name="Signer Sig Prefill Co",
            usdot_number="8810083",
            driver_count=5,
            vehicle_count=5,
        )
        await test_client.save(db)
        await _give_carrier_access(db, admin_user, test_client)

        template = EsignTemplate(
            client_id=test_client.id,
            name="Driver Sig Template",
            category="contract",
            s3_key="docs/driver-sig.pdf",
            fields_definition={
                "sections": [
                    {
                        "id": "s1",
                        "title": "S1",
                        "fields": [
                            {
                                "id": "driver_sig",
                                "label": "Signature",
                                "type": "signature",
                                "filled_by": "signer",
                            }
                        ],
                    }
                ]
            },
        )
        await template.save(db)

        response = await client.post(
            f"/api/v1/carriers/{test_client.id}/esign/agreements",
            json={
                "template_id": template.id,
                "entity_type": "driver",
                "entity_id": 0,
                "signers": [
                    {"name": "Driver", "email": "driver@example.com", "order": 1}
                ],
                "field_values": {"driver_sig": _SENDER_SIG_DATA_URI},
            },
            headers={"Authorization": f"Bearer {admin_token}"},
        )

        assert response.status_code == 201
        assert "driver_sig" not in (response.json()["field_values"] or {})


# 1x1 PNG — a real image so normalize_signature_image re-encodes it.
_SENDER_SIG_DATA_URI = (
    "data:image/png;base64,"
    "iVBORw0KGgoAAAANSUhEUgAAAAEAAAABCAYAAAAfFcSJAAAADUlEQVR42mNkYPhfDwAChwGA60e6kgAAAABJRU5ErkJggg=="
)


def _sender_signature_fields_definition() -> dict:
    return {
        "sections": [
            {
                "id": "s1",
                "title": "S1",
                "fields": [
                    {
                        "id": "sig_1",
                        "label": "Company Representative Signature",
                        "type": "signature",
                        "required": True,
                        "filled_by": "sender",
                        "signer_role": "Company Representative",
                    }
                ],
            }
        ]
    }


class TestCreatePackageWithFieldValues:
    """Tests for sender-provided field_values on POST /packages."""

    @pytest.mark.asyncio
    async def test_create_package_missing_sender_required_fields_returns_422(
        self, client: AsyncClient, db, admin_user, admin_token: str
    ):
        """Missing required sender fields in a package template return 422."""
        test_client = Client(
            name="Pkg Missing Fields Co",
            usdot_number="8820001",
            driver_count=5,
            vehicle_count=5,
        )
        await test_client.save(db)
        await _give_carrier_access(db, admin_user, test_client)

        template = EsignTemplate(
            client_id=test_client.id,
            name="Pkg Required Sender Tmpl",
            category="contract",
            s3_key="docs/pkg-required.pdf",
            fields_definition={
                "sections": [
                    {
                        "id": "s1",
                        "title": "S1",
                        "fields": [
                            {
                                "id": "start_date",
                                "label": "Start Date",
                                "type": "date",
                                "required": True,
                                "filled_by": "sender",
                            }
                        ],
                    }
                ]
            },
        )
        await template.save(db)

        package_data = {
            "template_ids": [template.id],
            "entity_type": "driver",
            "entity_id": 0,
            "signers": [{"name": "Driver", "email": "driver@example.com", "order": 1}],
            # No field_values provided
        }

        response = await client.post(
            f"/api/v1/carriers/{test_client.id}/esign/packages",
            json=package_data,
            headers={"Authorization": f"Bearer {admin_token}"},
        )

        assert response.status_code == 422
        detail = response.json()["detail"]
        assert detail["message"] == "Required sender fields are missing"
        assert any(f["field_id"] == "start_date" for f in detail["missing_fields"])

    @pytest.mark.asyncio
    async def test_create_package_with_per_template_field_values_succeeds(
        self, client: AsyncClient, db, admin_user, admin_token: str
    ):
        """Per-template field_values keyed by template_id str are merged correctly."""
        test_client = Client(
            name="Pkg Field Values Co",
            usdot_number="8820002",
            driver_count=5,
            vehicle_count=5,
        )
        await test_client.save(db)
        await _give_carrier_access(db, admin_user, test_client)

        template = EsignTemplate(
            client_id=test_client.id,
            name="Pkg Fill Template",
            category="contract",
            s3_key="docs/pkg-fill.pdf",
            fields_definition={
                "sections": [
                    {
                        "id": "s1",
                        "title": "S1",
                        "fields": [
                            {
                                "id": "start_date",
                                "label": "Start Date",
                                "type": "date",
                                "required": True,
                                "filled_by": "sender",
                            }
                        ],
                    }
                ]
            },
        )
        await template.save(db)

        package_data = {
            "template_ids": [template.id],
            "entity_type": "driver",
            "entity_id": 0,
            "signers": [{"name": "Driver", "email": "driver@example.com", "order": 1}],
            "field_values": {str(template.id): {"start_date": "2026-04-01"}},
        }

        response = await client.post(
            f"/api/v1/carriers/{test_client.id}/esign/packages",
            json=package_data,
            headers={"Authorization": f"Bearer {admin_token}"},
        )

        assert response.status_code == 201

    @pytest.mark.asyncio
    async def test_create_package_with_sender_signature_succeeds(
        self, client: AsyncClient, db, admin_user, admin_token: str
    ):
        """A sender-filled required signature satisfies package validation."""
        test_client = Client(
            name="Pkg Sender Sig Co",
            usdot_number="8820081",
            driver_count=5,
            vehicle_count=5,
        )
        await test_client.save(db)
        await _give_carrier_access(db, admin_user, test_client)

        template = EsignTemplate(
            client_id=test_client.id,
            name="Pkg Sender Sig Template",
            category="contract",
            s3_key="docs/pkg-sender-sig.pdf",
            fields_definition=_sender_signature_fields_definition(),
        )
        await template.save(db)

        response = await client.post(
            f"/api/v1/carriers/{test_client.id}/esign/packages",
            json={
                "template_ids": [template.id],
                "entity_type": "driver",
                "entity_id": 0,
                "signers": [
                    {"name": "Driver", "email": "driver@example.com", "order": 1}
                ],
                "field_values": {str(template.id): {"sig_1": _SENDER_SIG_DATA_URI}},
            },
            headers={"Authorization": f"Bearer {admin_token}"},
        )

        assert response.status_code == 201

    @pytest.mark.asyncio
    async def test_create_package_sender_signature_not_written_to_signer_slot(
        self, client: AsyncClient, db, admin_user, admin_token: str
    ):
        """A shared field id must not carry the sender's image into a driver's slot.

        Field ids are numbered per template, so ``sig_1`` can be the sender's
        signature in one template and the driver's in another.
        """
        test_client = Client(
            name="Pkg Shared Sig Id Co",
            usdot_number="8820082",
            driver_count=5,
            vehicle_count=5,
        )
        await test_client.save(db)
        await _give_carrier_access(db, admin_user, test_client)

        sender_tpl = EsignTemplate(
            client_id=test_client.id,
            name="Rep Signs",
            category="contract",
            s3_key="docs/rep-signs.pdf",
            fields_definition={
                "sections": [
                    {
                        "id": "s1",
                        "title": "S1",
                        "fields": [
                            {
                                "id": "sig_1",
                                "label": "Signature",
                                "type": "signature",
                                "filled_by": "sender",
                            }
                        ],
                    }
                ]
            },
        )
        await sender_tpl.save(db)
        driver_tpl = EsignTemplate(
            client_id=test_client.id,
            name="Driver Signs",
            category="contract",
            s3_key="docs/driver-signs.pdf",
            fields_definition={
                "sections": [
                    {
                        "id": "s1",
                        "title": "S1",
                        "fields": [
                            {
                                "id": "sig_1",
                                "label": "Signature",
                                "type": "signature",
                                "filled_by": "signer",
                            }
                        ],
                    }
                ]
            },
        )
        await driver_tpl.save(db)

        response = await client.post(
            f"/api/v1/carriers/{test_client.id}/esign/packages",
            json={
                "template_ids": [sender_tpl.id, driver_tpl.id],
                "entity_type": "driver",
                "entity_id": 0,
                "signers": [
                    {"name": "Driver", "email": "driver@example.com", "order": 1}
                ],
                # What a client mapping one value to every template sharing
                # the id would send.
                "field_values": {
                    str(sender_tpl.id): {"sig_1": _SENDER_SIG_DATA_URI},
                    str(driver_tpl.id): {"sig_1": _SENDER_SIG_DATA_URI},
                },
            },
            headers={"Authorization": f"Bearer {admin_token}"},
        )

        assert response.status_code == 201
        agreements = (
            (
                await db.execute(
                    select(EsignAgreement).where(
                        EsignAgreement.template_id.in_([sender_tpl.id, driver_tpl.id])
                    )
                )
            )
            .scalars()
            .all()
        )
        by_template = {a.template_id: a.field_values or {} for a in agreements}
        assert by_template[sender_tpl.id]["sig_1"].startswith("data:image/png")
        assert "sig_1" not in by_template[driver_tpl.id]


class TestEsignTemplateLockAndCopy:
    """Tests for eSign template lock and copy endpoints (API #40)."""

    async def _make_client_and_template(
        self, db, admin_user, *, usdot: str, name: str = "Test Template"
    ) -> tuple:
        test_client = Client(
            name=f"Lock Test {usdot}",
            usdot_number=usdot,
            driver_count=1,
            vehicle_count=1,
        )
        await test_client.save(db)
        await _give_carrier_access(db, admin_user, test_client)
        template = EsignTemplate(
            client_id=test_client.id,
            name=name,
            category="contract",
            content_html="<p>Hello {{name}}</p>",
            fields_definition={
                "sections": [
                    {
                        "id": "s1",
                        "title": "S1",
                        "fields": [{"id": "name", "label": "Name", "type": "text"}],
                    }
                ],
                "signer_roles": [],
            },
        )
        await template.save(db)
        return test_client, template

    @pytest.mark.asyncio
    async def test_lock_template_sets_locked_at(
        self, client: AsyncClient, db, admin_user, admin_token: str
    ):
        """POST /lock sets locked_at and returns the template."""
        test_client, template = await self._make_client_and_template(
            db, admin_user, usdot="4010001"
        )

        response = await client.post(
            f"/api/v1/carriers/{test_client.id}/esign/templates/{template.id}/lock",
            headers={"Authorization": f"Bearer {admin_token}"},
        )

        assert response.status_code == 200
        data = response.json()
        assert data["locked_at"] is not None
        assert data["locked_by_id"] == admin_user.id

    @pytest.mark.asyncio
    async def test_lock_template_idempotent(
        self, client: AsyncClient, db, admin_user, admin_token: str
    ):
        """Calling /lock twice returns 200 both times without error."""
        test_client, template = await self._make_client_and_template(
            db, admin_user, usdot="4010002"
        )

        for _ in range(2):
            resp = await client.post(
                f"/api/v1/carriers/{test_client.id}/esign/templates/{template.id}/lock",
                headers={"Authorization": f"Bearer {admin_token}"},
            )
            assert resp.status_code == 200

    @pytest.mark.asyncio
    async def test_update_locked_template_returns_409(
        self, client: AsyncClient, db, admin_user, admin_token: str
    ):
        """PATCH on a locked template must return 409 Conflict."""
        test_client, template = await self._make_client_and_template(
            db, admin_user, usdot="4010003"
        )

        # Lock the template
        await client.post(
            f"/api/v1/carriers/{test_client.id}/esign/templates/{template.id}/lock",
            headers={"Authorization": f"Bearer {admin_token}"},
        )

        # Try to update
        response = await client.patch(
            f"/api/v1/carriers/{test_client.id}/esign/templates/{template.id}",
            json={"name": "New Name"},
            headers={"Authorization": f"Bearer {admin_token}"},
        )

        assert response.status_code == 409
        assert "locked" in response.json()["detail"].lower()

    @pytest.mark.asyncio
    async def test_delete_locked_template_succeeds(
        self, client: AsyncClient, db, admin_user, admin_token: str
    ):
        """DELETE on a locked template should still succeed (lock prevents edits, not deletion)."""
        test_client, template = await self._make_client_and_template(
            db, admin_user, usdot="4010004"
        )

        # Lock the template
        await client.post(
            f"/api/v1/carriers/{test_client.id}/esign/templates/{template.id}/lock",
            headers={"Authorization": f"Bearer {admin_token}"},
        )

        response = await client.delete(
            f"/api/v1/carriers/{test_client.id}/esign/templates/{template.id}",
            headers={"Authorization": f"Bearer {admin_token}"},
        )

        assert response.status_code == 204

    @pytest.mark.asyncio
    async def test_copy_locked_template_produces_unlocked_clone(
        self, client: AsyncClient, db, admin_user, admin_token: str
    ):
        """POST /copy on a locked template creates an unlocked copy."""
        test_client, template = await self._make_client_and_template(
            db, admin_user, usdot="4010005", name="Locked Original"
        )

        # Lock the source
        await client.post(
            f"/api/v1/carriers/{test_client.id}/esign/templates/{template.id}/lock",
            headers={"Authorization": f"Bearer {admin_token}"},
        )

        # Copy it
        response = await client.post(
            f"/api/v1/carriers/{test_client.id}/esign/templates/{template.id}/copy",
            headers={"Authorization": f"Bearer {admin_token}"},
        )

        assert response.status_code == 201
        data = response.json()
        assert data["locked_at"] is None
        assert data["locked_by_id"] is None
        assert "Copy" in data["name"]
        assert data["id"] != template.id

    @pytest.mark.asyncio
    async def test_copy_preserves_client_id(
        self, client: AsyncClient, db, admin_user, admin_token: str
    ):
        """Copy of a client-specific template preserves the same client_id."""
        test_client, template = await self._make_client_and_template(
            db, admin_user, usdot="4010006"
        )

        response = await client.post(
            f"/api/v1/carriers/{test_client.id}/esign/templates/{template.id}/copy",
            headers={"Authorization": f"Bearer {admin_token}"},
        )

        assert response.status_code == 201
        data = response.json()
        assert data["client_id"] == test_client.id

    @pytest.mark.asyncio
    async def test_listing_includes_locked_at(
        self, client: AsyncClient, db, admin_user, admin_token: str
    ):
        """Template listing response includes locked_at field."""
        test_client, template = await self._make_client_and_template(
            db, admin_user, usdot="4010007"
        )

        # Lock the template
        await client.post(
            f"/api/v1/carriers/{test_client.id}/esign/templates/{template.id}/lock",
            headers={"Authorization": f"Bearer {admin_token}"},
        )

        response = await client.get(
            f"/api/v1/carriers/{test_client.id}/esign/templates",
            headers={"Authorization": f"Bearer {admin_token}"},
        )

        assert response.status_code == 200
        items = response.json()["items"]
        found = next((t for t in items if t["id"] == template.id), None)
        assert found is not None
        assert found["locked_at"] is not None

    @pytest.mark.asyncio
    async def test_lock_template_without_permission_returns_403(
        self, client: AsyncClient, db, admin_user, test_user, test_token: str
    ):
        """A user with no ESIGN_TEMPLATES_LOCK permission gets 403 on /lock."""
        test_client, template = await self._make_client_and_template(
            db, admin_user, usdot="4010008"
        )
        # Attach test_user to the client so ClientDep passes, but give no
        # carrier role that grants esign.templates.lock.
        from fleetmule_core.models.carrier import UserClientMembership

        membership = UserClientMembership(
            user_id=test_user.id,
            client_id=test_client.id,
        )
        await membership.save(db)

        response = await client.post(
            f"/api/v1/carriers/{test_client.id}/esign/templates/{template.id}/lock",
            headers={"Authorization": f"Bearer {test_token}"},
        )

        assert response.status_code == 403


class TestEsignGlobalTemplateLockCopy:
    """Tests for global eSign template lock and copy endpoints."""

    async def _make_global_template(
        self, db, *, name: str = "Global Test Template"
    ) -> EsignTemplate:
        template = EsignTemplate(
            client_id=None,
            is_global=True,
            name=name,
            category="contract",
            content_html="<p>Hello {{name}}</p>",
            fields_definition={
                "sections": [
                    {
                        "id": "s1",
                        "title": "S1",
                        "fields": [{"id": "name", "label": "Name", "type": "text"}],
                    }
                ],
                "signer_roles": [],
            },
        )
        await template.save(db)
        return template

    @pytest.mark.asyncio
    async def test_lock_global_template_sets_locked_at(
        self, client: AsyncClient, db, super_admin_user, super_admin_token: str
    ):
        """POST /lock sets locked_at and locked_by_id, returns 200."""
        template = await self._make_global_template(db, name="Lock SetTest Global")

        response = await client.post(
            f"/api/v1/esign/global-templates/{template.id}/lock",
            headers={"Authorization": f"Bearer {super_admin_token}"},
        )

        assert response.status_code == 200
        data = response.json()
        assert data["locked_at"] is not None
        assert data["locked_by_id"] == super_admin_user.id

    @pytest.mark.asyncio
    async def test_lock_global_template_idempotent(
        self, client: AsyncClient, db, super_admin_token: str
    ):
        """Calling /lock twice on a global template returns 200 both times."""
        template = await self._make_global_template(db, name="Idempotent Lock Global")

        first_resp = await client.post(
            f"/api/v1/esign/global-templates/{template.id}/lock",
            headers={"Authorization": f"Bearer {super_admin_token}"},
        )
        assert first_resp.status_code == 200
        first_locked_at = first_resp.json()["locked_at"]

        second_resp = await client.post(
            f"/api/v1/esign/global-templates/{template.id}/lock",
            headers={"Authorization": f"Bearer {super_admin_token}"},
        )
        assert second_resp.status_code == 200
        assert second_resp.json()["locked_at"] == first_locked_at

    @pytest.mark.asyncio
    async def test_update_locked_global_template_returns_409(
        self, client: AsyncClient, db, super_admin_token: str
    ):
        """PATCH on a locked global template must return 409 Conflict."""
        template = await self._make_global_template(db, name="Update Lock Test Global")

        await client.post(
            f"/api/v1/esign/global-templates/{template.id}/lock",
            headers={"Authorization": f"Bearer {super_admin_token}"},
        )

        response = await client.patch(
            f"/api/v1/esign/global-templates/{template.id}",
            json={"name": "Should Fail"},
            headers={"Authorization": f"Bearer {super_admin_token}"},
        )

        assert response.status_code == 409
        assert "locked" in response.json()["detail"].lower()

    @pytest.mark.asyncio
    async def test_delete_locked_global_template_succeeds(
        self, client: AsyncClient, db, super_admin_token: str
    ):
        """DELETE on a locked global template should still succeed (lock prevents edits, not deletion)."""
        template = await self._make_global_template(db, name="Delete Lock Test Global")

        await client.post(
            f"/api/v1/esign/global-templates/{template.id}/lock",
            headers={"Authorization": f"Bearer {super_admin_token}"},
        )

        response = await client.delete(
            f"/api/v1/esign/global-templates/{template.id}",
            headers={"Authorization": f"Bearer {super_admin_token}"},
        )

        assert response.status_code == 204

    @pytest.mark.asyncio
    async def test_copy_global_template_produces_unlocked_clone(
        self, client: AsyncClient, db, super_admin_token: str
    ):
        """POST /copy returns 201 with an unlocked global clone whose name ends with '(Copy)'."""
        template = await self._make_global_template(db, name="Copy Source Global")

        await client.post(
            f"/api/v1/esign/global-templates/{template.id}/lock",
            headers={"Authorization": f"Bearer {super_admin_token}"},
        )

        response = await client.post(
            f"/api/v1/esign/global-templates/{template.id}/copy",
            headers={"Authorization": f"Bearer {super_admin_token}"},
        )

        assert response.status_code == 201
        data = response.json()
        assert data["locked_at"] is None
        assert data["locked_by_id"] is None
        assert data["is_global"] is True
        assert data["client_id"] is None
        assert data["name"].endswith("(Copy)")
        assert data["id"] != template.id

    @pytest.mark.asyncio
    async def test_lock_global_template_not_found_returns_404(
        self, client: AsyncClient, db, super_admin_token: str
    ):
        """POST /lock on a non-existent global template returns 404."""
        response = await client.post(
            "/api/v1/esign/global-templates/999999/lock",
            headers={"Authorization": f"Bearer {super_admin_token}"},
        )

        assert response.status_code == 404


class TestSigningModeCRUD:
    """Test signing_mode column round-trip through create/update/read (ESIGN-M1-2)."""

    @pytest.mark.asyncio
    async def test_create_template_without_signing_mode_defaults_to_guided(
        self, client: AsyncClient, db, admin_user, admin_token: str
    ):
        """Creating a template without signing_mode → reads back as 'guided'."""
        test_client = Client(
            name="Default Mode Co",
            usdot_number="5661001",
            driver_count=5,
            vehicle_count=5,
        )
        await test_client.save(db)
        await _give_carrier_access(db, admin_user, test_client)

        response = await client.post(
            f"/api/v1/carriers/{test_client.id}/esign/templates",
            json={
                "name": "Default Mode Template",
                "s3_key": f"clients/{test_client.id}/docs/default-mode.pdf",
            },
            headers={"Authorization": f"Bearer {admin_token}"},
        )

        assert response.status_code == 201
        data = response.json()
        assert data["signing_mode"] == "guided"

    @pytest.mark.asyncio
    async def test_create_template_with_inline_signing_mode_round_trips(
        self, client: AsyncClient, db, admin_user, admin_token: str
    ):
        """Creating a template with signing_mode='inline' round-trips correctly."""
        test_client = Client(
            name="Inline Mode Co",
            usdot_number="5661002",
            driver_count=5,
            vehicle_count=5,
        )
        await test_client.save(db)
        await _give_carrier_access(db, admin_user, test_client)

        response = await client.post(
            f"/api/v1/carriers/{test_client.id}/esign/templates",
            json={
                "name": "Inline Mode Template",
                "s3_key": f"clients/{test_client.id}/docs/inline-mode.pdf",
                "signing_mode": "inline",
            },
            headers={"Authorization": f"Bearer {admin_token}"},
        )

        assert response.status_code == 201
        data = response.json()
        assert data["signing_mode"] == "inline"

    @pytest.mark.asyncio
    async def test_read_template_includes_signing_mode_field(
        self, client: AsyncClient, db, admin_user, admin_token: str
    ):
        """GET template detail returns signing_mode in the response schema."""
        test_client = Client(
            name="Read Mode Co",
            usdot_number="5661003",
            driver_count=5,
            vehicle_count=5,
        )
        await test_client.save(db)
        await _give_carrier_access(db, admin_user, test_client)

        # Create directly via DB with explicit inline mode
        template = EsignTemplate(
            client_id=test_client.id,
            name="Read Mode Template",
            category="contract",
            s3_key="docs/read-mode.pdf",
            fields_definition={},
            signing_mode="inline",
        )
        await template.save(db)

        response = await client.get(
            f"/api/v1/carriers/{test_client.id}/esign/templates/{template.id}",
            headers={"Authorization": f"Bearer {admin_token}"},
        )

        assert response.status_code == 200
        data = response.json()
        assert "signing_mode" in data
        assert data["signing_mode"] == "inline"

    @pytest.mark.asyncio
    async def test_update_signing_mode_from_guided_to_inline(
        self, client: AsyncClient, db, admin_user, admin_token: str
    ):
        """PATCH signing_mode from 'guided' to 'inline' persists correctly."""
        test_client = Client(
            name="Patch Mode Co",
            usdot_number="5661004",
            driver_count=5,
            vehicle_count=5,
        )
        await test_client.save(db)
        await _give_carrier_access(db, admin_user, test_client)

        # Create template with default (guided) mode
        create_resp = await client.post(
            f"/api/v1/carriers/{test_client.id}/esign/templates",
            json={
                "name": "Patch Mode Template",
                "s3_key": f"clients/{test_client.id}/docs/patch-mode.pdf",
            },
            headers={"Authorization": f"Bearer {admin_token}"},
        )
        assert create_resp.status_code == 201
        template_id = create_resp.json()["id"]
        assert create_resp.json()["signing_mode"] == "guided"

        # Patch to inline
        patch_resp = await client.patch(
            f"/api/v1/carriers/{test_client.id}/esign/templates/{template_id}",
            json={"signing_mode": "inline"},
            headers={"Authorization": f"Bearer {admin_token}"},
        )
        assert patch_resp.status_code == 200
        assert patch_resp.json()["signing_mode"] == "inline"

    @pytest.mark.asyncio
    async def test_update_signing_mode_from_inline_back_to_guided(
        self, client: AsyncClient, db, admin_user, admin_token: str
    ):
        """PATCH signing_mode from 'inline' back to 'guided' persists correctly."""
        test_client = Client(
            name="Round Trip Mode Co",
            usdot_number="5661005",
            driver_count=5,
            vehicle_count=5,
        )
        await test_client.save(db)
        await _give_carrier_access(db, admin_user, test_client)

        # Create template with inline mode
        create_resp = await client.post(
            f"/api/v1/carriers/{test_client.id}/esign/templates",
            json={
                "name": "Round Trip Template",
                "s3_key": f"clients/{test_client.id}/docs/round-trip.pdf",
                "signing_mode": "inline",
            },
            headers={"Authorization": f"Bearer {admin_token}"},
        )
        assert create_resp.status_code == 201
        template_id = create_resp.json()["id"]

        # Patch back to guided
        patch_resp = await client.patch(
            f"/api/v1/carriers/{test_client.id}/esign/templates/{template_id}",
            json={"signing_mode": "guided"},
            headers={"Authorization": f"Bearer {admin_token}"},
        )
        assert patch_resp.status_code == 200
        assert patch_resp.json()["signing_mode"] == "guided"

    @pytest.mark.asyncio
    async def test_create_template_with_choice_signing_mode_round_trips(
        self, client: AsyncClient, db, admin_user, admin_token: str
    ):
        """Creating a template with signing_mode='choice' round-trips correctly."""
        test_client = Client(
            name="Choice Mode Co",
            usdot_number="5661007",
            driver_count=5,
            vehicle_count=5,
        )
        await test_client.save(db)
        await _give_carrier_access(db, admin_user, test_client)

        response = await client.post(
            f"/api/v1/carriers/{test_client.id}/esign/templates",
            json={
                "name": "Choice Mode Template",
                "s3_key": f"clients/{test_client.id}/docs/choice-mode.pdf",
                "signing_mode": "choice",
            },
            headers={"Authorization": f"Bearer {admin_token}"},
        )

        assert response.status_code == 201
        data = response.json()
        assert data["signing_mode"] == "choice"

    @pytest.mark.asyncio
    async def test_update_signing_mode_to_choice(
        self, client: AsyncClient, db, admin_user, admin_token: str
    ):
        """PATCH signing_mode to 'choice' from 'guided' persists correctly."""
        test_client = Client(
            name="Patch To Choice Co",
            usdot_number="5661008",
            driver_count=5,
            vehicle_count=5,
        )
        await test_client.save(db)
        await _give_carrier_access(db, admin_user, test_client)

        # Create template with default (guided) mode
        create_resp = await client.post(
            f"/api/v1/carriers/{test_client.id}/esign/templates",
            json={
                "name": "Patch To Choice Template",
                "s3_key": f"clients/{test_client.id}/docs/patch-choice.pdf",
            },
            headers={"Authorization": f"Bearer {admin_token}"},
        )
        assert create_resp.status_code == 201
        template_id = create_resp.json()["id"]
        assert create_resp.json()["signing_mode"] == "guided"

        # Patch to choice
        patch_resp = await client.patch(
            f"/api/v1/carriers/{test_client.id}/esign/templates/{template_id}",
            json={"signing_mode": "choice"},
            headers={"Authorization": f"Bearer {admin_token}"},
        )
        assert patch_resp.status_code == 200
        assert patch_resp.json()["signing_mode"] == "choice"

    @pytest.mark.asyncio
    async def test_orm_default_for_signing_mode_is_guided(self, db):
        """Template row created directly via ORM without signing_mode resolves to 'guided'."""
        test_client = Client(
            name="ORM Default Co",
            usdot_number="5661006",
            driver_count=5,
            vehicle_count=5,
        )
        await test_client.save(db)

        template = EsignTemplate(
            client_id=test_client.id,
            name="ORM Default Template",
            category="contract",
            s3_key="docs/orm-default.pdf",
            fields_definition={},
        )
        await template.save(db)

        # Reload from DB to confirm the persisted value
        reloaded = await EsignTemplate.find(db, template.id)
        assert reloaded is not None
        assert reloaded.signing_mode == "guided"


# ---------------------------------------------------------------------------
# Helpers for the value_key signing integration test
# ---------------------------------------------------------------------------


def _make_base_pdf_bytes() -> bytes:
    """Create a minimal single-page blank PDF with ReportLab (no file I/O)."""
    from io import BytesIO

    from reportlab.lib.pagesizes import letter
    from reportlab.pdfgen import canvas as rl_canvas

    buf = BytesIO()
    c = rl_canvas.Canvas(buf, pagesize=letter)
    c.showPage()
    c.save()
    return buf.getvalue()


def _make_minimal_pdf_bytes() -> bytes:
    """Minimal hand-crafted 1-page PDF used for S3 stubs that don't need to be real."""
    return (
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


def _mock_s3_for_value_key_test(base_pdf_bytes: bytes):
    """Return a MagicMock S3 service that serves *base_pdf_bytes* on download."""
    from unittest.mock import MagicMock

    s3 = MagicMock()
    s3.object_exists.return_value = False
    s3.upload_file.return_value = True
    s3.get_presigned_download_url.return_value = "https://s3.example.com/signed"
    s3.download_file.return_value = base_pdf_bytes
    return s3


# ---------------------------------------------------------------------------
# Integration test: pdf_overlay template with value_key reuse signs end-to-end
# ---------------------------------------------------------------------------


class TestValueKeySigningIntegration:
    """End-to-end signing flow for a pdf_overlay template that reuses value_key.

    The overlay_config places two text fields: one primary and one that reuses
    the primary via value_key.  The test signs the document and asserts that
    the final artifact is a non-empty valid PDF.
    """

    @pytest.mark.asyncio
    async def test_sign_pdf_overlay_with_value_key_produces_non_empty_pdf(
        self, client: AsyncClient, db
    ):
        """Signing a pdf_overlay template whose overlay_config uses value_key succeeds.

        Both fields reference 'driver_full_name' via value_key.  The signer
        submits only 'driver_full_name' in field_values.  The generated
        artifact must be a non-empty application/pdf response.
        """
        from unittest.mock import MagicMock, patch

        from fleetmule_core.models.esign import RendererType

        test_carrier = Client(
            name="Value Key Sign Co",
            usdot_number="5662001",
            driver_count=5,
            vehicle_count=5,
        )
        await test_carrier.save(db)

        # overlay_config: two text placements — n1 is primary, n2 reuses n1
        overlay_config = {
            "fields": {
                "n1": {"page": 0, "x": 72, "y": 700, "font_size": 10},
                "n2": {
                    "page": 0,
                    "x": 72,
                    "y": 660,
                    "font_size": 10,
                    "value_key": "n1",
                },
            }
        }

        template = EsignTemplate(
            client_id=test_carrier.id,
            name="Value Key Template",
            category="contract",
            s3_key=f"clients/{test_carrier.id}/value-key-test.pdf",
            renderer_type=RendererType.pdf_overlay,
            overlay_config=overlay_config,
            fields_definition={
                "sections": [
                    {
                        "id": "sec1",
                        "title": "Driver Info",
                        "fields": [
                            {
                                "id": "n1",
                                "label": "Full Name",
                                "type": "text",
                                "required": False,
                                "signer_role": "driver",
                            }
                        ],
                    }
                ],
                "signer_roles": [{"role": "driver", "order": 1}],
            },
        )
        await template.save(db)

        agreement = EsignAgreement(
            client_id=test_carrier.id,
            template_id=template.id,
            entity_type="driver",
            entity_id=1,
            status="pending",
        )
        await agreement.save(db)

        signer = EsignSigner(
            agreement_id=agreement.id,
            name="Value Key Signer",
            email="vk@example.com",
            status="pending",
            order=1,
        )
        await signer.save(db)

        base_pdf = _make_base_pdf_bytes()
        sig_stub = _make_minimal_pdf_bytes()

        mock_s3 = _mock_s3_for_value_key_test(base_pdf)
        mock_pdf = MagicMock()
        # generate_overlay_pdf runs for real (not mocked here); only the
        # signatures-page and upload steps are stubbed out.
        mock_pdf.generate_signatures_page_pdf.return_value = sig_stub

        payload = {
            "signer_name": "Value Key Signer",
            "signature_data": "data:image/png;base64,iVBORw0KGgoAAAANSUhEUgAAAAUA",
            "user_agent": "Mozilla/5.0",
            "field_values": {"n1": "Jane Doe"},
        }

        # Patch S3 and the signatures-page helper; let generate_overlay_pdf run real
        with (
            patch(
                "fleetmule_core.integrations.s3.get_s3_service",
                return_value=mock_s3,
            ),
            patch(
                "fleetmule_core.services.docs.pdf.pdf_service.generate_signatures_page_pdf",
                new=mock_pdf.generate_signatures_page_pdf,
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
        data = response.json()
        assert data["status"] == "success"

        # Verify S3 upload was called (signing produced an artifact)
        upload_calls = mock_s3.upload_file.call_args_list
        assert len(upload_calls) >= 1
        # upload_file is called with keyword arg file_content=<bytes>
        uploaded_bytes = upload_calls[0].kwargs.get("file_content")
        assert uploaded_bytes is not None
        assert len(uploaded_bytes) > 0
        assert uploaded_bytes[:4] == b"%PDF"

    @pytest.mark.asyncio
    async def test_sign_pdf_overlay_with_value_key_field_values_stored(
        self, client: AsyncClient, db
    ):
        """Field values submitted by the signer are stored on the agreement."""
        from unittest.mock import MagicMock, patch

        from fleetmule_core.models.esign import RendererType

        test_carrier = Client(
            name="Value Key Store Co",
            usdot_number="5662002",
            driver_count=5,
            vehicle_count=5,
        )
        await test_carrier.save(db)

        overlay_config = {
            "fields": {
                "primary_name": {"page": 0, "x": 72, "y": 700, "font_size": 10},
                "linked_name": {
                    "page": 0,
                    "x": 72,
                    "y": 650,
                    "font_size": 10,
                    "value_key": "primary_name",
                },
            }
        }

        template = EsignTemplate(
            client_id=test_carrier.id,
            name="Store Test Template",
            category="contract",
            s3_key=f"clients/{test_carrier.id}/store-test.pdf",
            renderer_type=RendererType.pdf_overlay,
            overlay_config=overlay_config,
            fields_definition={
                "sections": [
                    {
                        "id": "main",
                        "title": "Main",
                        "fields": [
                            {
                                "id": "primary_name",
                                "label": "Name",
                                "type": "text",
                                "required": False,
                                "signer_role": "driver",
                            }
                        ],
                    }
                ],
                "signer_roles": [{"role": "driver", "order": 1}],
            },
        )
        await template.save(db)

        agreement = EsignAgreement(
            client_id=test_carrier.id,
            template_id=template.id,
            entity_type="driver",
            entity_id=1,
            status="pending",
        )
        await agreement.save(db)

        signer = EsignSigner(
            agreement_id=agreement.id,
            name="Store Signer",
            email="store@example.com",
            status="pending",
            order=1,
        )
        await signer.save(db)

        base_pdf = _make_base_pdf_bytes()
        sig_stub = _make_minimal_pdf_bytes()
        mock_s3 = _mock_s3_for_value_key_test(base_pdf)
        mock_pdf = MagicMock()
        mock_pdf.generate_signatures_page_pdf.return_value = sig_stub

        payload = {
            "signer_name": "Store Signer",
            "signature_data": "data:image/png;base64,iVBORw0KGgoAAAANSUhEUgAAAAUA",
            "user_agent": "Mozilla/5.0",
            "field_values": {"primary_name": "Alice Wonder"},
        }

        with (
            patch(
                "fleetmule_core.integrations.s3.get_s3_service",
                return_value=mock_s3,
            ),
            patch(
                "fleetmule_core.services.docs.pdf.pdf_service.generate_signatures_page_pdf",
                new=mock_pdf.generate_signatures_page_pdf,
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

        # Reload from DB to verify persistence
        await db.refresh(agreement)
        assert agreement.field_values is not None
        assert agreement.field_values.get("primary_name") == "Alice Wonder"
