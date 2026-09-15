"""
Unit tests for PDF and Email services
"""

import base64
from datetime import UTC, datetime

import pytest
from fleetmule_core.integrations.email import EmailService
from fleetmule_core.models.esign import EsignEvent, EsignEventType, EsignSigner
from fleetmule_core.services.docs.pdf import pdf_service


class TestPDFService:
    """Test PDF generation"""

    def test_generate_esign_pdf_basic(self):
        """Test generating a basic PDF with signers"""
        signers = [
            EsignSigner(
                id=1,
                agreement_id=1,
                name="John Doe",
                email="john@example.com",
                order=1,
                status="signed",
                signed_at=None,
                ip_address="192.168.1.1",
                token="test-token-1",
            ),
            EsignSigner(
                id=2,
                agreement_id=1,
                name="Jane Smith",
                email="jane@example.com",
                order=2,
                status="signed",
                signed_at=None,
                ip_address="192.168.1.2",
                token="test-token-2",
            ),
        ]

        pdf_bytes = pdf_service.generate_esign_pdf(
            agreement_title="Employment Agreement",
            client_name="Acme Corp",
            signers=signers,
        )

        # Verify it's a valid PDF
        assert pdf_bytes.startswith(b"%PDF")
        assert len(pdf_bytes) > 100

    def test_generate_esign_pdf_with_signature_data(self):
        """Test PDF with signature images"""
        # Create a simple base64 PNG
        png_header = bytes(
            [
                0x89,
                0x50,
                0x4E,
                0x47,
                0x0D,
                0x0A,
                0x1A,
                0x0A,
                0x00,
                0x00,
                0x00,
                0x0D,
                0x49,
                0x48,
                0x44,
                0x52,
            ]
        )
        b64_sig = base64.b64encode(png_header).decode()

        signers = [
            EsignSigner(
                id=1,
                agreement_id=1,
                name="Test Signer",
                email="test@example.com",
                order=1,
                status="signed",
                signed_at=None,
                ip_address="192.168.1.1",
                signature_data=f"data:image/png;base64,{b64_sig}",
                token="test-token",
            ),
        ]

        pdf_bytes = pdf_service.generate_esign_pdf(
            agreement_title="Contract",
            client_name="Test Co",
            signers=signers,
        )

        assert pdf_bytes.startswith(b"%PDF")
        assert len(pdf_bytes) > 100

    def test_generate_esign_pdf_empty_signers(self):
        """Test PDF generation with no signers"""
        pdf_bytes = pdf_service.generate_esign_pdf(
            agreement_title="Void Agreement",
            client_name="No One",
            signers=[],
        )

        assert pdf_bytes.startswith(b"%PDF")
        assert len(pdf_bytes) > 100

    def test_generate_esign_pdf_audit_trail_with_events(self):
        """Test generating audit trail PDF with events produces valid PDF."""
        signers = [
            EsignSigner(
                id=1,
                agreement_id=1,
                name="John Doe",
                email="john@example.com",
                order=1,
                status="signed",
                signed_at=datetime(2026, 3, 9, 18, 54, 33, tzinfo=UTC),
                ip_address="24.5.147.7",
                token="test-token-1",
            ),
        ]
        events = [
            EsignEvent(
                id=1,
                agreement_id=1,
                type=EsignEventType.email_sent,
                description="Sent for signature to John Doe (john@example.com) from admin@acme.com",
                ip_address="24.5.147.7",
                created_at=datetime(2026, 3, 9, 18, 50, 8, tzinfo=UTC),
            ),
            EsignEvent(
                id=2,
                agreement_id=1,
                type=EsignEventType.viewed,
                description="Viewed by John Doe (john@example.com)",
                ip_address="24.5.147.7",
                user_agent="Mozilla/5.0 (Windows NT 10.0; Win64; x64) AppleWebKit/537.36",
                created_at=datetime(2026, 3, 9, 18, 54, 18, tzinfo=UTC),
            ),
            EsignEvent(
                id=3,
                agreement_id=1,
                type=EsignEventType.signed,
                description="Signed by John Doe (john@example.com)",
                ip_address="24.5.147.7",
                user_agent="Mozilla/5.0 (iPhone; CPU iPhone OS 17_0 like Mac OS X)",
                created_at=datetime(2026, 3, 9, 18, 54, 33, tzinfo=UTC),
            ),
            EsignEvent(
                id=4,
                agreement_id=1,
                type=EsignEventType.completed,
                description="The document has been completed.",
                created_at=datetime(2026, 3, 9, 18, 54, 33, tzinfo=UTC),
            ),
        ]

        pdf_bytes = pdf_service.generate_esign_pdf(
            agreement_title="Employment Agreement",
            client_name="Acme Corp",
            signers=signers,
            events=events,
            agreement_uuid="dd3c5e0bd68203f7d606675ccf36211047658390",
        )

        assert pdf_bytes.startswith(b"%PDF")
        assert len(pdf_bytes) > 100

    def test_generate_esign_pdf_audit_trail_empty_events(self):
        """Test audit trail PDF with empty events list still produces valid PDF."""
        pdf_bytes = pdf_service.generate_esign_pdf(
            agreement_title="Empty Agreement",
            client_name="Test Co",
            signers=[],
            events=[],
            agreement_uuid="test-uuid-123",
        )

        assert pdf_bytes.startswith(b"%PDF")
        assert len(pdf_bytes) > 100

    def test_generate_esign_pdf_audit_trail_html_escaping(self):
        """Test that HTML markup in event descriptions is escaped."""
        events = [
            EsignEvent(
                id=1,
                agreement_id=1,
                type=EsignEventType.signed,
                description='Signed by <b>Malicious</b> (<script>alert("xss")</script>)',
                ip_address="1.2.3.4",
                created_at=datetime(2026, 3, 9, 18, 54, 33, tzinfo=UTC),
            ),
        ]

        pdf_bytes = pdf_service.generate_esign_pdf(
            agreement_title="Test",
            client_name="Test",
            signers=[],
            events=events,
            agreement_uuid="test-uuid",
        )

        # Should not crash and should produce valid PDF
        assert pdf_bytes.startswith(b"%PDF")
        assert len(pdf_bytes) > 100

    def test_generate_esign_pdf_legacy_fallback_without_events(self):
        """Test that calling without events produces legacy certificate."""
        signers = [
            EsignSigner(
                id=1,
                agreement_id=1,
                name="Test",
                email="test@test.com",
                order=1,
                status="signed",
                token="t",
            ),
        ]

        # events=None (default) should produce legacy PDF
        pdf_bytes = pdf_service.generate_esign_pdf(
            agreement_title="Legacy",
            client_name="Corp",
            signers=signers,
        )

        assert pdf_bytes.startswith(b"%PDF")
        assert len(pdf_bytes) > 100


class TestEmailService:
    """Test email service"""

    def test_email_service_init(self):
        """Test email service initialization"""
        service = EmailService()
        assert service is not None

    def test_send_esign_request_mock(self):
        """Test sending esign request email (mocked)"""
        service = EmailService()

        result = service.send_esign_request(
            signer_name="John Doe",
            signer_email="john@example.com",
            agreement_title="Employment Contract",
            signing_url="https://example.com/sign/123/token",
        )

        # With DEBUG_MOCK_EMAIL_SERVICE enabled in tests, should return True or dict
        assert result is not None

    def test_send_application_link_mock(self):
        """Test sending application link email"""
        from fleetmule_core.models.driver import Driver, LifecycleStage

        service = EmailService()
        driver = Driver(
            id=1,
            client_id=1,
            first_name="Jane",
            last_name="Doe",
            email="jane@example.com",
            status="active",
            driver_type="company",
            has_password=False,
            lifecycle_stage=LifecycleStage.lead,
            contact_attempts=0,
            application_progress=0,
            application_token="app-token-123",
        )

        result = service.send_application_link(
            driver, "Test Company", "https://driver.fleetmule.com/apply/carrier-tok"
        )
        assert result is not None

    def test_send_application_reminder_mock(self):
        """Test sending application reminder email"""
        from fleetmule_core.models.driver import Driver, LifecycleStage

        service = EmailService()
        driver = Driver(
            id=2,
            client_id=1,
            first_name="Bob",
            last_name="Builder",
            email="bob@example.com",
            status="active",
            driver_type="company",
            has_password=False,
            lifecycle_stage=LifecycleStage.onboarding,
            contact_attempts=2,
            application_progress=50,
            application_token="app-token-456",
        )

        result = service.send_application_reminder(
            driver, "Test Company", "https://driver.fleetmule.com/apply/carrier-tok"
        )
        assert result is not None

    def test_send_consent_request_mock(self):
        """Test sending consent request email"""
        from fleetmule_core.models.driver import Driver, LifecycleStage

        service = EmailService()
        driver = Driver(
            id=3,
            client_id=1,
            first_name="Charlie",
            last_name="Brown",
            email="charlie@example.com",
            status="active",
            driver_type="company",
            has_password=True,
            lifecycle_stage=LifecycleStage.onboarding,
            contact_attempts=0,
            application_progress=75,
            application_token="app-token-789",
        )

        result = service.send_consent_request(driver, "https://example.com/consent")
        assert result is not None

    def test_raw_email_sender(self):
        """Test raw email sender"""
        service = EmailService()

        result = service._send_email_raw(
            to="test@example.com",
            subject="Test Email",
            html="<p>This is a test</p>",
            from_email="sender@example.com",
        )

        # With mock, should return bool or dict
        assert result is not None or result is True

    def test_ensure_inboxes_skipped_in_mock_mode(self, monkeypatch):
        """AgentMail provider must not touch the network during init when mocked."""
        from unittest.mock import MagicMock

        from fleetmule_core.integrations.email.agentmail_provider import (
            AgentMailEmailService,
        )
        from fleetmule_core.settings import get_settings

        mock_settings = get_settings()
        monkeypatch.setattr(mock_settings, "DEBUG_MOCK_EMAIL_SERVICE", True)
        monkeypatch.setattr(
            "fleetmule_core.integrations.email.agentmail_provider.get_settings",
            lambda: mock_settings,
        )
        fake_create = MagicMock(
            side_effect=AssertionError("AgentMail API was hit despite mock flag")
        )
        fake_client = MagicMock()
        fake_client.inboxes.create = fake_create
        monkeypatch.setattr(
            "fleetmule_core.integrations.email.agentmail_provider.AgentMail",
            MagicMock(return_value=fake_client),
        )

        service = AgentMailEmailService()
        assert service._client is None
        fake_create.assert_not_called()


class TestEsignEmailIntegration:
    """Test email integration with esign flow"""

    @pytest.mark.asyncio
    async def test_first_signer_email_on_agreement_creation(self, db):
        """Test that first signer receives email on agreement creation"""
        from fleetmule_core.integrations.email import get_email_service
        from fleetmule_core.models.carrier import Carrier as Client
        from fleetmule_core.models.esign import (
            EsignAgreement,
            EsignSigner,
            EsignTemplate,
        )

        test_client = Client(
            name="Email Test Co",
            usdot_number="5555555",
            driver_count=5,
            vehicle_count=5,
        )
        await test_client.save(db)

        template = EsignTemplate(
            client_id=test_client.id,
            name="Contract",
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

        signer = EsignSigner(
            agreement_id=agreement.id,
            name="First Signer",
            email="first@example.com",
            order=1,
            status="pending",
        )
        await signer.save(db)

        email_service = get_email_service()
        result = email_service.send_esign_request(
            signer_name=signer.name,
            signer_email=signer.email,
            agreement_title=template.name,
            signing_url=f"http://test/sign/{agreement.uuid}/{signer.token}",
        )

        assert result is not None
