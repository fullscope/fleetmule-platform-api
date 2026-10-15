"""
Integration tests: bounced email / invalid phone return 422 instead of 500.

Issue A: POST /carriers/{id}/esign/packages — MessageRejectedError → 422
Issue A2: POST /carriers/{id}/esign/agreements — MessageRejectedError → 422, no orphaned rows
Issue B: POST /carriers/{id}/candidates/{id}/send-consents — SmsInvalidNumberError → 422
Issue C: POST /carriers/{id}/candidates/{id}/send-application — SmsInvalidNumberError → 422
"""

from unittest.mock import AsyncMock, MagicMock, patch

import pytest
from fleetmule_core.integrations.sms.base import SmsInvalidNumberError
from fleetmule_core.models.carrier import Carrier as Client
from fleetmule_core.models.carrier import UserClientMembership
from fleetmule_core.models.driver import Driver, DriverStatus
from fleetmule_core.models.esign import EsignAgreement, EsignSigner, EsignTemplate
from fleetmule_core.models.user import User
from fleetmule_core.rbac.carrier_role_service import auto_assign_carrier_owner
from httpx import AsyncClient
from sqlalchemy.ext.asyncio import AsyncSession
from sqlmodel import select

# ---------------------------------------------------------------------------
# Shared helpers
# ---------------------------------------------------------------------------


async def _make_carrier(
    db: AsyncSession, *, usdot: str, name: str = "Test Carrier"
) -> Client:
    carrier = Client(
        name=name,
        usdot_number=usdot,
        driver_count=0,
        vehicle_count=0,
        # Inviting a candidate sends the carrier's own apply link, so it has to
        # be live — send-application 422s otherwise rather than mailing a link
        # that lands on "not accepting applications".
        public_application_enabled=True,
    )
    await carrier.save(db)
    return carrier


async def _give_access(db: AsyncSession, user: User, carrier: Client) -> None:
    m = UserClientMembership(
        user_id=user.id,
        client_id=carrier.id,
        access_scope="full",
    )
    await m.save(db)
    await auto_assign_carrier_owner(db, user=user, carrier=carrier)


async def _make_candidate(
    db: AsyncSession,
    client_id: int,
    *,
    phone: str = "+12025550100",
    email: str = "candidate@example.com",
) -> Driver:
    driver = Driver(
        client_id=client_id,
        first_name="Test",
        last_name="Candidate",
        phone=phone,
        email=email,
        status=DriverStatus.screening,
    )
    await driver.save(db)
    return driver


async def _make_esign_template(db: AsyncSession, client_id: int) -> EsignTemplate:
    template = EsignTemplate(
        client_id=client_id,
        name="Test Contract",
        category="contract",
        s3_key="esign/test.pdf",
        fields_definition={},
    )
    await template.save(db)
    return template


# ---------------------------------------------------------------------------
# Issue A: esign package creation — bounced email → 422
# ---------------------------------------------------------------------------


class TestEsignPackageCreateBouncedEmail:
    """POST /api/v1/carriers/{client_id}/esign/packages bounced email returns 422."""

    @pytest.mark.asyncio
    async def test_create_package_bounced_email_returns_422(
        self,
        client: AsyncClient,
        db: AsyncSession,
        admin_user: User,
        admin_token: str,
    ):
        """MessageRejectedError from AgentMail must return 422 with actionable detail."""
        from agentmail.messages.errors.message_rejected_error import (
            MessageRejectedError,
        )
        from agentmail.types.error_response import ErrorResponse

        carrier = await _make_carrier(db, usdot="ESIGN422001")
        await _give_access(db, admin_user, carrier)
        template = await _make_esign_template(db, carrier.id)

        bounced_email = "bounced@blocked.example.com"

        # Build a realistic ErrorResponse body for the rejection
        mock_body = MagicMock(spec=ErrorResponse)
        mock_body.__str__ = lambda s: "Recipient(s) blocked: bounced (bounced)"
        rejected_error = MessageRejectedError(body=mock_body)

        package_payload = {
            "template_ids": [template.id],
            "entity_type": "driver",
            "entity_id": 0,
            "signers": [{"name": "Bounced Signer", "email": bounced_email, "order": 1}],
        }

        # get_email_service is imported inline inside create_package; patch at source
        with patch(
            "fleetmule_core.integrations.email.get_email_service"
        ) as mock_get_email:
            mock_email_svc = MagicMock()
            mock_email_svc.send_esign_package_request.side_effect = rejected_error
            mock_get_email.return_value = mock_email_svc

            response = await client.post(
                f"/api/v1/carriers/{carrier.id}/esign/packages",
                json=package_payload,
                headers={"Authorization": f"Bearer {admin_token}"},
            )

        assert response.status_code == 422
        detail = response.json()["detail"]
        assert bounced_email in detail
        assert "bounced" in detail.lower()

    @pytest.mark.asyncio
    async def test_create_package_other_email_error_propagates(
        self,
        client: AsyncClient,
        db: AsyncSession,
        admin_user: User,
        admin_token: str,
    ):
        """Unrelated email errors return 500 JSON (not swallowed as 422, not unhandled crash).

        Batch C2 hardening: generic RuntimeError from the email service is now
        caught by the outer except-Exception block and surfaced as a clean 500
        response — it no longer bypasses CORSMiddleware.
        """
        carrier = await _make_carrier(db, usdot="ESIGN422002")
        await _give_access(db, admin_user, carrier)
        template = await _make_esign_template(db, carrier.id)

        package_payload = {
            "template_ids": [template.id],
            "entity_type": "driver",
            "entity_id": 0,
            "signers": [
                {"name": "Test Signer", "email": "test@example.com", "order": 1}
            ],
        }

        with patch(
            "fleetmule_core.integrations.email.get_email_service"
        ) as mock_get_email:
            mock_email_svc = MagicMock()
            mock_email_svc.send_esign_package_request.side_effect = RuntimeError(
                "Unexpected connection timeout"
            )
            mock_get_email.return_value = mock_email_svc

            response = await client.post(
                f"/api/v1/carriers/{carrier.id}/esign/packages",
                json=package_payload,
                headers={"Authorization": f"Bearer {admin_token}"},
            )

        assert response.status_code == 500
        body = response.json()
        assert "detail" in body
        assert "Failed to create package" in body["detail"]


# ---------------------------------------------------------------------------
# Issue A2: esign agreement creation — bounced email → 422 + no orphaned rows
# ---------------------------------------------------------------------------


class TestEsignAgreementCreateBouncedEmail:
    """POST /api/v1/carriers/{client_id}/esign/agreements bounced email returns 422
    and leaves no orphaned agreement or signer rows in the database."""

    @pytest.mark.asyncio
    async def test_create_agreement_bounced_email_returns_422(
        self,
        client: AsyncClient,
        db: AsyncSession,
        admin_user: User,
        admin_token: str,
    ):
        """MessageRejectedError from AgentMail must return 422 with actionable detail."""
        from agentmail.messages.errors.message_rejected_error import (
            MessageRejectedError,
        )
        from agentmail.types.error_response import ErrorResponse

        carrier = await _make_carrier(db, usdot="ESIGNAGR422001")
        await _give_access(db, admin_user, carrier)
        template = await _make_esign_template(db, carrier.id)

        bounced_email = "bounced-agr@blocked.example.com"

        mock_body = MagicMock(spec=ErrorResponse)
        mock_body.__str__ = lambda s: "Recipient(s) blocked: bounced (bounced)"
        rejected_error = MessageRejectedError(body=mock_body)

        agreement_payload = {
            "template_id": template.id,
            "entity_type": "driver",
            "entity_id": 0,
            "signers": [{"name": "Bounced Signer", "email": bounced_email, "order": 1}],
        }

        with patch(
            "fleetmule_core.integrations.email.get_email_service"
        ) as mock_get_email:
            mock_email_svc = MagicMock()
            mock_email_svc.send_esign_request.side_effect = rejected_error
            mock_get_email.return_value = mock_email_svc

            response = await client.post(
                f"/api/v1/carriers/{carrier.id}/esign/agreements",
                json=agreement_payload,
                headers={"Authorization": f"Bearer {admin_token}"},
            )

        assert response.status_code == 422
        detail = response.json()["detail"]
        assert bounced_email in detail
        assert "bounced" in detail.lower()

    @pytest.mark.asyncio
    async def test_create_agreement_bounced_email_leaves_no_orphaned_rows(
        self,
        client: AsyncClient,
        db: AsyncSession,
        admin_user: User,
        admin_token: str,
    ):
        """After a bounced-email 422, no agreement or signer rows must remain in the DB."""
        from agentmail.messages.errors.message_rejected_error import (
            MessageRejectedError,
        )
        from agentmail.types.error_response import ErrorResponse

        carrier = await _make_carrier(db, usdot="ESIGNAGR422002")
        await _give_access(db, admin_user, carrier)
        template = await _make_esign_template(db, carrier.id)

        bounced_email = "orphan-check@blocked.example.com"

        mock_body = MagicMock(spec=ErrorResponse)
        mock_body.__str__ = lambda s: "Recipient(s) blocked"
        rejected_error = MessageRejectedError(body=mock_body)

        agreement_payload = {
            "template_id": template.id,
            "entity_type": "driver",
            "entity_id": 0,
            "signers": [
                {"name": "Signer One", "email": bounced_email, "order": 1},
                {"name": "Signer Two", "email": "second@example.com", "order": 2},
            ],
        }

        # Record agreement count before the failing call
        pre_count_result = await db.exec(
            select(EsignAgreement).where(EsignAgreement.client_id == carrier.id)
        )
        pre_count = len(pre_count_result.all())

        with patch(
            "fleetmule_core.integrations.email.get_email_service"
        ) as mock_get_email:
            mock_email_svc = MagicMock()
            mock_email_svc.send_esign_request.side_effect = rejected_error
            mock_get_email.return_value = mock_email_svc

            response = await client.post(
                f"/api/v1/carriers/{carrier.id}/esign/agreements",
                json=agreement_payload,
                headers={"Authorization": f"Bearer {admin_token}"},
            )

        assert response.status_code == 422

        # No new agreement rows must exist for this carrier
        post_count_result = await db.exec(
            select(EsignAgreement).where(EsignAgreement.client_id == carrier.id)
        )
        post_count = len(post_count_result.all())
        assert post_count == pre_count, (
            f"Expected {pre_count} agreements after bounce, found {post_count} — "
            "orphaned agreement row was not cleaned up"
        )

        # No signer rows with the bounced email must remain
        signer_result = await db.exec(
            select(EsignSigner).where(EsignSigner.email == bounced_email)
        )
        orphaned_signers = signer_result.all()
        assert len(orphaned_signers) == 0, (
            f"Found {len(orphaned_signers)} orphaned signer row(s) for {bounced_email}"
        )

    @pytest.mark.asyncio
    async def test_create_agreement_other_email_error_propagates(
        self,
        client: AsyncClient,
        db: AsyncSession,
        admin_user: User,
        admin_token: str,
    ):
        """Unrelated email errors return 500 JSON (not swallowed as 422, not unhandled crash).

        Batch C2 hardening: generic RuntimeError from the email service is now
        caught by the outer except-Exception block and surfaced as a clean 500
        response — it no longer bypasses CORSMiddleware.
        """
        carrier = await _make_carrier(db, usdot="ESIGNAGR422003")
        await _give_access(db, admin_user, carrier)
        template = await _make_esign_template(db, carrier.id)

        agreement_payload = {
            "template_id": template.id,
            "entity_type": "driver",
            "entity_id": 0,
            "signers": [
                {"name": "Test Signer", "email": "test@example.com", "order": 1}
            ],
        }

        with patch(
            "fleetmule_core.integrations.email.get_email_service"
        ) as mock_get_email:
            mock_email_svc = MagicMock()
            mock_email_svc.send_esign_request.side_effect = RuntimeError(
                "Unexpected connection timeout"
            )
            mock_get_email.return_value = mock_email_svc

            response = await client.post(
                f"/api/v1/carriers/{carrier.id}/esign/agreements",
                json=agreement_payload,
                headers={"Authorization": f"Bearer {admin_token}"},
            )

        assert response.status_code == 500
        body = response.json()
        assert "detail" in body
        assert "Failed to create agreement" in body["detail"]


# ---------------------------------------------------------------------------
# Issue B: send-consents — invalid phone → 422
# ---------------------------------------------------------------------------


class TestSendConsentsInvalidPhone:
    """POST /api/v1/carriers/{client_id}/candidates/{id}/send-consents invalid phone → 422."""

    @pytest.mark.asyncio
    async def test_send_consents_short_code_phone_returns_422(
        self,
        client: AsyncClient,
        db: AsyncSession,
        admin_user: User,
        admin_token: str,
    ):
        """SmsInvalidNumberError (Twilio code 21265) must return 422 with actionable detail."""
        carrier = await _make_carrier(db, usdot="CONSENTS422001")
        await _give_access(db, admin_user, carrier)
        short_code_phone = "12345"  # short code — invalid SMS destination
        candidate = await _make_candidate(db, carrier.id, phone=short_code_phone)

        sms_error = SmsInvalidNumberError(
            f"Invalid or unreachable phone number '{short_code_phone}': "
            "Twilio error 21265 — 'To' number cannot be a Short Code"
        )

        with (
            patch(
                "src.api.v1.endpoints.candidates.hiring_service.send_consent_link",
                new_callable=AsyncMock,
            ) as mock_send_link,
            patch("src.api.v1.endpoints.candidates.get_sms_service") as mock_get_sms,
        ):
            mock_send_link.return_value = {
                "channels": ["sms_pending"],
                "consent_url": "http://test/consent/abc",
                "warnings": [],
            }
            mock_sms_svc = MagicMock()
            mock_sms_svc.is_configured.return_value = True
            mock_sms_svc.send_hiring_sms = AsyncMock(side_effect=sms_error)
            mock_get_sms.return_value = mock_sms_svc

            response = await client.post(
                f"/api/v1/carriers/{carrier.id}/candidates/{candidate.id}/send-consents",
                json={"send_email": False, "send_sms": True},
                headers={"Authorization": f"Bearer {admin_token}"},
            )

        assert response.status_code == 422
        detail = response.json()["detail"]
        assert "invalid" in detail.lower() or "phone" in detail.lower()

    @pytest.mark.asyncio
    async def test_send_consents_sms_not_requested_skips_sms(
        self,
        client: AsyncClient,
        db: AsyncSession,
        admin_user: User,
        admin_token: str,
    ):
        """When send_sms=False the SMS path is skipped — no 422 even if phone is bad."""
        carrier = await _make_carrier(db, usdot="CONSENTS422002")
        await _give_access(db, admin_user, carrier)
        candidate = await _make_candidate(db, carrier.id, phone="12345")

        with patch(
            "src.api.v1.endpoints.candidates.hiring_service.send_consent_link",
            new_callable=AsyncMock,
        ) as mock_send_link:
            mock_send_link.return_value = {
                "channels": [],
                "consent_url": "",
                "warnings": [],
            }

            response = await client.post(
                f"/api/v1/carriers/{carrier.id}/candidates/{candidate.id}/send-consents",
                json={"send_email": True, "send_sms": False},
                headers={"Authorization": f"Bearer {admin_token}"},
            )

        assert response.status_code == 200


# ---------------------------------------------------------------------------
# Issue C: send-application — invalid phone → 422
# ---------------------------------------------------------------------------


class TestSendApplicationInvalidPhone:
    """POST /api/v1/carriers/{client_id}/candidates/{id}/send-application invalid phone → 422."""

    @pytest.mark.asyncio
    async def test_send_application_short_code_phone_returns_422(
        self,
        client: AsyncClient,
        db: AsyncSession,
        admin_user: User,
        admin_token: str,
    ):
        """SmsInvalidNumberError (Twilio code 21265) must return 422 with actionable detail."""
        carrier = await _make_carrier(db, usdot="APPLY422001")
        await _give_access(db, admin_user, carrier)
        short_code_phone = "54321"
        candidate = await _make_candidate(db, carrier.id, phone=short_code_phone)

        sms_error = SmsInvalidNumberError(
            f"Invalid or unreachable phone number '{short_code_phone}': "
            "Twilio error 21265 — 'To' number cannot be a Short Code"
        )

        with (
            patch(
                "src.api.v1.endpoints.candidates.hiring_service.send_application_link",
                new_callable=AsyncMock,
            ) as mock_send_link,
            patch("src.api.v1.endpoints.candidates.get_sms_service") as mock_get_sms,
        ):
            mock_send_link.return_value = {
                "channels": ["sms_pending"],
                "warnings": [],
            }
            mock_sms_svc = MagicMock()
            mock_sms_svc.is_configured.return_value = True
            mock_sms_svc.send_hiring_sms = AsyncMock(side_effect=sms_error)
            mock_get_sms.return_value = mock_sms_svc

            response = await client.post(
                f"/api/v1/carriers/{carrier.id}/candidates/{candidate.id}/send-application",
                json={"send_email": False, "send_sms": True},
                headers={"Authorization": f"Bearer {admin_token}"},
            )

        assert response.status_code == 422
        detail = response.json()["detail"]
        assert "invalid" in detail.lower() or "phone" in detail.lower()

    @pytest.mark.asyncio
    async def test_send_application_sms_not_requested_skips_sms(
        self,
        client: AsyncClient,
        db: AsyncSession,
        admin_user: User,
        admin_token: str,
    ):
        """When send_sms=False the SMS path is skipped — no 422 even if phone is bad."""
        carrier = await _make_carrier(db, usdot="APPLY422002")
        await _give_access(db, admin_user, carrier)
        candidate = await _make_candidate(db, carrier.id, phone="54321")

        with patch(
            "src.api.v1.endpoints.candidates.hiring_service.send_application_link",
            new_callable=AsyncMock,
        ) as mock_send_link:
            mock_send_link.return_value = {
                "channels": [],
                "warnings": [],
            }

            response = await client.post(
                f"/api/v1/carriers/{carrier.id}/candidates/{candidate.id}/send-application",
                json={"send_email": True, "send_sms": False},
                headers={"Authorization": f"Bearer {admin_token}"},
            )

        assert response.status_code == 200


# ---------------------------------------------------------------------------
# ENG-1113: core sends the text itself and raises on a refused number
# ---------------------------------------------------------------------------


class TestCoreRefusedNumberIs422:
    """The refusal reaches the recruiter the same way whichever layer sent it."""

    @pytest.mark.asyncio
    @pytest.mark.parametrize(
        ("route", "core_function"),
        [
            ("send-application", "send_application_link"),
            ("send-consents", "send_consent_link"),
        ],
    )
    async def test_core_raising_invalid_number_returns_422(
        self,
        client: AsyncClient,
        db: AsyncSession,
        admin_user: User,
        admin_token: str,
        route: str,
        core_function: str,
    ):
        carrier = await _make_carrier(db, usdot=f"CORE422{route[-5:].upper()}")
        carrier.public_application_enabled = True
        await carrier.save(db)
        await _give_access(db, admin_user, carrier)
        candidate = await _make_candidate(db, carrier.id, phone="12345")

        with (
            patch(
                f"src.api.v1.endpoints.candidates.hiring_service.{core_function}",
                new_callable=AsyncMock,
                side_effect=SmsInvalidNumberError("'To' number cannot be a Short Code"),
            ),
            patch("src.api.v1.endpoints.candidates.get_sms_service") as mock_get_sms,
        ):
            response = await client.post(
                f"/api/v1/carriers/{carrier.id}/candidates/{candidate.id}/{route}",
                json={"send_email": True, "send_sms": True},
                headers={"Authorization": f"Bearer {admin_token}"},
            )

        assert response.status_code == 422, response.text
        assert "12345" in response.json()["detail"]
        # Nothing left for this layer to send.
        mock_get_sms.assert_not_called()
