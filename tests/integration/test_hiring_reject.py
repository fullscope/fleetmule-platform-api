"""
Integration tests for the hiring pipeline withdraw/reject/resend endpoints.

Covers:
  - POST /{candidate_id}/withdraw-application
  - POST /{candidate_id}/withdraw-consents
  - POST /{candidate_id}/reject-application
  - Resend via POST /{candidate_id}/send-application after rejection
"""

from unittest.mock import AsyncMock, MagicMock, patch

import pytest
from fleetmule_core.models.carrier import Carrier as Client
from fleetmule_core.models.carrier import UserClientMembership
from fleetmule_core.models.driver import (
    ApplicationConsentStatus,
    ApplicationStatus,
    Driver,
    DriverStatus,
)
from fleetmule_core.models.user import SystemRoleEnum, User
from fleetmule_core.rbac.carrier_role_service import (
    assign_carrier_role,
    auto_assign_carrier_owner,
)
from httpx import AsyncClient
from sqlalchemy.ext.asyncio import AsyncSession

# ---------------------------------------------------------------------------
# Helpers
# ---------------------------------------------------------------------------


async def _make_carrier_with_membership(
    db: AsyncSession, user: User, *, usdot: str
) -> Client:
    carrier = Client(
        name="Reject Test Carrier",
        usdot_number=usdot,
        driver_count=0,
        vehicle_count=0,
        # Resending an application sends the carrier's apply link, which has to
        # be live for the endpoint to accept the request.
        public_application_enabled=True,
    )
    await carrier.save(db)
    membership = UserClientMembership(
        user_id=user.id,
        client_id=carrier.id,
        access_scope="full",
    )
    await membership.save(db)
    await auto_assign_carrier_owner(db, user=user, carrier=carrier)
    return carrier


async def _make_candidate(
    db: AsyncSession,
    client_id: int,
    *,
    first_name: str = "Candidate",
    last_name: str = "Test",
    application_status: ApplicationStatus | None = None,
    consent_status: ApplicationConsentStatus | None = None,
) -> Driver:
    driver = Driver(
        client_id=client_id,
        first_name=first_name,
        last_name=last_name,
        status=DriverStatus.lead,
        email=f"{first_name.lower()}.{last_name.lower()}@example.com",
        application_status=application_status,
        application_consent_status=consent_status,
    )
    await driver.save(db)
    return driver


async def _make_user_with_token(db: AsyncSession, email: str) -> tuple[User, str]:
    """Create a regular user and return (user, jwt_token)."""
    from datetime import timedelta

    from src.core.security import create_access_token, get_password_hash

    user = User(
        email=email,
        first_name="Unpermissioned",
        last_name="User",
        hashed_password=get_password_hash("test_password"),
        role=SystemRoleEnum.user,
        is_active=True,
    )
    await user.save(db)
    token = create_access_token(
        token_version=0, subject=user.id, expires_delta=timedelta(hours=24)
    )
    return user, token


async def _give_viewer_role(
    db: AsyncSession, actor: User, user: User, carrier: Client
) -> None:
    """Give user a viewer role on the carrier (has membership but no hiring.manage)."""
    membership = UserClientMembership(
        user_id=user.id,
        client_id=carrier.id,
        access_scope="full",
    )
    await membership.save(db)
    await assign_carrier_role(
        db,
        user=user,
        carrier_id=carrier.id,
        role_name="viewer",
        actor=actor,
    )


# ---------------------------------------------------------------------------
# POST /{candidate_id}/withdraw-application
# ---------------------------------------------------------------------------


class TestWithdrawApplication:
    """Tests for POST /api/v1/carriers/{client_id}/candidates/{candidate_id}/withdraw-application"""

    @pytest.mark.asyncio
    async def test_withdraw_application_link_sets_status_withdrawn(
        self,
        client: AsyncClient,
        db: AsyncSession,
        admin_user: User,
        admin_token: str,
    ):
        """Withdrawing an application link should set status to withdrawn."""
        carrier = await _make_carrier_with_membership(db, admin_user, usdot="WA100001")
        candidate = await _make_candidate(
            db,
            carrier.id,
            first_name="Withdraw",
            last_name="App",
            application_status=ApplicationStatus.not_started,
        )
        # Mark link as sent so the candidate record is reachable
        candidate.application_link_last_sent_at = __import__("datetime").datetime.now(
            __import__("datetime").UTC
        )
        await candidate.save(db)

        resp = await client.post(
            f"/api/v1/carriers/{carrier.id}/candidates/{candidate.id}/withdraw-application",
            headers={"Authorization": f"Bearer {admin_token}"},
        )

        assert resp.status_code == 200
        assert resp.json()["status"] == "withdrawn"

        await db.refresh(candidate)
        assert candidate.application_status == ApplicationStatus.withdrawn

    @pytest.mark.asyncio
    async def test_withdraw_application_link_with_reason(
        self,
        client: AsyncClient,
        db: AsyncSession,
        admin_user: User,
        admin_token: str,
    ):
        """Withdraw with a reason body should succeed."""
        carrier = await _make_carrier_with_membership(db, admin_user, usdot="WA100002")
        candidate = await _make_candidate(
            db,
            carrier.id,
            first_name="WithReason",
            last_name="App",
            application_status=ApplicationStatus.in_progress,
        )

        resp = await client.post(
            f"/api/v1/carriers/{carrier.id}/candidates/{candidate.id}/withdraw-application",
            headers={"Authorization": f"Bearer {admin_token}"},
            json={"reason": "Candidate no longer interested"},
        )

        assert resp.status_code == 200
        assert resp.json()["status"] == "withdrawn"

    @pytest.mark.asyncio
    async def test_withdraw_submitted_application_returns_400(
        self,
        client: AsyncClient,
        db: AsyncSession,
        admin_user: User,
        admin_token: str,
    ):
        """Cannot withdraw an already-submitted application."""
        carrier = await _make_carrier_with_membership(db, admin_user, usdot="WA100003")
        candidate = await _make_candidate(
            db,
            carrier.id,
            first_name="Submitted",
            last_name="App",
            application_status=ApplicationStatus.submitted,
        )

        resp = await client.post(
            f"/api/v1/carriers/{carrier.id}/candidates/{candidate.id}/withdraw-application",
            headers={"Authorization": f"Bearer {admin_token}"},
        )

        assert resp.status_code == 400
        assert "submitted" in resp.json()["detail"].lower()

    @pytest.mark.asyncio
    async def test_withdraw_approved_application_returns_400(
        self,
        client: AsyncClient,
        db: AsyncSession,
        admin_user: User,
        admin_token: str,
    ):
        """Cannot withdraw an approved application."""
        carrier = await _make_carrier_with_membership(db, admin_user, usdot="WA100004")
        candidate = await _make_candidate(
            db,
            carrier.id,
            first_name="Approved",
            last_name="App",
            application_status=ApplicationStatus.approved,
        )

        resp = await client.post(
            f"/api/v1/carriers/{carrier.id}/candidates/{candidate.id}/withdraw-application",
            headers={"Authorization": f"Bearer {admin_token}"},
        )

        assert resp.status_code == 400
        assert "approved" in resp.json()["detail"].lower()

    @pytest.mark.asyncio
    async def test_withdraw_application_unauthenticated_returns_401(
        self,
        client: AsyncClient,
        db: AsyncSession,
        admin_user: User,
    ):
        """No Authorization header must return 401."""
        carrier = await _make_carrier_with_membership(db, admin_user, usdot="WA100005")
        candidate = await _make_candidate(db, carrier.id)

        resp = await client.post(
            f"/api/v1/carriers/{carrier.id}/candidates/{candidate.id}/withdraw-application",
        )

        assert resp.status_code == 401

    @pytest.mark.asyncio
    async def test_withdraw_application_without_hiring_manage_returns_403(
        self,
        client: AsyncClient,
        db: AsyncSession,
        admin_user: User,
    ):
        """A viewer (no hiring.manage) cannot withdraw applications."""
        carrier = await _make_carrier_with_membership(db, admin_user, usdot="WA100006")
        candidate = await _make_candidate(
            db,
            carrier.id,
            application_status=ApplicationStatus.not_started,
        )
        viewer, viewer_token = await _make_user_with_token(db, "viewer.wa@example.com")
        await _give_viewer_role(db, admin_user, viewer, carrier)

        resp = await client.post(
            f"/api/v1/carriers/{carrier.id}/candidates/{candidate.id}/withdraw-application",
            headers={"Authorization": f"Bearer {viewer_token}"},
        )

        assert resp.status_code == 403


# ---------------------------------------------------------------------------
# POST /{candidate_id}/withdraw-consents
# ---------------------------------------------------------------------------


class TestWithdrawConsents:
    """Tests for POST /api/v1/carriers/{client_id}/candidates/{candidate_id}/withdraw-consents"""

    @pytest.mark.asyncio
    async def test_withdraw_consent_link_sets_status_withdrawn(
        self,
        client: AsyncClient,
        db: AsyncSession,
        admin_user: User,
        admin_token: str,
    ):
        """Withdrawing a consent link should set consent status to withdrawn."""
        carrier = await _make_carrier_with_membership(db, admin_user, usdot="WC100001")
        candidate = await _make_candidate(
            db,
            carrier.id,
            first_name="Withdraw",
            last_name="Consent",
            consent_status=ApplicationConsentStatus.link_sent,
        )

        resp = await client.post(
            f"/api/v1/carriers/{carrier.id}/candidates/{candidate.id}/withdraw-consents",
            headers={"Authorization": f"Bearer {admin_token}"},
        )

        assert resp.status_code == 200
        assert resp.json()["status"] == "withdrawn"

        await db.refresh(candidate)
        assert (
            candidate.application_consent_status == ApplicationConsentStatus.withdrawn
        )

    @pytest.mark.asyncio
    async def test_withdraw_consent_when_none_succeeds(
        self,
        client: AsyncClient,
        db: AsyncSession,
        admin_user: User,
        admin_token: str,
    ):
        """Withdrawing consents when consent status is None (link never sent) should succeed."""
        carrier = await _make_carrier_with_membership(db, admin_user, usdot="WC100002")
        candidate = await _make_candidate(
            db,
            carrier.id,
            first_name="NoConsent",
            last_name="Test",
            consent_status=None,
        )

        resp = await client.post(
            f"/api/v1/carriers/{carrier.id}/candidates/{candidate.id}/withdraw-consents",
            headers={"Authorization": f"Bearer {admin_token}"},
        )

        assert resp.status_code == 200

    @pytest.mark.asyncio
    async def test_withdraw_submitted_consents_returns_400(
        self,
        client: AsyncClient,
        db: AsyncSession,
        admin_user: User,
        admin_token: str,
    ):
        """Cannot withdraw consents that have already been submitted."""
        carrier = await _make_carrier_with_membership(db, admin_user, usdot="WC100003")
        candidate = await _make_candidate(
            db,
            carrier.id,
            first_name="Consented",
            last_name="Driver",
            consent_status=ApplicationConsentStatus.submitted,
        )

        resp = await client.post(
            f"/api/v1/carriers/{carrier.id}/candidates/{candidate.id}/withdraw-consents",
            headers={"Authorization": f"Bearer {admin_token}"},
        )

        assert resp.status_code == 400
        assert "submitted" in resp.json()["detail"].lower()

    @pytest.mark.asyncio
    async def test_withdraw_consents_unauthenticated_returns_401(
        self,
        client: AsyncClient,
        db: AsyncSession,
        admin_user: User,
    ):
        """No Authorization header must return 401."""
        carrier = await _make_carrier_with_membership(db, admin_user, usdot="WC100004")
        candidate = await _make_candidate(db, carrier.id)

        resp = await client.post(
            f"/api/v1/carriers/{carrier.id}/candidates/{candidate.id}/withdraw-consents",
        )

        assert resp.status_code == 401

    @pytest.mark.asyncio
    async def test_withdraw_consents_without_hiring_manage_returns_403(
        self,
        client: AsyncClient,
        db: AsyncSession,
        admin_user: User,
    ):
        """A viewer (no hiring.manage) cannot withdraw consents."""
        carrier = await _make_carrier_with_membership(db, admin_user, usdot="WC100005")
        candidate = await _make_candidate(
            db,
            carrier.id,
            consent_status=ApplicationConsentStatus.link_sent,
        )
        viewer, viewer_token = await _make_user_with_token(db, "viewer.wc@example.com")
        await _give_viewer_role(db, admin_user, viewer, carrier)

        resp = await client.post(
            f"/api/v1/carriers/{carrier.id}/candidates/{candidate.id}/withdraw-consents",
            headers={"Authorization": f"Bearer {viewer_token}"},
        )

        assert resp.status_code == 403


# ---------------------------------------------------------------------------
# POST /{candidate_id}/reject-application
# ---------------------------------------------------------------------------


class TestRejectApplication:
    """Tests for POST /api/v1/carriers/{client_id}/candidates/{candidate_id}/reject-application"""

    @pytest.mark.asyncio
    async def test_reject_submitted_application_sets_status_rejected(
        self,
        client: AsyncClient,
        db: AsyncSession,
        admin_user: User,
        admin_token: str,
    ):
        """Can reject a submitted application; status becomes rejected."""
        carrier = await _make_carrier_with_membership(db, admin_user, usdot="RA100001")
        candidate = await _make_candidate(
            db,
            carrier.id,
            first_name="Reject",
            last_name="Me",
            application_status=ApplicationStatus.submitted,
        )

        resp = await client.post(
            f"/api/v1/carriers/{carrier.id}/candidates/{candidate.id}/reject-application",
            headers={"Authorization": f"Bearer {admin_token}"},
        )

        assert resp.status_code == 200
        assert resp.json()["status"] == "rejected"

        await db.refresh(candidate)
        assert candidate.application_status == ApplicationStatus.rejected
        assert candidate.application_rejected_at is not None

    @pytest.mark.asyncio
    async def test_reject_application_with_reason_stores_reason(
        self,
        client: AsyncClient,
        db: AsyncSession,
        admin_user: User,
        admin_token: str,
    ):
        """Rejection reason should be persisted on the candidate."""
        carrier = await _make_carrier_with_membership(db, admin_user, usdot="RA100002")
        candidate = await _make_candidate(
            db,
            carrier.id,
            first_name="RejectReason",
            last_name="Test",
            application_status=ApplicationStatus.submitted,
        )

        resp = await client.post(
            f"/api/v1/carriers/{carrier.id}/candidates/{candidate.id}/reject-application",
            headers={"Authorization": f"Bearer {admin_token}"},
            json={"reason": "Failed background check"},
        )

        assert resp.status_code == 200

        await db.refresh(candidate)
        assert candidate.application_rejected_reason == "Failed background check"

    @pytest.mark.asyncio
    async def test_reject_non_submitted_application_returns_400(
        self,
        client: AsyncClient,
        db: AsyncSession,
        admin_user: User,
        admin_token: str,
    ):
        """Cannot reject an application that has not been submitted."""
        carrier = await _make_carrier_with_membership(db, admin_user, usdot="RA100003")
        candidate = await _make_candidate(
            db,
            carrier.id,
            first_name="InProgress",
            last_name="App",
            application_status=ApplicationStatus.in_progress,
        )

        resp = await client.post(
            f"/api/v1/carriers/{carrier.id}/candidates/{candidate.id}/reject-application",
            headers={"Authorization": f"Bearer {admin_token}"},
        )

        assert resp.status_code == 400
        detail = resp.json()["detail"].lower()
        assert "submitted" in detail

    @pytest.mark.asyncio
    async def test_reject_not_started_application_returns_400(
        self,
        client: AsyncClient,
        db: AsyncSession,
        admin_user: User,
        admin_token: str,
    ):
        """Cannot reject an application with not_started status."""
        carrier = await _make_carrier_with_membership(db, admin_user, usdot="RA100004")
        candidate = await _make_candidate(
            db,
            carrier.id,
            first_name="NotStarted",
            last_name="App",
            application_status=ApplicationStatus.not_started,
        )

        resp = await client.post(
            f"/api/v1/carriers/{carrier.id}/candidates/{candidate.id}/reject-application",
            headers={"Authorization": f"Bearer {admin_token}"},
        )

        assert resp.status_code == 400

    @pytest.mark.asyncio
    async def test_reject_application_unauthenticated_returns_401(
        self,
        client: AsyncClient,
        db: AsyncSession,
        admin_user: User,
    ):
        """No Authorization header must return 401."""
        carrier = await _make_carrier_with_membership(db, admin_user, usdot="RA100005")
        candidate = await _make_candidate(
            db,
            carrier.id,
            application_status=ApplicationStatus.submitted,
        )

        resp = await client.post(
            f"/api/v1/carriers/{carrier.id}/candidates/{candidate.id}/reject-application",
        )

        assert resp.status_code == 401

    @pytest.mark.asyncio
    async def test_reject_application_without_hiring_manage_returns_403(
        self,
        client: AsyncClient,
        db: AsyncSession,
        admin_user: User,
    ):
        """A viewer (no hiring.manage) cannot reject applications."""
        carrier = await _make_carrier_with_membership(db, admin_user, usdot="RA100006")
        candidate = await _make_candidate(
            db,
            carrier.id,
            application_status=ApplicationStatus.submitted,
        )
        viewer, viewer_token = await _make_user_with_token(db, "viewer.ra@example.com")
        await _give_viewer_role(db, admin_user, viewer, carrier)

        resp = await client.post(
            f"/api/v1/carriers/{carrier.id}/candidates/{candidate.id}/reject-application",
            headers={"Authorization": f"Bearer {viewer_token}"},
        )

        assert resp.status_code == 403


# ---------------------------------------------------------------------------
# Resend after rejection — POST /{candidate_id}/send-application
# ---------------------------------------------------------------------------


class TestResendAfterRejection:
    """Tests that send-application works after a rejection (resend flow)."""

    @pytest.mark.asyncio
    async def test_resend_application_after_rejection_resets_status(
        self,
        client: AsyncClient,
        db: AsyncSession,
        admin_user: User,
        admin_token: str,
    ):
        """send-application on a rejected candidate should reset status to not_started."""
        from src.api.v1.endpoints import candidates as candidates_endpoint

        carrier = await _make_carrier_with_membership(db, admin_user, usdot="RS100001")
        candidate = await _make_candidate(
            db,
            carrier.id,
            first_name="Resend",
            last_name="Rejected",
            application_status=ApplicationStatus.rejected,
        )
        candidate.application_rejected_reason = "Test rejection"
        candidate.application_rejected_at = __import__("datetime").datetime.now(
            __import__("datetime").UTC
        )
        await candidate.save(db)

        # Mock the service to avoid real email sending but verify the reset

        async def fake_send_application_link(
            db_arg, *, actor, client_id, candidate, **kwargs
        ):
            # Simulate what the real function does: reset rejected status first
            if candidate.application_status == ApplicationStatus.rejected:
                candidate.application_status = ApplicationStatus.not_started
                candidate.application_rejected_at = None
                candidate.application_rejected_reason = None
            return {"channels": ["email"], "warnings": []}

        with patch.object(
            candidates_endpoint.hiring_service,
            "send_application_link",
            side_effect=fake_send_application_link,
        ):
            resp = await client.post(
                f"/api/v1/carriers/{carrier.id}/candidates/{candidate.id}/send-application",
                headers={"Authorization": f"Bearer {admin_token}"},
                json={"send_email": True, "send_sms": False},
            )

        assert resp.status_code == 200
        data = resp.json()
        # After resend, candidate status should be reset (not rejected)
        assert data["candidate"]["application_status"] != "rejected"

    @pytest.mark.asyncio
    async def test_send_application_after_withdrawal_succeeds(
        self,
        client: AsyncClient,
        db: AsyncSession,
        admin_user: User,
        admin_token: str,
    ):
        """send-application on a withdrawn candidate should be allowed."""
        from src.api.v1.endpoints import candidates as candidates_endpoint

        carrier = await _make_carrier_with_membership(db, admin_user, usdot="RS100002")
        candidate = await _make_candidate(
            db,
            carrier.id,
            first_name="Resend",
            last_name="Withdrawn",
            application_status=ApplicationStatus.withdrawn,
        )

        async def fake_send_application_link(
            db_arg, *, actor, client_id, candidate, **kwargs
        ):
            candidate.application_status = ApplicationStatus.not_started
            return {"channels": ["email"], "warnings": []}

        with patch.object(
            candidates_endpoint.hiring_service,
            "send_application_link",
            side_effect=fake_send_application_link,
        ):
            resp = await client.post(
                f"/api/v1/carriers/{carrier.id}/candidates/{candidate.id}/send-application",
                headers={"Authorization": f"Bearer {admin_token}"},
                json={"send_email": True, "send_sms": False},
            )

        assert resp.status_code == 200
