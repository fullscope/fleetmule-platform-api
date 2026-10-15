"""Integration tests for PEV (Previous Employment Verification) endpoints.

Covers:
  POST /api/v1/carriers/{client_id}/candidates/{driver_id}/pev/
  GET  /api/v1/carriers/{client_id}/candidates/{driver_id}/pev/
  GET  /api/v1/carriers/{client_id}/candidates/{driver_id}/pev/{pev_id}
  POST /api/v1/carriers/{client_id}/candidates/{driver_id}/pev/{pev_id}/send
  PATCH /api/v1/carriers/{client_id}/candidates/{driver_id}/pev/{pev_id}
  POST /api/v1/carriers/{client_id}/candidates/{driver_id}/pev/send-all
  GET  /api/v1/carriers/{client_id}/candidates/{driver_id}/pev/{pev_id}/download
  POST /api/v1/carriers/{client_id}/candidates/{driver_id}/pev/report
"""

from datetime import UTC, datetime, timedelta
from unittest.mock import AsyncMock, MagicMock, patch

import pytest
from fleetmule_core.models.carrier import Carrier as Client
from fleetmule_core.models.carrier import UserClientMembership
from fleetmule_core.models.driver import Driver, DriverStatus
from fleetmule_core.models.driver_application import (
    DriverApplication,
    EmploymentHistory,
)
from fleetmule_core.models.esign import (
    EsignAgreement,
    EsignAgreementEntityType,
    EsignAgreementStatus,
    EsignArtifact,
    EsignArtifactType,
    EsignCategory,
    EsignSigner,
    EsignTemplate,
)
from fleetmule_core.models.pev import (
    PevAttempt,
    PevAttemptMethod,
    PevRequest,
    PevRequestStatus,
    PevScheduledSend,
    PevScheduledSendStatus,
)
from fleetmule_core.models.user import User
from fleetmule_core.rbac.carrier_role_service import auto_assign_carrier_owner
from httpx import AsyncClient
from sqlalchemy.ext.asyncio import AsyncSession
from sqlmodel import select

# ---------------------------------------------------------------------------
# Test data helpers
# ---------------------------------------------------------------------------


async def _make_carrier(db: AsyncSession, user: User, *, usdot: str) -> Client:
    """Create a carrier client and give the user full membership.

    Under RBAC v2 all users — including admin — must hold an explicit
    ``user_carrier_roles`` row to pass carrier-permission checks.  We assign
    ``carrier_owner`` so the user has both ``hiring.view`` and
    ``hiring.manage`` (and every other carrier permission).
    """
    carrier = Client(
        name="PEV Test Carrier",
        usdot_number=usdot,
        driver_count=0,
        vehicle_count=0,
    )
    await carrier.save(db)
    membership = UserClientMembership(
        user_id=user.id,
        client_id=carrier.id,
        access_scope="full",
    )
    await membership.save(db)
    # Assign carrier_owner role so RBAC v2 carrier-permission checks pass.
    await auto_assign_carrier_owner(db, user=user, carrier=carrier)
    return carrier


async def _make_driver_with_application(
    db: AsyncSession,
    client_id: int,
    *,
    first_name: str = "John",
    last_name: str = "Driver",
) -> tuple[Driver, DriverApplication]:
    """Create a candidate driver and a linked DriverApplication."""
    driver = Driver(
        client_id=client_id,
        first_name=first_name,
        last_name=last_name,
        status=DriverStatus.screening,
    )
    await driver.save(db)
    app = DriverApplication(
        driver_id=driver.id,
        first_name=first_name,
        last_name=last_name,
    )
    await app.save(db)
    return driver, app


async def _make_employment_history(
    db: AsyncSession,
    application_id: int,
    *,
    employer_name: str = "Old Trucking Co",
    employer_email: str | None = "hr@oldtrucking.example.com",
) -> EmploymentHistory:
    """Create an EmploymentHistory entry on a DriverApplication."""
    entry = EmploymentHistory(
        driver_application_id=application_id,
        employer_name=employer_name,
        employer_email=employer_email,
        employer_phone="555-111-2222",
        employer_address="100 Main St",
        employer_city="Dallas",
        employer_state="TX",
        position_held="Driver",
    )
    await entry.save(db)
    return entry


async def _make_pev_request(
    db: AsyncSession,
    driver_id: int,
    client_id: int,
    employment_history_id: int,
    *,
    employer_name: str = "Old Trucking Co",
    employer_email: str | None = "hr@oldtrucking.example.com",
    status: PevRequestStatus = PevRequestStatus.pending,
) -> PevRequest:
    """Create a PevRequest."""
    pev = PevRequest(
        driver_id=driver_id,
        client_id=client_id,
        employment_history_id=employment_history_id,
        employer_name=employer_name,
        employer_email=employer_email,
        status=status,
    )
    await pev.save(db)
    return pev


async def _make_pev_esign_template(db: AsyncSession) -> EsignTemplate:
    """Create the global PEV eSign template required by pev_service."""
    template = EsignTemplate(
        is_global=True,
        client_id=None,
        name="PEV Verification Form",
        category=EsignCategory.pev,
        fields_definition={},
    )
    await template.save(db)
    return template


# ---------------------------------------------------------------------------
# Unique USDOT counter (per-module, keeps tests isolated)
# ---------------------------------------------------------------------------

_usdot_counter = 8000


def _next_usdot() -> str:
    global _usdot_counter
    _usdot_counter += 1
    return str(_usdot_counter)


async def _make_carrier_no_role(db: AsyncSession, user: User, *, usdot: str) -> Client:
    """Create a carrier with UserClientMembership only — no carrier role.

    Used for permission-denial tests.  The user has carrier membership but
    no carrier-tier role, so ``require_carrier_permission`` returns 403.
    """
    carrier = Client(
        name="PEV No-Role Carrier",
        usdot_number=usdot,
        driver_count=0,
        vehicle_count=0,
    )
    await carrier.save(db)
    membership = UserClientMembership(
        user_id=user.id,
        client_id=carrier.id,
        access_scope="full",
    )
    await membership.save(db)
    return carrier


# ---------------------------------------------------------------------------
# TestPevCreateEndpoint
# ---------------------------------------------------------------------------


class TestPevCreateEndpoint:
    """POST /api/v1/carriers/{client_id}/candidates/{driver_id}/pev/"""

    @pytest.mark.asyncio
    async def test_create_standalone_pev_returns_201(
        self,
        client: AsyncClient,
        db: AsyncSession,
        admin_user: User,
        admin_token: str,
    ):
        """POST with employer_name and employer_email returns 201 with PevRequestRead shape."""
        carrier = await _make_carrier(db, admin_user, usdot=_next_usdot())
        driver, _app = await _make_driver_with_application(db, carrier.id)

        resp = await client.post(
            f"/api/v1/carriers/{carrier.id}/candidates/{driver.id}/pev/",
            headers={"Authorization": f"Bearer {admin_token}"},
            json={"employer_name": "Test Co", "employer_email": "test@example.com"},
        )

        assert resp.status_code == 201
        data = resp.json()
        assert data["employer_name"] == "Test Co"
        assert data["employer_email"] == "test@example.com"
        assert data["employment_history_id"] is None
        assert data["status"] == "pending"
        assert "id" in data
        assert "created_at" in data

    @pytest.mark.asyncio
    async def test_create_standalone_pev_without_email(
        self,
        client: AsyncClient,
        db: AsyncSession,
        admin_user: User,
        admin_token: str,
    ):
        """POST with only employer_name succeeds; employer_email is null."""
        carrier = await _make_carrier(db, admin_user, usdot=_next_usdot())
        driver, _app = await _make_driver_with_application(db, carrier.id)

        resp = await client.post(
            f"/api/v1/carriers/{carrier.id}/candidates/{driver.id}/pev/",
            headers={"Authorization": f"Bearer {admin_token}"},
            json={"employer_name": "Test Co"},
        )

        assert resp.status_code == 201
        data = resp.json()
        assert data["employer_name"] == "Test Co"
        assert data["employer_email"] is None
        assert data["employment_history_id"] is None

    @pytest.mark.asyncio
    async def test_create_pev_empty_name_returns_422(
        self,
        client: AsyncClient,
        db: AsyncSession,
        admin_user: User,
        admin_token: str,
    ):
        """POST with empty employer_name returns 422 (min_length=1 on schema)."""
        carrier = await _make_carrier(db, admin_user, usdot=_next_usdot())
        driver, _app = await _make_driver_with_application(db, carrier.id)

        resp = await client.post(
            f"/api/v1/carriers/{carrier.id}/candidates/{driver.id}/pev/",
            headers={"Authorization": f"Bearer {admin_token}"},
            json={"employer_name": ""},
        )

        assert resp.status_code == 422

    @pytest.mark.asyncio
    async def test_create_pev_unauthenticated_returns_401(
        self,
        client: AsyncClient,
        db: AsyncSession,
        admin_user: User,
        admin_token: str,
    ):
        """POST without auth header returns 401."""
        carrier = await _make_carrier(db, admin_user, usdot=_next_usdot())
        driver, _app = await _make_driver_with_application(db, carrier.id)

        resp = await client.post(
            f"/api/v1/carriers/{carrier.id}/candidates/{driver.id}/pev/",
            json={"employer_name": "Test Co", "employer_email": "test@example.com"},
        )

        assert resp.status_code == 401

    @pytest.mark.asyncio
    async def test_create_pev_without_hiring_manage_returns_403(
        self,
        client: AsyncClient,
        db: AsyncSession,
        test_user: User,
        test_token: str,
        admin_user: User,
        admin_token: str,
    ):
        """POST by user without hiring.manage permission returns 403."""
        # carrier has membership for test_user but no carrier role
        carrier = await _make_carrier_no_role(db, test_user, usdot=_next_usdot())
        # Admin creates the driver (needs carrier access)
        await _make_carrier(db, admin_user, usdot=_next_usdot())
        driver = Driver(
            client_id=carrier.id,
            first_name="No",
            last_name="Permission",
            status=DriverStatus.screening,
        )
        await driver.save(db)

        resp = await client.post(
            f"/api/v1/carriers/{carrier.id}/candidates/{driver.id}/pev/",
            headers={"Authorization": f"Bearer {test_token}"},
            json={"employer_name": "Test Co"},
        )

        assert resp.status_code == 403


# ---------------------------------------------------------------------------
# TestPevReportEndpoint
# ---------------------------------------------------------------------------


class TestPevReportEndpoint:
    """POST /api/v1/carriers/{client_id}/candidates/{driver_id}/pev/report"""

    @pytest.mark.asyncio
    async def test_generate_report_returns_url(
        self,
        client: AsyncClient,
        db: AsyncSession,
        admin_user: User,
        admin_token: str,
    ):
        """POST with existing PEV requests returns 200 with {url: ...}."""
        carrier = await _make_carrier(db, admin_user, usdot=_next_usdot())
        driver, app = await _make_driver_with_application(db, carrier.id)
        entry = await _make_employment_history(db, app.id)
        await _make_pev_request(db, driver.id, carrier.id, entry.id)

        mock_s3 = MagicMock()
        mock_s3.upload_file.return_value = True
        mock_s3.get_presigned_download_url.return_value = (
            "https://s3.example.com/test-report.pdf"
        )

        with (
            patch(
                "fleetmule_core.integrations.s3.get_s3_service",
                return_value=mock_s3,
            ),
            patch("fleetmule_core.services.docs.pdf.pdf_service") as mock_pdf,
        ):
            mock_pdf.generate_pev_log_report_pdf.return_value = b"fake-pdf"

            resp = await client.post(
                f"/api/v1/carriers/{carrier.id}/candidates/{driver.id}/pev/report",
                headers={"Authorization": f"Bearer {admin_token}"},
            )

        assert resp.status_code == 200
        data = resp.json()
        assert "url" in data
        assert "s3.example.com" in data["url"]

    @pytest.mark.asyncio
    async def test_generate_report_no_pevs_returns_404(
        self,
        client: AsyncClient,
        db: AsyncSession,
        admin_user: User,
        admin_token: str,
    ):
        """POST with a driver that has no PEV requests returns 404."""
        carrier = await _make_carrier(db, admin_user, usdot=_next_usdot())
        driver, _app = await _make_driver_with_application(db, carrier.id)

        resp = await client.post(
            f"/api/v1/carriers/{carrier.id}/candidates/{driver.id}/pev/report",
            headers={"Authorization": f"Bearer {admin_token}"},
        )

        assert resp.status_code == 404

    @pytest.mark.asyncio
    async def test_generate_report_unauthenticated_returns_401(
        self,
        client: AsyncClient,
        db: AsyncSession,
        admin_user: User,
        admin_token: str,
    ):
        """POST without auth header returns 401."""
        carrier = await _make_carrier(db, admin_user, usdot=_next_usdot())
        driver, _app = await _make_driver_with_application(db, carrier.id)

        resp = await client.post(
            f"/api/v1/carriers/{carrier.id}/candidates/{driver.id}/pev/report",
        )

        assert resp.status_code == 401

    @pytest.mark.asyncio
    async def test_generate_report_without_hiring_manage_returns_403(
        self,
        client: AsyncClient,
        db: AsyncSession,
        test_user: User,
        test_token: str,
    ):
        """POST by a user without hiring.manage permission returns 403."""
        # Carrier with membership for test_user but no carrier role assigned,
        # so require_carrier_permission("hiring.manage") returns 403.
        carrier = await _make_carrier_no_role(db, test_user, usdot=_next_usdot())
        driver = Driver(
            client_id=carrier.id,
            first_name="No",
            last_name="Permission",
            status=DriverStatus.screening,
        )
        await driver.save(db)

        resp = await client.post(
            f"/api/v1/carriers/{carrier.id}/candidates/{driver.id}/pev/report",
            headers={"Authorization": f"Bearer {test_token}"},
        )

        assert resp.status_code == 403


# ---------------------------------------------------------------------------
# TestPevListEndpoint
# ---------------------------------------------------------------------------


class TestPevListEndpoint:
    """GET /api/v1/carriers/{client_id}/candidates/{driver_id}/pev/"""

    @pytest.mark.asyncio
    async def test_list_pev_requests_as_admin(
        self,
        client: AsyncClient,
        db: AsyncSession,
        admin_user: User,
        admin_token: str,
    ):
        """Admin can list PEV requests for a candidate."""
        carrier = await _make_carrier(db, admin_user, usdot=_next_usdot())
        driver, app = await _make_driver_with_application(db, carrier.id)
        entry = await _make_employment_history(db, app.id)
        pev = await _make_pev_request(db, driver.id, carrier.id, entry.id)

        resp = await client.get(
            f"/api/v1/carriers/{carrier.id}/candidates/{driver.id}/pev/",
            headers={"Authorization": f"Bearer {admin_token}"},
        )

        assert resp.status_code == 200
        data = resp.json()
        assert isinstance(data, list)
        assert len(data) == 1
        assert data[0]["id"] == pev.id
        assert data[0]["employer_name"] == "Old Trucking Co"
        assert data[0]["status"] == "pending"

    @pytest.mark.asyncio
    async def test_list_pev_requests_empty(
        self,
        client: AsyncClient,
        db: AsyncSession,
        admin_user: User,
        admin_token: str,
    ):
        """Empty list returned when no PEV requests exist for the candidate."""
        carrier = await _make_carrier(db, admin_user, usdot=_next_usdot())
        driver, _app = await _make_driver_with_application(db, carrier.id)

        resp = await client.get(
            f"/api/v1/carriers/{carrier.id}/candidates/{driver.id}/pev/",
            headers={"Authorization": f"Bearer {admin_token}"},
        )

        assert resp.status_code == 200
        assert resp.json() == []

    @pytest.mark.asyncio
    async def test_list_pev_requests_unauthenticated(
        self,
        client: AsyncClient,
        db: AsyncSession,
        admin_user: User,
        admin_token: str,
    ):
        """401 returned when no auth header is provided."""
        carrier = await _make_carrier(db, admin_user, usdot=_next_usdot())
        driver, _app = await _make_driver_with_application(db, carrier.id)

        resp = await client.get(
            f"/api/v1/carriers/{carrier.id}/candidates/{driver.id}/pev/",
        )

        assert resp.status_code == 401

    @pytest.mark.asyncio
    async def test_list_pev_requests_scoped_to_driver(
        self,
        client: AsyncClient,
        db: AsyncSession,
        admin_user: User,
        admin_token: str,
    ):
        """Only PEV requests belonging to the specified driver are returned."""
        carrier = await _make_carrier(db, admin_user, usdot=_next_usdot())
        driver_a, app_a = await _make_driver_with_application(
            db, carrier.id, first_name="Alice"
        )
        driver_b, app_b = await _make_driver_with_application(
            db, carrier.id, first_name="Bob"
        )
        entry_a = await _make_employment_history(db, app_a.id, employer_name="Alpha Co")
        entry_b = await _make_employment_history(db, app_b.id, employer_name="Beta Co")
        await _make_pev_request(
            db, driver_a.id, carrier.id, entry_a.id, employer_name="Alpha Co"
        )
        await _make_pev_request(
            db, driver_b.id, carrier.id, entry_b.id, employer_name="Beta Co"
        )

        resp = await client.get(
            f"/api/v1/carriers/{carrier.id}/candidates/{driver_a.id}/pev/",
            headers={"Authorization": f"Bearer {admin_token}"},
        )

        assert resp.status_code == 200
        data = resp.json()
        assert len(data) == 1
        assert data[0]["employer_name"] == "Alpha Co"


# ---------------------------------------------------------------------------
# TestPevDetailEndpoint
# ---------------------------------------------------------------------------


class TestPevDetailEndpoint:
    """GET /api/v1/carriers/{client_id}/candidates/{driver_id}/pev/{pev_id}"""

    @pytest.mark.asyncio
    async def test_get_pev_detail(
        self,
        client: AsyncClient,
        db: AsyncSession,
        admin_user: User,
        admin_token: str,
    ):
        """Returns full detail with employment context fields."""
        carrier = await _make_carrier(db, admin_user, usdot=_next_usdot())
        driver, app = await _make_driver_with_application(db, carrier.id)
        entry = await _make_employment_history(
            db,
            app.id,
            employer_name="Detail Co",
            employer_email="detail@example.com",
        )
        pev = await _make_pev_request(
            db,
            driver.id,
            carrier.id,
            entry.id,
            employer_name="Detail Co",
            employer_email="detail@example.com",
        )

        resp = await client.get(
            f"/api/v1/carriers/{carrier.id}/candidates/{driver.id}/pev/{pev.id}",
            headers={"Authorization": f"Bearer {admin_token}"},
        )

        assert resp.status_code == 200
        data = resp.json()
        assert data["id"] == pev.id
        assert data["employer_name"] == "Detail Co"
        assert data["employer_email"] == "detail@example.com"
        # Employment context fields from EmploymentHistory
        assert data["employer_phone"] == "555-111-2222"
        assert data["employer_address"] == "100 Main St"
        assert data["employer_city"] == "Dallas"
        assert data["employer_state"] == "TX"
        assert data["position_held"] == "Driver"

    @pytest.mark.asyncio
    async def test_get_pev_not_found(
        self,
        client: AsyncClient,
        db: AsyncSession,
        admin_user: User,
        admin_token: str,
    ):
        """404 is returned for a non-existent PEV request ID."""
        carrier = await _make_carrier(db, admin_user, usdot=_next_usdot())
        driver, _app = await _make_driver_with_application(db, carrier.id)

        resp = await client.get(
            f"/api/v1/carriers/{carrier.id}/candidates/{driver.id}/pev/99999",
            headers={"Authorization": f"Bearer {admin_token}"},
        )

        assert resp.status_code == 404

    @pytest.mark.asyncio
    async def test_get_pev_cross_tenant(
        self,
        client: AsyncClient,
        db: AsyncSession,
        admin_user: User,
        admin_token: str,
    ):
        """404 when the PEV request belongs to a different client (tenant isolation)."""
        carrier_a = await _make_carrier(db, admin_user, usdot=_next_usdot())
        carrier_b = await _make_carrier(db, admin_user, usdot=_next_usdot())

        driver_a, app_a = await _make_driver_with_application(db, carrier_a.id)
        driver_b, app_b = await _make_driver_with_application(db, carrier_b.id)

        entry_a = await _make_employment_history(db, app_a.id)
        # PEV belongs to carrier_a / driver_a
        pev_a = await _make_pev_request(db, driver_a.id, carrier_a.id, entry_a.id)

        # Request it via carrier_b / driver_b — must be 404
        resp = await client.get(
            f"/api/v1/carriers/{carrier_b.id}/candidates/{driver_b.id}/pev/{pev_a.id}",
            headers={"Authorization": f"Bearer {admin_token}"},
        )

        assert resp.status_code == 404

    @pytest.mark.asyncio
    async def test_get_pev_detail_includes_attempts(
        self,
        client: AsyncClient,
        db: AsyncSession,
        admin_user: User,
        admin_token: str,
    ):
        """PEV detail response includes the attempts list."""
        carrier = await _make_carrier(db, admin_user, usdot=_next_usdot())
        driver, app = await _make_driver_with_application(db, carrier.id)
        entry = await _make_employment_history(db, app.id)
        pev = await _make_pev_request(
            db, driver.id, carrier.id, entry.id, status=PevRequestStatus.sent
        )
        # Manually create a PevAttempt
        attempt = PevAttempt(
            pev_request_id=pev.id,
            email_sent_to="hr@oldtrucking.example.com",
            method="manual",
            triggered_by_user_id=admin_user.id,
            success=True,
        )
        await attempt.save(db)

        # Remove the pev_req from the session identity map so the endpoint
        # reloads it fresh (including the selectin-loaded attempts relationship).
        await db.flush()
        db.expunge(pev)

        resp = await client.get(
            f"/api/v1/carriers/{carrier.id}/candidates/{driver.id}/pev/{pev.id}",
            headers={"Authorization": f"Bearer {admin_token}"},
        )

        assert resp.status_code == 200
        data = resp.json()
        assert "attempts" in data
        assert len(data["attempts"]) == 1
        assert data["attempts"][0]["email_sent_to"] == "hr@oldtrucking.example.com"


# ---------------------------------------------------------------------------
# TestPevSendEndpoint
# ---------------------------------------------------------------------------


class TestPevSendEndpoint:
    """POST /api/v1/carriers/{client_id}/candidates/{driver_id}/pev/{pev_id}/send"""

    @pytest.mark.asyncio
    async def test_manual_send_creates_attempt_and_updates_status(
        self,
        client: AsyncClient,
        db: AsyncSession,
        admin_user: User,
        admin_token: str,
    ):
        """Manual send creates a PevAttempt and moves status to 'sent'."""
        carrier = await _make_carrier(db, admin_user, usdot=_next_usdot())
        driver, app = await _make_driver_with_application(db, carrier.id)
        entry = await _make_employment_history(db, app.id)
        await _make_pev_esign_template(db)
        pev = await _make_pev_request(
            db,
            driver.id,
            carrier.id,
            entry.id,
            status=PevRequestStatus.pending,
        )

        with patch(
            "fleetmule_core.services.pev_service.pev_service.send_pev_email",
            new_callable=AsyncMock,
        ) as mock_send:
            mock_send.return_value = None

            resp = await client.post(
                f"/api/v1/carriers/{carrier.id}/candidates/{driver.id}/pev/{pev.id}/send",
                headers={"Authorization": f"Bearer {admin_token}"},
            )

        assert resp.status_code == 200
        mock_send.assert_awaited_once()
        call_kwargs = mock_send.call_args.kwargs
        assert call_kwargs["pev_request"].id == pev.id
        assert call_kwargs["triggered_by_user_id"] == admin_user.id

    @pytest.mark.asyncio
    async def test_send_with_email_override_updates_pev_email(
        self,
        client: AsyncClient,
        db: AsyncSession,
        admin_user: User,
        admin_token: str,
    ):
        """Providing employer_email in body updates the PEV request email before send.

        The new email is stored on the PEV request only — it is NOT synced back
        to the linked EmploymentHistory (decoupled design).
        """
        carrier = await _make_carrier(db, admin_user, usdot=_next_usdot())
        driver, app = await _make_driver_with_application(db, carrier.id)
        entry = await _make_employment_history(
            db, app.id, employer_email="old@example.com"
        )
        await _make_pev_esign_template(db)
        pev = await _make_pev_request(
            db,
            driver.id,
            carrier.id,
            entry.id,
            employer_email="old@example.com",
        )

        with patch(
            "fleetmule_core.services.pev_service.pev_service.send_pev_email",
            new_callable=AsyncMock,
        ) as mock_send:
            mock_send.return_value = None

            resp = await client.post(
                f"/api/v1/carriers/{carrier.id}/candidates/{driver.id}/pev/{pev.id}/send",
                headers={"Authorization": f"Bearer {admin_token}"},
                json={"employer_email": "new@example.com"},
            )

        assert resp.status_code == 200
        data = resp.json()
        assert data["employer_email"] == "new@example.com"

        # Confirm the PEV record was updated
        refreshed = await PevRequest.find(db, pev.id)
        assert refreshed.employer_email == "new@example.com"

        # EmploymentHistory must NOT be synced (decoupled design)
        refreshed_entry = await EmploymentHistory.find(db, entry.id)
        assert refreshed_entry.employer_email == "old@example.com"

    @pytest.mark.asyncio
    async def test_send_without_email_is_refused(
        self,
        client: AsyncClient,
        db: AsyncSession,
        admin_user: User,
        admin_token: str,
    ):
        """No address means nothing can go out, so the caller is told, not 200 (B5-08)."""
        carrier = await _make_carrier(db, admin_user, usdot=_next_usdot())
        driver, app = await _make_driver_with_application(db, carrier.id)
        entry = await _make_employment_history(db, app.id, employer_email=None)
        await _make_pev_esign_template(db)
        pev = await _make_pev_request(
            db,
            driver.id,
            carrier.id,
            entry.id,
            employer_email=None,
        )

        with patch(
            "fleetmule_core.services.pev_service.pev_service.send_pev_email",
            new_callable=AsyncMock,
        ) as mock_send:
            mock_send.return_value = None

            resp = await client.post(
                f"/api/v1/carriers/{carrier.id}/candidates/{driver.id}/pev/{pev.id}/send",
                headers={"Authorization": f"Bearer {admin_token}"},
            )

        assert resp.status_code == 400
        assert "email" in resp.json()["detail"].lower()
        mock_send.assert_not_awaited()

    @pytest.mark.asyncio
    async def test_send_that_the_provider_refuses_answers_502(
        self,
        client: AsyncClient,
        db: AsyncSession,
        admin_user: User,
        admin_token: str,
    ):
        """A refused address is a failed send, not a "PEV request sent" (B5-08)."""
        carrier = await _make_carrier(db, admin_user, usdot=_next_usdot())
        driver, app = await _make_driver_with_application(db, carrier.id)
        entry = await _make_employment_history(db, app.id)
        pev = await _make_pev_request(db, driver.id, carrier.id, entry.id)
        failed = PevAttempt(
            pev_request_id=pev.id,
            email_sent_to=pev.employer_email,
            method=PevAttemptMethod.manual,
            sent_at=datetime.now(UTC),
            success=False,
            error_message="502: Failed to send email",
        )
        await failed.save(db)

        with patch(
            "fleetmule_core.services.pev_service.pev_service.send_pev_email",
            new_callable=AsyncMock,
            return_value=failed,
        ):
            resp = await client.post(
                f"/api/v1/carriers/{carrier.id}/candidates/{driver.id}/pev/{pev.id}/send",
                headers={"Authorization": f"Bearer {admin_token}"},
            )

        assert resp.status_code == 502
        detail = resp.json()["detail"]
        assert pev.employer_email in detail
        assert "Failed to send email" in detail

    @pytest.mark.asyncio
    async def test_send_pev_not_found_returns_404(
        self,
        client: AsyncClient,
        db: AsyncSession,
        admin_user: User,
        admin_token: str,
    ):
        """404 when attempting to send a non-existent PEV request."""
        carrier = await _make_carrier(db, admin_user, usdot=_next_usdot())
        driver, _app = await _make_driver_with_application(db, carrier.id)

        resp = await client.post(
            f"/api/v1/carriers/{carrier.id}/candidates/{driver.id}/pev/99999/send",
            headers={"Authorization": f"Bearer {admin_token}"},
        )

        assert resp.status_code == 404

    @pytest.mark.asyncio
    async def test_send_unauthenticated_returns_401(
        self,
        client: AsyncClient,
        db: AsyncSession,
        admin_user: User,
        admin_token: str,
    ):
        """401 when no auth header is provided on send."""
        carrier = await _make_carrier(db, admin_user, usdot=_next_usdot())
        driver, app = await _make_driver_with_application(db, carrier.id)
        entry = await _make_employment_history(db, app.id)
        pev = await _make_pev_request(db, driver.id, carrier.id, entry.id)

        resp = await client.post(
            f"/api/v1/carriers/{carrier.id}/candidates/{driver.id}/pev/{pev.id}/send",
        )

        assert resp.status_code == 401


# ---------------------------------------------------------------------------
# TestPevUpdateEndpoint
# ---------------------------------------------------------------------------


class TestPevUpdateEndpoint:
    """PATCH /api/v1/carriers/{client_id}/candidates/{driver_id}/pev/{pev_id}"""

    @pytest.mark.asyncio
    async def test_update_email_persists_on_pev_request(
        self,
        client: AsyncClient,
        db: AsyncSession,
        admin_user: User,
        admin_token: str,
    ):
        """PATCH updates the employer_email on the PEV request."""
        carrier = await _make_carrier(db, admin_user, usdot=_next_usdot())
        driver, app = await _make_driver_with_application(db, carrier.id)
        entry = await _make_employment_history(
            db, app.id, employer_email="original@example.com"
        )
        pev = await _make_pev_request(
            db,
            driver.id,
            carrier.id,
            entry.id,
            employer_email="original@example.com",
        )

        resp = await client.patch(
            f"/api/v1/carriers/{carrier.id}/candidates/{driver.id}/pev/{pev.id}",
            headers={"Authorization": f"Bearer {admin_token}"},
            json={"employer_email": "updated@example.com"},
        )

        assert resp.status_code == 200
        data = resp.json()
        assert data["employer_email"] == "updated@example.com"

        refreshed = await PevRequest.find(db, pev.id)
        assert refreshed.employer_email == "updated@example.com"

    @pytest.mark.asyncio
    async def test_update_email_does_not_sync_to_employment_history(
        self,
        client: AsyncClient,
        db: AsyncSession,
        admin_user: User,
        admin_token: str,
    ):
        """PATCH does NOT sync the new email back to the linked EmploymentHistory (decoupled)."""
        carrier = await _make_carrier(db, admin_user, usdot=_next_usdot())
        driver, app = await _make_driver_with_application(db, carrier.id)
        entry = await _make_employment_history(
            db, app.id, employer_email="original@example.com"
        )
        pev = await _make_pev_request(
            db,
            driver.id,
            carrier.id,
            entry.id,
            employer_email="original@example.com",
        )

        resp = await client.patch(
            f"/api/v1/carriers/{carrier.id}/candidates/{driver.id}/pev/{pev.id}",
            headers={"Authorization": f"Bearer {admin_token}"},
            json={"employer_email": "changed@example.com"},
        )

        assert resp.status_code == 200

        # PEV email updated but employment history is NOT changed (decoupled)
        refreshed_entry = await EmploymentHistory.find(db, entry.id)
        assert refreshed_entry.employer_email == "original@example.com"

    @pytest.mark.asyncio
    async def test_update_email_invalid_format_returns_422(
        self,
        client: AsyncClient,
        db: AsyncSession,
        admin_user: User,
        admin_token: str,
    ):
        """422 returned when employer_email is not a valid email address."""
        carrier = await _make_carrier(db, admin_user, usdot=_next_usdot())
        driver, app = await _make_driver_with_application(db, carrier.id)
        entry = await _make_employment_history(db, app.id)
        pev = await _make_pev_request(db, driver.id, carrier.id, entry.id)

        resp = await client.patch(
            f"/api/v1/carriers/{carrier.id}/candidates/{driver.id}/pev/{pev.id}",
            headers={"Authorization": f"Bearer {admin_token}"},
            json={"employer_email": "not-a-valid-email"},
        )

        assert resp.status_code == 422

    @pytest.mark.asyncio
    async def test_update_pev_not_found_returns_404(
        self,
        client: AsyncClient,
        db: AsyncSession,
        admin_user: User,
        admin_token: str,
    ):
        """404 returned when the PEV request does not exist."""
        carrier = await _make_carrier(db, admin_user, usdot=_next_usdot())
        driver, _app = await _make_driver_with_application(db, carrier.id)

        resp = await client.patch(
            f"/api/v1/carriers/{carrier.id}/candidates/{driver.id}/pev/99999",
            headers={"Authorization": f"Bearer {admin_token}"},
            json={"employer_email": "valid@example.com"},
        )

        assert resp.status_code == 404

    @pytest.mark.asyncio
    async def test_update_pev_unauthenticated_returns_401(
        self,
        client: AsyncClient,
        db: AsyncSession,
        admin_user: User,
        admin_token: str,
    ):
        """401 when no auth header is provided on PATCH."""
        carrier = await _make_carrier(db, admin_user, usdot=_next_usdot())
        driver, app = await _make_driver_with_application(db, carrier.id)
        entry = await _make_employment_history(db, app.id)
        pev = await _make_pev_request(db, driver.id, carrier.id, entry.id)

        resp = await client.patch(
            f"/api/v1/carriers/{carrier.id}/candidates/{driver.id}/pev/{pev.id}",
            json={"employer_email": "noauth@example.com"},
        )

        assert resp.status_code == 401

    @pytest.mark.asyncio
    async def test_update_retry_interval_days_persists(
        self,
        client: AsyncClient,
        db: AsyncSession,
        admin_user: User,
        admin_token: str,
    ):
        """PATCH with retry_interval_days stores the new value on the PEV request."""
        carrier = await _make_carrier(db, admin_user, usdot=_next_usdot())
        driver, app = await _make_driver_with_application(db, carrier.id)
        entry = await _make_employment_history(db, app.id)
        pev = await _make_pev_request(db, driver.id, carrier.id, entry.id)

        resp = await client.patch(
            f"/api/v1/carriers/{carrier.id}/candidates/{driver.id}/pev/{pev.id}",
            headers={"Authorization": f"Bearer {admin_token}"},
            json={"retry_interval_days": 5},
        )

        assert resp.status_code == 200
        data = resp.json()
        assert data["retry_interval_days"] == 5

        # Verify the value was persisted in the DB
        refreshed = await PevRequest.find(db, pev.id)
        assert refreshed.retry_interval_days == 5

    @pytest.mark.asyncio
    async def test_update_retry_interval_days_zero_clears_value(
        self,
        client: AsyncClient,
        db: AsyncSession,
        admin_user: User,
        admin_token: str,
    ):
        """PATCH with retry_interval_days=0 clears the field (sets to None)."""
        carrier = await _make_carrier(db, admin_user, usdot=_next_usdot())
        driver, app = await _make_driver_with_application(db, carrier.id)
        entry = await _make_employment_history(db, app.id)
        pev = await _make_pev_request(db, driver.id, carrier.id, entry.id)

        # Set a value first
        await client.patch(
            f"/api/v1/carriers/{carrier.id}/candidates/{driver.id}/pev/{pev.id}",
            headers={"Authorization": f"Bearer {admin_token}"},
            json={"retry_interval_days": 7},
        )

        # Now clear it by sending 0
        resp = await client.patch(
            f"/api/v1/carriers/{carrier.id}/candidates/{driver.id}/pev/{pev.id}",
            headers={"Authorization": f"Bearer {admin_token}"},
            json={"retry_interval_days": 0},
        )

        assert resp.status_code == 200
        data = resp.json()
        assert data["retry_interval_days"] is None

        refreshed = await PevRequest.find(db, pev.id)
        assert refreshed.retry_interval_days is None


# ---------------------------------------------------------------------------
# TestPevScheduleAndCallLogEndpoints
# ---------------------------------------------------------------------------


class TestPevScheduleAndCallLogEndpoints:
    """PEV manual schedules and phone call logs."""

    @pytest.mark.asyncio
    async def test_create_schedule_appears_on_pev_timeline(
        self,
        client: AsyncClient,
        db: AsyncSession,
        admin_user: User,
        admin_token: str,
    ):
        carrier = await _make_carrier(db, admin_user, usdot=_next_usdot())
        driver, app = await _make_driver_with_application(db, carrier.id)
        entry = await _make_employment_history(db, app.id)
        pev = await _make_pev_request(db, driver.id, carrier.id, entry.id)
        scheduled_at = datetime.now(UTC) + timedelta(days=3)

        resp = await client.post(
            f"/api/v1/carriers/{carrier.id}/candidates/{driver.id}/pev/{pev.id}/schedules",
            headers={"Authorization": f"Bearer {admin_token}"},
            json={"scheduled_at": scheduled_at.isoformat()},
        )

        assert resp.status_code == 200
        schedule = resp.json()
        assert schedule["status"] == "pending"
        assert schedule["pev_request_id"] == pev.id

        list_resp = await client.get(
            f"/api/v1/carriers/{carrier.id}/candidates/{driver.id}/pev/",
            headers={"Authorization": f"Bearer {admin_token}"},
        )
        assert list_resp.status_code == 200
        data = list_resp.json()[0]
        assert data["scheduled_sends"][0]["id"] == schedule["id"]
        assert data["timeline_events"][0]["type"] == "scheduled_send"

    @pytest.mark.asyncio
    async def test_cancel_pending_schedule_updates_status(
        self,
        client: AsyncClient,
        db: AsyncSession,
        admin_user: User,
        admin_token: str,
    ):
        carrier = await _make_carrier(db, admin_user, usdot=_next_usdot())
        driver, app = await _make_driver_with_application(db, carrier.id)
        entry = await _make_employment_history(db, app.id)
        pev = await _make_pev_request(db, driver.id, carrier.id, entry.id)
        schedule = PevScheduledSend(
            pev_request_id=pev.id,
            scheduled_at=datetime.now(UTC) + timedelta(days=1),
            status=PevScheduledSendStatus.pending,
            created_by_user_id=admin_user.id,
        )
        await schedule.save(db)

        resp = await client.delete(
            f"/api/v1/carriers/{carrier.id}/candidates/{driver.id}/pev/{pev.id}/schedules/{schedule.id}",
            headers={"Authorization": f"Bearer {admin_token}"},
        )

        assert resp.status_code == 204
        refreshed = await PevScheduledSend.find(db, schedule.id)
        assert refreshed.status == PevScheduledSendStatus.cancelled

    @pytest.mark.asyncio
    async def test_create_call_log_uses_pev_attempts(
        self,
        client: AsyncClient,
        db: AsyncSession,
        admin_user: User,
        admin_token: str,
    ):
        carrier = await _make_carrier(db, admin_user, usdot=_next_usdot())
        driver, app = await _make_driver_with_application(db, carrier.id)
        entry = await _make_employment_history(db, app.id)
        pev = await _make_pev_request(db, driver.id, carrier.id, entry.id)
        occurred_at = datetime.now(UTC).replace(microsecond=0)

        resp = await client.post(
            f"/api/v1/carriers/{carrier.id}/candidates/{driver.id}/pev/{pev.id}/call-logs",
            headers={"Authorization": f"Bearer {admin_token}"},
            json={
                "occurred_at": occurred_at.isoformat(),
                "phone_number": "555-111-2222",
                "note": "Called at 12:45, left voicemail",
            },
        )

        assert resp.status_code == 200
        data = resp.json()
        assert data["method"] == "phone_call"
        assert data["email_sent_to"] is None
        assert data["phone_number"] == "555-111-2222"
        assert data["note"] == "Called at 12:45, left voicemail"

        result = await db.exec(select(PevAttempt).where(PevAttempt.id == data["id"]))
        attempt = result.one()
        assert attempt.method == PevAttemptMethod.phone_call
        assert attempt.note == "Called at 12:45, left voicemail"

        list_resp = await client.get(
            f"/api/v1/carriers/{carrier.id}/candidates/{driver.id}/pev/",
            headers={"Authorization": f"Bearer {admin_token}"},
        )
        assert list_resp.status_code == 200
        timeline = list_resp.json()[0]["timeline_events"]
        assert timeline[0]["type"] == "call_log"
        assert timeline[0]["description"] == "Called at 12:45, left voicemail"

    @pytest.mark.asyncio
    async def test_create_schedule_unauthenticated_returns_401(
        self,
        client: AsyncClient,
        db: AsyncSession,
        admin_user: User,
        admin_token: str,
    ):
        """401 returned when no auth header is provided on POST schedules."""
        carrier = await _make_carrier(db, admin_user, usdot=_next_usdot())
        driver, app = await _make_driver_with_application(db, carrier.id)
        entry = await _make_employment_history(db, app.id)
        pev = await _make_pev_request(db, driver.id, carrier.id, entry.id)
        scheduled_at = datetime.now(UTC) + timedelta(days=1)

        resp = await client.post(
            f"/api/v1/carriers/{carrier.id}/candidates/{driver.id}/pev/{pev.id}/schedules",
            json={"scheduled_at": scheduled_at.isoformat()},
        )

        assert resp.status_code == 401

    @pytest.mark.asyncio
    async def test_cancel_schedule_unauthenticated_returns_401(
        self,
        client: AsyncClient,
        db: AsyncSession,
        admin_user: User,
        admin_token: str,
    ):
        """401 returned when no auth header is provided on DELETE schedules."""
        carrier = await _make_carrier(db, admin_user, usdot=_next_usdot())
        driver, app = await _make_driver_with_application(db, carrier.id)
        entry = await _make_employment_history(db, app.id)
        pev = await _make_pev_request(db, driver.id, carrier.id, entry.id)
        schedule = PevScheduledSend(
            pev_request_id=pev.id,
            scheduled_at=datetime.now(UTC) + timedelta(days=1),
            status=PevScheduledSendStatus.pending,
            created_by_user_id=admin_user.id,
        )
        await schedule.save(db)

        resp = await client.delete(
            f"/api/v1/carriers/{carrier.id}/candidates/{driver.id}/pev/{pev.id}/schedules/{schedule.id}",
        )

        assert resp.status_code == 401

    @pytest.mark.asyncio
    async def test_create_call_log_unauthenticated_returns_401(
        self,
        client: AsyncClient,
        db: AsyncSession,
        admin_user: User,
        admin_token: str,
    ):
        """401 returned when no auth header is provided on POST call-logs."""
        carrier = await _make_carrier(db, admin_user, usdot=_next_usdot())
        driver, app = await _make_driver_with_application(db, carrier.id)
        entry = await _make_employment_history(db, app.id)
        pev = await _make_pev_request(db, driver.id, carrier.id, entry.id)

        resp = await client.post(
            f"/api/v1/carriers/{carrier.id}/candidates/{driver.id}/pev/{pev.id}/call-logs",
            json={
                "occurred_at": datetime.now(UTC).isoformat(),
                "note": "Left voicemail",
            },
        )

        assert resp.status_code == 401

    @pytest.mark.asyncio
    async def test_cancel_schedule_wrong_pev_returns_404(
        self,
        client: AsyncClient,
        db: AsyncSession,
        admin_user: User,
        admin_token: str,
    ):
        """404 when cancelling a schedule that belongs to a different PEV request."""
        carrier = await _make_carrier(db, admin_user, usdot=_next_usdot())
        driver, app = await _make_driver_with_application(db, carrier.id)
        entry_a = await _make_employment_history(
            db, app.id, employer_name="Employer A", employer_email="a@example.com"
        )
        entry_b = await _make_employment_history(
            db, app.id, employer_name="Employer B", employer_email="b@example.com"
        )
        pev_a = await _make_pev_request(
            db, driver.id, carrier.id, entry_a.id, employer_email="a@example.com"
        )
        pev_b = await _make_pev_request(
            db, driver.id, carrier.id, entry_b.id, employer_email="b@example.com"
        )

        # Create a schedule for PEV A
        schedule = PevScheduledSend(
            pev_request_id=pev_a.id,
            scheduled_at=datetime.now(UTC) + timedelta(days=2),
            status=PevScheduledSendStatus.pending,
            created_by_user_id=admin_user.id,
        )
        await schedule.save(db)

        # Try to cancel PEV A's schedule via PEV B's URL
        resp = await client.delete(
            f"/api/v1/carriers/{carrier.id}/candidates/{driver.id}/pev/{pev_b.id}/schedules/{schedule.id}",
            headers={"Authorization": f"Bearer {admin_token}"},
        )

        assert resp.status_code == 404

    @pytest.mark.asyncio
    async def test_create_schedule_completed_pev_returns_400(
        self,
        client: AsyncClient,
        db: AsyncSession,
        admin_user: User,
        admin_token: str,
    ):
        """400 returned when trying to schedule a PEV request that is already completed."""
        carrier = await _make_carrier(db, admin_user, usdot=_next_usdot())
        driver, app = await _make_driver_with_application(db, carrier.id)
        entry = await _make_employment_history(db, app.id)
        pev = await _make_pev_request(
            db, driver.id, carrier.id, entry.id, status=PevRequestStatus.completed
        )
        scheduled_at = datetime.now(UTC) + timedelta(days=1)

        resp = await client.post(
            f"/api/v1/carriers/{carrier.id}/candidates/{driver.id}/pev/{pev.id}/schedules",
            headers={"Authorization": f"Bearer {admin_token}"},
            json={"scheduled_at": scheduled_at.isoformat()},
        )

        assert resp.status_code == 400
        assert "completed" in resp.json()["detail"].lower()

    @pytest.mark.asyncio
    async def test_create_schedule_past_time_returns_400(
        self,
        client: AsyncClient,
        db: AsyncSession,
        admin_user: User,
        admin_token: str,
    ):
        """400 returned when scheduled_at is in the past."""
        carrier = await _make_carrier(db, admin_user, usdot=_next_usdot())
        driver, app = await _make_driver_with_application(db, carrier.id)
        entry = await _make_employment_history(db, app.id)
        pev = await _make_pev_request(db, driver.id, carrier.id, entry.id)
        past_time = datetime.now(UTC) - timedelta(hours=1)

        resp = await client.post(
            f"/api/v1/carriers/{carrier.id}/candidates/{driver.id}/pev/{pev.id}/schedules",
            headers={"Authorization": f"Bearer {admin_token}"},
            json={"scheduled_at": past_time.isoformat()},
        )

        assert resp.status_code == 400
        assert "future" in resp.json()["detail"].lower()

    @pytest.mark.asyncio
    async def test_create_call_log_empty_note_returns_422(
        self,
        client: AsyncClient,
        db: AsyncSession,
        admin_user: User,
        admin_token: str,
    ):
        """422 returned when call-log note is an empty string (min_length=1 on schema)."""
        carrier = await _make_carrier(db, admin_user, usdot=_next_usdot())
        driver, app = await _make_driver_with_application(db, carrier.id)
        entry = await _make_employment_history(db, app.id)
        pev = await _make_pev_request(db, driver.id, carrier.id, entry.id)

        resp = await client.post(
            f"/api/v1/carriers/{carrier.id}/candidates/{driver.id}/pev/{pev.id}/call-logs",
            headers={"Authorization": f"Bearer {admin_token}"},
            json={
                "occurred_at": datetime.now(UTC).isoformat(),
                "note": "",
            },
        )

        assert resp.status_code == 422


# ---------------------------------------------------------------------------
# TestPevSendAllEndpoint
# ---------------------------------------------------------------------------


class TestPevSendAllEndpoint:
    """POST /api/v1/carriers/{client_id}/candidates/{driver_id}/pev/send-all"""

    @pytest.mark.asyncio
    async def test_send_all_dispatches_to_pending_requests_with_email(
        self,
        client: AsyncClient,
        db: AsyncSession,
        admin_user: User,
        admin_token: str,
    ):
        """send-all sends to all pending/sent PEV requests that have an email."""
        carrier = await _make_carrier(db, admin_user, usdot=_next_usdot())
        driver, app = await _make_driver_with_application(db, carrier.id)
        entry_1 = await _make_employment_history(
            db, app.id, employer_name="Co One", employer_email="co1@example.com"
        )
        entry_2 = await _make_employment_history(
            db, app.id, employer_name="Co Two", employer_email="co2@example.com"
        )
        await _make_pev_esign_template(db)
        await _make_pev_request(
            db,
            driver.id,
            carrier.id,
            entry_1.id,
            employer_email="co1@example.com",
            status=PevRequestStatus.pending,
        )
        await _make_pev_request(
            db,
            driver.id,
            carrier.id,
            entry_2.id,
            employer_email="co2@example.com",
            status=PevRequestStatus.pending,
        )

        with patch(
            "fleetmule_core.services.pev_service.pev_service.send_pev_email",
            new_callable=AsyncMock,
        ) as mock_send:
            mock_send.return_value = None

            resp = await client.post(
                f"/api/v1/carriers/{carrier.id}/candidates/{driver.id}/pev/send-all",
                headers={"Authorization": f"Bearer {admin_token}"},
            )

        assert resp.status_code == 200
        data = resp.json()
        assert data["sent"] == 2
        assert data["skipped"] == 0
        assert data["errors"] == []
        assert mock_send.await_count == 2

    @pytest.mark.asyncio
    async def test_send_all_skips_requests_without_email(
        self,
        client: AsyncClient,
        db: AsyncSession,
        admin_user: User,
        admin_token: str,
    ):
        """send-all skips PEV requests that have no employer_email set."""
        carrier = await _make_carrier(db, admin_user, usdot=_next_usdot())
        driver, app = await _make_driver_with_application(db, carrier.id)
        entry_with = await _make_employment_history(
            db, app.id, employer_name="Has Email Co", employer_email="has@example.com"
        )
        entry_without = await _make_employment_history(
            db, app.id, employer_name="No Email Co", employer_email=None
        )
        await _make_pev_esign_template(db)
        await _make_pev_request(
            db,
            driver.id,
            carrier.id,
            entry_with.id,
            employer_email="has@example.com",
            status=PevRequestStatus.pending,
        )
        # This request has no email — the endpoint filters it via SQL WHERE clause
        await _make_pev_request(
            db,
            driver.id,
            carrier.id,
            entry_without.id,
            employer_email=None,
            status=PevRequestStatus.pending,
        )

        with patch(
            "fleetmule_core.services.pev_service.pev_service.send_pev_email",
            new_callable=AsyncMock,
        ) as mock_send:
            mock_send.return_value = None

            resp = await client.post(
                f"/api/v1/carriers/{carrier.id}/candidates/{driver.id}/pev/send-all",
                headers={"Authorization": f"Bearer {admin_token}"},
            )

        assert resp.status_code == 200
        data = resp.json()
        # Only the request with an email was fetched from DB (WHERE clause excludes None)
        assert data["sent"] == 1
        assert mock_send.await_count == 1

    @pytest.mark.asyncio
    async def test_send_all_excludes_completed_requests(
        self,
        client: AsyncClient,
        db: AsyncSession,
        admin_user: User,
        admin_token: str,
    ):
        """send-all ignores PEV requests that are already completed."""
        carrier = await _make_carrier(db, admin_user, usdot=_next_usdot())
        driver, app = await _make_driver_with_application(db, carrier.id)
        entry = await _make_employment_history(
            db, app.id, employer_email="done@example.com"
        )
        await _make_pev_esign_template(db)
        await _make_pev_request(
            db,
            driver.id,
            carrier.id,
            entry.id,
            employer_email="done@example.com",
            status=PevRequestStatus.completed,
        )

        with patch(
            "fleetmule_core.services.pev_service.pev_service.send_pev_email",
            new_callable=AsyncMock,
        ) as mock_send:
            mock_send.return_value = None

            resp = await client.post(
                f"/api/v1/carriers/{carrier.id}/candidates/{driver.id}/pev/send-all",
                headers={"Authorization": f"Bearer {admin_token}"},
            )

        assert resp.status_code == 200
        data = resp.json()
        assert data["sent"] == 0
        mock_send.assert_not_awaited()

    @pytest.mark.asyncio
    async def test_send_all_reports_a_refused_address_as_an_error(
        self,
        client: AsyncClient,
        db: AsyncSession,
        admin_user: User,
        admin_token: str,
    ):
        """A recorded failed attempt is an error, not one more "sent" (B5-08)."""
        carrier = await _make_carrier(db, admin_user, usdot=_next_usdot())
        driver, app = await _make_driver_with_application(db, carrier.id)
        good_entry = await _make_employment_history(db, app.id, employer_name="Good Co")
        bad_entry = await _make_employment_history(db, app.id, employer_name="Bad Co")
        good = await _make_pev_request(
            db, driver.id, carrier.id, good_entry.id, employer_name="Good Co"
        )
        await _make_pev_request(
            db,
            driver.id,
            carrier.id,
            bad_entry.id,
            employer_name="Bad Co",
            employer_email="not-an-email",
        )

        async def send(*, db, pev_request, **kwargs):
            attempt = PevAttempt(
                pev_request_id=pev_request.id,
                email_sent_to=pev_request.employer_email,
                method=PevAttemptMethod.manual,
                sent_at=datetime.now(UTC),
                success=pev_request.id == good.id,
                error_message=None
                if pev_request.id == good.id
                else "502: Failed to send email",
            )
            await attempt.save(db)
            return attempt

        with patch(
            "fleetmule_core.services.pev_service.pev_service.send_pev_email",
            new=send,
        ):
            resp = await client.post(
                f"/api/v1/carriers/{carrier.id}/candidates/{driver.id}/pev/send-all",
                headers={"Authorization": f"Bearer {admin_token}"},
            )

        assert resp.status_code == 200
        data = resp.json()
        assert data["sent"] == 1
        assert data["errors"] == ["Bad Co (not-an-email): 502: Failed to send email"]

    @pytest.mark.asyncio
    async def test_send_all_returns_errors_on_service_exception(
        self,
        client: AsyncClient,
        db: AsyncSession,
        admin_user: User,
        admin_token: str,
    ):
        """send-all captures service exceptions per-request and returns them in 'errors'."""
        carrier = await _make_carrier(db, admin_user, usdot=_next_usdot())
        driver, app = await _make_driver_with_application(db, carrier.id)
        entry = await _make_employment_history(
            db, app.id, employer_email="fail@example.com"
        )
        await _make_pev_esign_template(db)
        await _make_pev_request(
            db,
            driver.id,
            carrier.id,
            entry.id,
            employer_email="fail@example.com",
            status=PevRequestStatus.pending,
        )

        with patch(
            "fleetmule_core.services.pev_service.pev_service.send_pev_email",
            new_callable=AsyncMock,
            side_effect=RuntimeError("SMTP timeout"),
        ):
            resp = await client.post(
                f"/api/v1/carriers/{carrier.id}/candidates/{driver.id}/pev/send-all",
                headers={"Authorization": f"Bearer {admin_token}"},
            )

        assert resp.status_code == 200
        data = resp.json()
        assert data["sent"] == 0
        assert len(data["errors"]) == 1
        # Error message is sanitized — does not leak internal exception details
        assert "pev_request_id=" in data["errors"][0]
        assert "SMTP timeout" not in data["errors"][0]

    @pytest.mark.asyncio
    async def test_send_all_unauthenticated_returns_401(
        self,
        client: AsyncClient,
        db: AsyncSession,
        admin_user: User,
        admin_token: str,
    ):
        """401 when no auth header is provided on send-all."""
        carrier = await _make_carrier(db, admin_user, usdot=_next_usdot())
        driver, _app = await _make_driver_with_application(db, carrier.id)

        resp = await client.post(
            f"/api/v1/carriers/{carrier.id}/candidates/{driver.id}/pev/send-all",
        )

        assert resp.status_code == 401


# ---------------------------------------------------------------------------
# Helpers for new test classes
# ---------------------------------------------------------------------------


async def _make_esign_agreement(
    db: AsyncSession,
    client_id: int,
    driver_id: int,
    template_id: int,
    *,
    status: EsignAgreementStatus = EsignAgreementStatus.pending,
) -> EsignAgreement:
    """Create an EsignAgreement linked to a driver."""
    agreement = EsignAgreement(
        client_id=client_id,
        template_id=template_id,
        entity_type=EsignAgreementEntityType.employer,
        entity_id=driver_id,
        status=status,
    )
    await agreement.save(db)
    return agreement


async def _make_esign_signer(
    db: AsyncSession,
    agreement_id: int,
    *,
    name: str = "Employer Rep",
    email: str = "employer@example.com",
    filled_fields: dict | None = None,
) -> EsignSigner:
    """Create an EsignSigner on an agreement."""
    signer = EsignSigner(
        agreement_id=agreement_id,
        name=name,
        email=email,
        filled_fields=filled_fields or {},
    )
    await signer.save(db)
    return signer


async def _make_esign_artifact(
    db: AsyncSession,
    agreement_id: int,
    *,
    artifact_type: EsignArtifactType = EsignArtifactType.final_pdf,
    s3_key: str = "pev/test-agreement/final.pdf",
    filename: str = "pev-final.pdf",
) -> EsignArtifact:
    """Create an EsignArtifact for an agreement."""
    artifact = EsignArtifact(
        agreement_id=agreement_id,
        type=artifact_type,
        s3_key=s3_key,
        filename=filename,
        size_bytes=1024,
    )
    await artifact.save(db)
    return artifact


# ---------------------------------------------------------------------------
# TestPevDownloadEndpoint
# ---------------------------------------------------------------------------


class TestPevDownloadEndpoint:
    """GET /api/v1/carriers/{client_id}/candidates/{driver_id}/pev/{pev_id}/download"""

    @pytest.mark.asyncio
    async def test_download_completed_pev_returns_url(
        self,
        client: AsyncClient,
        db: AsyncSession,
        admin_user: User,
        admin_token: str,
    ):
        """Completed PEV with a final_pdf artifact returns 200 with a presigned URL."""
        carrier = await _make_carrier(db, admin_user, usdot=_next_usdot())
        driver, app = await _make_driver_with_application(db, carrier.id)
        entry = await _make_employment_history(db, app.id)
        template = await _make_pev_esign_template(db)
        agreement = await _make_esign_agreement(
            db,
            carrier.id,
            driver.id,
            template.id,
            status=EsignAgreementStatus.completed,
        )
        artifact = await _make_esign_artifact(
            db,
            agreement.id,
            s3_key="pev/test/final.pdf",
            filename="pev-final.pdf",
        )
        pev = PevRequest(
            driver_id=driver.id,
            client_id=carrier.id,
            employment_history_id=entry.id,
            employer_name="Old Trucking Co",
            employer_email="hr@oldtrucking.example.com",
            status=PevRequestStatus.completed,
            esign_agreement_id=agreement.id,
        )
        await pev.save(db)

        mock_s3 = MagicMock()
        mock_s3.object_exists.return_value = True
        mock_s3.get_presigned_download_url.return_value = (
            "https://s3.example.com/pev/test/final.pdf?X-Amz-Signature=abc123"
        )

        with patch(
            "fleetmule_core.integrations.s3.get_s3_service",
            return_value=mock_s3,
        ):
            resp = await client.get(
                f"/api/v1/carriers/{carrier.id}/candidates/{driver.id}/pev/{pev.id}/download",
                headers={"Authorization": f"Bearer {admin_token}"},
            )

        assert resp.status_code == 200
        data = resp.json()
        assert "url" in data
        assert "s3.example.com" in data["url"]
        mock_s3.object_exists.assert_called_once_with(artifact.s3_key)
        mock_s3.get_presigned_download_url.assert_called_once()

    @pytest.mark.asyncio
    async def test_download_non_ascii_filename_is_ascii_safe(
        self,
        client: AsyncClient,
        db: AsyncSession,
        admin_user: User,
        admin_token: str,
    ):
        """An em dash in the artifact filename never reaches Content-Disposition (ENG-1170)."""
        carrier = await _make_carrier(db, admin_user, usdot=_next_usdot())
        driver, app = await _make_driver_with_application(db, carrier.id)
        entry = await _make_employment_history(db, app.id)
        template = await _make_pev_esign_template(db)
        agreement = await _make_esign_agreement(
            db,
            carrier.id,
            driver.id,
            template.id,
            status=EsignAgreementStatus.completed,
        )
        artifact = await _make_esign_artifact(
            db,
            agreement.id,
            s3_key="pev/test/final.pdf",
            filename="PEV_\u2014_Old_Trucking_signed.pdf",
        )
        pev = PevRequest(
            driver_id=driver.id,
            client_id=carrier.id,
            employment_history_id=entry.id,
            employer_name="Old Trucking Co",
            employer_email="hr@oldtrucking.example.com",
            status=PevRequestStatus.completed,
            esign_agreement_id=agreement.id,
        )
        await pev.save(db)

        mock_s3 = MagicMock()
        mock_s3.object_exists.return_value = True
        mock_s3.get_presigned_download_url.return_value = (
            "https://s3.example.com/pev/test/final.pdf?X-Amz-Signature=abc123"
        )

        with patch(
            "fleetmule_core.integrations.s3.get_s3_service",
            return_value=mock_s3,
        ):
            resp = await client.get(
                f"/api/v1/carriers/{carrier.id}/candidates/{driver.id}/pev/{pev.id}/download",
                headers={"Authorization": f"Bearer {admin_token}"},
            )

        assert resp.status_code == 200
        data = resp.json()
        assert "url" in data
        assert "s3.example.com" in data["url"]
        mock_s3.object_exists.assert_called_once_with(artifact.s3_key)
        mock_s3.get_presigned_download_url.assert_called_once()
        filename = mock_s3.get_presigned_download_url.call_args.kwargs["filename"]
        assert filename == "PEV_-_Old_Trucking_signed.pdf"

    @pytest.mark.asyncio
    async def test_download_incomplete_pev_returns_400(
        self,
        client: AsyncClient,
        db: AsyncSession,
        admin_user: User,
        admin_token: str,
    ):
        """400 returned when PEV request is not yet completed."""
        carrier = await _make_carrier(db, admin_user, usdot=_next_usdot())
        driver, app = await _make_driver_with_application(db, carrier.id)
        entry = await _make_employment_history(db, app.id)
        pev = await _make_pev_request(
            db,
            driver.id,
            carrier.id,
            entry.id,
            status=PevRequestStatus.sent,
        )

        resp = await client.get(
            f"/api/v1/carriers/{carrier.id}/candidates/{driver.id}/pev/{pev.id}/download",
            headers={"Authorization": f"Bearer {admin_token}"},
        )

        assert resp.status_code == 400

    @pytest.mark.asyncio
    async def test_download_pev_no_artifact_returns_404(
        self,
        client: AsyncClient,
        db: AsyncSession,
        admin_user: User,
        admin_token: str,
    ):
        """404 when PEV is completed and has a linked agreement but no EsignArtifact."""
        carrier = await _make_carrier(db, admin_user, usdot=_next_usdot())
        driver, app = await _make_driver_with_application(db, carrier.id)
        entry = await _make_employment_history(db, app.id)
        template = await _make_pev_esign_template(db)
        agreement = await _make_esign_agreement(
            db,
            carrier.id,
            driver.id,
            template.id,
            status=EsignAgreementStatus.completed,
        )
        # No EsignArtifact created for this agreement
        pev = PevRequest(
            driver_id=driver.id,
            client_id=carrier.id,
            employment_history_id=entry.id,
            employer_name="Old Trucking Co",
            employer_email="hr@oldtrucking.example.com",
            status=PevRequestStatus.completed,
            esign_agreement_id=agreement.id,
        )
        await pev.save(db)

        resp = await client.get(
            f"/api/v1/carriers/{carrier.id}/candidates/{driver.id}/pev/{pev.id}/download",
            headers={"Authorization": f"Bearer {admin_token}"},
        )

        assert resp.status_code == 404


# ---------------------------------------------------------------------------
# TestPevNullableEmploymentHistory
# ---------------------------------------------------------------------------


class TestPevNullableEmploymentHistory:
    """Tests that PEV requests survive employment history deletion (nullable FK)."""

    @pytest.mark.asyncio
    async def test_pev_survives_when_employment_history_id_is_null(
        self,
        client: AsyncClient,
        db: AsyncSession,
        admin_user: User,
        admin_token: str,
    ):
        """List endpoint returns PEV requests even when employment_history_id is None.

        Note: pending orphans (NULL employment_history_id + pending status) are
        intentionally pruned by `_sync_pev_with_employment` — see
        `test_pev_sync.test_lazy_sync_prunes_orphaned_pending_pev`. Only
        sent/completed/voided orphans are preserved for audit history, so this
        test uses `sent` status to verify the survival path.
        """
        carrier = await _make_carrier(db, admin_user, usdot=_next_usdot())
        driver, _app = await _make_driver_with_application(db, carrier.id)
        # Simulate post-deletion state: employment_history_id set to None
        pev = PevRequest(
            driver_id=driver.id,
            client_id=carrier.id,
            employment_history_id=None,
            employer_name="Deleted Co",
            employer_email="deleted@example.com",
            status=PevRequestStatus.sent,
        )
        await pev.save(db)

        resp = await client.get(
            f"/api/v1/carriers/{carrier.id}/candidates/{driver.id}/pev/",
            headers={"Authorization": f"Bearer {admin_token}"},
        )

        assert resp.status_code == 200
        data = resp.json()
        assert len(data) == 1
        assert data[0]["id"] == pev.id
        assert data[0]["employment_history_id"] is None

    @pytest.mark.asyncio
    async def test_pev_detail_with_null_employment_history_id(
        self,
        client: AsyncClient,
        db: AsyncSession,
        admin_user: User,
        admin_token: str,
    ):
        """Detail endpoint returns 200 with None employment context when FK is null."""
        carrier = await _make_carrier(db, admin_user, usdot=_next_usdot())
        driver, _app = await _make_driver_with_application(db, carrier.id)
        pev = PevRequest(
            driver_id=driver.id,
            client_id=carrier.id,
            employment_history_id=None,
            employer_name="Orphaned Co",
            employer_email="orphan@example.com",
            status=PevRequestStatus.pending,
        )
        await pev.save(db)

        resp = await client.get(
            f"/api/v1/carriers/{carrier.id}/candidates/{driver.id}/pev/{pev.id}",
            headers={"Authorization": f"Bearer {admin_token}"},
        )

        assert resp.status_code == 200
        data = resp.json()
        assert data["id"] == pev.id
        assert data["employment_history_id"] is None
        # Employment context fields should all be None when no history is linked
        assert data["employer_phone"] is None
        assert data["employer_address"] is None
        assert data["employer_city"] is None
        assert data["employer_state"] is None
        assert data["position_held"] is None


# ---------------------------------------------------------------------------
# TestPevEmployerResponses
# ---------------------------------------------------------------------------


class TestPevEmployerResponses:
    """Tests that completed PEV detail includes employer responses from signer."""

    @pytest.mark.asyncio
    async def test_completed_pev_detail_includes_employer_responses(
        self,
        client: AsyncClient,
        db: AsyncSession,
        admin_user: User,
        admin_token: str,
    ):
        """Detail for a completed PEV includes filled_fields from the first signer."""
        carrier = await _make_carrier(db, admin_user, usdot=_next_usdot())
        driver, app = await _make_driver_with_application(db, carrier.id)
        entry = await _make_employment_history(db, app.id)
        template = await _make_pev_esign_template(db)
        agreement = await _make_esign_agreement(
            db,
            carrier.id,
            driver.id,
            template.id,
            status=EsignAgreementStatus.completed,
        )
        filled = {"was_employed": "Yes", "employment_from": "01/2020"}
        await _make_esign_signer(
            db,
            agreement.id,
            name="HR Manager",
            email="hr@employer.example.com",
            filled_fields=filled,
        )
        pev = PevRequest(
            driver_id=driver.id,
            client_id=carrier.id,
            employment_history_id=entry.id,
            employer_name="Old Trucking Co",
            employer_email="hr@employer.example.com",
            status=PevRequestStatus.completed,
            esign_agreement_id=agreement.id,
        )
        await pev.save(db)
        # Expunge both pev and agreement so the endpoint reloads them fresh
        # from DB, including the selectin-loaded signers relationship.
        await db.flush()
        db.expunge(pev)
        db.expunge(agreement)

        resp = await client.get(
            f"/api/v1/carriers/{carrier.id}/candidates/{driver.id}/pev/{pev.id}",
            headers={"Authorization": f"Bearer {admin_token}"},
        )

        assert resp.status_code == 200
        data = resp.json()
        assert data["employer_responses"] == filled

    @pytest.mark.asyncio
    async def test_pending_pev_detail_has_no_employer_responses(
        self,
        client: AsyncClient,
        db: AsyncSession,
        admin_user: User,
        admin_token: str,
    ):
        """Detail for a pending PEV has employer_responses=None (not yet filled)."""
        carrier = await _make_carrier(db, admin_user, usdot=_next_usdot())
        driver, app = await _make_driver_with_application(db, carrier.id)
        entry = await _make_employment_history(db, app.id)
        pev = await _make_pev_request(
            db,
            driver.id,
            carrier.id,
            entry.id,
            status=PevRequestStatus.pending,
        )

        resp = await client.get(
            f"/api/v1/carriers/{carrier.id}/candidates/{driver.id}/pev/{pev.id}",
            headers={"Authorization": f"Bearer {admin_token}"},
        )

        assert resp.status_code == 200
        data = resp.json()
        assert data["employer_responses"] is None


# ---------------------------------------------------------------------------
# TestPevEmployerPhoneField
# ---------------------------------------------------------------------------


class TestPevEmployerPhoneField:
    """Tests that employer_phone from EmploymentHistory appears in list and detail responses."""

    @pytest.mark.asyncio
    async def test_list_includes_employer_phone_from_employment_history(
        self,
        client: AsyncClient,
        db: AsyncSession,
        admin_user: User,
        admin_token: str,
    ):
        """employer_phone is populated in each list item from the linked EmploymentHistory."""
        carrier = await _make_carrier(db, admin_user, usdot=_next_usdot())
        driver, app = await _make_driver_with_application(db, carrier.id)
        entry = await _make_employment_history(
            db,
            app.id,
            employer_name="Phone Test Co",
            employer_email="phone@example.com",
        )
        # _make_employment_history sets employer_phone="555-111-2222"
        await _make_pev_request(
            db,
            driver.id,
            carrier.id,
            entry.id,
            employer_name="Phone Test Co",
            employer_email="phone@example.com",
        )

        resp = await client.get(
            f"/api/v1/carriers/{carrier.id}/candidates/{driver.id}/pev/",
            headers={"Authorization": f"Bearer {admin_token}"},
        )

        assert resp.status_code == 200
        data = resp.json()
        assert len(data) == 1
        assert data[0]["employer_phone"] == "555-111-2222"

    @pytest.mark.asyncio
    async def test_list_employer_phone_none_when_no_employment_history(
        self,
        client: AsyncClient,
        db: AsyncSession,
        admin_user: User,
        admin_token: str,
    ):
        """employer_phone is None in list response when employment_history_id is null."""
        carrier = await _make_carrier(db, admin_user, usdot=_next_usdot())
        driver, _app = await _make_driver_with_application(db, carrier.id)
        pev = PevRequest(
            driver_id=driver.id,
            client_id=carrier.id,
            employment_history_id=None,
            employer_name="Orphan Co",
            employer_email="orphan@example.com",
            status=PevRequestStatus.sent,
        )
        await pev.save(db)

        resp = await client.get(
            f"/api/v1/carriers/{carrier.id}/candidates/{driver.id}/pev/",
            headers={"Authorization": f"Bearer {admin_token}"},
        )

        assert resp.status_code == 200
        data = resp.json()
        assert len(data) == 1
        assert data[0]["employer_phone"] is None

    @pytest.mark.asyncio
    async def test_detail_includes_employer_phone_from_employment_history(
        self,
        client: AsyncClient,
        db: AsyncSession,
        admin_user: User,
        admin_token: str,
    ):
        """employer_phone is populated in the detail response from the linked EmploymentHistory."""
        carrier = await _make_carrier(db, admin_user, usdot=_next_usdot())
        driver, app = await _make_driver_with_application(db, carrier.id)
        entry = await _make_employment_history(
            db,
            app.id,
            employer_name="Detail Phone Co",
            employer_email="detailphone@example.com",
        )
        # _make_employment_history sets employer_phone="555-111-2222"
        pev = await _make_pev_request(
            db,
            driver.id,
            carrier.id,
            entry.id,
            employer_name="Detail Phone Co",
            employer_email="detailphone@example.com",
        )

        resp = await client.get(
            f"/api/v1/carriers/{carrier.id}/candidates/{driver.id}/pev/{pev.id}",
            headers={"Authorization": f"Bearer {admin_token}"},
        )

        assert resp.status_code == 200
        data = resp.json()
        assert data["employer_phone"] == "555-111-2222"


# ---------------------------------------------------------------------------
# TestPevSigningLinkVisibility
# ---------------------------------------------------------------------------


class TestPevSigningLinkVisibility:
    """The employer's signing link is a credential, not a read-only field.

    Whoever holds it can open the form and submit the verification as the
    employer, so the ``hiring.view`` reads return it only to a caller who also
    holds ``hiring.manage`` (B5-17).
    """

    async def _pev_with_live_link(
        self, db: AsyncSession, owner: User
    ) -> tuple[Client, Driver, PevRequest]:
        carrier = await _make_carrier(db, owner, usdot=_next_usdot())
        driver, app = await _make_driver_with_application(db, carrier.id)
        entry = await _make_employment_history(db, app.id)
        template = await _make_pev_esign_template(db)
        agreement = await _make_esign_agreement(db, carrier.id, driver.id, template.id)
        await _make_esign_signer(
            db, agreement.id, name="Old Trucking Co", email="hr@oldtrucking.example.com"
        )
        pev = PevRequest(
            driver_id=driver.id,
            client_id=carrier.id,
            employment_history_id=entry.id,
            employer_name="Old Trucking Co",
            employer_email="hr@oldtrucking.example.com",
            status=PevRequestStatus.sent,
            esign_agreement_id=agreement.id,
        )
        await pev.save(db)
        await db.flush()
        db.expunge(agreement)
        return carrier, driver, pev

    async def _as_viewer(self, db: AsyncSession, user: User, carrier: Client) -> None:
        from fleetmule_core.models.carrier_role import CarrierRole
        from fleetmule_core.models.user_carrier_role import UserCarrierRole

        role = (
            await db.exec(
                select(CarrierRole).where(
                    CarrierRole.name == "viewer", CarrierRole.carrier_id.is_(None)
                )
            )
        ).first()
        assert role is not None, "built-in viewer role not seeded"
        await UserCarrierRole(
            user_id=user.id, carrier_id=carrier.id, carrier_role_id=role.id
        ).save(db)

    @pytest.mark.asyncio
    async def test_a_manager_still_gets_the_link(
        self,
        client: AsyncClient,
        db: AsyncSession,
        admin_user: User,
        admin_token: str,
    ):
        carrier, driver, pev = await self._pev_with_live_link(db, admin_user)
        base = f"/api/v1/carriers/{carrier.id}/candidates/{driver.id}/pev"
        headers = {"Authorization": f"Bearer {admin_token}"}

        listed = await client.get(f"{base}/", headers=headers)
        detail = await client.get(f"{base}/{pev.id}", headers=headers)

        assert listed.status_code == 200
        assert listed.json()[0]["esign_signing_url"]
        assert detail.status_code == 200
        assert detail.json()["esign_signing_url"]

    @pytest.mark.asyncio
    async def test_a_viewer_reads_the_pev_without_the_link(
        self,
        client: AsyncClient,
        db: AsyncSession,
        admin_user: User,
        test_user: User,
        test_token: str,
    ):
        carrier, driver, pev = await self._pev_with_live_link(db, admin_user)
        await self._as_viewer(db, test_user, carrier)
        base = f"/api/v1/carriers/{carrier.id}/candidates/{driver.id}/pev"
        headers = {"Authorization": f"Bearer {test_token}"}

        listed = await client.get(f"{base}/", headers=headers)
        detail = await client.get(f"{base}/{pev.id}", headers=headers)

        assert listed.status_code == 200
        (row,) = listed.json()
        assert row["id"] == pev.id
        assert row["esign_agreement_status"] == "pending"
        assert row["esign_signing_url"] is None
        assert detail.status_code == 200
        assert detail.json()["esign_signing_url"] is None
