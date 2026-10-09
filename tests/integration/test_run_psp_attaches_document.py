"""Integration tests for POST /{candidate_id}/run-psp — PDF attach flow.

Verifies that after a successful PSP order:
  - driver.psp_status and psp_report_url are updated
  - An EntityDocument row is created with document_type="PSP report"
  - An EntityDocumentFile row links to it with mime_type="application/pdf"
  - driver.psp_report_document_id is set to the new EntityDocument.id

All external calls (FMCSA API, S3) are mocked.
RBAC v2: admin_user has an explicit user_carrier_roles row created by
_make_carrier_with_membership() — the admin bypass has been removed and
ClientDep enforces membership-only access for all users.
"""

from __future__ import annotations

from datetime import date
from unittest.mock import AsyncMock, MagicMock, patch

import pytest
from fleetmule_core.models.carrier import Carrier as Client
from fleetmule_core.models.carrier import UserClientMembership
from fleetmule_core.models.document import EntityDocument, EntityDocumentFile
from fleetmule_core.models.driver import Driver, DriverStatus
from fleetmule_core.models.driver_application import DriverApplication
from fleetmule_core.models.user import SystemRoleEnum, User
from fleetmule_core.rbac.carrier_role_service import auto_assign_carrier_owner
from fleetmule_core.services.psp_service.base import PspOrderResult
from httpx import AsyncClient
from sqlalchemy.ext.asyncio import AsyncSession
from sqlmodel import select

from src.core.security import create_access_token, get_password_hash

# ---------------------------------------------------------------------------
# Fixtures / helpers
# ---------------------------------------------------------------------------

_FAKE_RAW = {
    "driverInformationResponse": {
        "status": 0,
        "statusDescription": "Success",
        "transKey": "TEST_TRANSKEY_123",
        "authCode": "TESTAUTH",
        "dotNumber": "9999999",
    },
    "driverReportSummaryResponse": {
        "numInspections": 5,
        "numCrashes": 0,
        "driverOutOfServiceRate": 5.0,
    },
    "inspectionViolationSummary": [
        {
            "violationCode": "392.2",
            "violationDesc": "Reckless Driving",
            "violationCount": 1,
            "severity": "10",
        },
        {
            "violationCode": "395.8A",
            "violationDesc": "Hours of Service",
            "violationCount": 1,
            "severity": "7",
        },
    ],
}

_FAKE_ORDER = PspOrderResult(
    order_id="TEST_TRANSKEY_123",
    status="clear",
    report_url="https://psp.fmcsa.dot.gov/Portal",
    auth_code="TESTAUTH",
    inspection_count=5,
    violation_count=2,
    crash_count=0,
    oos_rate=5.0,
    raw=_FAKE_RAW,
)


async def _make_carrier_with_membership(
    db: AsyncSession, user: User, *, usdot: str
) -> Client:
    """Create a Carrier and establish membership for the given user.

    Creates both a legacy UserClientMembership row (for backward compat) and
    a user_carrier_roles row via auto_assign_carrier_owner. ClientDep now
    checks user_carrier_roles exclusively — all users require explicit membership.
    """
    carrier = Client(
        name="PSP Test Carrier",
        usdot_number=usdot,
        driver_count=0,
        vehicle_count=0,
    )
    await carrier.save(db)
    m = UserClientMembership(
        user_id=user.id,
        client_id=carrier.id,
        access_scope="full",
    )
    await m.save(db)
    await auto_assign_carrier_owner(db, user, carrier)
    return carrier


async def _make_candidate(
    db: AsyncSession,
    client_id: int,
    *,
    last_name: str = "TestDriver",
    status: DriverStatus = DriverStatus.screening,
) -> Driver:
    driver = Driver(
        client_id=client_id,
        first_name="Test",
        last_name=last_name,
        license_number="DL123456",
        license_state="TX",
        date_of_birth=date(1985, 6, 15),
        status=status,
    )
    await driver.save(db)
    # run-psp refuses a candidate without signed FCRA and PSP consent.
    await DriverApplication(
        driver_id=driver.id, fcra_consent=True, psp_consent=True
    ).save(db)
    return driver


# ---------------------------------------------------------------------------
# Tests
# ---------------------------------------------------------------------------


class TestRunPspAttachesDocument:
    """POST /api/v1/carriers/{client_id}/candidates/{candidate_id}/run-psp"""

    @pytest.mark.asyncio
    async def test_run_psp_clear_result_attaches_pdf_document(
        self,
        client: AsyncClient,
        db: AsyncSession,
        admin_user: User,
        admin_token: str,
    ):
        """Successful PSP order with status=clear creates EntityDocument + EntityDocumentFile,
        sets driver.psp_report_document_id, and psp_report_url contains authCode."""
        carrier = await _make_carrier_with_membership(db, admin_user, usdot="PSP100001")
        candidate = await _make_candidate(db, carrier.id, last_name="Ramirez")

        mock_psp = MagicMock()
        mock_psp.order_psp = AsyncMock(return_value=_FAKE_ORDER)
        mock_psp.download_report_pdf = AsyncMock(return_value=None)

        mock_s3 = MagicMock()
        mock_s3.upload_file = MagicMock(return_value=True)

        with (
            patch(
                "fleetmule_core.services.psp_service.get_psp_service",
                return_value=mock_psp,
            ),
            patch(
                "fleetmule_core.integrations.s3.get_s3_service",
                return_value=mock_s3,
            ),
            patch(
                "fleetmule_core.services.notification_service.notify_screening_complete",
                new_callable=AsyncMock,
            ),
        ):
            resp = await client.post(
                f"/api/v1/carriers/{carrier.id}/candidates/{candidate.id}/run-psp",
                headers={"Authorization": f"Bearer {admin_token}"},
            )

        assert resp.status_code == 200
        data = resp.json()

        assert data["psp_status"] == "clear"
        assert data["psp_report_url"] is not None
        assert "authCode=TESTAUTH" in data["psp_report_url"]

        await db.refresh(candidate)
        assert candidate.psp_status == "clear"
        assert candidate.psp_report_url is not None
        assert candidate.psp_report_url.endswith("?authCode=TESTAUTH")
        assert candidate.psp_report_document_id is not None

        # Verify EntityDocument row
        result = await db.exec(
            select(EntityDocument).where(
                EntityDocument.entity_id == candidate.id,
                EntityDocument.document_type == "PSP report",
            )
        )
        doc = result.one_or_none()
        assert doc is not None
        assert doc.document_type == "PSP report"
        assert doc.entity_id == candidate.id
        assert doc.entity_type.value == "driver"
        assert doc.id == candidate.psp_report_document_id

        # Verify EntityDocumentFile row
        file_result = await db.exec(
            select(EntityDocumentFile).where(EntityDocumentFile.document_id == doc.id)
        )
        doc_file = file_result.one_or_none()
        assert doc_file is not None
        assert doc_file.mime_type == "application/pdf"
        assert doc_file.is_primary is True
        assert doc_file.filename.startswith("PSP_")

    @pytest.mark.asyncio
    async def test_run_psp_review_status_attaches_pdf_document(
        self,
        client: AsyncClient,
        db: AsyncSession,
        admin_user: User,
        admin_token: str,
    ):
        """PSP order with status=review also attaches an EntityDocument + EntityDocumentFile."""
        review_order = PspOrderResult(
            order_id="REVIEW_ORDER_001",
            status="review",
            report_url="https://psp.fmcsa.dot.gov/Portal",
            auth_code="REVIEWAUTH",
            inspection_count=3,
            violation_count=4,
            crash_count=1,
            oos_rate=12.5,
            raw=_FAKE_RAW,
        )

        carrier = await _make_carrier_with_membership(db, admin_user, usdot="PSP200001")
        candidate = await _make_candidate(db, carrier.id, last_name="Garcia")

        mock_psp = MagicMock()
        mock_psp.order_psp = AsyncMock(return_value=review_order)
        mock_psp.download_report_pdf = AsyncMock(return_value=None)

        mock_s3 = MagicMock()
        mock_s3.upload_file = MagicMock(return_value=True)

        with (
            patch(
                "fleetmule_core.services.psp_service.get_psp_service",
                return_value=mock_psp,
            ),
            patch(
                "fleetmule_core.integrations.s3.get_s3_service",
                return_value=mock_s3,
            ),
            patch(
                "fleetmule_core.services.notification_service.notify_screening_complete",
                new_callable=AsyncMock,
            ),
        ):
            resp = await client.post(
                f"/api/v1/carriers/{carrier.id}/candidates/{candidate.id}/run-psp",
                headers={"Authorization": f"Bearer {admin_token}"},
            )

        assert resp.status_code == 200
        assert resp.json()["psp_status"] == "review"

        await db.refresh(candidate)
        assert candidate.psp_report_document_id is not None

        result = await db.exec(
            select(EntityDocument).where(
                EntityDocument.entity_id == candidate.id,
                EntityDocument.document_type == "PSP report",
            )
        )
        doc = result.one_or_none()
        assert doc is not None
        assert doc.id == candidate.psp_report_document_id

    @pytest.mark.asyncio
    async def test_run_psp_s3_failure_is_nonfatal_driver_still_saved(
        self,
        client: AsyncClient,
        db: AsyncSession,
        admin_user: User,
        admin_token: str,
    ):
        """When S3 upload raises, the endpoint must still return 200 with PSP status fields set.
        psp_report_document_id remains None but all other psp_* fields are persisted."""
        carrier = await _make_carrier_with_membership(db, admin_user, usdot="PSP300001")
        candidate = await _make_candidate(db, carrier.id, last_name="Nguyen")

        mock_psp = MagicMock()
        mock_psp.order_psp = AsyncMock(return_value=_FAKE_ORDER)
        mock_psp.download_report_pdf = AsyncMock(return_value=None)

        mock_s3 = MagicMock()
        mock_s3.upload_file = MagicMock(side_effect=RuntimeError("S3 unavailable"))

        with (
            patch(
                "fleetmule_core.services.psp_service.get_psp_service",
                return_value=mock_psp,
            ),
            patch(
                "fleetmule_core.integrations.s3.get_s3_service",
                return_value=mock_s3,
            ),
            patch(
                "fleetmule_core.services.notification_service.notify_screening_complete",
                new_callable=AsyncMock,
            ),
        ):
            resp = await client.post(
                f"/api/v1/carriers/{carrier.id}/candidates/{candidate.id}/run-psp",
                headers={"Authorization": f"Bearer {admin_token}"},
            )

        assert resp.status_code == 200
        data = resp.json()
        assert data["psp_status"] == "clear"
        assert data["psp_order_id"] == "TEST_TRANSKEY_123"
        assert data["psp_report_document_id"] is None

        await db.refresh(candidate)
        assert candidate.psp_status == "clear"
        assert candidate.psp_order_id == "TEST_TRANSKEY_123"
        assert candidate.psp_report_document_id is None

        result = await db.exec(
            select(EntityDocument).where(
                EntityDocument.entity_id == candidate.id,
                EntityDocument.document_type == "PSP report",
            )
        )
        assert result.one_or_none() is None

    @pytest.mark.asyncio
    async def test_run_psp_missing_license_returns_400(
        self,
        client: AsyncClient,
        db: AsyncSession,
        admin_user: User,
        admin_token: str,
    ):
        """Candidate without license_number → 400 before any PSP call is made."""
        carrier = await _make_carrier_with_membership(db, admin_user, usdot="PSP100003")
        driver = Driver(
            client_id=carrier.id,
            first_name="No",
            last_name="License",
            date_of_birth=date(1990, 1, 1),
            status=DriverStatus.screening,
        )
        await driver.save(db)
        await DriverApplication(
            driver_id=driver.id, fcra_consent=True, psp_consent=True
        ).save(db)

        mock_psp = MagicMock()
        mock_psp.order_psp = AsyncMock(
            side_effect=ValueError("license_number is required")
        )

        with patch(
            "fleetmule_core.services.psp_service.get_psp_service",
            return_value=mock_psp,
        ):
            resp = await client.post(
                f"/api/v1/carriers/{carrier.id}/candidates/{driver.id}/run-psp",
                headers={"Authorization": f"Bearer {admin_token}"},
            )

        assert resp.status_code == 400

    @pytest.mark.asyncio
    async def test_run_psp_without_auth_returns_401(
        self,
        client: AsyncClient,
        db: AsyncSession,
        admin_user: User,
    ):
        """No auth header → 401."""
        carrier = await _make_carrier_with_membership(db, admin_user, usdot="PSP100099")
        candidate = await _make_candidate(db, carrier.id, last_name="NoAuth")

        resp = await client.post(
            f"/api/v1/carriers/{carrier.id}/candidates/{candidate.id}/run-psp",
        )

        assert resp.status_code == 401

    @pytest.mark.asyncio
    async def test_run_psp_not_found_status_attaches_pdf_document(
        self,
        client: AsyncClient,
        db: AsyncSession,
        admin_user: User,
        admin_token: str,
    ):
        """PSP order with status=not-found still generates and attaches a PDF document."""
        not_found_order = PspOrderResult(
            order_id="NOT_FOUND_001",
            status="not-found",
            report_url=None,
            auth_code=None,
            inspection_count=0,
            violation_count=0,
            crash_count=0,
            oos_rate=0.0,
            raw={
                "driverInformationResponse": {"status": 1, "transKey": "NOT_FOUND_001"}
            },
        )

        carrier = await _make_carrier_with_membership(db, admin_user, usdot="PSP400001")
        candidate = await _make_candidate(db, carrier.id, last_name="Unknown")

        mock_psp = MagicMock()
        mock_psp.order_psp = AsyncMock(return_value=not_found_order)

        mock_s3 = MagicMock()
        mock_s3.upload_file = MagicMock(return_value=True)

        with (
            patch(
                "fleetmule_core.services.psp_service.get_psp_service",
                return_value=mock_psp,
            ),
            patch(
                "fleetmule_core.integrations.s3.get_s3_service",
                return_value=mock_s3,
            ),
            patch(
                "fleetmule_core.services.notification_service.notify_screening_complete",
                new_callable=AsyncMock,
            ),
        ):
            resp = await client.post(
                f"/api/v1/carriers/{carrier.id}/candidates/{candidate.id}/run-psp",
                headers={"Authorization": f"Bearer {admin_token}"},
            )

        assert resp.status_code == 200
        data = resp.json()
        assert data["psp_status"] == "not-found"

        await db.refresh(candidate)
        assert candidate.psp_report_document_id is not None

        result = await db.exec(
            select(EntityDocument).where(
                EntityDocument.entity_id == candidate.id,
                EntityDocument.document_type == "PSP report",
            )
        )
        doc = result.one_or_none()
        assert doc is not None
        assert doc.document_type == "PSP report"

    @pytest.mark.asyncio
    async def test_run_psp_without_carrier_permission_returns_403(
        self,
        client: AsyncClient,
        db: AsyncSession,
        admin_user: User,
    ):
        """User without carrier-role assignment → 403 (RBAC v2 carrier-permission check)."""
        carrier = await _make_carrier_with_membership(db, admin_user, usdot="PSP100098")
        candidate = await _make_candidate(db, carrier.id, last_name="NoPerm")

        # Create a plain user with no carrier role — system role "user" does NOT
        # bypass carrier-permission checks.
        unprivileged = User(
            email="noperm_psp@example.com",
            first_name="No",
            last_name="Perm",
            hashed_password=get_password_hash("pw"),
            role=SystemRoleEnum.user,
            is_active=True,
        )
        await unprivileged.save(db)
        from datetime import timedelta

        token = create_access_token(
            subject=unprivileged.id, expires_delta=timedelta(hours=1)
        )

        resp = await client.post(
            f"/api/v1/carriers/{carrier.id}/candidates/{candidate.id}/run-psp",
            headers={"Authorization": f"Bearer {token}"},
        )

        assert resp.status_code == 403

    @pytest.mark.asyncio
    async def test_run_psp_prefers_fmcsa_pdf_download(
        self,
        client: AsyncClient,
        db: AsyncSession,
        admin_user: User,
        admin_token: str,
    ):
        """When FMCSA PDF download succeeds, use those bytes instead of building from template."""
        carrier = await _make_carrier_with_membership(db, admin_user, usdot="PSP500001")
        candidate = await _make_candidate(db, carrier.id, last_name="FmcsaPdf")

        fmcsa_pdf = b"%PDF-1.4 official fmcsa pdf content"

        mock_psp = MagicMock()
        mock_psp.order_psp = AsyncMock(return_value=_FAKE_ORDER)
        mock_psp.download_report_pdf = AsyncMock(return_value=fmcsa_pdf)

        mock_s3 = MagicMock()
        mock_s3.upload_file = MagicMock(return_value=True)

        with (
            patch(
                "fleetmule_core.services.psp_service.get_psp_service",
                return_value=mock_psp,
            ),
            patch(
                "fleetmule_core.integrations.s3.get_s3_service",
                return_value=mock_s3,
            ),
            patch(
                "fleetmule_core.services.notification_service.notify_screening_complete",
                new_callable=AsyncMock,
            ),
        ):
            resp = await client.post(
                f"/api/v1/carriers/{carrier.id}/candidates/{candidate.id}/run-psp",
                headers={"Authorization": f"Bearer {admin_token}"},
            )

        assert resp.status_code == 200

        # Verify download_report_pdf was called with the auth code
        mock_psp.download_report_pdf.assert_called_once_with(
            "TESTAUTH",
        )

        # Verify document was created
        await db.refresh(candidate)
        assert candidate.psp_report_document_id is not None

    @pytest.mark.asyncio
    async def test_run_psp_falls_back_to_template_when_download_returns_none(
        self,
        client: AsyncClient,
        db: AsyncSession,
        admin_user: User,
        admin_token: str,
    ):
        """When FMCSA PDF download returns None, fall back to build_psp_pdf."""
        carrier = await _make_carrier_with_membership(db, admin_user, usdot="PSP600001")
        candidate = await _make_candidate(db, carrier.id, last_name="Fallback")

        mock_psp = MagicMock()
        mock_psp.order_psp = AsyncMock(return_value=_FAKE_ORDER)
        mock_psp.download_report_pdf = AsyncMock(return_value=None)

        mock_s3 = MagicMock()
        mock_s3.upload_file = MagicMock(return_value=True)

        with (
            patch(
                "fleetmule_core.services.psp_service.get_psp_service",
                return_value=mock_psp,
            ),
            patch(
                "fleetmule_core.integrations.s3.get_s3_service",
                return_value=mock_s3,
            ),
            patch(
                "fleetmule_core.services.notification_service.notify_screening_complete",
                new_callable=AsyncMock,
            ),
        ):
            resp = await client.post(
                f"/api/v1/carriers/{carrier.id}/candidates/{candidate.id}/run-psp",
                headers={"Authorization": f"Bearer {admin_token}"},
            )

        assert resp.status_code == 200
        mock_psp.download_report_pdf.assert_called_once_with(
            "TESTAUTH",
        )

        await db.refresh(candidate)
        assert candidate.psp_report_document_id is not None

    @pytest.mark.asyncio
    async def test_run_psp_skips_download_when_no_auth_code(
        self,
        client: AsyncClient,
        db: AsyncSession,
        admin_user: User,
        admin_token: str,
    ):
        """When order has no auth_code, skip FMCSA download and use template."""
        no_auth_order = PspOrderResult(
            order_id="NO_AUTH_001",
            status="clear",
            report_url=None,
            auth_code=None,
            inspection_count=3,
            violation_count=1,
            crash_count=0,
            oos_rate=5.0,
            raw=_FAKE_RAW,
        )

        carrier = await _make_carrier_with_membership(db, admin_user, usdot="PSP700001")
        candidate = await _make_candidate(db, carrier.id, last_name="NoAuth")

        mock_psp = MagicMock()
        mock_psp.order_psp = AsyncMock(return_value=no_auth_order)
        mock_psp.download_report_pdf = AsyncMock(return_value=None)

        mock_s3 = MagicMock()
        mock_s3.upload_file = MagicMock(return_value=True)

        with (
            patch(
                "fleetmule_core.services.psp_service.get_psp_service",
                return_value=mock_psp,
            ),
            patch(
                "fleetmule_core.integrations.s3.get_s3_service",
                return_value=mock_s3,
            ),
            patch(
                "fleetmule_core.services.notification_service.notify_screening_complete",
                new_callable=AsyncMock,
            ),
        ):
            resp = await client.post(
                f"/api/v1/carriers/{carrier.id}/candidates/{candidate.id}/run-psp",
                headers={"Authorization": f"Bearer {admin_token}"},
            )

        assert resp.status_code == 200
        # download_report_pdf should NOT have been called
        mock_psp.download_report_pdf.assert_not_called()

        await db.refresh(candidate)
        assert candidate.psp_report_document_id is not None
