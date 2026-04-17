"""Integration tests for POST /{candidate_id}/run-psp — PDF attach flow.

Verifies that after a successful PSP order:
  - driver.psp_status and psp_report_url are updated
  - An EntityDocument row is created with document_type="PSP Report"
  - An EntityDocumentFile row links to it with mime_type="application/pdf"
  - driver.psp_report_document_id is set to the new EntityDocument.id

All external calls (FMCSA API, S3) are mocked.
"""

from __future__ import annotations

from datetime import date
from unittest.mock import AsyncMock, MagicMock, patch

import pytest
from httpx import AsyncClient
from sqlalchemy.ext.asyncio import AsyncSession
from sqlmodel import select

from src.db.models.client import Client, UserClientMembership
from src.db.models.document import EntityDocument, EntityDocumentFile
from src.db.models.driver import Driver, LifecycleStage
from src.db.models.user import User
from src.services.psp_service.base import PspOrderResult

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


async def _make_client_with_membership(
    db: AsyncSession, user: User, *, usdot: str
) -> Client:
    c = Client(
        name="PSP Test Carrier",
        usdot_number=usdot,
        driver_count=0,
        vehicle_count=0,
    )
    await c.save(db)
    m = UserClientMembership(
        user_id=user.id,
        client_id=c.id,
        access_scope="full",
    )
    await m.save(db)
    return c


async def _make_candidate(
    db: AsyncSession,
    client_id: int,
    *,
    last_name: str = "TestDriver",
    lifecycle_stage: LifecycleStage = LifecycleStage.screening,
) -> Driver:
    driver = Driver(
        client_id=client_id,
        first_name="Test",
        last_name=last_name,
        license_number="DL123456",
        license_state="TX",
        date_of_birth=date(1985, 6, 15),
        lifecycle_stage=lifecycle_stage,
    )
    await driver.save(db)
    return driver


# ---------------------------------------------------------------------------
# Tests
# ---------------------------------------------------------------------------


class TestRunPspAttachesDocument:
    """POST /api/v1/clients/{client_id}/candidates/{candidate_id}/run-psp"""

    @pytest.mark.asyncio
    async def test_run_psp_clear_result_attaches_pdf_document(
        self,
        client: AsyncClient,
        db: AsyncSession,
        admin_user: User,
        admin_token: str,
    ):
        """Successful PSP order with status=clear → EntityDocument + EntityDocumentFile created,
        driver.psp_report_document_id set, psp_report_url contains authCode query param."""
        c = await _make_client_with_membership(db, admin_user, usdot="PSP100001")
        candidate = await _make_candidate(db, c.id, last_name="Ramirez")

        mock_s3 = MagicMock()
        mock_s3.upload_file = MagicMock(return_value=True)

        with (
            patch(
                "src.services.psp_service.fmcsa_provider.FmcsaPSPService.order_psp",
                new_callable=AsyncMock,
                return_value=_FAKE_ORDER,
            ),
            patch(
                "src.services.psp_service.fmcsa_provider.FmcsaPSPService.is_configured",
                return_value=True,
            ),
            patch(
                "src.services.s3_service.get_s3_service",
                return_value=mock_s3,
            ),
            patch(
                "src.services.notification_service.notify_screening_complete",
                new_callable=AsyncMock,
            ),
        ):
            resp = await client.post(
                f"/api/v1/clients/{c.id}/candidates/{candidate.id}/run-psp",
                headers={"Authorization": f"Bearer {admin_token}"},
            )

        assert resp.status_code == 200
        data = resp.json()

        # Status fields
        assert data["psp_status"] == "clear"
        assert data["psp_report_url"] is not None
        assert "authCode=TESTAUTH" in data["psp_report_url"]

        # Reload driver to verify DB state
        await db.refresh(candidate)
        assert candidate.psp_status == "clear"
        assert candidate.psp_report_url is not None
        assert candidate.psp_report_url.endswith("?authCode=TESTAUTH")
        assert candidate.psp_report_document_id is not None

        # Verify EntityDocument row
        result = await db.exec(
            select(EntityDocument).where(
                EntityDocument.entity_id == candidate.id,
                EntityDocument.document_type == "PSP Report",
            )
        )
        doc = result.one_or_none()
        assert doc is not None
        assert doc.document_type == "PSP Report"
        assert doc.entity_id == candidate.id
        # Candidate in screening stage → entity_type should be "candidate"
        assert doc.entity_type.value == "candidate"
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
    async def test_run_psp_s3_upload_called_once(
        self,
        client: AsyncClient,
        db: AsyncSession,
        admin_user: User,
        admin_token: str,
    ):
        """S3 upload_file must be called exactly once per successful PSP run."""
        c = await _make_client_with_membership(db, admin_user, usdot="PSP100002")
        candidate = await _make_candidate(db, c.id, last_name="Ortega")

        mock_s3 = MagicMock()
        upload_spy = MagicMock(return_value=True)
        mock_s3.upload_file = upload_spy

        with (
            patch(
                "src.services.psp_service.fmcsa_provider.FmcsaPSPService.order_psp",
                new_callable=AsyncMock,
                return_value=_FAKE_ORDER,
            ),
            patch(
                "src.services.psp_service.fmcsa_provider.FmcsaPSPService.is_configured",
                return_value=True,
            ),
            patch(
                "src.services.s3_service.get_s3_service",
                return_value=mock_s3,
            ),
            patch(
                "src.services.notification_service.notify_screening_complete",
                new_callable=AsyncMock,
            ),
        ):
            resp = await client.post(
                f"/api/v1/clients/{c.id}/candidates/{candidate.id}/run-psp",
                headers={"Authorization": f"Bearer {admin_token}"},
            )

        assert resp.status_code == 200
        upload_spy.assert_called_once()
        _, call_args, _ = upload_spy.mock_calls[0]
        # Second positional arg is the s3_key
        s3_key = upload_spy.call_args[0][1]
        assert "PSP" in s3_key

    @pytest.mark.asyncio
    async def test_run_psp_missing_license_returns_400(
        self,
        client: AsyncClient,
        db: AsyncSession,
        admin_user: User,
        admin_token: str,
    ):
        """Candidate without license_number → 400 before any PSP call is made."""
        c = await _make_client_with_membership(db, admin_user, usdot="PSP100003")
        driver = Driver(
            client_id=c.id,
            first_name="No",
            last_name="License",
            date_of_birth=date(1990, 1, 1),
            lifecycle_stage=LifecycleStage.screening,
        )
        await driver.save(db)

        resp = await client.post(
            f"/api/v1/clients/{c.id}/candidates/{driver.id}/run-psp",
            headers={"Authorization": f"Bearer {admin_token}"},
        )

        assert resp.status_code == 400
        assert "license" in resp.json()["detail"].lower()

    @pytest.mark.asyncio
    async def test_run_psp_not_configured_returns_503(
        self,
        client: AsyncClient,
        db: AsyncSession,
        admin_user: User,
        admin_token: str,
    ):
        """When PSP service is not configured → 503 with meaningful message."""
        c = await _make_client_with_membership(db, admin_user, usdot="PSP100004")
        candidate = await _make_candidate(db, c.id, last_name="NoConfig")

        with patch(
            "src.services.psp_service.fmcsa_provider.FmcsaPSPService.is_configured",
            return_value=False,
        ):
            resp = await client.post(
                f"/api/v1/clients/{c.id}/candidates/{candidate.id}/run-psp",
                headers={"Authorization": f"Bearer {admin_token}"},
            )

        assert resp.status_code == 503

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

        c = await _make_client_with_membership(db, admin_user, usdot="PSP200001")
        candidate = await _make_candidate(db, c.id, last_name="Garcia")

        mock_s3 = MagicMock()
        mock_s3.upload_file = MagicMock(return_value=True)

        with (
            patch(
                "src.services.psp_service.fmcsa_provider.FmcsaPSPService.order_psp",
                new_callable=AsyncMock,
                return_value=review_order,
            ),
            patch(
                "src.services.psp_service.fmcsa_provider.FmcsaPSPService.is_configured",
                return_value=True,
            ),
            patch(
                "src.services.s3_service.get_s3_service",
                return_value=mock_s3,
            ),
            patch(
                "src.services.notification_service.notify_screening_complete",
                new_callable=AsyncMock,
            ),
        ):
            resp = await client.post(
                f"/api/v1/clients/{c.id}/candidates/{candidate.id}/run-psp",
                headers={"Authorization": f"Bearer {admin_token}"},
            )

        assert resp.status_code == 200
        data = resp.json()
        assert data["psp_status"] == "review"

        await db.refresh(candidate)
        assert candidate.psp_report_document_id is not None

        # Verify EntityDocument was created for the review result
        result = await db.exec(
            select(EntityDocument).where(
                EntityDocument.entity_id == candidate.id,
                EntityDocument.document_type == "PSP Report",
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
        """When S3 upload raises an exception the endpoint must still return 200
        with PSP status fields set.  The PDF attach failure must be non-fatal:
        driver.psp_report_document_id remains None but all other psp_* fields
        are persisted."""
        c = await _make_client_with_membership(db, admin_user, usdot="PSP300001")
        candidate = await _make_candidate(db, c.id, last_name="Nguyen")

        mock_s3 = MagicMock()
        mock_s3.upload_file = MagicMock(side_effect=RuntimeError("S3 unavailable"))

        with (
            patch(
                "src.services.psp_service.fmcsa_provider.FmcsaPSPService.order_psp",
                new_callable=AsyncMock,
                return_value=_FAKE_ORDER,
            ),
            patch(
                "src.services.psp_service.fmcsa_provider.FmcsaPSPService.is_configured",
                return_value=True,
            ),
            patch(
                "src.services.s3_service.get_s3_service",
                return_value=mock_s3,
            ),
            patch(
                "src.services.notification_service.notify_screening_complete",
                new_callable=AsyncMock,
            ),
        ):
            resp = await client.post(
                f"/api/v1/clients/{c.id}/candidates/{candidate.id}/run-psp",
                headers={"Authorization": f"Bearer {admin_token}"},
            )

        # Endpoint must succeed even though PDF attach failed
        assert resp.status_code == 200
        data = resp.json()
        assert data["psp_status"] == "clear"
        assert data["psp_order_id"] == "TEST_TRANSKEY_123"

        # psp_report_document_id is None because S3 failed
        assert data["psp_report_document_id"] is None

        # Verify the driver row was still saved with PSP fields
        await db.refresh(candidate)
        assert candidate.psp_status == "clear"
        assert candidate.psp_order_id == "TEST_TRANSKEY_123"
        assert candidate.psp_report_document_id is None

        # No orphan EntityDocument should exist
        result = await db.exec(
            select(EntityDocument).where(
                EntityDocument.entity_id == candidate.id,
                EntityDocument.document_type == "PSP Report",
            )
        )
        orphan_doc = result.one_or_none()
        assert orphan_doc is None

    @pytest.mark.asyncio
    async def test_run_psp_build_pdf_offloaded_to_thread(
        self,
        client: AsyncClient,
        db: AsyncSession,
        admin_user: User,
        admin_token: str,
    ):
        """build_psp_pdf (CPU-bound) must be called via asyncio.to_thread so it
        does not block the event loop.  We verify this by patching asyncio.to_thread
        and asserting it is called with build_psp_pdf as the first argument."""
        import asyncio as _asyncio

        c = await _make_client_with_membership(db, admin_user, usdot="PSP400001")
        candidate = await _make_candidate(db, c.id, last_name="Kim")

        mock_s3 = MagicMock()
        mock_s3.upload_file = MagicMock(return_value=True)

        to_thread_calls: list = []
        _original_to_thread = _asyncio.to_thread

        async def _spy_to_thread(func, *args, **kwargs):
            to_thread_calls.append(func)
            return await _original_to_thread(func, *args, **kwargs)

        with (
            patch(
                "src.services.psp_service.fmcsa_provider.FmcsaPSPService.order_psp",
                new_callable=AsyncMock,
                return_value=_FAKE_ORDER,
            ),
            patch(
                "src.services.psp_service.fmcsa_provider.FmcsaPSPService.is_configured",
                return_value=True,
            ),
            patch(
                "src.services.s3_service.get_s3_service",
                return_value=mock_s3,
            ),
            patch(
                "src.services.notification_service.notify_screening_complete",
                new_callable=AsyncMock,
            ),
            patch(
                "src.api.v1.endpoints.candidates.asyncio.to_thread",
                side_effect=_spy_to_thread,
            ),
        ):
            resp = await client.post(
                f"/api/v1/clients/{c.id}/candidates/{candidate.id}/run-psp",
                headers={"Authorization": f"Bearer {admin_token}"},
            )

        assert resp.status_code == 200

        # build_psp_pdf must have been dispatched via asyncio.to_thread
        from src.services.psp_service.pdf import build_psp_pdf

        assert build_psp_pdf in to_thread_calls, (
            "build_psp_pdf was not offloaded to asyncio.to_thread — "
            "this would block the event loop during PDF rendering"
        )
