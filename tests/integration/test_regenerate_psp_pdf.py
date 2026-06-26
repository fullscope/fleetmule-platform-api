"""Integration tests for POST /{candidate_id}/regenerate-psp-pdf.

Verifies:
  - Happy path: stored psp_raw_response → 200, psp_report_document_id set,
    EntityDocument + EntityDocumentFile created.
  - 400 if psp_raw_response is None.
  - CandidateActivity row created with type="psp_pdf_regenerated".
  - 403 for non-admin users without carrier hiring.manage permission.

All external calls (S3) are mocked.
RBAC v2: admin_user bypasses carrier-permission checks automatically.
"""

from __future__ import annotations

from datetime import UTC, date, datetime, timedelta
from unittest.mock import AsyncMock, MagicMock, patch

import pytest
from fleetmule_core.models.candidate import CandidateActivity
from fleetmule_core.models.carrier import Carrier as Client
from fleetmule_core.models.carrier import UserClientMembership
from fleetmule_core.models.document import EntityDocument, EntityDocumentFile
from fleetmule_core.models.driver import Driver, LifecycleStage
from fleetmule_core.models.user import SystemRoleEnum, User
from fleetmule_core.rbac.carrier_role_service import auto_assign_carrier_owner
from httpx import AsyncClient
from sqlalchemy.ext.asyncio import AsyncSession
from sqlmodel import select

from src.core.security import create_access_token, get_password_hash

# ---------------------------------------------------------------------------
# Helpers / fixtures
# ---------------------------------------------------------------------------

_FAKE_RAW = {
    "driverInformationResponse": {
        "status": 0,
        "statusDescription": "Success",
        "transKey": "REGEN_TRANSKEY_001",
        "authCode": "REGENAUTH",
        "dotNumber": "1234567",
    },
    "driverReportSummaryResponse": {
        "numInspections": 2,
        "numCrashes": 0,
        "driverOutOfServiceRate": 0.0,
    },
}


async def _make_carrier_with_membership(
    db: AsyncSession, user: User, *, usdot: str
) -> Client:
    carrier = Client(
        name="Regen PSP Test Carrier",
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
    await auto_assign_carrier_owner(db, user=user, carrier=carrier)
    return carrier


async def _make_candidate(
    db: AsyncSession,
    client_id: int,
    *,
    last_name: str = "RegenDriver",
    psp_raw_response: dict | None = None,
    psp_order_id: str | None = "REGEN_TRANSKEY_001",
    psp_status: str | None = "clear",
) -> Driver:
    if psp_raw_response is None:
        psp_raw_response = _FAKE_RAW
    driver = Driver(
        client_id=client_id,
        first_name="Test",
        last_name=last_name,
        license_number="DL555555",
        license_state="TX",
        date_of_birth=date(1985, 1, 10),
        lifecycle_stage=LifecycleStage.screening,
        psp_raw_response=psp_raw_response,
        psp_order_id=psp_order_id,
        psp_status=psp_status,
        psp_inspection_count=2,
        psp_violation_count=0,
        psp_crash_count=0,
        psp_oos_rate=0.0,
    )
    await driver.save(db)
    return driver


async def _make_candidate_no_raw(
    db: AsyncSession,
    client_id: int,
    *,
    last_name: str = "NoRaw",
) -> Driver:
    driver = Driver(
        client_id=client_id,
        first_name="Test",
        last_name=last_name,
        license_number="DL666666",
        license_state="CA",
        date_of_birth=date(1990, 1, 1),
        lifecycle_stage=LifecycleStage.screening,
        psp_raw_response=None,
    )
    await driver.save(db)
    return driver


# ---------------------------------------------------------------------------
# Tests
# ---------------------------------------------------------------------------


class TestRegeneratePspPdf:
    """POST /api/v1/carriers/{client_id}/candidates/{candidate_id}/regenerate-psp-pdf"""

    @pytest.mark.asyncio
    async def test_regenerate_with_stored_raw_returns_200_and_attaches_doc(
        self,
        client: AsyncClient,
        db: AsyncSession,
        admin_user: User,
        admin_token: str,
    ):
        """Stored psp_raw_response → 200, EntityDocument created, doc_id set on driver."""
        carrier = await _make_carrier_with_membership(db, admin_user, usdot="RG100001")
        candidate = await _make_candidate(db, carrier.id, last_name="Garcia")

        mock_s3 = MagicMock()
        mock_s3.upload_file = MagicMock(return_value=True)

        with (
            patch(
                "fleetmule_core.services.psp_service.fmcsa_provider.extract_auth_code",
                return_value=None,
                create=True,
            ),
            patch(
                "fleetmule_core.integrations.s3.get_s3_service",
                return_value=mock_s3,
            ),
        ):
            resp = await client.post(
                f"/api/v1/carriers/{carrier.id}/candidates/{candidate.id}/regenerate-psp-pdf",
                headers={"Authorization": f"Bearer {admin_token}"},
            )

        assert resp.status_code == 200
        data = resp.json()
        assert data["psp_report_document_id"] is not None

        await db.refresh(candidate)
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
    async def test_regenerate_without_stored_raw_returns_400(
        self,
        client: AsyncClient,
        db: AsyncSession,
        admin_user: User,
        admin_token: str,
    ):
        """No PSP ever run (no status, no order, no raw) → 400."""
        carrier = await _make_carrier_with_membership(db, admin_user, usdot="RG100002")
        candidate = await _make_candidate_no_raw(db, carrier.id, last_name="NoRaw")

        resp = await client.post(
            f"/api/v1/carriers/{carrier.id}/candidates/{candidate.id}/regenerate-psp-pdf",
            headers={"Authorization": f"Bearer {admin_token}"},
        )

        assert resp.status_code == 400
        assert "No PSP check on record" in resp.json()["detail"]

    @pytest.mark.asyncio
    async def test_regenerate_clear_without_raw_returns_200(
        self,
        client: AsyncClient,
        db: AsyncSession,
        admin_user: User,
        admin_token: str,
    ):
        """Clear PSP with no records and no stored raw → 200, builds empty report.

        Covers PSP checks run via the Molly agent path before the raw response
        was persisted: a 'clear' result with zero inspections/violations/crashes
        can still be rebuilt from the stored summary counts + driver identity.
        """
        carrier = await _make_carrier_with_membership(db, admin_user, usdot="RG100009")
        driver = Driver(
            client_id=carrier.id,
            first_name="Clear",
            last_name="NoRaw",
            license_number="DL777777",
            license_state="NV",
            date_of_birth=date(1991, 2, 2),
            lifecycle_stage=LifecycleStage.screening,
            psp_raw_response=None,
            psp_order_id="CLEAR_NORAW_001",
            psp_status="clear",
            psp_inspection_count=0,
            psp_violation_count=0,
            psp_crash_count=0,
            psp_oos_rate=0.0,
        )
        await driver.save(db)

        mock_s3 = MagicMock()
        mock_s3.upload_file = MagicMock(return_value=True)

        with patch(
            "fleetmule_core.integrations.s3.get_s3_service",
            return_value=mock_s3,
        ):
            resp = await client.post(
                f"/api/v1/carriers/{carrier.id}/candidates/{driver.id}/regenerate-psp-pdf",
                headers={"Authorization": f"Bearer {admin_token}"},
            )

        assert resp.status_code == 200
        await db.refresh(driver)
        assert driver.psp_report_document_id is not None

    @pytest.mark.asyncio
    async def test_regenerate_without_raw_but_with_records_returns_200(
        self,
        client: AsyncClient,
        db: AsyncSession,
        admin_user: User,
        admin_token: str,
    ):
        """A PSP that was run must always produce a PDF — even with no stored raw.

        The summary counts still render; detail tables are empty when the raw
        records aren't available.
        """
        carrier = await _make_carrier_with_membership(db, admin_user, usdot="RG100010")
        driver = Driver(
            client_id=carrier.id,
            first_name="Review",
            last_name="NoRaw",
            license_number="DL888888",
            license_state="AZ",
            date_of_birth=date(1989, 3, 3),
            lifecycle_stage=LifecycleStage.screening,
            psp_raw_response=None,
            psp_order_id="REVIEW_NORAW_001",
            psp_status="review",
            psp_inspection_count=2,
            psp_violation_count=1,
            psp_crash_count=1,
            psp_oos_rate=0.0,
        )
        await driver.save(db)

        mock_s3 = MagicMock()
        mock_s3.upload_file = MagicMock(return_value=True)

        with patch(
            "fleetmule_core.integrations.s3.get_s3_service",
            return_value=mock_s3,
        ):
            resp = await client.post(
                f"/api/v1/carriers/{carrier.id}/candidates/{driver.id}/regenerate-psp-pdf",
                headers={"Authorization": f"Bearer {admin_token}"},
            )

        assert resp.status_code == 200
        await db.refresh(driver)
        assert driver.psp_report_document_id is not None

    @pytest.mark.asyncio
    async def test_regenerate_creates_activity_entry(
        self,
        client: AsyncClient,
        db: AsyncSession,
        admin_user: User,
        admin_token: str,
    ):
        """After regenerate-psp-pdf, a CandidateActivity row with type='psp_pdf_regenerated' exists."""
        carrier = await _make_carrier_with_membership(db, admin_user, usdot="RG100005")
        candidate = await _make_candidate(db, carrier.id, last_name="ActivityTest")

        mock_s3 = MagicMock()
        mock_s3.upload_file = MagicMock(return_value=True)

        with (
            patch(
                "fleetmule_core.services.psp_service.fmcsa_provider.extract_auth_code",
                return_value=None,
                create=True,
            ),
            patch(
                "fleetmule_core.integrations.s3.get_s3_service",
                return_value=mock_s3,
            ),
        ):
            resp = await client.post(
                f"/api/v1/carriers/{carrier.id}/candidates/{candidate.id}/regenerate-psp-pdf",
                headers={"Authorization": f"Bearer {admin_token}"},
            )

        assert resp.status_code == 200

        result = await db.exec(
            select(CandidateActivity).where(
                CandidateActivity.driver_id == candidate.id,
                CandidateActivity.type == "psp_pdf_regenerated",
            )
        )
        activity = result.one_or_none()
        assert activity is not None
        assert "PSP PDF regenerated" in activity.description
        assert activity.metadata_["order_id"] == candidate.psp_order_id
        assert activity.metadata_["document_id"] is not None

    @pytest.mark.asyncio
    async def test_regenerate_without_carrier_permission_returns_403(
        self,
        client: AsyncClient,
        db: AsyncSession,
        admin_user: User,
    ):
        """Non-admin user without carrier hiring.manage permission → 403."""
        carrier = await _make_carrier_with_membership(db, admin_user, usdot="RG100004")
        candidate = await _make_candidate(db, carrier.id, last_name="NoPermDriver")

        unprivileged = User(
            email="noperm_regen@example.com",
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
            f"/api/v1/carriers/{carrier.id}/candidates/{candidate.id}/regenerate-psp-pdf",
            headers={"Authorization": f"Bearer {token}"},
        )

        assert resp.status_code == 403

    @pytest.mark.asyncio
    async def test_regenerate_without_auth_returns_401(
        self,
        client: AsyncClient,
        db: AsyncSession,
        admin_user: User,
    ):
        """No auth header → 401."""
        carrier = await _make_carrier_with_membership(db, admin_user, usdot="RG100099")
        candidate = await _make_candidate(db, carrier.id, last_name="NoAuth")

        resp = await client.post(
            f"/api/v1/carriers/{carrier.id}/candidates/{candidate.id}/regenerate-psp-pdf",
        )

        assert resp.status_code == 401

    @pytest.mark.asyncio
    async def test_regenerate_uses_fmcsa_pdf_when_within_window(
        self,
        client: AsyncClient,
        db: AsyncSession,
        admin_user: User,
        admin_token: str,
    ):
        """Within 5-day window + auth code in raw response → FMCSA PDF downloaded."""
        carrier = await _make_carrier_with_membership(db, admin_user, usdot="RG200001")
        candidate = await _make_candidate(db, carrier.id, last_name="FmcsaRegen")
        # psp_raw_response already has authCode="REGENAUTH" via _FAKE_RAW
        candidate.psp_ordered_at = datetime.now(UTC) - timedelta(hours=1)
        await candidate.save(db)

        fmcsa_pdf = b"%PDF-1.4 fmcsa content"

        mock_psp = MagicMock()
        mock_psp.download_report_pdf = AsyncMock(return_value=fmcsa_pdf)

        mock_s3 = MagicMock()
        mock_s3.upload_file = MagicMock(return_value=True)

        with (
            patch(
                "fleetmule_core.services.psp_service.fmcsa_provider.extract_auth_code",
                return_value="REGENAUTH",
                create=True,
            ),
            patch(
                "fleetmule_core.services.psp_service.get_psp_service",
                return_value=mock_psp,
            ),
            patch(
                "fleetmule_core.integrations.s3.get_s3_service",
                return_value=mock_s3,
            ),
        ):
            resp = await client.post(
                f"/api/v1/carriers/{carrier.id}/candidates/{candidate.id}/regenerate-psp-pdf",
                headers={"Authorization": f"Bearer {admin_token}"},
            )

        assert resp.status_code == 200
        mock_psp.download_report_pdf.assert_called_once_with(
            "REGENAUTH",
        )

        await db.refresh(candidate)
        assert candidate.psp_report_document_id is not None

    @pytest.mark.asyncio
    async def test_regenerate_falls_back_when_report_expired(
        self,
        client: AsyncClient,
        db: AsyncSession,
        admin_user: User,
        admin_token: str,
    ):
        """When psp_ordered_at is 6 days ago, skip FMCSA download and use template."""
        carrier = await _make_carrier_with_membership(db, admin_user, usdot="RG200002")
        candidate = await _make_candidate(db, carrier.id, last_name="ExpiredRegen")
        candidate.psp_ordered_at = datetime.now(UTC) - timedelta(days=6)
        await candidate.save(db)

        mock_psp = MagicMock()
        mock_psp.download_report_pdf = AsyncMock(
            return_value=b"%PDF-1.4 should-not-be-called"
        )

        mock_s3 = MagicMock()
        mock_s3.upload_file = MagicMock(return_value=True)

        with (
            patch(
                "fleetmule_core.services.psp_service.fmcsa_provider.extract_auth_code",
                return_value="REGENAUTH",
                create=True,
            ),
            patch(
                "fleetmule_core.services.psp_service.get_psp_service",
                return_value=mock_psp,
            ),
            patch(
                "fleetmule_core.integrations.s3.get_s3_service",
                return_value=mock_s3,
            ),
        ):
            resp = await client.post(
                f"/api/v1/carriers/{carrier.id}/candidates/{candidate.id}/regenerate-psp-pdf",
                headers={"Authorization": f"Bearer {admin_token}"},
            )

        assert resp.status_code == 200
        # download_report_pdf should NOT have been called (window expired)
        mock_psp.download_report_pdf.assert_not_called()

        await db.refresh(candidate)
        assert candidate.psp_report_document_id is not None

    @pytest.mark.asyncio
    async def test_regenerate_falls_back_when_download_fails(
        self,
        client: AsyncClient,
        db: AsyncSession,
        admin_user: User,
        admin_token: str,
    ):
        """When FMCSA download returns None, fall back to template rebuild."""
        carrier = await _make_carrier_with_membership(db, admin_user, usdot="RG200003")
        candidate = await _make_candidate(db, carrier.id, last_name="DownloadFail")
        candidate.psp_ordered_at = datetime.now(UTC) - timedelta(hours=1)
        await candidate.save(db)

        mock_psp = MagicMock()
        mock_psp.download_report_pdf = AsyncMock(return_value=None)

        mock_s3 = MagicMock()
        mock_s3.upload_file = MagicMock(return_value=True)

        with (
            patch(
                "fleetmule_core.services.psp_service.fmcsa_provider.extract_auth_code",
                return_value="REGENAUTH",
                create=True,
            ),
            patch(
                "fleetmule_core.services.psp_service.get_psp_service",
                return_value=mock_psp,
            ),
            patch(
                "fleetmule_core.integrations.s3.get_s3_service",
                return_value=mock_s3,
            ),
        ):
            resp = await client.post(
                f"/api/v1/carriers/{carrier.id}/candidates/{candidate.id}/regenerate-psp-pdf",
                headers={"Authorization": f"Bearer {admin_token}"},
            )

        assert resp.status_code == 200
        mock_psp.download_report_pdf.assert_called_once_with(
            "REGENAUTH",
        )

        await db.refresh(candidate)
        assert candidate.psp_report_document_id is not None
