"""Integration tests for POST /{candidate_id}/regenerate-psp-pdf.

Verifies:
  - Happy path: stored psp_raw_response → 200, psp_report_document_id set,
    EntityDocument + EntityDocumentFile created.
  - 400 if psp_raw_response is None.
  - PDF build is offloaded to asyncio.to_thread.
  - 403 for non-admin users without HIRING_MANAGE permission.
  - CandidateActivity row is created with type="psp_pdf_regenerated".

All external calls (S3) are mocked.
"""

from __future__ import annotations

from datetime import date
from unittest.mock import AsyncMock, MagicMock, patch

import pytest
from httpx import AsyncClient
from sqlalchemy.ext.asyncio import AsyncSession
from sqlmodel import select

from src.db.models.candidate import CandidateActivity
from src.db.models.client import Client, UserClientMembership
from src.db.models.document import EntityDocument, EntityDocumentFile
from src.db.models.driver import Driver, LifecycleStage
from src.db.models.user import User, UserRole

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


async def _make_client_with_membership(
    db: AsyncSession, user: User, *, usdot: str
) -> Client:
    c = Client(
        name="Regen PSP Test Carrier",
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
    last_name: str = "RegenDriver",
    psp_raw_response: dict | None = _FAKE_RAW,
    psp_order_id: str | None = "REGEN_TRANSKEY_001",
    psp_status: str | None = "clear",
) -> Driver:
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


# ---------------------------------------------------------------------------
# Tests
# ---------------------------------------------------------------------------


class TestRegeneratePspPdf:
    """POST /api/v1/clients/{client_id}/candidates/{candidate_id}/regenerate-psp-pdf"""

    @pytest.mark.asyncio
    async def test_regenerate_with_stored_raw_returns_200_and_attaches_doc(
        self,
        client: AsyncClient,
        db: AsyncSession,
        admin_user: User,
        admin_token: str,
    ):
        """Stored psp_raw_response → 200, EntityDocument created, doc_id set on driver."""
        c = await _make_client_with_membership(db, admin_user, usdot="RG100001")
        candidate = await _make_candidate(db, c.id, last_name="Garcia")

        mock_s3 = MagicMock()
        mock_s3.upload_file = MagicMock(return_value=True)

        with patch(
            "src.services.s3_service.get_s3_service",
            return_value=mock_s3,
        ):
            resp = await client.post(
                f"/api/v1/clients/{c.id}/candidates/{candidate.id}/regenerate-psp-pdf",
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
                EntityDocument.document_type == "PSP Report",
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
        """psp_raw_response is None → 400 with descriptive error message."""
        c = await _make_client_with_membership(db, admin_user, usdot="RG100002")
        candidate = await _make_candidate(
            db, c.id, last_name="NoRaw", psp_raw_response=None
        )

        resp = await client.post(
            f"/api/v1/clients/{c.id}/candidates/{candidate.id}/regenerate-psp-pdf",
            headers={"Authorization": f"Bearer {admin_token}"},
        )

        assert resp.status_code == 400
        assert "No stored PSP response" in resp.json()["detail"]

    @pytest.mark.asyncio
    async def test_regenerate_build_pdf_offloaded_to_thread(
        self,
        client: AsyncClient,
        db: AsyncSession,
        admin_user: User,
        admin_token: str,
    ):
        """build_psp_pdf (CPU-bound WeasyPrint) must be called via asyncio.to_thread."""
        import asyncio as _asyncio

        c = await _make_client_with_membership(db, admin_user, usdot="RG100003")
        candidate = await _make_candidate(db, c.id, last_name="ThreadTest")

        mock_s3 = MagicMock()
        mock_s3.upload_file = MagicMock(return_value=True)

        to_thread_calls: list = []
        _original_to_thread = _asyncio.to_thread

        async def _spy_to_thread(func, *args, **kwargs):
            to_thread_calls.append(func)
            return await _original_to_thread(func, *args, **kwargs)

        with (
            patch(
                "src.services.s3_service.get_s3_service",
                return_value=mock_s3,
            ),
            patch(
                "src.api.v1.endpoints.candidates.asyncio.to_thread",
                side_effect=_spy_to_thread,
            ),
        ):
            resp = await client.post(
                f"/api/v1/clients/{c.id}/candidates/{candidate.id}/regenerate-psp-pdf",
                headers={"Authorization": f"Bearer {admin_token}"},
            )

        assert resp.status_code == 200

        from src.services.psp_service.pdf import build_psp_pdf

        assert build_psp_pdf in to_thread_calls, (
            "build_psp_pdf was not offloaded to asyncio.to_thread — "
            "this would block the event loop during PDF rendering"
        )

    @pytest.mark.asyncio
    async def test_regenerate_requires_hiring_manage_permission(
        self,
        client: AsyncClient,
        db: AsyncSession,
        admin_user: User,
    ):
        """Non-admin user without HIRING_MANAGE permission → 403."""
        # Create a regular (non-admin) user
        regular_user = User(
            email="regular_regen@example.com",
            first_name="Regular",
            last_name="User",
            role=UserRole.manager,
            is_active=True,
        )
        from src.core.security import get_password_hash

        regular_user.hashed_password = get_password_hash("password123")
        await regular_user.save(db)

        from datetime import timedelta

        from src.core.security import create_access_token

        regular_token = create_access_token(
            subject=regular_user.id, expires_delta=timedelta(hours=1)
        )

        c = await _make_client_with_membership(db, admin_user, usdot="RG100004")
        candidate = await _make_candidate(db, c.id, last_name="NoPermDriver")

        resp = await client.post(
            f"/api/v1/clients/{c.id}/candidates/{candidate.id}/regenerate-psp-pdf",
            headers={"Authorization": f"Bearer {regular_token}"},
        )

        assert resp.status_code == 403

    @pytest.mark.asyncio
    async def test_regenerate_creates_activity_entry(
        self,
        client: AsyncClient,
        db: AsyncSession,
        admin_user: User,
        admin_token: str,
    ):
        """After regenerate-psp-pdf, a CandidateActivity row with type='psp_pdf_regenerated' exists."""
        c = await _make_client_with_membership(db, admin_user, usdot="RG100005")
        candidate = await _make_candidate(db, c.id, last_name="ActivityTest")

        mock_s3 = MagicMock()
        mock_s3.upload_file = MagicMock(return_value=True)

        with patch(
            "src.services.s3_service.get_s3_service",
            return_value=mock_s3,
        ):
            resp = await client.post(
                f"/api/v1/clients/{c.id}/candidates/{candidate.id}/regenerate-psp-pdf",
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
