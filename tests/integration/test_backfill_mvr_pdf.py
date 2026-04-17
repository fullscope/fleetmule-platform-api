"""Integration tests for POST /{candidate_id}/backfill-mvr-pdf.

Verifies:
  - Happy path: mock TazWorks returns PDF bytes → 200, doc attached.
  - Idempotent: already has mvr_report_document_id → returns 200 with existing id, no new doc.
  - 400 if mvr_order_id is None.
  - 502 if TazWorks returns None.
  - 403 for non-admin users without HIRING_MANAGE permission.
  - CandidateActivity row created with type="mvr_pdf_backfilled".

All external calls (TazWorks API, S3) are mocked.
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

_FAKE_PDF = b"%PDF-1.4\nfake mvr pdf bytes"
_MVR_ORDER_ID = "MVR-ORDER-GUID-001"


async def _make_client_with_membership(
    db: AsyncSession, user: User, *, usdot: str
) -> Client:
    c = Client(
        name="MVR Backfill Test Carrier",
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
    last_name: str = "BackfillDriver",
    mvr_order_id: str | None = _MVR_ORDER_ID,
    mvr_report_document_id: int | None = None,
    mvr_status: str | None = "clear",
) -> Driver:
    driver = Driver(
        client_id=client_id,
        first_name="Test",
        last_name=last_name,
        license_number="DL777777",
        license_state="FL",
        date_of_birth=date(1988, 7, 4),
        lifecycle_stage=LifecycleStage.background_check,
        mvr_order_id=mvr_order_id,
        mvr_status=mvr_status,
        mvr_report_document_id=mvr_report_document_id,
    )
    await driver.save(db)
    return driver


# ---------------------------------------------------------------------------
# Tests
# ---------------------------------------------------------------------------


class TestBackfillMvrPdf:
    """POST /api/v1/clients/{client_id}/candidates/{candidate_id}/backfill-mvr-pdf"""

    @pytest.mark.asyncio
    async def test_backfill_happy_path_attaches_document(
        self,
        client: AsyncClient,
        db: AsyncSession,
        admin_user: User,
        admin_token: str,
    ):
        """TazWorks returns PDF bytes → 200, EntityDocument + EntityDocumentFile created."""
        c = await _make_client_with_membership(db, admin_user, usdot="BF100001")
        candidate = await _make_candidate(db, c.id, last_name="HappyPath")

        mock_s3 = MagicMock()
        mock_s3.upload_file = MagicMock(return_value=True)

        with (
            patch(
                "src.services.mvr_service.tazworks_provider.TazWorksMVRService.get_order_report_pdf",
                new_callable=AsyncMock,
                return_value=_FAKE_PDF,
            ),
            patch(
                "src.services.s3_service.get_s3_service",
                return_value=mock_s3,
            ),
        ):
            resp = await client.post(
                f"/api/v1/clients/{c.id}/candidates/{candidate.id}/backfill-mvr-pdf",
                headers={"Authorization": f"Bearer {admin_token}"},
            )

        assert resp.status_code == 200
        data = resp.json()
        assert data["mvr_report_document_id"] is not None

        await db.refresh(candidate)
        assert candidate.mvr_report_document_id is not None

        # Verify EntityDocument row
        result = await db.exec(
            select(EntityDocument).where(
                EntityDocument.entity_id == candidate.id,
                EntityDocument.document_type == "MVR Report",
            )
        )
        doc = result.one_or_none()
        assert doc is not None
        assert doc.id == candidate.mvr_report_document_id

        # Verify EntityDocumentFile row
        file_result = await db.exec(
            select(EntityDocumentFile).where(EntityDocumentFile.document_id == doc.id)
        )
        doc_file = file_result.one_or_none()
        assert doc_file is not None
        assert doc_file.mime_type == "application/pdf"
        assert doc_file.is_primary is True
        assert doc_file.filename.startswith("MVR_")

    @pytest.mark.asyncio
    async def test_backfill_idempotent_when_doc_already_attached(
        self,
        client: AsyncClient,
        db: AsyncSession,
        admin_user: User,
        admin_token: str,
    ):
        """If mvr_report_document_id is already set, return 200 with existing id — no new doc rows."""
        c = await _make_client_with_membership(db, admin_user, usdot="BF100002")

        # We use a fake document_id directly on the driver (simulating a pre-existing document).
        # The FK is nullable with SET NULL on delete, so a non-existent FK value is fine in SQLite.
        candidate = await _make_candidate(
            db,
            c.id,
            last_name="AlreadyHasDoc",
            mvr_report_document_id=9999,
        )

        mock_s3 = MagicMock()
        mock_s3.upload_file = MagicMock(return_value=True)

        with (
            patch(
                "src.services.mvr_service.tazworks_provider.TazWorksMVRService.get_order_report_pdf",
                new_callable=AsyncMock,
                return_value=_FAKE_PDF,
            ),
            patch(
                "src.services.s3_service.get_s3_service",
                return_value=mock_s3,
            ),
        ):
            resp = await client.post(
                f"/api/v1/clients/{c.id}/candidates/{candidate.id}/backfill-mvr-pdf",
                headers={"Authorization": f"Bearer {admin_token}"},
            )

        assert resp.status_code == 200
        data = resp.json()
        # Existing doc id must be unchanged
        assert data["mvr_report_document_id"] == 9999

        # No new EntityDocument row should have been created
        result = await db.exec(
            select(EntityDocument).where(
                EntityDocument.entity_id == candidate.id,
                EntityDocument.document_type == "MVR Report",
            )
        )
        all_docs = result.all()
        assert len(all_docs) == 0  # no new doc was created

        # S3 upload should NOT have been called
        mock_s3.upload_file.assert_not_called()

    @pytest.mark.asyncio
    async def test_backfill_without_order_returns_400(
        self,
        client: AsyncClient,
        db: AsyncSession,
        admin_user: User,
        admin_token: str,
    ):
        """Candidate with no mvr_order_id → 400."""
        c = await _make_client_with_membership(db, admin_user, usdot="BF100003")
        candidate = await _make_candidate(
            db, c.id, last_name="NoOrder", mvr_order_id=None
        )

        resp = await client.post(
            f"/api/v1/clients/{c.id}/candidates/{candidate.id}/backfill-mvr-pdf",
            headers={"Authorization": f"Bearer {admin_token}"},
        )

        assert resp.status_code == 400
        assert "No MVR order" in resp.json()["detail"]

    @pytest.mark.asyncio
    async def test_backfill_tazworks_returns_none_returns_502(
        self,
        client: AsyncClient,
        db: AsyncSession,
        admin_user: User,
        admin_token: str,
    ):
        """get_order_report_pdf returns None → 502 with descriptive message."""
        c = await _make_client_with_membership(db, admin_user, usdot="BF100004")
        candidate = await _make_candidate(db, c.id, last_name="TazNone")

        with patch(
            "src.services.mvr_service.tazworks_provider.TazWorksMVRService.get_order_report_pdf",
            new_callable=AsyncMock,
            return_value=None,
        ):
            resp = await client.post(
                f"/api/v1/clients/{c.id}/candidates/{candidate.id}/backfill-mvr-pdf",
                headers={"Authorization": f"Bearer {admin_token}"},
            )

        assert resp.status_code == 502
        assert "TazWorks report not available" in resp.json()["detail"]

    @pytest.mark.asyncio
    async def test_backfill_requires_hiring_manage_permission(
        self,
        client: AsyncClient,
        db: AsyncSession,
        admin_user: User,
    ):
        """Non-admin user without HIRING_MANAGE permission → 403."""
        regular_user = User(
            email="regular_backfill@example.com",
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

        c = await _make_client_with_membership(db, admin_user, usdot="BF100005")
        candidate = await _make_candidate(db, c.id, last_name="NoPermMVR")

        resp = await client.post(
            f"/api/v1/clients/{c.id}/candidates/{candidate.id}/backfill-mvr-pdf",
            headers={"Authorization": f"Bearer {regular_token}"},
        )

        assert resp.status_code == 403

    @pytest.mark.asyncio
    async def test_backfill_creates_activity_entry(
        self,
        client: AsyncClient,
        db: AsyncSession,
        admin_user: User,
        admin_token: str,
    ):
        """After backfill-mvr-pdf, a CandidateActivity row with type='mvr_pdf_backfilled' exists."""
        c = await _make_client_with_membership(db, admin_user, usdot="BF100006")
        candidate = await _make_candidate(db, c.id, last_name="ActivityMVR")

        mock_s3 = MagicMock()
        mock_s3.upload_file = MagicMock(return_value=True)

        with (
            patch(
                "src.services.mvr_service.tazworks_provider.TazWorksMVRService.get_order_report_pdf",
                new_callable=AsyncMock,
                return_value=_FAKE_PDF,
            ),
            patch(
                "src.services.s3_service.get_s3_service",
                return_value=mock_s3,
            ),
        ):
            resp = await client.post(
                f"/api/v1/clients/{c.id}/candidates/{candidate.id}/backfill-mvr-pdf",
                headers={"Authorization": f"Bearer {admin_token}"},
            )

        assert resp.status_code == 200

        result = await db.exec(
            select(CandidateActivity).where(
                CandidateActivity.driver_id == candidate.id,
                CandidateActivity.type == "mvr_pdf_backfilled",
            )
        )
        activity = result.one_or_none()
        assert activity is not None
        assert "MVR PDF backfilled" in activity.description
        assert activity.metadata_["order_guid"] == candidate.mvr_order_id
        assert activity.metadata_["document_id"] is not None
