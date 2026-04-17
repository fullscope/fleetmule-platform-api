"""Integration tests for POST /{candidate_id}/refresh-mvr — PDF attach flow.

Verifies that polling refresh-mvr when the order is complete:
  - Updates driver.mvr_status to "clear"
  - Attaches an EntityDocument with document_type="MVR Report"
  - Sets driver.mvr_report_document_id
  - Does NOT re-attach if document already exists (idempotency guard)

All external calls (TazWorks API, S3) are mocked.
"""

from __future__ import annotations

from unittest.mock import AsyncMock, MagicMock, patch

import pytest
from httpx import AsyncClient
from sqlalchemy.ext.asyncio import AsyncSession
from sqlmodel import select

from src.db.models.client import Client, UserClientMembership
from src.db.models.document import EntityDocument, EntityDocumentFile
from src.db.models.driver import Driver, LifecycleStage
from src.db.models.user import User

# ---------------------------------------------------------------------------
# Helpers
# ---------------------------------------------------------------------------

_FAKE_PDF = b"%PDF-1.4\nbytes"
_ORDER_ID = "ORDER-REFRESH-123"


async def _make_client_with_membership(
    db: AsyncSession, user: User, *, usdot: str
) -> Client:
    c = Client(
        name="MVR Refresh Test Carrier",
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


async def _make_candidate_with_mvr_order(
    db: AsyncSession,
    client_id: int,
    *,
    order_id: str = _ORDER_ID,
    last_name: str = "RefreshDriver",
    lifecycle_stage: LifecycleStage = LifecycleStage.background_check,
) -> Driver:
    driver = Driver(
        client_id=client_id,
        first_name="Test",
        last_name=last_name,
        mvr_order_id=order_id,
        mvr_status="pending",
        lifecycle_stage=lifecycle_stage,
    )
    await driver.save(db)
    return driver


_COMPLETE_STATUS_RESPONSE = {
    "orderDetail": {
        "status": "complete",
        "reportUrl": "https://taz/report/abc",
    }
}


# ---------------------------------------------------------------------------
# Tests
# ---------------------------------------------------------------------------


class TestRefreshMvrAttachesPdf:
    """POST /api/v1/clients/{client_id}/candidates/{candidate_id}/refresh-mvr"""

    @pytest.mark.asyncio
    async def test_refresh_mvr_complete_status_attaches_document(
        self,
        client: AsyncClient,
        db: AsyncSession,
        admin_user: User,
        admin_token: str,
    ):
        """When order status is 'complete', refresh-mvr attaches an MVR Report document."""
        c = await _make_client_with_membership(db, admin_user, usdot="RFR100001")
        candidate = await _make_candidate_with_mvr_order(db, c.id)

        mock_s3 = MagicMock()
        mock_s3.upload_file = MagicMock(return_value=True)

        with (
            patch(
                "src.services.mvr_service.tazworks_provider.TazWorksMVRService.get_order_status",
                new_callable=AsyncMock,
                return_value=_COMPLETE_STATUS_RESPONSE,
            ),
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
                f"/api/v1/clients/{c.id}/candidates/{candidate.id}/refresh-mvr",
                headers={"Authorization": f"Bearer {admin_token}"},
            )

        assert resp.status_code == 200
        data = resp.json()
        assert data["mvr_status"] == "clear"

        await db.refresh(candidate)
        assert candidate.mvr_status == "clear"
        assert candidate.mvr_report_document_id is not None

        # Verify EntityDocument
        result = await db.exec(
            select(EntityDocument).where(
                EntityDocument.entity_id == candidate.id,
                EntityDocument.document_type == "MVR Report",
            )
        )
        doc = result.one_or_none()
        assert doc is not None
        assert doc.document_type == "MVR Report"
        assert doc.id == candidate.mvr_report_document_id

        # Verify EntityDocumentFile
        file_result = await db.exec(
            select(EntityDocumentFile).where(EntityDocumentFile.document_id == doc.id)
        )
        doc_file = file_result.one_or_none()
        assert doc_file is not None
        assert doc_file.mime_type == "application/pdf"
        assert doc_file.is_primary is True
        assert doc_file.filename.startswith("MVR_")

    @pytest.mark.asyncio
    async def test_refresh_mvr_already_attached_skips_reattach(
        self,
        client: AsyncClient,
        db: AsyncSession,
        admin_user: User,
        admin_token: str,
    ):
        """If mvr_report_document_id is already set, refresh-mvr must NOT create a new document."""
        c = await _make_client_with_membership(db, admin_user, usdot="RFR100002")
        candidate = await _make_candidate_with_mvr_order(
            db, c.id, order_id="ORDER-ALREADY-DONE", last_name="AlreadyAttached"
        )

        mock_s3 = MagicMock()
        mock_s3.upload_file = MagicMock(return_value=True)

        # First refresh — attaches document
        with (
            patch(
                "src.services.mvr_service.tazworks_provider.TazWorksMVRService.get_order_status",
                new_callable=AsyncMock,
                return_value=_COMPLETE_STATUS_RESPONSE,
            ),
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
            resp1 = await client.post(
                f"/api/v1/clients/{c.id}/candidates/{candidate.id}/refresh-mvr",
                headers={"Authorization": f"Bearer {admin_token}"},
            )
        assert resp1.status_code == 200

        await db.refresh(candidate)
        first_doc_id = candidate.mvr_report_document_id
        assert first_doc_id is not None

        # Second call: status is already terminal ("clear") — endpoint returns early
        # without polling or re-attaching
        resp2 = await client.post(
            f"/api/v1/clients/{c.id}/candidates/{candidate.id}/refresh-mvr",
            headers={"Authorization": f"Bearer {admin_token}"},
        )
        assert resp2.status_code == 200

        await db.refresh(candidate)
        # Document ID unchanged
        assert candidate.mvr_report_document_id == first_doc_id

        # Still only one document in DB
        result = await db.exec(
            select(EntityDocument).where(
                EntityDocument.entity_id == candidate.id,
                EntityDocument.document_type == "MVR Report",
            )
        )
        all_docs = result.all()
        assert len(all_docs) == 1

    @pytest.mark.asyncio
    async def test_refresh_mvr_no_order_returns_400(
        self,
        client: AsyncClient,
        db: AsyncSession,
        admin_user: User,
        admin_token: str,
    ):
        """Candidate without mvr_order_id → 400."""
        c = await _make_client_with_membership(db, admin_user, usdot="RFR100003")
        driver = Driver(
            client_id=c.id,
            first_name="No",
            last_name="Order",
            lifecycle_stage=LifecycleStage.screening,
        )
        await driver.save(db)

        resp = await client.post(
            f"/api/v1/clients/{c.id}/candidates/{driver.id}/refresh-mvr",
            headers={"Authorization": f"Bearer {admin_token}"},
        )

        assert resp.status_code == 400
        assert "order" in resp.json()["detail"].lower()

    @pytest.mark.asyncio
    async def test_refresh_mvr_pending_status_no_document_attached(
        self,
        client: AsyncClient,
        db: AsyncSession,
        admin_user: User,
        admin_token: str,
    ):
        """When TazWorks returns 'pending', no document should be attached."""
        c = await _make_client_with_membership(db, admin_user, usdot="RFR100004")
        candidate = await _make_candidate_with_mvr_order(
            db, c.id, order_id="ORDER-STILL-PENDING", last_name="StillPending"
        )

        with (
            patch(
                "src.services.mvr_service.tazworks_provider.TazWorksMVRService.get_order_status",
                new_callable=AsyncMock,
                return_value={"orderDetail": {"status": "pending", "reportUrl": None}},
            ),
        ):
            resp = await client.post(
                f"/api/v1/clients/{c.id}/candidates/{candidate.id}/refresh-mvr",
                headers={"Authorization": f"Bearer {admin_token}"},
            )

        assert resp.status_code == 200
        data = resp.json()
        assert data["mvr_status"] == "pending"

        await db.refresh(candidate)
        assert candidate.mvr_report_document_id is None

    @pytest.mark.asyncio
    async def test_refresh_mvr_pdf_fetch_none_leaves_doc_id_unset(
        self,
        client: AsyncClient,
        db: AsyncSession,
        admin_user: User,
        admin_token: str,
    ):
        """If get_order_report_pdf returns None, mvr_report_document_id must remain unset."""
        c = await _make_client_with_membership(db, admin_user, usdot="RFR100005")
        candidate = await _make_candidate_with_mvr_order(
            db, c.id, order_id="ORDER-PDF-NONE", last_name="PdfNone"
        )

        with (
            patch(
                "src.services.mvr_service.tazworks_provider.TazWorksMVRService.get_order_status",
                new_callable=AsyncMock,
                return_value=_COMPLETE_STATUS_RESPONSE,
            ),
            patch(
                "src.services.mvr_service.tazworks_provider.TazWorksMVRService.get_order_report_pdf",
                new_callable=AsyncMock,
                return_value=None,
            ),
        ):
            resp = await client.post(
                f"/api/v1/clients/{c.id}/candidates/{candidate.id}/refresh-mvr",
                headers={"Authorization": f"Bearer {admin_token}"},
            )

        assert resp.status_code == 200

        await db.refresh(candidate)
        assert candidate.mvr_status == "clear"
        assert candidate.mvr_report_document_id is None
