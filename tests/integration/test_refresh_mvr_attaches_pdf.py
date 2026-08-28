"""Integration tests for POST /{candidate_id}/refresh-mvr — PDF attach flow.

Verifies that polling refresh-mvr when the order is complete:
  - Updates driver.mvr_status to "clear"
  - Attaches an EntityDocument with document_type="Pre-hire MVR report"
  - Sets driver.mvr_report_document_id
  - Does NOT re-attach if document already exists (idempotency guard)

All external calls (TazWorks API, S3) are mocked.
RBAC v2: admin_user bypasses carrier-permission checks automatically.
"""

from __future__ import annotations

import contextlib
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
# Helpers
# ---------------------------------------------------------------------------

_FAKE_PDF = b"%PDF-1.4\nbytes"
_ORDER_ID = "ORDER-REFRESH-123"


async def _make_carrier_with_membership(
    db: AsyncSession, user: User, *, usdot: str
) -> Client:
    carrier = Client(
        name="MVR Refresh Test Carrier",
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
    """POST /api/v1/carriers/{client_id}/candidates/{candidate_id}/refresh-mvr"""

    @pytest.mark.asyncio
    async def test_refresh_mvr_complete_status_attaches_document(
        self,
        client: AsyncClient,
        db: AsyncSession,
        admin_user: User,
        admin_token: str,
    ):
        """When order status is 'complete', refresh-mvr attaches an MVR Report document."""
        carrier = await _make_carrier_with_membership(db, admin_user, usdot="RFR100001")
        candidate = await _make_candidate_with_mvr_order(db, carrier.id)

        mock_mvr = MagicMock()
        mock_mvr.get_order_status = AsyncMock(return_value=_COMPLETE_STATUS_RESPONSE)
        mock_mvr.get_order_report_pdf = AsyncMock(return_value=_FAKE_PDF)

        mock_s3 = MagicMock()
        mock_s3.upload_file = MagicMock(return_value=True)

        with (
            patch(
                "fleetmule_core.services.mvr_service.get_mvr_service",
                return_value=mock_mvr,
            ),
            patch(
                "fleetmule_core.integrations.s3.get_s3_service",
                return_value=mock_s3,
            ),
        ):
            resp = await client.post(
                f"/api/v1/carriers/{carrier.id}/candidates/{candidate.id}/refresh-mvr",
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
                EntityDocument.document_type == "Pre-hire MVR report",
            )
        )
        doc = result.one_or_none()
        assert doc is not None
        assert doc.document_type == "Pre-hire MVR report"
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
        carrier = await _make_carrier_with_membership(db, admin_user, usdot="RFR100002")
        candidate = await _make_candidate_with_mvr_order(
            db, carrier.id, order_id="ORDER-ALREADY-DONE", last_name="AlreadyAttached"
        )

        mock_mvr = MagicMock()
        mock_mvr.get_order_status = AsyncMock(return_value=_COMPLETE_STATUS_RESPONSE)
        mock_mvr.get_order_report_pdf = AsyncMock(return_value=_FAKE_PDF)

        mock_s3 = MagicMock()
        mock_s3.upload_file = MagicMock(return_value=True)

        # First refresh — attaches document
        with (
            patch(
                "fleetmule_core.services.mvr_service.get_mvr_service",
                return_value=mock_mvr,
            ),
            patch(
                "fleetmule_core.integrations.s3.get_s3_service",
                return_value=mock_s3,
            ),
        ):
            resp1 = await client.post(
                f"/api/v1/carriers/{carrier.id}/candidates/{candidate.id}/refresh-mvr",
                headers={"Authorization": f"Bearer {admin_token}"},
            )
        assert resp1.status_code == 200

        await db.refresh(candidate)
        first_doc_id = candidate.mvr_report_document_id
        assert first_doc_id is not None

        # Second call: status is already terminal ("clear") and doc is attached
        # — endpoint returns early without polling or re-attaching
        resp2 = await client.post(
            f"/api/v1/carriers/{carrier.id}/candidates/{candidate.id}/refresh-mvr",
            headers={"Authorization": f"Bearer {admin_token}"},
        )
        assert resp2.status_code == 200

        await db.refresh(candidate)
        assert candidate.mvr_report_document_id == first_doc_id

        # Still only one document in DB
        result = await db.exec(
            select(EntityDocument).where(
                EntityDocument.entity_id == candidate.id,
                EntityDocument.document_type == "Pre-hire MVR report",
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
        carrier = await _make_carrier_with_membership(db, admin_user, usdot="RFR100003")
        driver = Driver(
            client_id=carrier.id,
            first_name="No",
            last_name="Order",
            lifecycle_stage=LifecycleStage.screening,
        )
        await driver.save(db)

        resp = await client.post(
            f"/api/v1/carriers/{carrier.id}/candidates/{driver.id}/refresh-mvr",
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
        carrier = await _make_carrier_with_membership(db, admin_user, usdot="RFR100004")
        candidate = await _make_candidate_with_mvr_order(
            db,
            carrier.id,
            order_id="ORDER-STILL-PENDING",
            last_name="StillPending",
        )

        mock_mvr = MagicMock()
        mock_mvr.get_order_status = AsyncMock(
            return_value={"orderDetail": {"status": "pending", "reportUrl": None}}
        )

        with patch(
            "fleetmule_core.services.mvr_service.get_mvr_service",
            return_value=mock_mvr,
        ):
            resp = await client.post(
                f"/api/v1/carriers/{carrier.id}/candidates/{candidate.id}/refresh-mvr",
                headers={"Authorization": f"Bearer {admin_token}"},
            )

        assert resp.status_code == 200
        assert resp.json()["mvr_status"] == "pending"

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
        carrier = await _make_carrier_with_membership(db, admin_user, usdot="RFR100005")
        candidate = await _make_candidate_with_mvr_order(
            db, carrier.id, order_id="ORDER-PDF-NONE", last_name="PdfNone"
        )

        mock_mvr = MagicMock()
        mock_mvr.get_order_status = AsyncMock(return_value=_COMPLETE_STATUS_RESPONSE)
        mock_mvr.get_order_report_pdf = AsyncMock(return_value=None)

        with patch(
            "fleetmule_core.services.mvr_service.get_mvr_service",
            return_value=mock_mvr,
        ):
            resp = await client.post(
                f"/api/v1/carriers/{carrier.id}/candidates/{candidate.id}/refresh-mvr",
                headers={"Authorization": f"Bearer {admin_token}"},
            )

        assert resp.status_code == 200

        await db.refresh(candidate)
        assert candidate.mvr_status == "clear"
        assert candidate.mvr_report_document_id is None

    @pytest.mark.asyncio
    async def test_refresh_mvr_without_carrier_permission_returns_403(
        self,
        client: AsyncClient,
        db: AsyncSession,
        admin_user: User,
    ):
        """Non-admin user without carrier hiring.manage permission → 403."""
        carrier = await _make_carrier_with_membership(db, admin_user, usdot="RFR100006")
        candidate = await _make_candidate_with_mvr_order(
            db, carrier.id, last_name="NoPerm"
        )

        unprivileged = User(
            email="noperm_refresh@example.com",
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
            f"/api/v1/carriers/{carrier.id}/candidates/{candidate.id}/refresh-mvr",
            headers={"Authorization": f"Bearer {token}"},
        )

        assert resp.status_code == 403

    @pytest.mark.asyncio
    async def test_refresh_mvr_without_auth_returns_401(
        self,
        client: AsyncClient,
        db: AsyncSession,
        admin_user: User,
    ):
        """No auth header → 401."""
        carrier = await _make_carrier_with_membership(db, admin_user, usdot="RFR100099")
        candidate = await _make_candidate_with_mvr_order(
            db, carrier.id, last_name="NoAuth"
        )

        resp = await client.post(
            f"/api/v1/carriers/{carrier.id}/candidates/{candidate.id}/refresh-mvr",
        )

        assert resp.status_code == 401


# ---------------------------------------------------------------------------
# Cross-channel ordering: refresh-mvr vs the TazWorks webhook
# ---------------------------------------------------------------------------

# The webhook extracts the order GUID from resourcePath, so this order id must
# be UUID-shaped (unlike the plain _ORDER_ID used by the tests above).
_UUID_ORDER_ID = "5da87ec6-bb3b-4ab1-b0c7-b1112822a80c"


def _webhook_session_factory(db):
    """async_session_factory stand-in so the webhook's background task uses *db*."""

    @contextlib.asynccontextmanager
    async def _factory():
        yield db

    return _factory


class TestRefreshThenWebhookOrdering:
    """A recruiter-initiated poll must not disarm the webhook's auto-advance.

    ``refresh-mvr`` stamps ``mvr_completed_at`` but never advances the stage
    itself, so if it wins the race against the provider callback, the callback
    is the only thing left that can advance the candidate.
    """

    @pytest.mark.asyncio
    async def test_refresh_before_webhook_still_auto_advances(
        self,
        client: AsyncClient,
        db: AsyncSession,
        admin_user: User,
        admin_token: str,
    ):
        carrier = await _make_carrier_with_membership(db, admin_user, usdot="RFR100010")
        carrier.settings = {
            "hiring_pipeline": {
                "steps": [{"id": "mvr", "enabled": True, "position": 0}],
                "enforce_order": False,
                "auto_advance": {"enabled": True},
            }
        }
        await carrier.save(db)

        candidate = await _make_candidate_with_mvr_order(
            db,
            carrier.id,
            order_id=_UUID_ORDER_ID,
            last_name="RaceWinner",
            lifecycle_stage=LifecycleStage.screening,
        )

        mock_mvr = MagicMock()
        mock_mvr.get_order_status = AsyncMock(return_value=_COMPLETE_STATUS_RESPONSE)
        mock_mvr.get_order_report_pdf = AsyncMock(return_value=_FAKE_PDF)
        mock_s3 = MagicMock()
        mock_s3.upload_file = MagicMock(return_value=True)

        # 1. Recruiter clicks "Refresh MVR" and the order is already complete.
        with (
            patch(
                "fleetmule_core.services.mvr_service.get_mvr_service",
                return_value=mock_mvr,
            ),
            patch(
                "fleetmule_core.integrations.s3.get_s3_service", return_value=mock_s3
            ),
        ):
            resp = await client.post(
                f"/api/v1/carriers/{carrier.id}/candidates/{candidate.id}/refresh-mvr",
                headers={"Authorization": f"Bearer {admin_token}"},
            )
        assert resp.status_code == 200

        await db.refresh(candidate)
        assert candidate.mvr_completed_at is not None
        assert candidate.lifecycle_stage == LifecycleStage.screening

        # 2. The provider callback for that same fresh order arrives afterwards.
        with (
            patch(
                "fleetmule_core.db.session.async_session_factory",
                _webhook_session_factory(db),
            ),
            patch(
                "fleetmule_core.services.mvr_service.get_mvr_service",
                return_value=mock_mvr,
            ),
            patch(
                "fleetmule_core.integrations.s3.get_s3_service", return_value=mock_s3
            ),
            patch(
                "fleetmule_core.services.notification_service."
                "notify_screening_complete",
                new_callable=AsyncMock,
            ),
        ):
            resp = await client.post(
                "/api/v1/webhooks/tazworks",
                json={
                    "version": 1,
                    "resourceGuid": _UUID_ORDER_ID,
                    "event": "order.completed",
                    "resourcePath": f"/clients/abc/orders/{_UUID_ORDER_ID}",
                    # Newer than mvr_completed_at, so the pre-existing
                    # out-of-order guard does not short-circuit the event.
                    "timestamp": 4102444800,
                    "baseClientGuid": "abc",
                    "instanceGuid": "def",
                },
            )
        assert resp.status_code == 200

        await db.refresh(candidate)
        assert candidate.lifecycle_stage == LifecycleStage.background_check

        result = await db.execute(
            select(CandidateActivity).where(
                CandidateActivity.driver_id == candidate.id,
                CandidateActivity.type == "stage_change",
            )
        )
        auto_moves = [
            a
            for a in result.scalars().all()
            if (a.metadata_ or {}).get("trigger_step") == "mvr"
        ]
        assert len(auto_moves) == 1
