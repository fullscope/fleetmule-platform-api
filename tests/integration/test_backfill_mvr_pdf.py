"""Integration tests for POST /{candidate_id}/backfill-mvr-pdf.

Verifies:
  - Happy path: mock TazWorks returns PDF bytes → 200, doc attached.
  - AccuSource path uses AccuSource service only (never TazWorks).
  - Missing provider → 400 (no silent TazWorks fallback).
  - Idempotent: already has mvr_report_document_id → returns 200 with existing id, no new doc.
  - 400 if mvr_order_id is None.
  - 502 if provider returns None.
  - 403 for non-admin users without carrier hiring.manage permission.
  - CandidateActivity row created with type="mvr_pdf_backfilled".

All external calls (provider API, S3) are mocked.
RBAC v2: admin_user bypasses carrier-permission checks automatically.
"""

from __future__ import annotations

from datetime import date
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

_FAKE_PDF = b"%PDF-1.4\nfake mvr pdf bytes"
_MVR_ORDER_ID = "MVR-ORDER-GUID-001"


async def _make_carrier_with_membership(
    db: AsyncSession, user: User, *, usdot: str
) -> Client:
    carrier = Client(
        name="MVR Backfill Test Carrier",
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
    last_name: str = "BackfillDriver",
    mvr_order_id: str | None = _MVR_ORDER_ID,
    mvr_report_document_id: int | None = None,
    mvr_status: str | None = "clear",
    mvr_provider: str | None = "tazworks",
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
        mvr_provider=mvr_provider,
        mvr_status=mvr_status,
        mvr_report_document_id=mvr_report_document_id,
    )
    await driver.save(db)
    return driver


# ---------------------------------------------------------------------------
# Tests
# ---------------------------------------------------------------------------


class TestBackfillMvrPdf:
    """POST /api/v1/carriers/{client_id}/candidates/{candidate_id}/backfill-mvr-pdf"""

    @pytest.mark.asyncio
    async def test_backfill_happy_path_attaches_document(
        self,
        client: AsyncClient,
        db: AsyncSession,
        admin_user: User,
        admin_token: str,
    ):
        """TazWorks returns PDF bytes → 200, EntityDocument + EntityDocumentFile created."""
        carrier = await _make_carrier_with_membership(db, admin_user, usdot="BF100001")
        candidate = await _make_candidate(db, carrier.id, last_name="HappyPath")

        mock_mvr = MagicMock()
        mock_mvr.get_order_report_pdf = AsyncMock(return_value=_FAKE_PDF)

        mock_s3 = MagicMock()
        mock_s3.upload_file = MagicMock(return_value=True)

        with (
            patch(
                "fleetmule_core.services.mvr_service.get_tazworks_mvr_service",
                return_value=mock_mvr,
            ),
            patch(
                "fleetmule_core.integrations.s3.get_s3_service",
                return_value=mock_s3,
            ),
        ):
            resp = await client.post(
                f"/api/v1/carriers/{carrier.id}/candidates/{candidate.id}/backfill-mvr-pdf",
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
                EntityDocument.document_type == "Pre-hire MVR report",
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
        carrier = await _make_carrier_with_membership(db, admin_user, usdot="BF100002")
        # Use a fake pre-existing doc id (9999). FK is nullable in SQLite test DB.
        candidate = await _make_candidate(
            db,
            carrier.id,
            last_name="AlreadyHasDoc",
            mvr_report_document_id=9999,
        )

        mock_mvr = MagicMock()
        mock_mvr.get_order_report_pdf = AsyncMock(return_value=_FAKE_PDF)

        mock_s3 = MagicMock()
        mock_s3.upload_file = MagicMock(return_value=True)

        with (
            patch(
                "fleetmule_core.services.mvr_service.get_tazworks_mvr_service",
                return_value=mock_mvr,
            ),
            patch(
                "fleetmule_core.integrations.s3.get_s3_service",
                return_value=mock_s3,
            ),
        ):
            resp = await client.post(
                f"/api/v1/carriers/{carrier.id}/candidates/{candidate.id}/backfill-mvr-pdf",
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
                EntityDocument.document_type == "Pre-hire MVR report",
            )
        )
        all_docs = result.all()
        assert len(all_docs) == 0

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
        carrier = await _make_carrier_with_membership(db, admin_user, usdot="BF100003")
        candidate = await _make_candidate(
            db, carrier.id, last_name="NoOrder", mvr_order_id=None
        )

        resp = await client.post(
            f"/api/v1/carriers/{carrier.id}/candidates/{candidate.id}/backfill-mvr-pdf",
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
        carrier = await _make_carrier_with_membership(db, admin_user, usdot="BF100004")
        candidate = await _make_candidate(db, carrier.id, last_name="TazNone")

        mock_mvr = MagicMock()
        mock_mvr.get_order_report_pdf = AsyncMock(return_value=None)

        with patch(
            "fleetmule_core.services.mvr_service.get_tazworks_mvr_service",
            return_value=mock_mvr,
        ):
            resp = await client.post(
                f"/api/v1/carriers/{carrier.id}/candidates/{candidate.id}/backfill-mvr-pdf",
                headers={"Authorization": f"Bearer {admin_token}"},
            )

        assert resp.status_code == 502
        assert "TazWorks report not available" in resp.json()["detail"]

    @pytest.mark.asyncio
    async def test_backfill_without_carrier_permission_returns_403(
        self,
        client: AsyncClient,
        db: AsyncSession,
        admin_user: User,
    ):
        """Non-admin user without carrier hiring.manage permission → 403."""
        carrier = await _make_carrier_with_membership(db, admin_user, usdot="BF100005")
        candidate = await _make_candidate(db, carrier.id, last_name="NoPermMVR")

        unprivileged = User(
            email="noperm_backfill@example.com",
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
            f"/api/v1/carriers/{carrier.id}/candidates/{candidate.id}/backfill-mvr-pdf",
            headers={"Authorization": f"Bearer {token}"},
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
        carrier = await _make_carrier_with_membership(db, admin_user, usdot="BF100006")
        candidate = await _make_candidate(db, carrier.id, last_name="ActivityMVR")

        mock_mvr = MagicMock()
        mock_mvr.get_order_report_pdf = AsyncMock(return_value=_FAKE_PDF)

        mock_s3 = MagicMock()
        mock_s3.upload_file = MagicMock(return_value=True)

        with (
            patch(
                "fleetmule_core.services.mvr_service.get_tazworks_mvr_service",
                return_value=mock_mvr,
            ),
            patch(
                "fleetmule_core.integrations.s3.get_s3_service",
                return_value=mock_s3,
            ),
        ):
            resp = await client.post(
                f"/api/v1/carriers/{carrier.id}/candidates/{candidate.id}/backfill-mvr-pdf",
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

    @pytest.mark.asyncio
    async def test_backfill_without_auth_returns_401(
        self,
        client: AsyncClient,
        db: AsyncSession,
        admin_user: User,
    ):
        """No auth header → 401."""
        carrier = await _make_carrier_with_membership(db, admin_user, usdot="BF100099")
        candidate = await _make_candidate(db, carrier.id, last_name="NoAuth")

        resp = await client.post(
            f"/api/v1/carriers/{carrier.id}/candidates/{candidate.id}/backfill-mvr-pdf",
        )

        assert resp.status_code == 401

    @pytest.mark.asyncio
    async def test_backfill_accusource_uses_accusource_service(
        self,
        client: AsyncClient,
        db: AsyncSession,
        admin_user: User,
        admin_token: str,
    ):
        """AccuSource provider → AccuSource MVR service (not TazWorks)."""
        carrier = await _make_carrier_with_membership(db, admin_user, usdot="BF100010")
        candidate = await _make_candidate(
            db,
            carrier.id,
            last_name="AccuBackfill",
            mvr_provider="accusource",
            mvr_order_id="17932",
        )

        mock_as = MagicMock()
        mock_as.get_order_report_pdf = AsyncMock(return_value=_FAKE_PDF)
        mock_taz = MagicMock()
        mock_taz.get_order_report_pdf = AsyncMock(return_value=b"should-not-call")

        mock_s3 = MagicMock()
        mock_s3.upload_file = MagicMock(return_value=True)

        with (
            patch(
                "fleetmule_core.integrations.accusource.credentials.resolve_accusource_credentials",
                new_callable=AsyncMock,
                return_value=MagicMock(
                    client_id="test-id",
                    client_secret="test-secret",
                    api_base_url=None,
                    source="env",
                ),
            ),
            patch(
                "fleetmule_core.services.mvr_service.accusource_provider.AccuSourceMVRService",
                return_value=mock_as,
            ) as as_cls,
            patch(
                "fleetmule_core.services.mvr_service.get_tazworks_mvr_service",
                return_value=mock_taz,
            ) as taz_getter,
            patch(
                "fleetmule_core.integrations.s3.get_s3_service",
                return_value=mock_s3,
            ),
        ):
            resp = await client.post(
                f"/api/v1/carriers/{carrier.id}/candidates/{candidate.id}/backfill-mvr-pdf",
                headers={"Authorization": f"Bearer {admin_token}"},
            )

        assert resp.status_code == 200
        as_cls.assert_called_once()
        taz_getter.assert_not_called()
        mock_as.get_order_report_pdf.assert_awaited_once_with("17932")
        mock_taz.get_order_report_pdf.assert_not_called()

    @pytest.mark.asyncio
    async def test_backfill_missing_provider_returns_400(
        self,
        client: AsyncClient,
        db: AsyncSession,
        admin_user: User,
        admin_token: str,
    ):
        """Missing mvr_provider must not fall back to TazWorks."""
        carrier = await _make_carrier_with_membership(db, admin_user, usdot="BF100011")
        candidate = await _make_candidate(
            db,
            carrier.id,
            last_name="NoProvider",
            mvr_provider=None,
        )

        resp = await client.post(
            f"/api/v1/carriers/{carrier.id}/candidates/{candidate.id}/backfill-mvr-pdf",
            headers={"Authorization": f"Bearer {admin_token}"},
        )

        assert resp.status_code == 400
        assert "Unknown or missing MVR provider" in resp.json()["detail"]
