"""Integration tests for POST /{candidate_id}/backfill-drug-pdf.

Verifies:
  - Happy path: AccuSource returns PDF bytes → 200, doc attached in notes.
  - Idempotent: already has drug_report_document_id → 200, no new fetch.
  - 400 if profile_id missing from notes.
  - 502 if AccuSource returns None.
"""

from __future__ import annotations

from datetime import date
from unittest.mock import AsyncMock, MagicMock, patch

import pytest
from fleetmule_core.models.candidate import CandidateActivity
from fleetmule_core.models.carrier import Carrier as Client
from fleetmule_core.models.carrier import UserClientMembership
from fleetmule_core.models.document import EntityDocument
from fleetmule_core.models.driver import Driver, LifecycleStage
from fleetmule_core.models.user import User
from fleetmule_core.rbac.carrier_role_service import auto_assign_carrier_owner
from httpx import AsyncClient
from sqlalchemy.ext.asyncio import AsyncSession
from sqlmodel import select

_FAKE_PDF = b"%PDF-1.4\nfake drug pdf bytes"
_PROFILE_ID = "60703"


def _patch_resolved_accusource_client(mock_as):
    """Mock vault/env resolve + AccuSourceClient.from_credentials."""
    return (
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
            "fleetmule_core.integrations.accusource.client.AccuSourceClient.from_credentials",
            return_value=mock_as,
        ),
    )


async def _make_carrier_with_membership(
    db: AsyncSession, user: User, *, usdot: str
) -> Client:
    carrier = Client(
        name="Drug Backfill Test Carrier",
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
    notes: dict | None = None,
    status: str = "results_ready",
) -> Driver:
    driver = Driver(
        client_id=client_id,
        first_name="Test",
        last_name="DrugBackfill",
        license_number="DL888888",
        license_state="TX",
        date_of_birth=date(1990, 1, 1),
        lifecycle_stage=LifecycleStage.background_check,
        drug_test_status=status,
        drug_test_notes=notes
        if notes is not None
        else {"provider": "accusource", "profile_id": _PROFILE_ID},
    )
    await driver.save(db)
    return driver


class TestBackfillDrugPdf:
    """POST /api/v1/carriers/{client_id}/candidates/{candidate_id}/backfill-drug-pdf"""

    @pytest.mark.asyncio
    async def test_backfill_happy_path_attaches_document(
        self,
        client: AsyncClient,
        db: AsyncSession,
        admin_user: User,
        admin_token: str,
    ):
        carrier = await _make_carrier_with_membership(db, admin_user, usdot="DB100001")
        candidate = await _make_candidate(db, carrier.id)

        mock_as = MagicMock()
        mock_as.download_report_url = AsyncMock(return_value=None)
        mock_as.get_drug_report_pdf = AsyncMock(return_value=_FAKE_PDF)

        mock_s3 = MagicMock()
        mock_s3.upload_file = MagicMock(return_value=True)

        with (
            *_patch_resolved_accusource_client(mock_as),
            patch(
                "fleetmule_core.integrations.s3.get_s3_service",
                return_value=mock_s3,
            ),
        ):
            resp = await client.post(
                f"/api/v1/carriers/{carrier.id}/candidates/{candidate.id}/backfill-drug-pdf",
                headers={"Authorization": f"Bearer {admin_token}"},
            )

        assert resp.status_code == 200
        await db.refresh(candidate)
        notes = candidate.drug_test_notes or {}
        assert notes.get("drug_report_document_id") is not None

        result = await db.exec(
            select(EntityDocument).where(
                EntityDocument.entity_id == candidate.id,
                EntityDocument.document_type == "Pre-employment drug test results",
            )
        )
        doc = result.one_or_none()
        assert doc is not None
        assert doc.id == notes["drug_report_document_id"]

        acts = await db.exec(
            select(CandidateActivity).where(
                CandidateActivity.driver_id == candidate.id,
                CandidateActivity.type == "drug_pdf_backfilled",
            )
        )
        assert acts.one_or_none() is not None

    @pytest.mark.asyncio
    async def test_backfill_idempotent_when_doc_exists(
        self,
        client: AsyncClient,
        db: AsyncSession,
        admin_user: User,
        admin_token: str,
    ):
        carrier = await _make_carrier_with_membership(db, admin_user, usdot="DB100002")
        candidate = await _make_candidate(
            db,
            carrier.id,
            notes={
                "provider": "accusource",
                "profile_id": _PROFILE_ID,
                "drug_report_document_id": 42,
            },
        )

        mock_as = MagicMock()
        mock_as.get_drug_report_pdf = AsyncMock(return_value=_FAKE_PDF)

        # Early return before AccuSource is contacted — no client patch required.
        resp = await client.post(
            f"/api/v1/carriers/{carrier.id}/candidates/{candidate.id}/backfill-drug-pdf",
            headers={"Authorization": f"Bearer {admin_token}"},
        )

        assert resp.status_code == 200
        mock_as.get_drug_report_pdf.assert_not_called()
        await db.refresh(candidate)
        assert candidate.drug_test_notes["drug_report_document_id"] == 42

    @pytest.mark.asyncio
    async def test_backfill_400_without_profile_id(
        self,
        client: AsyncClient,
        db: AsyncSession,
        admin_user: User,
        admin_token: str,
    ):
        carrier = await _make_carrier_with_membership(db, admin_user, usdot="DB100003")
        candidate = await _make_candidate(
            db, carrier.id, notes={"provider": "accusource"}
        )

        resp = await client.post(
            f"/api/v1/carriers/{carrier.id}/candidates/{candidate.id}/backfill-drug-pdf",
            headers={"Authorization": f"Bearer {admin_token}"},
        )
        assert resp.status_code == 400

    @pytest.mark.asyncio
    async def test_backfill_502_when_pdf_unavailable(
        self,
        client: AsyncClient,
        db: AsyncSession,
        admin_user: User,
        admin_token: str,
    ):
        carrier = await _make_carrier_with_membership(db, admin_user, usdot="DB100004")
        candidate = await _make_candidate(db, carrier.id)

        mock_as = MagicMock()
        mock_as.download_report_url = AsyncMock(return_value=None)
        mock_as.get_drug_report_pdf = AsyncMock(return_value=None)

        with (*_patch_resolved_accusource_client(mock_as),):
            resp = await client.post(
                f"/api/v1/carriers/{carrier.id}/candidates/{candidate.id}/backfill-drug-pdf",
                headers={"Authorization": f"Bearer {admin_token}"},
            )

        assert resp.status_code == 502
        assert "AccuSource drug report not available" in resp.json()["detail"]

    @pytest.mark.asyncio
    async def test_backfill_rejects_non_accusource_provider(
        self,
        client: AsyncClient,
        db: AsyncSession,
        admin_user: User,
        admin_token: str,
    ):
        carrier = await _make_carrier_with_membership(db, admin_user, usdot="DB100005")
        candidate = await _make_candidate(
            db,
            carrier.id,
            notes={"provider": "medstop", "profile_id": _PROFILE_ID},
        )

        resp = await client.post(
            f"/api/v1/carriers/{carrier.id}/candidates/{candidate.id}/backfill-drug-pdf",
            headers={"Authorization": f"Bearer {admin_token}"},
        )
        assert resp.status_code == 400
        assert "AccuSource" in resp.json()["detail"]
