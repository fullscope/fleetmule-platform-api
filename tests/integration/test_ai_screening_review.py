"""Integration tests for AI screening review endpoints.

Tests:
- GET /{candidate_id}/cdl-documents
- POST /{candidate_id}/ai-cdl-review
- POST /{candidate_id}/ai-review/{step_id}
- Carrier settings hiring_requirements field
"""

from datetime import timedelta
from unittest.mock import AsyncMock, MagicMock, patch

import pytest
from fleetmule_core.models.carrier import Carrier as Client
from fleetmule_core.models.carrier import UserClientMembership
from fleetmule_core.models.document import (
    DocumentStatus,
    EntityDocument,
    EntityDocumentFile,
    EntityType,
)
from fleetmule_core.models.driver import Driver, DriverStatus
from fleetmule_core.models.user import SystemRoleEnum, User
from fleetmule_core.rbac.carrier_role_service import (
    assign_carrier_role,
    auto_assign_carrier_owner,
)
from httpx import AsyncClient
from sqlalchemy.ext.asyncio import AsyncSession

from src.core.security import create_access_token, get_password_hash

# ---------------------------------------------------------------------------
# Helpers
# ---------------------------------------------------------------------------


async def _make_carrier(db: AsyncSession, user: User, *, usdot: str) -> Client:
    """Create a carrier with membership + carrier_owner for the user."""
    c = Client(
        name="AI Screening Test Carrier",
        usdot_number=usdot,
        driver_count=0,
        vehicle_count=0,
    )
    await c.save(db)
    m = UserClientMembership(user_id=user.id, client_id=c.id, access_scope="full")
    await m.save(db)
    await auto_assign_carrier_owner(db, user=user, carrier=c)
    return c


async def _make_candidate(
    db: AsyncSession,
    client_id: int,
    *,
    first_name: str = "Jane",
    last_name: str = "Driver",
) -> Driver:
    driver = Driver(
        client_id=client_id,
        first_name=first_name,
        last_name=last_name,
        status=DriverStatus.screening,
    )
    await driver.save(db)
    return driver


async def _make_cdl_documents(
    db: AsyncSession,
    client_id: int,
    candidate_id: int,
) -> list[EntityDocument]:
    """Create CDL Front and CDL Back documents with mock files."""
    docs = []
    for doc_type in ("CDL Front", "CDL Back"):
        doc = EntityDocument(
            client_id=client_id,
            entity_type=EntityType.candidate,
            entity_id=candidate_id,
            document_type=doc_type,
            status=DocumentStatus.pending_review,
        )
        await doc.save(db)
        f = EntityDocumentFile(
            document_id=doc.id,
            filename=f"{doc_type.lower().replace(' ', '_')}.jpg",
            s3_key=f"test/{doc_type.lower().replace(' ', '_')}.jpg",
            size_bytes=1024,
            mime_type="image/jpeg",
            is_primary=True,
        )
        await f.save(db)
        docs.append(doc)
    return docs


async def _make_viewer_user(
    db: AsyncSession,
    carrier: Client,
    admin_user: User,
    *,
    email_suffix: str = "",
) -> tuple[User, str]:
    """Create a user with viewer carrier role (lacks hiring.manage).

    Returns the user and a JWT token for that user.
    """
    email = f"viewer{email_suffix}@test-ai-screening.com"
    user = User(
        email=email,
        first_name="Viewer",
        last_name="User",
        hashed_password=get_password_hash("viewer_password"),
        role=SystemRoleEnum.user,
        is_active=True,
    )
    await user.save(db)

    # Membership row (required by ClientDep)
    m = UserClientMembership(user_id=user.id, client_id=carrier.id, access_scope="full")
    await m.save(db)

    # Assign viewer carrier role (does NOT include hiring.manage)
    await assign_carrier_role(
        db,
        user=user,
        carrier_id=carrier.id,
        role_name="viewer",
        actor=admin_user,
    )

    token = create_access_token(
        token_version=0, subject=user.id, expires_delta=timedelta(hours=1)
    )
    return user, token


BASE = "/api/v1/carriers/{client_id}/candidates"


# ---------------------------------------------------------------------------
# GET /{candidate_id}/cdl-documents
# ---------------------------------------------------------------------------


class TestGetCdlDocuments:
    """Test GET /candidates/{candidate_id}/cdl-documents"""

    @pytest.mark.asyncio
    async def test_returns_empty_list_when_no_cdl_docs(
        self,
        client: AsyncClient,
        db: AsyncSession,
        admin_user: User,
        admin_token: str,
    ):
        carrier = await _make_carrier(db, admin_user, usdot="CDL0001")
        candidate = await _make_candidate(db, carrier.id)

        with patch(
            "fleetmule_core.integrations.s3.s3_service.get_s3_service"
        ) as mock_s3:
            mock_s3.return_value = MagicMock()
            resp = await client.get(
                f"{BASE.format(client_id=carrier.id)}/{candidate.id}/cdl-documents",
                headers={"Authorization": f"Bearer {admin_token}"},
            )

        assert resp.status_code == 200
        assert resp.json() == []

    @pytest.mark.asyncio
    async def test_returns_cdl_docs_with_presigned_urls(
        self,
        client: AsyncClient,
        db: AsyncSession,
        admin_user: User,
        admin_token: str,
    ):
        carrier = await _make_carrier(db, admin_user, usdot="CDL0002")
        candidate = await _make_candidate(db, carrier.id)
        await _make_cdl_documents(db, carrier.id, candidate.id)

        mock_s3_svc = MagicMock()
        mock_s3_svc.get_presigned_download_url.return_value = (
            "https://s3.example.com/signed"
        )

        with patch(
            "fleetmule_core.integrations.s3.s3_service.get_s3_service",
            return_value=mock_s3_svc,
        ):
            resp = await client.get(
                f"{BASE.format(client_id=carrier.id)}/{candidate.id}/cdl-documents",
                headers={"Authorization": f"Bearer {admin_token}"},
            )

        assert resp.status_code == 200
        data = resp.json()
        assert len(data) == 2
        assert data[0]["url"] == "https://s3.example.com/signed"
        doc_types = {item["document_type"] for item in data}
        assert doc_types == {"CDL Front", "CDL Back"}

    @pytest.mark.asyncio
    async def test_unauthenticated_returns_401(
        self,
        client: AsyncClient,
        db: AsyncSession,
        admin_user: User,
        admin_token: str,
    ):
        carrier = await _make_carrier(db, admin_user, usdot="CDL0003")
        candidate = await _make_candidate(db, carrier.id)

        resp = await client.get(
            f"{BASE.format(client_id=carrier.id)}/{candidate.id}/cdl-documents",
        )
        assert resp.status_code == 401

    @pytest.mark.asyncio
    async def test_returns_403_without_hiring_manage(
        self,
        client: AsyncClient,
        db: AsyncSession,
        admin_user: User,
        admin_token: str,
    ):
        carrier = await _make_carrier(db, admin_user, usdot="CDL0004")
        candidate = await _make_candidate(db, carrier.id)
        _, viewer_token = await _make_viewer_user(
            db, carrier, admin_user, email_suffix="_cdl0004"
        )

        resp = await client.get(
            f"{BASE.format(client_id=carrier.id)}/{candidate.id}/cdl-documents",
            headers={"Authorization": f"Bearer {viewer_token}"},
        )
        assert resp.status_code == 403


# ---------------------------------------------------------------------------
# POST /{candidate_id}/ai-cdl-review
# ---------------------------------------------------------------------------


class TestAiCdlReview:
    """Test POST /candidates/{candidate_id}/ai-cdl-review"""

    @pytest.mark.asyncio
    async def test_returns_404_when_no_cdl_docs(
        self,
        client: AsyncClient,
        db: AsyncSession,
        admin_user: User,
        admin_token: str,
        monkeypatch: pytest.MonkeyPatch,
    ):
        carrier = await _make_carrier(db, admin_user, usdot="AICDL001")
        candidate = await _make_candidate(db, carrier.id)

        # Must set API key so the check passes before we hit the 404 path
        from src.settings.settings import get_settings

        settings = get_settings()
        monkeypatch.setattr(
            settings,
            "GOOGLE_API_KEY",
            MagicMock(get_secret_value=lambda: "test-key"),
        )

        resp = await client.post(
            f"{BASE.format(client_id=carrier.id)}/{candidate.id}/ai-cdl-review",
            headers={"Authorization": f"Bearer {admin_token}"},
        )
        assert resp.status_code == 404

    @pytest.mark.asyncio
    async def test_returns_503_when_no_api_key(
        self,
        client: AsyncClient,
        db: AsyncSession,
        admin_user: User,
        admin_token: str,
        monkeypatch: pytest.MonkeyPatch,
    ):
        carrier = await _make_carrier(db, admin_user, usdot="AICDL002")
        candidate = await _make_candidate(db, carrier.id)
        await _make_cdl_documents(db, carrier.id, candidate.id)

        # Ensure no API key is set
        from src.settings.settings import get_settings

        settings = get_settings()
        monkeypatch.setattr(settings, "GOOGLE_API_KEY", None)
        monkeypatch.setattr(settings, "AGENTS_CONFIG", None)

        resp = await client.post(
            f"{BASE.format(client_id=carrier.id)}/{candidate.id}/ai-cdl-review",
            headers={"Authorization": f"Bearer {admin_token}"},
        )
        assert resp.status_code == 503

    @pytest.mark.asyncio
    async def test_happy_path_returns_review(
        self,
        client: AsyncClient,
        db: AsyncSession,
        admin_user: User,
        admin_token: str,
        monkeypatch: pytest.MonkeyPatch,
    ):
        carrier = await _make_carrier(db, admin_user, usdot="AICDL003")
        candidate = await _make_candidate(db, carrier.id)
        await _make_cdl_documents(db, carrier.id, candidate.id)

        from fleetmule_core.services.screening_review.models import (
            ScreeningReviewResult,
        )

        mock_result = ScreeningReviewResult(
            summary="CDL verified. All info matches.",
            decision="pass",
            key_findings=["CDL class A matches", "Expiry valid"],
            risk_factors=[],
        )

        from src.settings.settings import get_settings

        settings = get_settings()
        monkeypatch.setattr(
            settings,
            "GOOGLE_API_KEY",
            MagicMock(get_secret_value=lambda: "test-key"),
        )

        mock_s3_svc = MagicMock()
        mock_s3_svc.download_file.return_value = b"fake-jpeg-bytes"

        with (
            patch(
                "fleetmule_core.integrations.s3.s3_service.get_s3_service",
                return_value=mock_s3_svc,
            ),
            patch(
                "fleetmule_core.services.screening_review.review_cdl",
                new_callable=AsyncMock,
                return_value=(mock_result, 100, 50),
            ) as mock_review,
            patch(
                "fleetmule_core.services.usage.usage_service.record_usage",
                new_callable=AsyncMock,
            ),
        ):
            resp = await client.post(
                f"{BASE.format(client_id=carrier.id)}/{candidate.id}/ai-cdl-review",
                headers={"Authorization": f"Bearer {admin_token}"},
            )

        assert resp.status_code == 200
        data = resp.json()
        assert data["decision"] == "pass"
        assert data["summary"] == "CDL verified. All info matches."
        assert len(data["key_findings"]) == 2
        assert data["risk_factors"] == []
        mock_review.assert_called_once()

    @pytest.mark.asyncio
    async def test_returns_403_without_hiring_manage(
        self,
        client: AsyncClient,
        db: AsyncSession,
        admin_user: User,
        admin_token: str,
    ):
        carrier = await _make_carrier(db, admin_user, usdot="AICDL004")
        candidate = await _make_candidate(db, carrier.id)
        _, viewer_token = await _make_viewer_user(
            db, carrier, admin_user, email_suffix="_aicdl004"
        )

        resp = await client.post(
            f"{BASE.format(client_id=carrier.id)}/{candidate.id}/ai-cdl-review",
            headers={"Authorization": f"Bearer {viewer_token}"},
        )
        assert resp.status_code == 403


# ---------------------------------------------------------------------------
# POST /{candidate_id}/ai-review/{step_id}
# ---------------------------------------------------------------------------


class TestAiReviewStep:
    """Test POST /candidates/{candidate_id}/ai-review/{step_id}"""

    @pytest.mark.asyncio
    async def test_invalid_step_returns_400(
        self,
        client: AsyncClient,
        db: AsyncSession,
        admin_user: User,
        admin_token: str,
    ):
        carrier = await _make_carrier(db, admin_user, usdot="AISTEP001")
        candidate = await _make_candidate(db, carrier.id)

        resp = await client.post(
            f"{BASE.format(client_id=carrier.id)}/{candidate.id}/ai-review/invalid_step",
            headers={"Authorization": f"Bearer {admin_token}"},
        )
        assert resp.status_code == 400
        assert "Invalid step" in resp.json()["detail"]

    @pytest.mark.asyncio
    async def test_cdl_review_not_valid_for_async_endpoint(
        self,
        client: AsyncClient,
        db: AsyncSession,
        admin_user: User,
        admin_token: str,
    ):
        """cdl_review should be rejected — use /ai-cdl-review instead."""
        carrier = await _make_carrier(db, admin_user, usdot="AISTEP002")
        candidate = await _make_candidate(db, carrier.id)

        resp = await client.post(
            f"{BASE.format(client_id=carrier.id)}/{candidate.id}/ai-review/cdl_review",
            headers={"Authorization": f"Bearer {admin_token}"},
        )
        assert resp.status_code == 400

    @pytest.mark.asyncio
    async def test_valid_step_returns_202_accepted(
        self,
        client: AsyncClient,
        db: AsyncSession,
        admin_user: User,
        admin_token: str,
    ):
        carrier = await _make_carrier(db, admin_user, usdot="AISTEP003")
        # Set mvr_status so the screening data guard passes
        candidate = await _make_candidate(db, carrier.id)
        candidate.mvr_status = "clear"
        await candidate.save(db)

        with patch(
            "src.workers.tasks.screening_ai_review.run_screening_ai_review"
        ) as mock_task:
            mock_task.delay = MagicMock()
            resp = await client.post(
                f"{BASE.format(client_id=carrier.id)}/{candidate.id}/ai-review/mvr",
                headers={"Authorization": f"Bearer {admin_token}"},
            )

        assert resp.status_code == 202
        data = resp.json()
        assert data["status"] == "accepted"
        assert "mvr" in data["message"]

    @pytest.mark.asyncio
    async def test_unauthenticated_returns_401(
        self,
        client: AsyncClient,
        db: AsyncSession,
        admin_user: User,
        admin_token: str,
    ):
        carrier = await _make_carrier(db, admin_user, usdot="AISTEP004")
        candidate = await _make_candidate(db, carrier.id)

        resp = await client.post(
            f"{BASE.format(client_id=carrier.id)}/{candidate.id}/ai-review/mvr",
        )
        assert resp.status_code == 401

    @pytest.mark.asyncio
    async def test_returns_403_without_hiring_manage(
        self,
        client: AsyncClient,
        db: AsyncSession,
        admin_user: User,
        admin_token: str,
    ):
        carrier = await _make_carrier(db, admin_user, usdot="AISTEP005")
        candidate = await _make_candidate(db, carrier.id)
        _, viewer_token = await _make_viewer_user(
            db, carrier, admin_user, email_suffix="_aistep005"
        )

        resp = await client.post(
            f"{BASE.format(client_id=carrier.id)}/{candidate.id}/ai-review/mvr",
            headers={"Authorization": f"Bearer {viewer_token}"},
        )
        assert resp.status_code == 403

    @pytest.mark.asyncio
    async def test_no_data_no_document_returns_400(
        self,
        client: AsyncClient,
        db: AsyncSession,
        admin_user: User,
        admin_token: str,
    ):
        """No screening data AND no uploaded document → 400."""
        carrier = await _make_carrier(db, admin_user, usdot="AISTEP006")
        candidate = await _make_candidate(db, carrier.id)
        # No mvr_status set, no document uploaded

        resp = await client.post(
            f"{BASE.format(client_id=carrier.id)}/{candidate.id}/ai-review/mvr",
            headers={"Authorization": f"Bearer {admin_token}"},
        )
        assert resp.status_code == 400
        assert "upload a report document" in resp.json()["detail"]

    @pytest.mark.asyncio
    async def test_no_data_but_fk_document_returns_202(
        self,
        client: AsyncClient,
        db: AsyncSession,
        admin_user: User,
        admin_token: str,
    ):
        """No screening data but mvr_report_document_id is set → 202."""
        carrier = await _make_carrier(db, admin_user, usdot="AISTEP007")
        candidate = await _make_candidate(db, carrier.id)

        # Create an MVR report document and link via FK
        doc = EntityDocument(
            client_id=carrier.id,
            entity_type=EntityType.candidate,
            entity_id=candidate.id,
            document_type="MVR Report",
            status=DocumentStatus.valid,
        )
        await doc.save(db)
        f = EntityDocumentFile(
            document_id=doc.id,
            filename="mvr_report.pdf",
            s3_key="test/mvr_report.pdf",
            size_bytes=2048,
            mime_type="application/pdf",
            is_primary=True,
        )
        await f.save(db)
        candidate.mvr_report_document_id = doc.id
        await candidate.save(db)

        with patch(
            "src.workers.tasks.screening_ai_review.run_screening_ai_review"
        ) as mock_task:
            mock_task.delay = MagicMock()
            resp = await client.post(
                f"{BASE.format(client_id=carrier.id)}/{candidate.id}/ai-review/mvr",
                headers={"Authorization": f"Bearer {admin_token}"},
            )

        assert resp.status_code == 202
        mock_task.delay.assert_called_once()
        assert mock_task.delay.call_args.kwargs["document_id"] == doc.id

    @pytest.mark.asyncio
    async def test_no_data_but_entity_document_query_returns_202(
        self,
        client: AsyncClient,
        db: AsyncSession,
        admin_user: User,
        admin_token: str,
    ):
        """No screening data, no FK, but EntityDocument exists by type → 202."""
        carrier = await _make_carrier(db, admin_user, usdot="AISTEP008")
        candidate = await _make_candidate(db, carrier.id)

        # Create a PSP report document (no FK link)
        doc = EntityDocument(
            client_id=carrier.id,
            entity_type=EntityType.candidate,
            entity_id=candidate.id,
            document_type="PSP Report",
            status=DocumentStatus.valid,
        )
        await doc.save(db)
        f = EntityDocumentFile(
            document_id=doc.id,
            filename="psp_report.pdf",
            s3_key="test/psp_report.pdf",
            size_bytes=3072,
            mime_type="application/pdf",
            is_primary=True,
        )
        await f.save(db)
        # Note: candidate.psp_report_document_id is NOT set

        with patch(
            "src.workers.tasks.screening_ai_review.run_screening_ai_review"
        ) as mock_task:
            mock_task.delay = MagicMock()
            resp = await client.post(
                f"{BASE.format(client_id=carrier.id)}/{candidate.id}/ai-review/psp",
                headers={"Authorization": f"Bearer {admin_token}"},
            )

        assert resp.status_code == 202
        mock_task.delay.assert_called_once()
        assert mock_task.delay.call_args.kwargs["document_id"] == doc.id

    @pytest.mark.asyncio
    async def test_clearinghouse_document_fallback_returns_202(
        self,
        client: AsyncClient,
        db: AsyncSession,
        admin_user: User,
        admin_token: str,
    ):
        """Clearinghouse has no FK — relies on EntityDocument type query."""
        carrier = await _make_carrier(db, admin_user, usdot="AISTEP009")
        candidate = await _make_candidate(db, carrier.id)

        doc = EntityDocument(
            client_id=carrier.id,
            entity_type=EntityType.candidate,
            entity_id=candidate.id,
            document_type="clearinghouse_full_query",
            status=DocumentStatus.valid,
        )
        await doc.save(db)
        f = EntityDocumentFile(
            document_id=doc.id,
            filename="clearinghouse.png",
            s3_key="test/clearinghouse.png",
            size_bytes=4096,
            mime_type="image/png",
            is_primary=True,
        )
        await f.save(db)

        with patch(
            "src.workers.tasks.screening_ai_review.run_screening_ai_review"
        ) as mock_task:
            mock_task.delay = MagicMock()
            resp = await client.post(
                f"{BASE.format(client_id=carrier.id)}/{candidate.id}/ai-review/clearinghouse",
                headers={"Authorization": f"Bearer {admin_token}"},
            )

        assert resp.status_code == 202
        mock_task.delay.assert_called_once()
        assert mock_task.delay.call_args.kwargs["document_id"] == doc.id

    @pytest.mark.asyncio
    async def test_screening_data_with_mvr_document_passes_document_id(
        self,
        client: AsyncClient,
        db: AsyncSession,
        admin_user: User,
        admin_token: str,
    ):
        """When BOTH MVR screening data AND document exist, document_id is passed to the task."""
        carrier = await _make_carrier(db, admin_user, usdot="AISTEP010")
        candidate = await _make_candidate(db, carrier.id)
        candidate.mvr_status = "clear"

        # Create an MVR report document and link via FK
        doc = EntityDocument(
            client_id=carrier.id,
            entity_type=EntityType.candidate,
            entity_id=candidate.id,
            document_type="MVR Report",
            status=DocumentStatus.valid,
        )
        await doc.save(db)
        f = EntityDocumentFile(
            document_id=doc.id,
            filename="mvr_report.pdf",
            s3_key="test/mvr_report.pdf",
            size_bytes=2048,
            mime_type="application/pdf",
            is_primary=True,
        )
        await f.save(db)
        candidate.mvr_report_document_id = doc.id
        await candidate.save(db)

        with patch(
            "src.workers.tasks.screening_ai_review.run_screening_ai_review"
        ) as mock_task:
            mock_task.delay = MagicMock()
            resp = await client.post(
                f"{BASE.format(client_id=carrier.id)}/{candidate.id}/ai-review/mvr",
                headers={"Authorization": f"Bearer {admin_token}"},
            )

        assert resp.status_code == 202
        mock_task.delay.assert_called_once()
        # KEY ASSERTION: document_id is passed even though screening data exists
        assert mock_task.delay.call_args.kwargs["document_id"] == doc.id

    @pytest.mark.asyncio
    async def test_screening_data_with_psp_document_passes_document_id(
        self,
        client: AsyncClient,
        db: AsyncSession,
        admin_user: User,
        admin_token: str,
    ):
        """When BOTH PSP screening data AND document exist, document_id is passed to the task."""
        carrier = await _make_carrier(db, admin_user, usdot="AISTEP011")
        candidate = await _make_candidate(db, carrier.id)
        candidate.psp_status = "clear"

        # Create a PSP report document and link via FK
        doc = EntityDocument(
            client_id=carrier.id,
            entity_type=EntityType.candidate,
            entity_id=candidate.id,
            document_type="PSP Report",
            status=DocumentStatus.valid,
        )
        await doc.save(db)
        f = EntityDocumentFile(
            document_id=doc.id,
            filename="psp_report.pdf",
            s3_key="test/psp_report.pdf",
            size_bytes=3072,
            mime_type="application/pdf",
            is_primary=True,
        )
        await f.save(db)
        candidate.psp_report_document_id = doc.id
        await candidate.save(db)

        with patch(
            "src.workers.tasks.screening_ai_review.run_screening_ai_review"
        ) as mock_task:
            mock_task.delay = MagicMock()
            resp = await client.post(
                f"{BASE.format(client_id=carrier.id)}/{candidate.id}/ai-review/psp",
                headers={"Authorization": f"Bearer {admin_token}"},
            )

        assert resp.status_code == 202
        mock_task.delay.assert_called_once()
        # KEY ASSERTION: document_id is passed even though screening data exists
        assert mock_task.delay.call_args.kwargs["document_id"] == doc.id


# ---------------------------------------------------------------------------
# Carrier settings: hiring_requirements
# ---------------------------------------------------------------------------


class TestHiringRequirementsSettings:
    """Test PATCH/GET carrier settings with hiring_requirements field."""

    @pytest.mark.asyncio
    async def test_set_and_get_hiring_requirements(
        self,
        client: AsyncClient,
        db: AsyncSession,
        admin_user: User,
        admin_token: str,
    ):
        carrier = await _make_carrier(db, admin_user, usdot="HR0001")

        # Set hiring_requirements (per-step dict)
        resp = await client.patch(
            f"/api/v1/carriers/{carrier.id}/settings",
            json={"hiring_requirements": {"mvr": "No violations in last 2 years."}},
            headers={"Authorization": f"Bearer {admin_token}"},
        )
        assert resp.status_code == 200

        # Read it back
        resp = await client.get(
            f"/api/v1/carriers/{carrier.id}/settings",
            headers={"Authorization": f"Bearer {admin_token}"},
        )
        assert resp.status_code == 200
        data = resp.json()
        assert data["hiring_requirements"] == {"mvr": "No violations in last 2 years."}

    @pytest.mark.asyncio
    async def test_hiring_requirements_max_length(
        self,
        client: AsyncClient,
        db: AsyncSession,
        admin_user: User,
        admin_token: str,
    ):
        carrier = await _make_carrier(db, admin_user, usdot="HR0002")

        resp = await client.patch(
            f"/api/v1/carriers/{carrier.id}/settings",
            json={"hiring_requirements": {"mvr": "x" * 5001}},
            headers={"Authorization": f"Bearer {admin_token}"},
        )
        assert resp.status_code == 422

    @pytest.mark.asyncio
    async def test_hiring_requirements_invalid_step(
        self,
        client: AsyncClient,
        db: AsyncSession,
        admin_user: User,
        admin_token: str,
    ):
        carrier = await _make_carrier(db, admin_user, usdot="HR0003")

        resp = await client.patch(
            f"/api/v1/carriers/{carrier.id}/settings",
            json={"hiring_requirements": {"invalid_step": "some text"}},
            headers={"Authorization": f"Bearer {admin_token}"},
        )
        assert resp.status_code == 422

    @pytest.mark.asyncio
    async def test_returns_403_without_hiring_manage(
        self,
        client: AsyncClient,
        db: AsyncSession,
        admin_user: User,
        admin_token: str,
    ):
        carrier = await _make_carrier(db, admin_user, usdot="HR0004")
        _, viewer_token = await _make_viewer_user(
            db, carrier, admin_user, email_suffix="_hr0004"
        )

        resp = await client.patch(
            f"/api/v1/carriers/{carrier.id}/settings",
            json={"hiring_requirements": {"mvr": "No violations in last 2 years."}},
            headers={"Authorization": f"Bearer {viewer_token}"},
        )
        assert resp.status_code == 403
