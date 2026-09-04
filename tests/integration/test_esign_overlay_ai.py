"""
Integration tests for the AI overlay field detection job endpoints.

POST /api/v1/carriers/{client_id}/esign/templates/ai-detect-overlay
GET  /api/v1/carriers/{client_id}/esign/templates/ai-detect-overlay/{job_id}
"""

import asyncio
import json
from datetime import timedelta
from unittest.mock import AsyncMock, MagicMock, patch

import pytest
from fleetmule_core.models.carrier import Carrier as Client
from fleetmule_core.models.user import SystemRoleEnum, User
from fleetmule_core.rbac.carrier_role_service import assign_carrier_role
from httpx import AsyncClient
from sqlalchemy.ext.asyncio import AsyncSession

from src.core.security import create_access_token
from src.services.overlay_ai_jobs import JOB_KEY
from tests.conftest import give_carrier_access
from tests.fakes import FakeRedis

# Patch at the source module: submit/run import these inside the functions.
_PATCH_S3 = "fleetmule_core.integrations.s3.get_s3_service"
_PATCH_DETECT = "src.services.overlay_ai_service.detect_overlay_fields"
_PATCH_REDIS = "src.services.overlay_ai_jobs.make_redis"

_DETECT_META = {
    "field_summary": {"0": 4},
    "page_dimensions": [{"width": 612.0, "height": 792.0}],
}

_SAMPLE_OVERLAY_CONFIG = {
    "page_count": 1,
    "fields": {
        "driver_name": {
            "page": 0,
            "x": 100.0,
            "y": 700.0,
            "font_size": 10,
            "max_width": 200.0,
        },
        "date_of_birth": {
            "page": 0,
            "x": 350.0,
            "y": 700.0,
            "font_size": 10,
            "max_width": 150.0,
        },
    },
    "checkboxes": {
        "agree_terms": {"page": 0, "x": 72.0, "y": 600.0, "size": 12},
    },
    "signatures": {
        "driver_signature": {
            "page": 0,
            "x": 72.0,
            "y": 100.0,
            "width": 200.0,
            "height": 50.0,
        },
    },
}


def _detect_url(carrier_id: int, job_id: str | None = None) -> str:
    base = f"/api/v1/carriers/{carrier_id}/esign/templates/ai-detect-overlay"
    return f"{base}/{job_id}" if job_id else base


async def _wait_for_job(
    client: AsyncClient,
    carrier_id: int,
    job_id: str,
    token: str,
) -> dict:
    """Poll until the background job reaches a terminal status."""
    data: dict = {}
    for _ in range(40):
        response = await client.get(
            _detect_url(carrier_id, job_id),
            headers={"Authorization": f"Bearer {token}"},
        )
        assert response.status_code == 200
        data = response.json()
        if data["status"] in ("succeeded", "failed"):
            return data
        await asyncio.sleep(0.05)
    raise AssertionError(f"job {job_id} did not finish: {data}")


class TestAIDetectOverlayEndpoint:
    """Tests for POST /carriers/{client_id}/esign/templates/ai-detect-overlay."""

    @pytest.fixture(autouse=True)
    def overlay_ai_redis(self):
        redis = FakeRedis()
        with patch(_PATCH_REDIS, return_value=redis):
            yield redis

    @pytest.mark.asyncio
    async def test_ai_detect_overlay_returns_detected_config(
        self,
        client: AsyncClient,
        db: AsyncSession,
        admin_user: User,
        admin_token: str,
    ) -> None:
        """A user with esign.manage permission gets a detected overlay config."""
        carrier = Client(
            name="Test Carrier",
            usdot_number="9990001",
            driver_count=5,
            vehicle_count=5,
        )
        await carrier.save(db)
        await give_carrier_access(db, admin_user, carrier)

        fake_pdf_bytes = b"%PDF-1.4 fake pdf content"

        mock_s3 = MagicMock()
        mock_s3.download_file.return_value = fake_pdf_bytes

        with (
            patch(_PATCH_S3, return_value=mock_s3),
            patch(
                _PATCH_DETECT,
                new=AsyncMock(
                    return_value=(_SAMPLE_OVERLAY_CONFIG, 100, 50, _DETECT_META)
                ),
            ),
        ):
            response = await client.post(
                _detect_url(carrier.id),
                json={"s3_key": f"esign/{carrier.id}/templates/test.pdf"},
                headers={"Authorization": f"Bearer {admin_token}"},
            )

            assert response.status_code == 200
            queued = response.json()
            assert queued["job_id"]
            assert queued["status"] in ("queued", "running", "succeeded")
            job = await _wait_for_job(client, carrier.id, queued["job_id"], admin_token)

        assert job["status"] == "succeeded"
        result = job["result"]
        assert result["overlay_config"] == _SAMPLE_OVERLAY_CONFIG
        # 2 fields + 1 checkbox + 1 signature
        assert result["detected_fields_count"] == 4
        assert result["pages_analyzed"] == 1

    @pytest.mark.asyncio
    async def test_ai_detect_overlay_with_fields_definition_hint(
        self,
        client: AsyncClient,
        db: AsyncSession,
        admin_user: User,
        admin_token: str,
    ) -> None:
        """Passing fields_definition as hint is forwarded to the service."""
        carrier = Client(
            name="Carrier2",
            usdot_number="9990002",
            driver_count=5,
            vehicle_count=5,
        )
        await carrier.save(db)
        await give_carrier_access(db, admin_user, carrier)

        fake_pdf_bytes = b"%PDF-1.4 another fake pdf"

        mock_s3 = MagicMock()
        mock_s3.download_file.return_value = fake_pdf_bytes

        fields_def = {
            "sections": [
                {
                    "id": "personal",
                    "title": "Personal Info",
                    "fields": [
                        {
                            "id": "full_name",
                            "label": "Full Name",
                            "type": "text",
                        },
                    ],
                }
            ]
        }

        captured_args: dict = {}

        async def _mock_detect(
            pdf_bytes: bytes,
            fields_definition: dict | None = None,
            **_kwargs,
        ) -> tuple[dict, int, int, dict]:
            captured_args["pdf_bytes"] = pdf_bytes
            captured_args["fields_definition"] = fields_definition
            return _SAMPLE_OVERLAY_CONFIG, 100, 50, _DETECT_META

        with (
            patch(_PATCH_S3, return_value=mock_s3),
            patch(_PATCH_DETECT, new=_mock_detect),
        ):
            response = await client.post(
                _detect_url(carrier.id),
                json={
                    "s3_key": f"esign/{carrier.id}/templates/test2.pdf",
                    "fields_definition": fields_def,
                },
                headers={"Authorization": f"Bearer {admin_token}"},
            )
            assert response.status_code == 200
            job = await _wait_for_job(
                client, carrier.id, response.json()["job_id"], admin_token
            )

        assert job["status"] == "succeeded"
        assert captured_args["pdf_bytes"] == fake_pdf_bytes
        assert captured_args["fields_definition"] == fields_def

    @pytest.mark.asyncio
    async def test_ai_detect_overlay_returns_404_when_pdf_not_found(
        self,
        client: AsyncClient,
        db: AsyncSession,
        admin_user: User,
        admin_token: str,
    ) -> None:
        """Returns 404 when S3 download_file returns None (file missing)."""
        carrier = Client(
            name="Carrier3",
            usdot_number="9990003",
            driver_count=5,
            vehicle_count=5,
        )
        await carrier.save(db)
        await give_carrier_access(db, admin_user, carrier)

        mock_s3 = MagicMock()
        mock_s3.download_file.return_value = None

        with patch(_PATCH_S3, return_value=mock_s3):
            response = await client.post(
                f"/api/v1/carriers/{carrier.id}/esign/templates/ai-detect-overlay",
                json={"s3_key": f"esign/{carrier.id}/templates/missing.pdf"},
                headers={"Authorization": f"Bearer {admin_token}"},
            )

        assert response.status_code == 404
        assert "not found" in response.json()["detail"].lower()

    @pytest.mark.asyncio
    async def test_ai_detect_overlay_returns_503_when_ai_fails(
        self,
        client: AsyncClient,
        db: AsyncSession,
        admin_user: User,
        admin_token: str,
    ) -> None:
        """Job fails when the AI service raises an exception."""
        carrier = Client(
            name="Carrier4",
            usdot_number="9990004",
            driver_count=5,
            vehicle_count=5,
        )
        await carrier.save(db)
        await give_carrier_access(db, admin_user, carrier)

        mock_s3 = MagicMock()
        mock_s3.download_file.return_value = b"%PDF-1.4 pdf bytes"

        async def _failing_detect(
            pdf_bytes: bytes, fields_definition: dict | None = None, **_kwargs
        ) -> tuple[dict, int, int, dict]:
            raise RuntimeError("Anthropic API is unreachable")

        with (
            patch(_PATCH_S3, return_value=mock_s3),
            patch(_PATCH_DETECT, new=_failing_detect),
        ):
            response = await client.post(
                _detect_url(carrier.id),
                json={"s3_key": f"esign/{carrier.id}/templates/test.pdf"},
                headers={"Authorization": f"Bearer {admin_token}"},
            )
            assert response.status_code == 200
            job = await _wait_for_job(
                client, carrier.id, response.json()["job_id"], admin_token
            )

        assert job["status"] == "failed"
        assert "unavailable" in (job["error"] or "").lower()

    @pytest.mark.asyncio
    async def test_ai_detect_overlay_rejects_invalid_s3_key(
        self,
        client: AsyncClient,
        db: AsyncSession,
        admin_user: User,
        admin_token: str,
    ) -> None:
        """Returns 400 when s3_key contains path traversal or wrong prefix."""
        carrier = Client(
            name="Carrier7",
            usdot_number="9990007",
            driver_count=5,
            vehicle_count=5,
        )
        await carrier.save(db)
        await give_carrier_access(db, admin_user, carrier)

        # Path traversal attempt
        response = await client.post(
            f"/api/v1/carriers/{carrier.id}/esign/templates/ai-detect-overlay",
            json={"s3_key": "../../../etc/passwd"},
            headers={"Authorization": f"Bearer {admin_token}"},
        )
        assert response.status_code == 400

        # Wrong prefix (cross-tenant attempt)
        response = await client.post(
            f"/api/v1/carriers/{carrier.id}/esign/templates/ai-detect-overlay",
            json={"s3_key": "other-tenant/private.pdf"},
            headers={"Authorization": f"Bearer {admin_token}"},
        )
        assert response.status_code == 400

        # Empty key
        response = await client.post(
            f"/api/v1/carriers/{carrier.id}/esign/templates/ai-detect-overlay",
            json={"s3_key": ""},
            headers={"Authorization": f"Bearer {admin_token}"},
        )
        assert response.status_code == 400

    @pytest.mark.asyncio
    async def test_ai_detect_overlay_requires_authentication(
        self,
        client: AsyncClient,
        db: AsyncSession,
    ) -> None:
        """Returns 401/403 when no auth token is provided."""
        carrier = Client(
            name="Carrier5",
            usdot_number="9990005",
            driver_count=5,
            vehicle_count=5,
        )
        await carrier.save(db)

        response = await client.post(
            f"/api/v1/carriers/{carrier.id}/esign/templates/ai-detect-overlay",
            json={"s3_key": "esign/templates/test.pdf"},
        )

        assert response.status_code in (401, 403)

    @pytest.mark.asyncio
    async def test_ai_detect_overlay_requires_carrier_membership(
        self,
        client: AsyncClient,
        db: AsyncSession,
        test_user: User,
        test_token: str,
    ) -> None:
        """Returns 403 when the user has no carrier membership."""
        carrier = Client(
            name="Carrier6",
            usdot_number="9990006",
            driver_count=5,
            vehicle_count=5,
        )
        await carrier.save(db)
        # Note: test_user is NOT given carrier access.

        response = await client.post(
            f"/api/v1/carriers/{carrier.id}/esign/templates/ai-detect-overlay",
            json={"s3_key": "esign/templates/test.pdf"},
            headers={"Authorization": f"Bearer {test_token}"},
        )

        assert response.status_code == 403

    @pytest.mark.asyncio
    async def test_ai_detect_overlay_requires_esign_manage_permission(
        self,
        client: AsyncClient,
        db: AsyncSession,
        super_admin_user: User,
        test_user: User,
        test_token: str,
    ) -> None:
        """Returns 403 for a user with carrier membership but only viewer role
        (which does not have esign.manage permission)."""
        carrier = Client(
            name="Carrier8",
            usdot_number="9990008",
            driver_count=5,
            vehicle_count=5,
        )
        await carrier.save(db)

        # Give membership + viewer role (no esign.manage permission)
        from fleetmule_core.models.carrier import UserClientMembership

        membership = UserClientMembership(
            user_id=test_user.id,
            client_id=carrier.id,
            access_scope="full",
        )
        await membership.save(db)
        await assign_carrier_role(db, test_user, carrier.id, "viewer", super_admin_user)

        response = await client.post(
            f"/api/v1/carriers/{carrier.id}/esign/templates/ai-detect-overlay",
            json={"s3_key": "esign/templates/test.pdf"},
            headers={"Authorization": f"Bearer {test_token}"},
        )

        assert response.status_code == 403

    @pytest.mark.asyncio
    async def test_ai_detect_overlay_rejects_cross_tenant_s3_key(
        self,
        client: AsyncClient,
        db: AsyncSession,
        admin_user: User,
        admin_token: str,
    ) -> None:
        """Returns 403 when s3_key belongs to a different carrier (cross-tenant read)."""
        carrier = Client(
            name="CarrierTenantA",
            usdot_number="9990009",
            driver_count=5,
            vehicle_count=5,
        )
        await carrier.save(db)

        other_carrier = Client(
            name="CarrierTenantB",
            usdot_number="9990010",
            driver_count=5,
            vehicle_count=5,
        )
        await other_carrier.save(db)

        await give_carrier_access(db, admin_user, carrier)

        # Key starts with allowed prefix but belongs to other_carrier's namespace
        cross_tenant_key = f"clients/{other_carrier.id}/esign/secret.pdf"

        response = await client.post(
            f"/api/v1/carriers/{carrier.id}/esign/templates/ai-detect-overlay",
            json={"s3_key": cross_tenant_key},
            headers={"Authorization": f"Bearer {admin_token}"},
        )

        assert response.status_code == 403
        assert "Access denied" in response.json()["detail"]

    @pytest.mark.asyncio
    async def test_ai_detect_overlay_accepts_attachment_upload_prefix(
        self,
        client: AsyncClient,
        db: AsyncSession,
        admin_user: User,
        admin_token: str,
    ) -> None:
        """Returns 200 for esign/attachments/{carrier_id}/... (template PDF upload path)."""
        carrier = Client(
            name="CarrierAttachment",
            usdot_number="9990013",
            driver_count=5,
            vehicle_count=5,
        )
        await carrier.save(db)
        await give_carrier_access(db, admin_user, carrier)

        attachment_key = f"esign/attachments/{carrier.id}/abc123/form.pdf"
        fake_pdf_bytes = b"%PDF-1.4 attachment upload pdf"

        mock_s3 = MagicMock()
        mock_s3.download_file.return_value = fake_pdf_bytes

        with (
            patch(_PATCH_S3, return_value=mock_s3),
            patch(
                _PATCH_DETECT,
                new=AsyncMock(
                    return_value=(_SAMPLE_OVERLAY_CONFIG, 100, 50, _DETECT_META)
                ),
            ),
        ):
            response = await client.post(
                _detect_url(carrier.id),
                json={"s3_key": attachment_key},
                headers={"Authorization": f"Bearer {admin_token}"},
            )
            assert response.status_code == 200
            job = await _wait_for_job(
                client, carrier.id, response.json()["job_id"], admin_token
            )
        assert job["status"] == "succeeded"

    @pytest.mark.asyncio
    async def test_ai_detect_overlay_accepts_own_tenant_clients_prefix(
        self,
        client: AsyncClient,
        db: AsyncSession,
        admin_user: User,
        admin_token: str,
    ) -> None:
        """Returns 200 for a clients/<own_carrier_id>/... prefixed key."""
        carrier = Client(
            name="CarrierOwn",
            usdot_number="9990011",
            driver_count=5,
            vehicle_count=5,
        )
        await carrier.save(db)
        await give_carrier_access(db, admin_user, carrier)

        own_key = f"clients/{carrier.id}/esign/template.pdf"
        fake_pdf_bytes = b"%PDF-1.4 own carrier pdf"

        mock_s3 = MagicMock()
        mock_s3.download_file.return_value = fake_pdf_bytes

        with (
            patch(_PATCH_S3, return_value=mock_s3),
            patch(
                _PATCH_DETECT,
                new=AsyncMock(
                    return_value=(_SAMPLE_OVERLAY_CONFIG, 100, 50, _DETECT_META)
                ),
            ),
        ):
            response = await client.post(
                _detect_url(carrier.id),
                json={"s3_key": own_key},
                headers={"Authorization": f"Bearer {admin_token}"},
            )
            assert response.status_code == 200
            job = await _wait_for_job(
                client, carrier.id, response.json()["job_id"], admin_token
            )
        assert job["status"] == "succeeded"

    @pytest.mark.asyncio
    async def test_ai_detect_overlay_rejects_oversized_pdf(
        self,
        client: AsyncClient,
        db: AsyncSession,
        admin_user: User,
        admin_token: str,
    ) -> None:
        """Returns 413 when the downloaded PDF exceeds MAX_AI_DETECT_PDF_BYTES."""
        from src.services.overlay_ai_service import MAX_AI_DETECT_PDF_BYTES

        carrier = Client(
            name="CarrierSizeCheck",
            usdot_number="9990012",
            driver_count=5,
            vehicle_count=5,
        )
        await carrier.save(db)
        await give_carrier_access(db, admin_user, carrier)

        oversized_pdf = b"X" * (MAX_AI_DETECT_PDF_BYTES + 1)
        mock_s3 = MagicMock()
        mock_s3.download_file.return_value = oversized_pdf

        with patch(_PATCH_S3, return_value=mock_s3):
            response = await client.post(
                f"/api/v1/carriers/{carrier.id}/esign/templates/ai-detect-overlay",
                json={"s3_key": f"esign/{carrier.id}/big.pdf"},
                headers={"Authorization": f"Bearer {admin_token}"},
            )

        assert response.status_code == 413
        assert "20 MB" in response.json()["detail"]

    @pytest.mark.asyncio
    async def test_ai_detect_overlay_rejects_too_many_pages(
        self,
        client: AsyncClient,
        db: AsyncSession,
        admin_user: User,
        admin_token: str,
    ) -> None:
        """Returns 413 when the PDF exceeds MAX_AI_DETECT_PAGES."""
        from io import BytesIO

        from reportlab.lib.pagesizes import letter
        from reportlab.pdfgen import canvas as rl_canvas

        carrier = Client(
            name="CarrierPageLimit",
            usdot_number="9990013",
            driver_count=5,
            vehicle_count=5,
        )
        await carrier.save(db)
        await give_carrier_access(db, admin_user, carrier)

        buf = BytesIO()
        c = rl_canvas.Canvas(buf, pagesize=letter)
        for _ in range(20):
            c.showPage()
        c.save()
        pdf_bytes = buf.getvalue()

        mock_s3 = MagicMock()
        mock_s3.download_file.return_value = pdf_bytes

        with (
            patch(_PATCH_S3, return_value=mock_s3),
            patch(
                "src.services.overlay_ai_service.get_max_ai_detect_pages",
                return_value=15,
            ),
        ):
            response = await client.post(
                _detect_url(carrier.id),
                json={"s3_key": f"esign/{carrier.id}/long.pdf"},
                headers={"Authorization": f"Bearer {admin_token}"},
            )

        assert response.status_code == 413
        assert "20 pages" in response.json()["detail"]
        assert "15" in response.json()["detail"]

    @pytest.mark.asyncio
    async def test_get_ai_detect_job_returns_404_for_unknown_job(
        self,
        client: AsyncClient,
        db: AsyncSession,
        admin_user: User,
        admin_token: str,
    ) -> None:
        carrier = Client(
            name="CarrierMissingJob",
            usdot_number="9990015",
            driver_count=5,
            vehicle_count=5,
        )
        await carrier.save(db)
        await give_carrier_access(db, admin_user, carrier)

        response = await client.get(
            _detect_url(carrier.id, "missingjobid"),
            headers={"Authorization": f"Bearer {admin_token}"},
        )
        assert response.status_code == 404

    @pytest.mark.asyncio
    async def test_get_ai_detect_job_hides_other_users_on_same_carrier(
        self,
        client: AsyncClient,
        db: AsyncSession,
        admin_user: User,
        admin_token: str,
        overlay_ai_redis: FakeRedis,
    ) -> None:
        carrier = Client(
            name="CarrierSharedJob",
            usdot_number="9990016",
            driver_count=5,
            vehicle_count=5,
        )
        await carrier.save(db)
        await give_carrier_access(db, admin_user, carrier)

        job_id = "sharedcarrierjob"
        overlay_ai_redis.kv[JOB_KEY.format(job_id=job_id)] = json.dumps(
            {
                "job_id": job_id,
                "status": "succeeded",
                "user_id": admin_user.id,
                "client_id": carrier.id,
                "page_count": 1,
                "pages": [{"page_index": 0, "status": "done", "field_count": 1}],
                "result": None,
            }
        )

        other = User(
            email="overlay-ai-other@example.com",
            first_name="Other",
            last_name="User",
            role=SystemRoleEnum.user,
            is_active=True,
        )
        await other.save(db)
        await give_carrier_access(db, other, carrier)
        other_token = create_access_token(
            subject=other.id, expires_delta=timedelta(hours=1)
        )

        response = await client.get(
            _detect_url(carrier.id, job_id),
            headers={"Authorization": f"Bearer {other_token}"},
        )
        assert response.status_code == 404

        own = await client.get(
            _detect_url(carrier.id, job_id),
            headers={"Authorization": f"Bearer {admin_token}"},
        )
        assert own.status_code == 200

    @pytest.mark.asyncio
    async def test_get_ai_detect_job_hides_same_user_on_other_carrier(
        self,
        client: AsyncClient,
        db: AsyncSession,
        admin_user: User,
        admin_token: str,
        overlay_ai_redis: FakeRedis,
    ) -> None:
        carrier_a = Client(
            name="CarrierJobA",
            usdot_number="9990017",
            driver_count=5,
            vehicle_count=5,
        )
        carrier_b = Client(
            name="CarrierJobB",
            usdot_number="9990018",
            driver_count=5,
            vehicle_count=5,
        )
        await carrier_a.save(db)
        await carrier_b.save(db)
        await give_carrier_access(db, admin_user, carrier_a)
        await give_carrier_access(db, admin_user, carrier_b)

        job_id = "othercarrierjob"
        overlay_ai_redis.kv[JOB_KEY.format(job_id=job_id)] = json.dumps(
            {
                "job_id": job_id,
                "status": "succeeded",
                "user_id": admin_user.id,
                "client_id": carrier_a.id,
                "page_count": 1,
                "pages": [{"page_index": 0, "status": "done", "field_count": 1}],
                "result": None,
            }
        )

        response = await client.get(
            _detect_url(carrier_b.id, job_id),
            headers={"Authorization": f"Bearer {admin_token}"},
        )
        assert response.status_code == 404

        own = await client.get(
            _detect_url(carrier_a.id, job_id),
            headers={"Authorization": f"Bearer {admin_token}"},
        )
        assert own.status_code == 200

    @pytest.mark.asyncio
    async def test_get_overlay_ai_config_returns_page_limit(
        self,
        client: AsyncClient,
        db: AsyncSession,
        admin_user: User,
        admin_token: str,
    ) -> None:
        """GET overlay-ai-config exposes APP_MAX_AI_DETECT_PAGES to the editor."""
        carrier = Client(
            name="CarrierAiConfig",
            usdot_number="9990014",
            driver_count=5,
            vehicle_count=5,
        )
        await carrier.save(db)
        await give_carrier_access(db, admin_user, carrier)

        response = await client.get(
            f"/api/v1/carriers/{carrier.id}/esign/templates/overlay-ai-config",
            headers={"Authorization": f"Bearer {admin_token}"},
        )

        assert response.status_code == 200
        data = response.json()
        assert data["max_ai_detect_pages"] >= 1

    @pytest.mark.asyncio
    async def test_get_overlay_ai_config_exposes_engine(
        self,
        client: AsyncClient,
        db: AsyncSession,
        admin_user: User,
        admin_token: str,
    ) -> None:
        """The editor can see which detection engine the backend runs."""
        carrier = Client(
            name="CarrierAiConfigEngine",
            usdot_number="9990016",
            driver_count=5,
            vehicle_count=5,
        )
        await carrier.save(db)
        await give_carrier_access(db, admin_user, carrier)

        response = await client.get(
            f"/api/v1/carriers/{carrier.id}/esign/templates/overlay-ai-config",
            headers={"Authorization": f"Bearer {admin_token}"},
        )

        assert response.status_code == 200
        data = response.json()
        assert data["engine"] in ("claude", "extend_hybrid")

    @pytest.mark.asyncio
    async def test_hybrid_engine_keeps_the_endpoint_contract(
        self,
        client: AsyncClient,
        db: AsyncSession,
        admin_user: User,
        admin_token: str,
        monkeypatch,
    ) -> None:
        """Flipping APP_ESIGN_DETECT_ENGINE does not change the job contract."""
        from src.settings import get_settings

        settings = get_settings()
        monkeypatch.setattr(settings, "ESIGN_DETECT_ENGINE", "extend_hybrid", False)

        carrier = Client(
            name="CarrierHybrid",
            usdot_number="9990017",
            driver_count=5,
            vehicle_count=5,
        )
        await carrier.save(db)
        await give_carrier_access(db, admin_user, carrier)

        mock_s3 = MagicMock()
        mock_s3.download_file.return_value = b"%PDF-1.4 fake pdf content"

        hybrid_meta = {
            **_DETECT_META,
            "engine": "extend_hybrid",
            "extend_run_id": "sgr_test",
            "timed_out_pages": [],
            "skipped_pages": [],
        }

        with (
            patch(_PATCH_S3, return_value=mock_s3),
            patch(
                _PATCH_DETECT,
                new=AsyncMock(
                    return_value=(_SAMPLE_OVERLAY_CONFIG, 100, 50, hybrid_meta)
                ),
            ),
        ):
            response = await client.post(
                _detect_url(carrier.id),
                json={"s3_key": f"esign/{carrier.id}/templates/test.pdf"},
                headers={"Authorization": f"Bearer {admin_token}"},
            )
            assert response.status_code == 200
            queued = response.json()
            job = await _wait_for_job(client, carrier.id, queued["job_id"], admin_token)

        assert job["status"] == "succeeded"
        result = job["result"]
        # Identical shape to the Claude engine's result.
        assert result["overlay_config"] == _SAMPLE_OVERLAY_CONFIG
        assert result["detected_fields_count"] == 4
        assert result["pages_analyzed"] == 1
        assert result["engine"] == "extend_hybrid"
        assert result["timed_out_pages"] == []
        assert result["skipped_pages"] == []
