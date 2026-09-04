"""Integration tests for template PDF page insert/delete RBAC and tenant scope.

POST /api/v1/carriers/{client_id}/esign/templates/pdf-pages
POST /api/v1/esign/global-templates/pdf-pages
"""

from io import BytesIO
from unittest.mock import MagicMock, patch

import pytest
from fleetmule_core.models.carrier import Carrier as Client
from fleetmule_core.models.carrier import UserClientMembership
from fleetmule_core.models.user import User
from fleetmule_core.rbac.carrier_role_service import assign_carrier_role
from httpx import AsyncClient
from reportlab.lib.pagesizes import letter
from reportlab.pdfgen import canvas as rl_canvas
from sqlalchemy.ext.asyncio import AsyncSession

_GET_S3_SERVICE = "fleetmule_core.integrations.s3.get_s3_service"


def _labeled_pdf(labels: list[str]) -> bytes:
    buf = BytesIO()
    c = rl_canvas.Canvas(buf, pagesize=letter)
    for label in labels:
        c.setFont("Helvetica", 18)
        c.drawString(72, 720, label)
        c.showPage()
    c.save()
    return buf.getvalue()


def _mock_s3(pdf_bytes: bytes) -> MagicMock:
    svc = MagicMock()
    svc.download_file = MagicMock(return_value=pdf_bytes)
    svc.upload_file = MagicMock(return_value=True)
    svc.get_presigned_download_url = MagicMock(
        return_value="https://example.com/updated.pdf"
    )
    return svc


class TestMutateTemplatePdfPagesRbac:
    @pytest.mark.asyncio
    async def test_viewer_is_denied(
        self,
        client: AsyncClient,
        db: AsyncSession,
        super_admin_user: User,
        test_user: User,
        test_token: str,
    ) -> None:
        carrier = Client(
            name="PdfPages Viewer Co",
            usdot_number="PPVIEW01",
            driver_count=1,
            vehicle_count=1,
        )
        await carrier.save(db)
        await UserClientMembership(
            user_id=test_user.id,
            client_id=carrier.id,
            access_scope="full",
        ).save(db)
        await assign_carrier_role(db, test_user, carrier.id, "viewer", super_admin_user)

        response = await client.post(
            f"/api/v1/carriers/{carrier.id}/esign/templates/pdf-pages",
            json={
                "s3_key": f"esign/attachments/{carrier.id}/abc/form.pdf",
                "action": "insert",
                "page_index": 0,
            },
            headers={"Authorization": f"Bearer {test_token}"},
        )

        assert response.status_code == 403

    @pytest.mark.asyncio
    async def test_carrier_admin_is_allowed(
        self,
        client: AsyncClient,
        db: AsyncSession,
        super_admin_user: User,
        test_user: User,
        test_token: str,
    ) -> None:
        carrier = Client(
            name="PdfPages Admin Co",
            usdot_number="PPADMIN1",
            driver_count=1,
            vehicle_count=1,
        )
        await carrier.save(db)
        await UserClientMembership(
            user_id=test_user.id,
            client_id=carrier.id,
            access_scope="full",
        ).save(db)
        await assign_carrier_role(
            db, test_user, carrier.id, "carrier_admin", super_admin_user
        )
        mock_s3 = _mock_s3(_labeled_pdf(["A", "B"]))

        with patch(_GET_S3_SERVICE, return_value=mock_s3):
            response = await client.post(
                f"/api/v1/carriers/{carrier.id}/esign/templates/pdf-pages",
                json={
                    "s3_key": f"esign/attachments/{carrier.id}/abc/form.pdf",
                    "action": "insert",
                    "page_index": 0,
                },
                headers={"Authorization": f"Bearer {test_token}"},
            )

        assert response.status_code == 200, response.text
        assert response.json()["page_count"] == 3


class TestMutateGlobalTemplatePdfPagesScope:
    @pytest.mark.asyncio
    async def test_rejects_other_carrier_document_key(
        self,
        client: AsyncClient,
        admin_token: str,
    ) -> None:
        mock_s3 = _mock_s3(_labeled_pdf(["A", "B"]))

        with patch(_GET_S3_SERVICE, return_value=mock_s3):
            response = await client.post(
                "/api/v1/esign/global-templates/pdf-pages",
                json={
                    "s3_key": "clients/9999/driver/1/medical_certificate/secret.pdf",
                    "action": "insert",
                    "page_index": 0,
                },
                headers={"Authorization": f"Bearer {admin_token}"},
            )

        assert response.status_code == 403
        mock_s3.download_file.assert_not_called()
