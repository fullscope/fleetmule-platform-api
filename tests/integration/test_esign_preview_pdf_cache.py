"""Integration tests for base-PDF caching on the eSign preview-pdf endpoints.

Covers:
- ``POST /api/v1/esign/preview-pdf`` (global/admin template-editor route)
- ``POST /api/v1/public/sign/{agreement_uuid}/{signer_token}/preview-pdf``
  (public signer route)

Both endpoints download a base PDF from S3 for ``pdf_overlay`` templates.
These tests assert that a second call with the same ``s3_key`` does not
call ``download_file`` on the S3 service again — the whole point of the
caching fix.
"""

from __future__ import annotations

from io import BytesIO
from unittest.mock import MagicMock, patch

import pytest
from fleetmule_core.models.carrier import Carrier as Client
from fleetmule_core.models.esign import (
    EsignAgreement,
    EsignSigner,
    EsignTemplate,
    RendererType,
)
from httpx import AsyncClient
from reportlab.lib.pagesizes import letter
from reportlab.pdfgen import canvas as rl_canvas

from src.services.esign_pdf_cache import get_esign_pdf_cache


@pytest.fixture(autouse=True)
async def _reset_esign_pdf_cache():
    """Isolate each test from cache state left over by other tests."""
    await get_esign_pdf_cache().clear()
    yield
    await get_esign_pdf_cache().clear()


def _make_base_pdf_bytes() -> bytes:
    buf = BytesIO()
    c = rl_canvas.Canvas(buf, pagesize=letter)
    c.showPage()
    c.save()
    return buf.getvalue()


def _mock_s3(base_pdf_bytes: bytes) -> MagicMock:
    s3 = MagicMock()
    s3.download_file.return_value = base_pdf_bytes
    return s3


_OVERLAY_CONFIG = {
    "fields": {
        "n1": {"page": 0, "x": 72, "y": 700, "font_size": 10},
    },
}


class TestGlobalPreviewPdfCachesBaseDownload:
    """POST /api/v1/esign/preview-pdf (admin template-editor route)."""

    @pytest.mark.asyncio
    async def test_second_call_same_s3_key_does_not_redownload(
        self, client: AsyncClient, admin_token: str
    ):
        base_pdf = _make_base_pdf_bytes()
        mock_s3 = _mock_s3(base_pdf)

        payload = {
            "template_name": "Preview",
            "content_html": "",
            "fields_definition": {"sections": [], "signer_roles": []},
            "renderer_type": RendererType.pdf_overlay.value,
            "overlay_config": _OVERLAY_CONFIG,
            "s3_key": "esign/templates/global/cache-test.pdf",
        }

        with patch(
            "fleetmule_core.integrations.s3.get_s3_service", return_value=mock_s3
        ):
            resp1 = await client.post(
                "/api/v1/esign/preview-pdf",
                json=payload,
                headers={"Authorization": f"Bearer {admin_token}"},
            )
            resp2 = await client.post(
                "/api/v1/esign/preview-pdf",
                json=payload,
                headers={"Authorization": f"Bearer {admin_token}"},
            )

        assert resp1.status_code == 200, resp1.text
        assert resp2.status_code == 200, resp2.text
        assert resp1.headers["content-type"] == "application/pdf"
        assert len(resp1.content) > 0
        assert len(resp2.content) > 0
        mock_s3.download_file.assert_called_once_with(
            "esign/templates/global/cache-test.pdf"
        )

    @pytest.mark.asyncio
    async def test_different_s3_keys_each_download_once(
        self, client: AsyncClient, admin_token: str
    ):
        base_pdf = _make_base_pdf_bytes()
        mock_s3 = _mock_s3(base_pdf)

        def _payload(s3_key: str) -> dict:
            return {
                "template_name": "Preview",
                "content_html": "",
                "fields_definition": {"sections": [], "signer_roles": []},
                "renderer_type": RendererType.pdf_overlay.value,
                "overlay_config": _OVERLAY_CONFIG,
                "s3_key": s3_key,
            }

        with patch(
            "fleetmule_core.integrations.s3.get_s3_service", return_value=mock_s3
        ):
            resp_a = await client.post(
                "/api/v1/esign/preview-pdf",
                json=_payload("esign/templates/global/key-a.pdf"),
                headers={"Authorization": f"Bearer {admin_token}"},
            )
            resp_b = await client.post(
                "/api/v1/esign/preview-pdf",
                json=_payload("esign/templates/global/key-b.pdf"),
                headers={"Authorization": f"Bearer {admin_token}"},
            )

        assert resp_a.status_code == 200
        assert resp_b.status_code == 200
        assert mock_s3.download_file.call_count == 2

    @pytest.mark.asyncio
    async def test_invalid_s3_key_prefix_rejected_before_cache_lookup(
        self, client: AsyncClient, admin_token: str
    ):
        """Prefix validation must still run — invalid keys never reach S3/cache."""
        base_pdf = _make_base_pdf_bytes()
        mock_s3 = _mock_s3(base_pdf)

        payload = {
            "template_name": "Preview",
            "content_html": "",
            "fields_definition": {"sections": [], "signer_roles": []},
            "renderer_type": RendererType.pdf_overlay.value,
            "overlay_config": _OVERLAY_CONFIG,
            "s3_key": "not-allowed/evil.pdf",
        }

        with patch(
            "fleetmule_core.integrations.s3.get_s3_service", return_value=mock_s3
        ):
            resp = await client.post(
                "/api/v1/esign/preview-pdf",
                json=payload,
                headers={"Authorization": f"Bearer {admin_token}"},
            )

        assert resp.status_code == 400
        mock_s3.download_file.assert_not_called()

    @pytest.mark.asyncio
    async def test_path_traversal_s3_key_rejected_before_cache_lookup(
        self, client: AsyncClient, admin_token: str
    ):
        base_pdf = _make_base_pdf_bytes()
        mock_s3 = _mock_s3(base_pdf)

        payload = {
            "template_name": "Preview",
            "content_html": "",
            "fields_definition": {"sections": [], "signer_roles": []},
            "renderer_type": RendererType.pdf_overlay.value,
            "overlay_config": _OVERLAY_CONFIG,
            "s3_key": "esign/templates/../../secrets.pdf",
        }

        with patch(
            "fleetmule_core.integrations.s3.get_s3_service", return_value=mock_s3
        ):
            resp = await client.post(
                "/api/v1/esign/preview-pdf",
                json=payload,
                headers={"Authorization": f"Bearer {admin_token}"},
            )

        assert resp.status_code == 400
        mock_s3.download_file.assert_not_called()

    @pytest.mark.asyncio
    async def test_missing_s3_key_still_returns_placeholder_pdf(
        self, client: AsyncClient, admin_token: str
    ):
        """No s3_key at all: falls back to placeholder PDF, no S3/cache involved."""
        mock_s3 = _mock_s3(_make_base_pdf_bytes())

        payload = {
            "template_name": "Preview",
            "content_html": "",
            "fields_definition": {"sections": [], "signer_roles": []},
            "renderer_type": RendererType.pdf_overlay.value,
            "overlay_config": _OVERLAY_CONFIG,
            "s3_key": None,
        }

        with patch(
            "fleetmule_core.integrations.s3.get_s3_service", return_value=mock_s3
        ):
            resp = await client.post(
                "/api/v1/esign/preview-pdf",
                json=payload,
                headers={"Authorization": f"Bearer {admin_token}"},
            )

        assert resp.status_code == 200, resp.text
        mock_s3.download_file.assert_not_called()


class TestPublicPreviewPdfCachesBaseDownload:
    """POST /api/v1/public/sign/{agreement_uuid}/{signer_token}/preview-pdf."""

    async def _create_overlay_agreement(self, db):
        test_carrier = Client(
            name="Preview Cache Test Co",
            usdot_number="9911002",
            driver_count=1,
            vehicle_count=1,
        )
        await test_carrier.save(db)

        template = EsignTemplate(
            client_id=test_carrier.id,
            name="Overlay Preview Cache Template",
            category="contract",
            s3_key="clients/preview-cache-test/base.pdf",
            renderer_type=RendererType.pdf_overlay,
            overlay_config=_OVERLAY_CONFIG,
            fields_definition={
                "sections": [],
                "signer_roles": [{"role": "driver", "order": 1}],
            },
        )
        await template.save(db)

        agreement = EsignAgreement(
            client_id=test_carrier.id,
            template_id=template.id,
            entity_type="driver",
            entity_id=1,
            status="pending",
        )
        await agreement.save(db)

        signer = EsignSigner(
            agreement_id=agreement.id,
            name="Preview Cache Signer",
            email="preview-cache-signer@example.com",
            status="pending",
            order=1,
        )
        await signer.save(db)
        return agreement, signer

    @pytest.mark.asyncio
    async def test_second_call_same_agreement_does_not_redownload(
        self, client: AsyncClient, db
    ):
        agreement, signer = await self._create_overlay_agreement(db)
        base_pdf = _make_base_pdf_bytes()
        mock_s3 = _mock_s3(base_pdf)

        url = f"/api/v1/public/sign/{agreement.uuid}/{signer.token}/preview-pdf"

        with patch(
            "fleetmule_core.integrations.s3.get_s3_service", return_value=mock_s3
        ):
            resp1 = await client.post(url, json={"field_values": {}})
            resp2 = await client.post(url, json={"field_values": {}})

        assert resp1.status_code == 200, resp1.text
        assert resp2.status_code == 200, resp2.text
        assert resp1.headers["content-type"] == "application/pdf"
        mock_s3.download_file.assert_called_once_with(
            "clients/preview-cache-test/base.pdf"
        )

    @pytest.mark.asyncio
    async def test_two_signers_same_template_share_cached_base_pdf(
        self, client: AsyncClient, db
    ):
        """Two different agreements sharing the same template s3_key hit the cache."""
        agreement1, signer1 = await self._create_overlay_agreement(db)

        # Second agreement re-using the same template (and thus s3_key).
        template = await EsignTemplate.find(db, agreement1.template_id)
        agreement2 = EsignAgreement(
            client_id=template.client_id,
            template_id=template.id,
            entity_type="driver",
            entity_id=2,
            status="pending",
        )
        await agreement2.save(db)
        signer2 = EsignSigner(
            agreement_id=agreement2.id,
            name="Second Signer",
            email="second-signer@example.com",
            status="pending",
            order=1,
        )
        await signer2.save(db)

        mock_s3 = _mock_s3(_make_base_pdf_bytes())

        with patch(
            "fleetmule_core.integrations.s3.get_s3_service", return_value=mock_s3
        ):
            resp1 = await client.post(
                f"/api/v1/public/sign/{agreement1.uuid}/{signer1.token}/preview-pdf",
                json={"field_values": {}},
            )
            resp2 = await client.post(
                f"/api/v1/public/sign/{agreement2.uuid}/{signer2.token}/preview-pdf",
                json={"field_values": {}},
            )

        assert resp1.status_code == 200, resp1.text
        assert resp2.status_code == 200, resp2.text
        mock_s3.download_file.assert_called_once_with(
            "clients/preview-cache-test/base.pdf"
        )
