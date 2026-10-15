"""Unit tests for POST /carriers/{client_id}/esign/templates/pdf-pages."""

from __future__ import annotations

import asyncio
import time
from io import BytesIO
from unittest.mock import AsyncMock, MagicMock, patch

from fastapi import FastAPI
from fastapi.testclient import TestClient
from fleetmule_core.models.carrier import Carrier as Client
from fleetmule_core.models.user import SystemRoleEnum, User
from pypdf import PdfReader
from reportlab.lib.pagesizes import letter
from reportlab.pdfgen import canvas as rl_canvas

from src.api.deps import get_client, get_current_active_user
from src.api.v1.endpoints.esign import global_router as esign_global_router
from src.api.v1.endpoints.esign import pages_router as esign_pages_router
from src.api.v1.endpoints.esign import router as esign_router

_GET_S3_SERVICE = "fleetmule_core.integrations.s3.get_s3_service"
_CARRIER_FIND = "fleetmule_core.models.carrier.Carrier.find"
_HAS_CARRIER_PERMISSION = "src.deps.rbac.has_carrier_permission"
_HAS_SYSTEM_PERMISSION = "src.deps.rbac.has_system_permission"


def _labeled_pdf(labels: list[str]) -> bytes:
    buf = BytesIO()
    c = rl_canvas.Canvas(buf, pagesize=letter)
    for label in labels:
        c.setFont("Helvetica", 18)
        c.drawString(72, 720, label)
        c.showPage()
    c.save()
    return buf.getvalue()


def _page_count(pdf_bytes: bytes) -> int:
    return len(PdfReader(BytesIO(pdf_bytes)).pages)


def _make_mock_user(user_id: int = 1) -> MagicMock:
    user = MagicMock(spec=User)
    user.id = user_id
    user.is_active = True
    return user


def _make_mock_carrier(carrier_id: int = 42) -> MagicMock:
    carrier = MagicMock(spec=Client)
    carrier.id = carrier_id
    return carrier


def _make_mock_s3_service(pdf_bytes: bytes | None) -> MagicMock:
    svc = MagicMock()
    svc.download_file = MagicMock(return_value=pdf_bytes)
    svc.upload_file = MagicMock(return_value=True)
    svc.get_presigned_download_url = MagicMock(
        return_value="https://example.com/updated.pdf"
    )
    return svc


def _build_app(carrier: MagicMock | None = None) -> FastAPI:
    if carrier is None:
        carrier = _make_mock_carrier()
    user = _make_mock_user()
    app = FastAPI()
    app.include_router(esign_router, prefix="/carriers/{client_id}/esign")
    app.include_router(esign_pages_router, prefix="/carriers/{client_id}/esign")

    async def _override_current_user():
        return user

    async def _override_get_client():
        return carrier

    async def _override_get_db():
        yield AsyncMock()

    from fleetmule_core.db.session import get_db as core_get_db

    app.dependency_overrides[get_current_active_user] = _override_current_user
    app.dependency_overrides[get_client] = _override_get_client
    app.dependency_overrides[core_get_db] = _override_get_db
    return app


def _rbac_patches(carrier: MagicMock):
    async def _find(_db, _id):
        return carrier

    async def _has_permission(*_args, **_kwargs):
        return True

    return (
        patch(_CARRIER_FIND, new=_find),
        patch(_HAS_CARRIER_PERMISSION, new=_has_permission),
    )


def _build_global_app() -> FastAPI:
    # Global-template writes are platform admins' alone.
    user = _make_mock_user()
    user.role = SystemRoleEnum.admin
    app = FastAPI()
    app.include_router(esign_global_router, prefix="/esign")

    async def _override_current_user():
        return user

    async def _override_get_db():
        yield AsyncMock()

    from fleetmule_core.db.session import get_db as core_get_db

    app.dependency_overrides[get_current_active_user] = _override_current_user
    app.dependency_overrides[core_get_db] = _override_get_db
    return app


def _system_perm_patch():
    async def _has_permission(*_args, **_kwargs):
        return True

    return patch(_HAS_SYSTEM_PERMISSION, new=_has_permission)


def _post(http: TestClient, payload: dict):
    return http.post("/carriers/42/esign/templates/pdf-pages", json=payload)


class TestMutateTemplatePdfPages:
    def test_insert_uploads_pdf_with_extra_page(self):
        carrier = _make_mock_carrier(42)
        app = _build_app(carrier)
        http = TestClient(app, raise_server_exceptions=False)
        original = _labeled_pdf(["A", "B"])
        mock_s3 = _make_mock_s3_service(original)
        find_patch, perm_patch = _rbac_patches(carrier)

        with find_patch, perm_patch, patch(_GET_S3_SERVICE, return_value=mock_s3):
            resp = _post(
                http,
                {
                    "s3_key": "esign/attachments/42/abc/form.pdf",
                    "action": "insert",
                    "page_index": 0,
                },
            )

        assert resp.status_code == 200
        data = resp.json()
        assert data["page_count"] == 3
        assert data["url"] == "https://example.com/updated.pdf"
        assert data["s3_key"].startswith("esign/attachments/42/")
        uploaded = mock_s3.upload_file.call_args.kwargs["file_content"]
        assert _page_count(uploaded) == 3

    def test_delete_uploads_pdf_with_page_removed(self):
        carrier = _make_mock_carrier(42)
        app = _build_app(carrier)
        http = TestClient(app, raise_server_exceptions=False)
        original = _labeled_pdf(["A", "B", "C"])
        mock_s3 = _make_mock_s3_service(original)
        find_patch, perm_patch = _rbac_patches(carrier)

        with find_patch, perm_patch, patch(_GET_S3_SERVICE, return_value=mock_s3):
            resp = _post(
                http,
                {
                    "s3_key": "esign/attachments/42/abc/form.pdf",
                    "action": "delete",
                    "page_index": 1,
                },
            )

        assert resp.status_code == 200
        assert resp.json()["page_count"] == 2
        uploaded = mock_s3.upload_file.call_args.kwargs["file_content"]
        texts = [
            (page.extract_text() or "").strip()
            for page in PdfReader(BytesIO(uploaded)).pages
        ]
        assert any("A" in t for t in texts)
        assert any("C" in t for t in texts)
        assert all("B" not in t for t in texts)

    def test_rejects_deleting_last_page(self):
        carrier = _make_mock_carrier(42)
        app = _build_app(carrier)
        http = TestClient(app, raise_server_exceptions=False)
        mock_s3 = _make_mock_s3_service(_labeled_pdf(["A"]))
        find_patch, perm_patch = _rbac_patches(carrier)

        with find_patch, perm_patch, patch(_GET_S3_SERVICE, return_value=mock_s3):
            resp = _post(
                http,
                {
                    "s3_key": "esign/attachments/42/abc/form.pdf",
                    "action": "delete",
                    "page_index": 0,
                },
            )

        assert resp.status_code == 400
        assert "last remaining page" in resp.json()["detail"]
        mock_s3.upload_file.assert_not_called()

    def test_rejects_cross_tenant_s3_key(self):
        carrier = _make_mock_carrier(42)
        app = _build_app(carrier)
        http = TestClient(app, raise_server_exceptions=False)
        mock_s3 = _make_mock_s3_service(_labeled_pdf(["A", "B"]))
        find_patch, perm_patch = _rbac_patches(carrier)

        with find_patch, perm_patch, patch(_GET_S3_SERVICE, return_value=mock_s3):
            resp = _post(
                http,
                {
                    "s3_key": "esign/attachments/99/abc/form.pdf",
                    "action": "insert",
                    "page_index": 0,
                },
            )

        assert resp.status_code == 403
        mock_s3.download_file.assert_not_called()

    def test_rejects_invalid_action(self):
        carrier = _make_mock_carrier(42)
        app = _build_app(carrier)
        http = TestClient(app, raise_server_exceptions=False)
        find_patch, perm_patch = _rbac_patches(carrier)

        with find_patch, perm_patch:
            resp = _post(
                http,
                {
                    "s3_key": "esign/attachments/42/abc/form.pdf",
                    "action": "rotate",
                    "page_index": 0,
                },
            )

        assert resp.status_code == 422

    def test_missing_pdf_returns_404(self):
        carrier = _make_mock_carrier(42)
        app = _build_app(carrier)
        http = TestClient(app, raise_server_exceptions=False)
        mock_s3 = _make_mock_s3_service(None)
        find_patch, perm_patch = _rbac_patches(carrier)

        with find_patch, perm_patch, patch(_GET_S3_SERVICE, return_value=mock_s3):
            resp = _post(
                http,
                {
                    "s3_key": "esign/attachments/42/abc/form.pdf",
                    "action": "insert",
                    "page_index": 0,
                },
            )

        assert resp.status_code == 404

    def test_rejects_pdf_over_size_limit(self):
        carrier = _make_mock_carrier(42)
        app = _build_app(carrier)
        http = TestClient(app, raise_server_exceptions=False)
        mock_s3 = _make_mock_s3_service(_labeled_pdf(["A"]))
        find_patch, perm_patch = _rbac_patches(carrier)

        with (
            find_patch,
            perm_patch,
            patch(_GET_S3_SERVICE, return_value=mock_s3),
            patch("src.api.v1.endpoints.esign._MAX_MUTATE_PDF_BYTES", 10),
        ):
            resp = _post(
                http,
                {
                    "s3_key": "esign/attachments/42/abc/form.pdf",
                    "action": "insert",
                    "page_index": 0,
                },
            )

        assert resp.status_code == 413
        mock_s3.upload_file.assert_not_called()

    def test_rewrite_is_offloaded_to_a_worker_thread(self):
        """S3 + pypdf must not run on the event loop (asyncio.to_thread)."""
        from src.api.v1.endpoints.esign import _mutate_template_pdf_sync

        carrier = _make_mock_carrier(42)
        app = _build_app(carrier)
        http = TestClient(app, raise_server_exceptions=False)
        mock_s3 = _make_mock_s3_service(_labeled_pdf(["A", "B"]))
        find_patch, perm_patch = _rbac_patches(carrier)
        to_thread_targets: list[object] = []
        real_to_thread = asyncio.to_thread

        async def _spy_to_thread(fn, *args, **kwargs):
            to_thread_targets.append(fn)
            return await real_to_thread(fn, *args, **kwargs)

        with (
            find_patch,
            perm_patch,
            patch(_GET_S3_SERVICE, return_value=mock_s3),
            patch("src.api.v1.endpoints.esign.asyncio.to_thread", _spy_to_thread),
        ):
            resp = _post(
                http,
                {
                    "s3_key": "esign/attachments/42/abc/form.pdf",
                    "action": "insert",
                    "page_index": 0,
                },
            )

        assert resp.status_code == 200
        assert to_thread_targets == [_mutate_template_pdf_sync]

    async def test_event_loop_stays_responsive_during_rewrite(self):
        """Slow S3/pypdf work must overlap with other async tasks on the loop.

        ``time.sleep`` inside download_file holds a worker thread. If the
        rewrite ran on the event loop, a concurrent 50ms sleep would queue
        behind 250ms and wall time would jump from ~250ms to ~300ms+.
        """
        from src.api.v1.endpoints.esign import _mutate_template_pdf_pages
        from src.schemas.esign import TemplatePdfPagesRequest

        pdf_bytes = _labeled_pdf(["A", "B"])
        mock_s3 = _make_mock_s3_service(pdf_bytes)

        def slow_download(_key: str) -> bytes:
            time.sleep(0.25)
            return pdf_bytes

        mock_s3.download_file = MagicMock(side_effect=slow_download)
        request = TemplatePdfPagesRequest(
            s3_key="esign/attachments/42/abc/form.pdf",
            action="insert",
            page_index=0,
        )

        with patch(_GET_S3_SERVICE, return_value=mock_s3):
            start = time.monotonic()
            result, _ = await asyncio.gather(
                _mutate_template_pdf_pages(
                    request,
                    new_s3_prefix="esign/attachments/42",
                    tenant_prefixes=("esign/attachments/42/",),
                ),
                asyncio.sleep(0.05),
            )
            elapsed = time.monotonic() - start

        assert result.page_count == 3
        assert elapsed < 0.28, (
            f"event loop was blocked during PDF rewrite (elapsed={elapsed:.3f}s)"
        )

    def test_rejects_same_tenant_clients_prefix(self):
        """This endpoint is not a generic documents-read bypass."""
        carrier = _make_mock_carrier(42)
        app = _build_app(carrier)
        http = TestClient(app, raise_server_exceptions=False)
        mock_s3 = _make_mock_s3_service(_labeled_pdf(["A"]))
        find_patch, perm_patch = _rbac_patches(carrier)

        with find_patch, perm_patch, patch(_GET_S3_SERVICE, return_value=mock_s3):
            resp = _post(
                http,
                {
                    "s3_key": "clients/42/driver/1/medical_certificate/secret.pdf",
                    "action": "insert",
                    "page_index": 0,
                },
            )

        assert resp.status_code == 403
        mock_s3.download_file.assert_not_called()

    def test_rejects_negative_page_index(self):
        carrier = _make_mock_carrier(42)
        app = _build_app(carrier)
        http = TestClient(app, raise_server_exceptions=False)
        find_patch, perm_patch = _rbac_patches(carrier)

        with find_patch, perm_patch:
            resp = _post(
                http,
                {
                    "s3_key": "esign/attachments/42/abc/form.pdf",
                    "action": "insert",
                    "page_index": -1,
                },
            )

        assert resp.status_code == 422

    async def test_timeout_does_not_upload_an_orphan(self):
        from src.api.v1.endpoints.esign import _mutate_template_pdf_pages
        from src.schemas.esign import TemplatePdfPagesRequest

        pdf_bytes = _labeled_pdf(["A"])
        mock_s3 = _make_mock_s3_service(pdf_bytes)

        def slow_download(_key: str) -> bytes:
            time.sleep(0.25)
            return pdf_bytes

        mock_s3.download_file = MagicMock(side_effect=slow_download)
        request = TemplatePdfPagesRequest(
            s3_key="esign/attachments/42/abc/form.pdf",
            action="insert",
            page_index=0,
        )

        with (
            patch(_GET_S3_SERVICE, return_value=mock_s3),
            patch("src.api.v1.endpoints.esign._PDF_PAGE_MUTATE_TIMEOUT_SECONDS", 0.05),
        ):
            from fastapi import HTTPException

            try:
                await _mutate_template_pdf_pages(
                    request,
                    new_s3_prefix="esign/attachments/42",
                    tenant_prefixes=("esign/attachments/42/",),
                )
                raise AssertionError("expected timeout")
            except HTTPException as exc:
                assert exc.status_code == 504
            await asyncio.sleep(0.35)

        mock_s3.upload_file.assert_not_called()


class TestMutateGlobalTemplatePdfPages:
    def test_rejects_carrier_document_key(self):
        app = _build_global_app()
        http = TestClient(app, raise_server_exceptions=False)
        mock_s3 = _make_mock_s3_service(_labeled_pdf(["A", "B"]))

        with (
            _system_perm_patch(),
            patch(_GET_S3_SERVICE, return_value=mock_s3),
        ):
            resp = http.post(
                "/esign/global-templates/pdf-pages",
                json={
                    "s3_key": "clients/9999/driver/1/medical_certificate/secret.pdf",
                    "action": "insert",
                    "page_index": 0,
                },
            )

        assert resp.status_code == 403
        mock_s3.download_file.assert_not_called()

    def test_insert_accepts_global_template_key(self):
        app = _build_global_app()
        http = TestClient(app, raise_server_exceptions=False)
        mock_s3 = _make_mock_s3_service(_labeled_pdf(["A", "B"]))

        with (
            _system_perm_patch(),
            patch(_GET_S3_SERVICE, return_value=mock_s3),
        ):
            resp = http.post(
                "/esign/global-templates/pdf-pages",
                json={
                    "s3_key": "esign/templates/global/abc/form.pdf",
                    "action": "insert",
                    "page_index": 0,
                },
            )

        assert resp.status_code == 200
        data = resp.json()
        assert data["page_count"] == 3
        assert data["s3_key"].startswith("esign/templates/global/")
