"""Unit tests for the esign attachment upload endpoint.

Tests POST /carriers/{client_id}/esign/attachments/upload

Uses a minimal FastAPI app with all dependencies overridden — no real DB,
no real S3, no real auth.  The endpoint logic (size check, MIME type check,
S3 upload, response shape) is exercised by mocking the two external
collaborators: get_s3_service (from fleetmule_core) and sanitize_filename.

Dependency override strategy
------------------------------
The endpoint has three dependency layers:

1. ``CurrentUser`` / ``get_current_active_user`` — overridden directly via
   ``app.dependency_overrides``.
2. ``ClientDep`` / ``get_client`` — overridden directly via
   ``app.dependency_overrides``.
3. ``require_carrier_permission("esign.manage")`` — this is a *closure*
   returned by a factory at router-registration time, so it cannot be keyed in
   ``dependency_overrides``.  Instead we patch two callables that the closure
   ultimately calls:

   - ``fleetmule_core.models.carrier.Carrier.find`` → returns our mock carrier
     so the 404 guard inside the permission dep passes.
   - ``fleetmule_core.rbac.carrier_role_service.has_carrier_permission`` →
     returns ``True`` so the 403 gate is bypassed.

This lets all tests run without a live database or RBAC store.
"""

from __future__ import annotations

import io
from unittest.mock import AsyncMock, MagicMock, patch

import pytest
from fastapi import FastAPI
from fastapi.testclient import TestClient
from fleetmule_core.models.carrier import Carrier as Client
from fleetmule_core.models.user import User

from src.api.deps import get_client, get_current_active_user
from src.api.v1.endpoints.esign import router as esign_router

# ---------------------------------------------------------------------------
# Patch targets
# ---------------------------------------------------------------------------

# get_s3_service is imported lazily inside upload_esign_attachment:
#   from fleetmule_core.integrations.s3 import get_s3_service
# Patch at the canonical location in fleetmule_core.
_GET_S3_SERVICE = "fleetmule_core.integrations.s3.get_s3_service"

# sanitize_filename is imported at the top of the esign module.
_SANITIZE_FILENAME = "src.api.v1.endpoints.esign.sanitize_filename"

# Carrier.find is called by require_carrier_permission to verify the carrier
# exists (404 guard).  Patch it so it returns our mock without a real DB.
_CARRIER_FIND = "fleetmule_core.models.carrier.Carrier.find"

# has_carrier_permission is imported at the top of src.deps.rbac, so we must
# patch the *local binding* there — not the canonical module — to affect calls
# made via require_carrier_permission.
_HAS_CARRIER_PERMISSION = "src.deps.rbac.has_carrier_permission"

# get_db is used by all the permission/auth dependency sub-deps.  We need it
# to yield something DB-like so the dep chain doesn't crash.
_GET_DB = "fleetmule_core.db.session.get_db"

# ---------------------------------------------------------------------------
# Test constants — file type signatures
# ---------------------------------------------------------------------------

_PDF_MAGIC = b"%PDF-1.4 fake pdf content"
_PNG_MAGIC = b"\x89PNG\r\n\x1a\n fake png content"
_JPEG_MAGIC = b"\xff\xd8\xff\xe0 fake jpeg content"
_DOCX_MAGIC = b"PK\x03\x04 fake docx content"  # ZIP-based (DOCX/XLSX)
_UNKNOWN_MAGIC = b"\x00\x01\x02\x03 unknown bytes"


# ---------------------------------------------------------------------------
# Helpers
# ---------------------------------------------------------------------------


def _make_mock_user(user_id: int = 1) -> MagicMock:
    user = MagicMock(spec=User)
    user.id = user_id
    user.is_active = True
    return user


def _make_mock_carrier(carrier_id: int = 42) -> MagicMock:
    carrier = MagicMock(spec=Client)
    carrier.id = carrier_id
    return carrier


def _make_mock_s3_service(upload_result: bool = True) -> MagicMock:
    svc = MagicMock()
    svc.upload_file = MagicMock(return_value=upload_result)
    return svc


def _make_mock_db() -> AsyncMock:
    """Return an AsyncMock that looks enough like AsyncSession for dep resolution."""
    return AsyncMock()


def _build_app(
    user: MagicMock | None = None,
    carrier: MagicMock | None = None,
) -> FastAPI:
    """Build a minimal FastAPI app mounting only the esign router.

    Dependency overrides:
    - ``get_current_active_user`` → fixed mock user (bypasses JWT auth)
    - ``get_client`` → fixed mock carrier (bypasses DB lookup)
    - ``get_db`` → AsyncMock (satisfies DB-dependent sub-deps)

    The ``require_carrier_permission`` closure itself is bypassed via patches
    on ``Carrier.find`` (returns mock carrier) and ``has_carrier_permission``
    (returns True) — see module docstring for rationale.
    """
    if user is None:
        user = _make_mock_user()
    if carrier is None:
        carrier = _make_mock_carrier()

    app = FastAPI()
    # Use the parametric prefix (same as production) so carrier_id / client_id
    # is captured as a path param — required by require_carrier_permission.
    app.include_router(esign_router, prefix="/carriers/{client_id}/esign")

    async def _override_current_user():
        return user

    async def _override_get_client():
        return carrier

    async def _override_get_db():
        yield _make_mock_db()

    from fleetmule_core.db.session import get_db as core_get_db

    app.dependency_overrides[get_current_active_user] = _override_current_user
    app.dependency_overrides[get_client] = _override_get_client
    app.dependency_overrides[core_get_db] = _override_get_db

    return app


def _make_upload_file(
    content: bytes,
    filename: str = "document.pdf",
    content_type: str = "application/pdf",
) -> dict:
    """Build a files dict for multipart upload via TestClient."""
    return {"file": (filename, io.BytesIO(content), content_type)}


def _all_rbac_patches(carrier: MagicMock | None = None):
    """Return a context-manager stack that bypasses the RBAC permission check.

    Patches:
    - ``Carrier.find`` → coroutine returning *carrier* (satisfies 404 guard).
      ``Carrier.find`` is an inherited classmethod called as
      ``await Carrier.find(db, id)``; when patched, the replacement is called
      with ``(db, id)`` — the class is NOT passed as the first argument.
    - ``has_carrier_permission`` → coroutine returning True (satisfies 403 guard)
    """
    if carrier is None:
        carrier = _make_mock_carrier()

    async def _find(_db, _id):
        return carrier

    async def _has_permission(*_args, **_kwargs):
        return True

    return (
        patch(_CARRIER_FIND, new=_find),
        patch(_HAS_CARRIER_PERMISSION, new=_has_permission),
    )


# ===========================================================================
# TestUploadEsignAttachment
# ===========================================================================


class TestUploadEsignAttachment:
    """Tests for POST /carriers/{client_id}/esign/attachments/upload."""

    # -----------------------------------------------------------------------
    # Successful PDF upload
    # -----------------------------------------------------------------------

    def test_upload_pdf_returns_201_with_correct_response_shape(self):
        """Successful PDF upload returns 201 and the expected response keys."""
        carrier = _make_mock_carrier(carrier_id=42)
        app = _build_app(carrier=carrier)
        http = TestClient(app, raise_server_exceptions=False)
        mock_s3 = _make_mock_s3_service(upload_result=True)

        find_patch, perm_patch = _all_rbac_patches(carrier)
        with (
            find_patch,
            perm_patch,
            patch(_GET_S3_SERVICE, return_value=mock_s3),
            patch(_SANITIZE_FILENAME, return_value="document.pdf"),
        ):
            resp = http.post(
                "/carriers/42/esign/attachments/upload",
                files=_make_upload_file(_PDF_MAGIC, "document.pdf", "application/pdf"),
            )

        assert resp.status_code == 201
        data = resp.json()
        assert "s3_key" in data
        assert data["filename"] == "document.pdf"
        assert data["content_type"] == "application/pdf"
        assert data["size_bytes"] == len(_PDF_MAGIC)

    # -----------------------------------------------------------------------
    # Valid PNG magic bytes
    # -----------------------------------------------------------------------

    def test_upload_png_returns_201(self):
        """Valid PNG upload (image/png content-type) succeeds with 201."""
        app = _build_app()
        http = TestClient(app, raise_server_exceptions=False)
        mock_s3 = _make_mock_s3_service(upload_result=True)

        find_patch, perm_patch = _all_rbac_patches()
        with (
            find_patch,
            perm_patch,
            patch(_GET_S3_SERVICE, return_value=mock_s3),
            patch(_SANITIZE_FILENAME, return_value="image.png"),
        ):
            resp = http.post(
                "/carriers/42/esign/attachments/upload",
                files=_make_upload_file(_PNG_MAGIC, "image.png", "image/png"),
            )

        assert resp.status_code == 201
        assert resp.json()["content_type"] == "image/png"

    # -----------------------------------------------------------------------
    # Valid JPEG magic bytes
    # -----------------------------------------------------------------------

    def test_upload_jpeg_returns_201(self):
        """Valid JPEG upload (image/jpeg content-type) succeeds with 201."""
        app = _build_app()
        http = TestClient(app, raise_server_exceptions=False)
        mock_s3 = _make_mock_s3_service(upload_result=True)

        find_patch, perm_patch = _all_rbac_patches()
        with (
            find_patch,
            perm_patch,
            patch(_GET_S3_SERVICE, return_value=mock_s3),
            patch(_SANITIZE_FILENAME, return_value="photo.jpg"),
        ):
            resp = http.post(
                "/carriers/42/esign/attachments/upload",
                files=_make_upload_file(_JPEG_MAGIC, "photo.jpg", "image/jpeg"),
            )

        assert resp.status_code == 201
        assert resp.json()["content_type"] == "image/jpeg"

    # -----------------------------------------------------------------------
    # Valid DOCX magic bytes (PK prefix)
    # -----------------------------------------------------------------------

    def test_upload_docx_returns_201(self):
        """Valid DOCX upload succeeds with 201."""
        app = _build_app()
        http = TestClient(app, raise_server_exceptions=False)
        mock_s3 = _make_mock_s3_service(upload_result=True)
        docx_ct = (
            "application/vnd.openxmlformats-officedocument.wordprocessingml.document"
        )

        find_patch, perm_patch = _all_rbac_patches()
        with (
            find_patch,
            perm_patch,
            patch(_GET_S3_SERVICE, return_value=mock_s3),
            patch(_SANITIZE_FILENAME, return_value="contract.docx"),
        ):
            resp = http.post(
                "/carriers/42/esign/attachments/upload",
                files=_make_upload_file(_DOCX_MAGIC, "contract.docx", docx_ct),
            )

        assert resp.status_code == 201
        assert resp.json()["content_type"] == docx_ct

    # -----------------------------------------------------------------------
    # S3 key structure
    # -----------------------------------------------------------------------

    def test_s3_key_contains_client_id_and_sanitized_filename(self):
        """The s3_key embeds the carrier id and the sanitized filename."""
        carrier = _make_mock_carrier(carrier_id=42)
        app = _build_app(carrier=carrier)
        http = TestClient(app, raise_server_exceptions=False)
        mock_s3 = _make_mock_s3_service(upload_result=True)

        find_patch, perm_patch = _all_rbac_patches(carrier)
        with (
            find_patch,
            perm_patch,
            patch(_GET_S3_SERVICE, return_value=mock_s3),
            patch(_SANITIZE_FILENAME, return_value="safe_name.pdf"),
        ):
            resp = http.post(
                "/carriers/42/esign/attachments/upload",
                files=_make_upload_file(_PDF_MAGIC, "my file.pdf", "application/pdf"),
            )

        assert resp.status_code == 201
        s3_key = resp.json()["s3_key"]
        assert s3_key.startswith("esign/attachments/42/")
        assert s3_key.endswith("/safe_name.pdf")

    # -----------------------------------------------------------------------
    # S3 upload_file called with correct arguments
    # -----------------------------------------------------------------------

    def test_upload_calls_s3_upload_file_with_correct_args(self):
        """S3 upload_file is invoked with file content, object_name, and content_type."""
        app = _build_app()
        http = TestClient(app, raise_server_exceptions=False)
        mock_s3 = _make_mock_s3_service(upload_result=True)

        find_patch, perm_patch = _all_rbac_patches()
        with (
            find_patch,
            perm_patch,
            patch(_GET_S3_SERVICE, return_value=mock_s3),
            patch(_SANITIZE_FILENAME, return_value="doc.pdf"),
        ):
            resp = http.post(
                "/carriers/42/esign/attachments/upload",
                files=_make_upload_file(_PDF_MAGIC, "doc.pdf", "application/pdf"),
            )

        assert resp.status_code == 201
        call_kwargs = mock_s3.upload_file.call_args
        assert call_kwargs.kwargs["file_content"] == _PDF_MAGIC
        assert call_kwargs.kwargs["content_type"] == "application/pdf"
        assert "object_name" in call_kwargs.kwargs

    # -----------------------------------------------------------------------
    # File too large → 413
    # -----------------------------------------------------------------------

    def test_oversized_file_returns_413(self):
        """File content exceeding 10 MB is rejected with HTTP 413."""
        app = _build_app()
        http = TestClient(app, raise_server_exceptions=False)

        oversized = b"X" * (10 * 1024 * 1024 + 1)  # 10 MB + 1 byte

        find_patch, perm_patch = _all_rbac_patches()
        with (
            find_patch,
            perm_patch,
        ):
            resp = http.post(
                "/carriers/42/esign/attachments/upload",
                files=_make_upload_file(oversized, "big.pdf", "application/pdf"),
            )

        assert resp.status_code == 413

    def test_oversized_file_error_detail_mentions_size_limit(self):
        """413 response detail describes the 10 MB limit."""
        app = _build_app()
        http = TestClient(app, raise_server_exceptions=False)

        oversized = b"X" * (10 * 1024 * 1024 + 100)

        find_patch, perm_patch = _all_rbac_patches()
        with (
            find_patch,
            perm_patch,
        ):
            resp = http.post(
                "/carriers/42/esign/attachments/upload",
                files=_make_upload_file(oversized, "huge.pdf", "application/pdf"),
            )

        assert resp.status_code == 413
        assert "10MB" in resp.json()["detail"]

    def test_exactly_10mb_file_is_accepted(self):
        """A file exactly 10 MB (not one byte over) must be accepted."""
        app = _build_app()
        http = TestClient(app, raise_server_exceptions=False)
        mock_s3 = _make_mock_s3_service(upload_result=True)

        # Prepend PDF magic bytes so detect_content_type recognises the file.
        pdf_header = b"%PDF-1.4"
        exact_10mb = pdf_header + b"X" * (10 * 1024 * 1024 - len(pdf_header))

        find_patch, perm_patch = _all_rbac_patches()
        with (
            find_patch,
            perm_patch,
            patch(_GET_S3_SERVICE, return_value=mock_s3),
            patch(_SANITIZE_FILENAME, return_value="tenmegs.pdf"),
        ):
            resp = http.post(
                "/carriers/42/esign/attachments/upload",
                files=_make_upload_file(exact_10mb, "tenmegs.pdf", "application/pdf"),
            )

        assert resp.status_code == 201

    # -----------------------------------------------------------------------
    # Unsupported MIME type → 400
    # -----------------------------------------------------------------------

    def test_unsupported_content_type_returns_400(self):
        """A disallowed content_type header is rejected with HTTP 400."""
        app = _build_app()
        http = TestClient(app, raise_server_exceptions=False)

        find_patch, perm_patch = _all_rbac_patches()
        with (
            find_patch,
            perm_patch,
        ):
            resp = http.post(
                "/carriers/42/esign/attachments/upload",
                files=_make_upload_file(
                    _UNKNOWN_MAGIC, "script.exe", "application/x-msdownload"
                ),
            )

        assert resp.status_code == 400

    def test_unsupported_content_type_detail_enumerates_allowed_types(self):
        """400 response detail enumerates the allowed file types."""
        app = _build_app()
        http = TestClient(app, raise_server_exceptions=False)

        find_patch, perm_patch = _all_rbac_patches()
        with (
            find_patch,
            perm_patch,
        ):
            resp = http.post(
                "/carriers/42/esign/attachments/upload",
                files=_make_upload_file(
                    _UNKNOWN_MAGIC, "script.exe", "application/x-msdownload"
                ),
            )

        assert resp.status_code == 400
        detail = resp.json()["detail"]
        # Detail must enumerate at least one allowed format so the caller
        # knows what to upload instead.
        assert "PDF" in detail
        assert "PNG" in detail

    def test_text_plain_content_type_returns_400(self):
        """Uploading a text/plain file is rejected with HTTP 400."""
        app = _build_app()
        http = TestClient(app, raise_server_exceptions=False)

        find_patch, perm_patch = _all_rbac_patches()
        with (
            find_patch,
            perm_patch,
        ):
            resp = http.post(
                "/carriers/42/esign/attachments/upload",
                files=_make_upload_file(b"hello world", "readme.txt", "text/plain"),
            )

        assert resp.status_code == 400

    def test_html_content_is_rejected(self):
        """HTML is a recognized type, but not one this endpoint accepts.

        The content sniffer identifies markup (document uploads need that), so
        this gate has to check membership in the allowed set rather than
        "did the sniffer recognize anything".
        """
        app = _build_app()
        http = TestClient(app, raise_server_exceptions=False)

        find_patch, perm_patch = _all_rbac_patches()
        with (
            find_patch,
            perm_patch,
        ):
            resp = http.post(
                "/carriers/42/esign/attachments/upload",
                files=_make_upload_file(
                    b"<html><body><script>alert(1)</script></body></html>",
                    "payload.html",
                    "text/html",
                ),
            )

        assert resp.status_code == 400

    # -----------------------------------------------------------------------
    # S3 upload failure → 500
    # -----------------------------------------------------------------------

    def test_s3_upload_failure_returns_500(self):
        """When S3 upload_file returns False the endpoint raises HTTP 500."""
        app = _build_app()
        http = TestClient(app, raise_server_exceptions=False)
        mock_s3 = _make_mock_s3_service(upload_result=False)

        find_patch, perm_patch = _all_rbac_patches()
        with (
            find_patch,
            perm_patch,
            patch(_GET_S3_SERVICE, return_value=mock_s3),
            patch(_SANITIZE_FILENAME, return_value="document.pdf"),
        ):
            resp = http.post(
                "/carriers/42/esign/attachments/upload",
                files=_make_upload_file(_PDF_MAGIC, "document.pdf", "application/pdf"),
            )

        assert resp.status_code == 500

    def test_s3_upload_failure_detail_mentions_failed_upload(self):
        """500 error detail indicates the upload failure."""
        app = _build_app()
        http = TestClient(app, raise_server_exceptions=False)
        mock_s3 = _make_mock_s3_service(upload_result=False)

        find_patch, perm_patch = _all_rbac_patches()
        with (
            find_patch,
            perm_patch,
            patch(_GET_S3_SERVICE, return_value=mock_s3),
            patch(_SANITIZE_FILENAME, return_value="document.pdf"),
        ):
            resp = http.post(
                "/carriers/42/esign/attachments/upload",
                files=_make_upload_file(_PDF_MAGIC, "document.pdf", "application/pdf"),
            )

        assert resp.status_code == 500
        assert "upload" in resp.json()["detail"].lower()

    # -----------------------------------------------------------------------
    # Fallback filename when none provided
    # -----------------------------------------------------------------------

    def test_sanitize_filename_called_with_provided_name(self):
        """sanitize_filename is called with the uploaded file's name."""
        app = _build_app()
        http = TestClient(app, raise_server_exceptions=False)
        mock_s3 = _make_mock_s3_service(upload_result=True)
        captured_args: list = []

        def _capture_sanitize(name: str) -> str:
            captured_args.append(name)
            return "sanitized.pdf"

        find_patch, perm_patch = _all_rbac_patches()
        with (
            find_patch,
            perm_patch,
            patch(_GET_S3_SERVICE, return_value=mock_s3),
            patch(_SANITIZE_FILENAME, side_effect=_capture_sanitize),
        ):
            resp = http.post(
                "/carriers/42/esign/attachments/upload",
                files=_make_upload_file(
                    _PDF_MAGIC, "my weird (file).pdf", "application/pdf"
                ),
            )

        assert resp.status_code == 201
        assert len(captured_args) == 1
        assert captured_args[0] == "my weird (file).pdf"
        # Response uses the sanitized version
        assert resp.json()["filename"] == "sanitized.pdf"

    # -----------------------------------------------------------------------
    # Response structure integrity
    # -----------------------------------------------------------------------

    def test_response_size_bytes_matches_actual_content_length(self):
        """size_bytes in the response equals the byte-length of the uploaded content."""
        content = _PDF_MAGIC + b" extra padding bytes 12345"
        app = _build_app()
        http = TestClient(app, raise_server_exceptions=False)
        mock_s3 = _make_mock_s3_service(upload_result=True)

        find_patch, perm_patch = _all_rbac_patches()
        with (
            find_patch,
            perm_patch,
            patch(_GET_S3_SERVICE, return_value=mock_s3),
            patch(_SANITIZE_FILENAME, return_value="doc.pdf"),
        ):
            resp = http.post(
                "/carriers/42/esign/attachments/upload",
                files=_make_upload_file(content, "doc.pdf", "application/pdf"),
            )

        assert resp.status_code == 201
        assert resp.json()["size_bytes"] == len(content)

    def test_response_contains_all_required_keys(self):
        """Every successful response includes all four required keys."""
        app = _build_app()
        http = TestClient(app, raise_server_exceptions=False)
        mock_s3 = _make_mock_s3_service(upload_result=True)

        find_patch, perm_patch = _all_rbac_patches()
        with (
            find_patch,
            perm_patch,
            patch(_GET_S3_SERVICE, return_value=mock_s3),
            patch(_SANITIZE_FILENAME, return_value="doc.pdf"),
        ):
            resp = http.post(
                "/carriers/42/esign/attachments/upload",
                files=_make_upload_file(_PDF_MAGIC, "doc.pdf", "application/pdf"),
            )

        assert resp.status_code == 201
        data = resp.json()
        for key in ("s3_key", "filename", "content_type", "size_bytes"):
            assert key in data, f"Missing response key: {key}"
