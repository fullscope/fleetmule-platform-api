"""Unit tests for the uc_attachments proxy endpoints."""

from __future__ import annotations

from datetime import UTC, datetime, timedelta
from unittest.mock import AsyncMock, MagicMock, patch

import httpx
import pytest
from fastapi import FastAPI, HTTPException
from fastapi.testclient import TestClient
from fleetmule_core.db.session import get_db
from fleetmule_core.models.user import SystemRoleEnum
from pydantic import SecretStr

from src.api.deps import get_uc_db
from src.api.v1.endpoints import uc_attachments

_MODULE = "src.api.v1.endpoints.uc_attachments"
_SETTINGS_PATCH = f"{_MODULE}.get_settings"
_REQUIRE_AUTH_PATCH = f"{_MODULE}.authenticate_request"
_HTTPX_PATCH = f"{_MODULE}.httpx.AsyncClient"


@pytest.fixture(autouse=True)
def _every_message_viewable():
    """Per-role channel access needs real role rows; it has its own tests
    (``test_uc_channel_view_paths.py``). Tests of a refusal patch over this."""
    with patch(f"{_MODULE}.message_viewable_by", AsyncMock(return_value=True)):
        yield


# get_agentmail_email_service is a lazy import inside the function body —
# patch the canonical location in the providers package.
_AGENTMAIL_PATCH = (
    "src.services.unifiedchat_service.providers.get_agentmail_email_service"
)
_S3_PATCH = "fleetmule_core.integrations.s3.s3_service.get_s3_service"


def _mock_s3(download_return: bytes | None = b"s3-bytes") -> MagicMock:
    s3 = MagicMock()
    s3.download_object = AsyncMock(return_value=download_return)
    return s3


# ---------------------------------------------------------------------------
# Helpers
# ---------------------------------------------------------------------------


def _make_mock_settings(bot_token: str = "test-bot-token") -> MagicMock:
    mock = MagicMock()
    mock.unifiedchat.telegram.bot_token = SecretStr(bot_token)
    return mock


def _make_uc_message(
    content_attributes: dict | None = None, carrier_id: int | None = None
) -> MagicMock:
    """A message on the platform inbox by default, which the admin test user
    may read; pass ``carrier_id`` for a carrier's message."""
    msg = MagicMock()
    msg.content_attributes = content_attributes or {}
    msg.carrier_id = carrier_id
    msg.save = AsyncMock()
    return msg


def _mock_db_with_message(msg) -> AsyncMock:
    """Return a mock AsyncSession whose exec().first() returns *msg*."""
    result_mock = MagicMock()
    result_mock.first = MagicMock(return_value=msg)
    result_mock.all = MagicMock(return_value=[msg] if msg is not None else [])
    db = AsyncMock()
    db.exec = AsyncMock(return_value=result_mock)
    return db


def _mock_db_no_message() -> AsyncMock:
    return _mock_db_with_message(None)


def _mock_db_uncached_telegram_file(file_id: str) -> AsyncMock:
    """A message holding *file_id* but no cached Telegram file path."""
    return _mock_db_with_message(_make_uc_message({"telegram_file_id": file_id}))


def _make_httpx_response(
    status_code: int = 200,
    content: bytes = b"file-bytes",
    content_type: str = "image/jpeg",
) -> MagicMock:
    resp = MagicMock(spec=httpx.Response)
    resp.status_code = status_code
    resp.content = content
    resp.headers = {"content-type": content_type}
    return resp


def _build_app(db: AsyncMock) -> FastAPI:
    """Build a minimal FastAPI app with the uc_attachments router.

    Overrides ``get_uc_db`` so tests never touch a real database session.
    """
    app = FastAPI()
    app.include_router(uc_attachments.router, prefix="/attachments")

    async def _override_db():
        yield db

    async def _override_main_db():
        # No carrier memberships: only the platform inbox is in scope.
        no_rows = MagicMock()
        no_rows.all = MagicMock(return_value=[])
        no_rows.first = MagicMock(return_value=None)
        main_db = AsyncMock()
        main_db.exec = AsyncMock(return_value=no_rows)
        yield main_db

    app.dependency_overrides[get_uc_db] = _override_db
    app.dependency_overrides[get_db] = _override_main_db
    return app


# ---------------------------------------------------------------------------
# Auth helpers
# ---------------------------------------------------------------------------


def _auth_raises_401():
    async def _side_effect(request):
        raise HTTPException(status_code=401)

    return patch(_REQUIRE_AUTH_PATCH, side_effect=_side_effect)


def _auth_ok():
    async def _side_effect(request):
        user = MagicMock()
        user.role = SystemRoleEnum.super_admin
        return user

    return patch(_REQUIRE_AUTH_PATCH, side_effect=_side_effect)


# ===========================================================================
# TestProxyTelegramFile
# ===========================================================================


class TestProxyTelegramFile:
    # --- auth ------------------------------------------------------------------

    def test_returns_401_when_not_authenticated(self):
        """Endpoint propagates 401 from _require_auth."""
        db = _mock_db_no_message()
        app = _build_app(db)
        client = TestClient(app, raise_server_exceptions=False)

        with _auth_raises_401():
            resp = client.get("/attachments/telegram/abc123")

        assert resp.status_code == 401

    # --- bot_token configuration -----------------------------------------------

    def test_returns_503_when_bot_token_not_configured(self):
        """Returns 503 when settings.unifiedchat.telegram.bot_token is falsy."""
        db = _mock_db_uncached_telegram_file("abc123")
        app = _build_app(db)
        client = TestClient(app, raise_server_exceptions=False)

        with (
            _auth_ok(),
            patch(_SETTINGS_PATCH, return_value=_make_mock_settings(bot_token="")),
        ):
            resp = client.get("/attachments/telegram/abc123")

        assert resp.status_code == 503

    # --- cached file_path in DB ------------------------------------------------

    def test_returns_file_when_path_cached_in_db(self):
        """Uses stored telegram_file_path from DB cache without calling getFile."""
        msg = _make_uc_message(
            {
                "telegram_file_id": "abc123",
                "telegram_file_path": "photos/file_123.jpg",
                "mime_type": "image/jpeg",
                "file_name": "photo.jpg",
            }
        )
        db = _mock_db_with_message(msg)
        app = _build_app(db)
        client = TestClient(app, raise_server_exceptions=False)

        file_resp = _make_httpx_response(
            200, b"jpeg-content", "application/octet-stream"
        )
        http_mock = AsyncMock()
        http_mock.get = AsyncMock(return_value=file_resp)
        http_ctx = MagicMock()
        http_ctx.__aenter__ = AsyncMock(return_value=http_mock)
        http_ctx.__aexit__ = AsyncMock(return_value=False)

        with (
            _auth_ok(),
            patch(_SETTINGS_PATCH, return_value=_make_mock_settings()),
            patch(_HTTPX_PATCH, return_value=http_ctx),
        ):
            resp = client.get("/attachments/telegram/abc123")

        assert resp.status_code == 200
        assert resp.content == b"jpeg-content"
        # stored mime_type should be preferred over Telegram's content-type
        assert resp.headers["content-type"] == "image/jpeg"

    def test_sets_content_disposition_with_stored_filename(self):
        """Content-Disposition includes stored filename when present."""
        msg = _make_uc_message(
            {
                "telegram_file_id": "abc123",
                "telegram_file_path": "photos/file_123.jpg",
                "mime_type": "image/jpeg",
                "file_name": "my_photo.jpg",
            }
        )
        db = _mock_db_with_message(msg)
        app = _build_app(db)
        client = TestClient(app, raise_server_exceptions=False)

        file_resp = _make_httpx_response(200, b"jpeg-content", "image/jpeg")
        http_mock = AsyncMock()
        http_mock.get = AsyncMock(return_value=file_resp)
        http_ctx = MagicMock()
        http_ctx.__aenter__ = AsyncMock(return_value=http_mock)
        http_ctx.__aexit__ = AsyncMock(return_value=False)

        with (
            _auth_ok(),
            patch(_SETTINGS_PATCH, return_value=_make_mock_settings()),
            patch(_HTTPX_PATCH, return_value=http_ctx),
        ):
            resp = client.get("/attachments/telegram/abc123")

        assert resp.status_code == 200
        assert "my_photo.jpg" in resp.headers["content-disposition"]
        assert resp.headers["content-disposition"].startswith("inline")

    def test_html_attachment_is_forced_to_an_inert_download(self):
        """A sender-supplied .html must never render from this API origin.

        Serving it inline would be stored XSS against the app's own origin —
        strictly worse than the same payload served from object storage.
        """
        msg = _make_uc_message(
            {
                "telegram_file_id": "abc123",
                "telegram_file_path": "documents/payload.html",
                "mime_type": "text/html",
                "file_name": "payload.html",
            }
        )
        db = _mock_db_with_message(msg)
        app = _build_app(db)
        client = TestClient(app, raise_server_exceptions=False)

        file_resp = _make_httpx_response(
            200, b"<html><script>alert(1)</script></html>", "text/html"
        )
        http_mock = AsyncMock()
        http_mock.get = AsyncMock(return_value=file_resp)
        http_ctx = MagicMock()
        http_ctx.__aenter__ = AsyncMock(return_value=http_mock)
        http_ctx.__aexit__ = AsyncMock(return_value=False)

        with (
            _auth_ok(),
            patch(_SETTINGS_PATCH, return_value=_make_mock_settings()),
            patch(_HTTPX_PATCH, return_value=http_ctx),
        ):
            resp = client.get("/attachments/telegram/abc123")

        assert resp.status_code == 200
        assert resp.headers["content-disposition"].startswith("attachment")
        assert "text/html" not in resp.headers["content-type"]
        assert resp.headers["x-content-type-options"] == "nosniff"

    def test_uses_stored_mime_type_over_telegram_content_type(self):
        """Stored mime_type takes precedence over Telegram's response content-type."""
        msg = _make_uc_message(
            {
                "telegram_file_id": "abc123",
                "telegram_file_path": "documents/file.pdf",
                "mime_type": "application/pdf",
                "file_name": "doc.pdf",
            }
        )
        db = _mock_db_with_message(msg)
        app = _build_app(db)
        client = TestClient(app, raise_server_exceptions=False)

        file_resp = _make_httpx_response(200, b"pdf-bytes", "application/octet-stream")
        http_mock = AsyncMock()
        http_mock.get = AsyncMock(return_value=file_resp)
        http_ctx = MagicMock()
        http_ctx.__aenter__ = AsyncMock(return_value=http_mock)
        http_ctx.__aexit__ = AsyncMock(return_value=False)

        with (
            _auth_ok(),
            patch(_SETTINGS_PATCH, return_value=_make_mock_settings()),
            patch(_HTTPX_PATCH, return_value=http_ctx),
        ):
            resp = client.get("/attachments/telegram/abc123")

        assert resp.status_code == 200
        assert resp.headers["content-type"] == "application/pdf"

    # --- cache miss: calls getFile API -----------------------------------------

    def test_calls_getfile_api_on_cache_miss(self):
        """Calls Telegram getFile when no telegram_file_path cached in DB."""
        db = _mock_db_uncached_telegram_file("file999")
        app = _build_app(db)
        client = TestClient(app, raise_server_exceptions=False)

        getfile_resp = MagicMock(spec=httpx.Response)
        getfile_resp.status_code = 200
        getfile_resp.json = MagicMock(
            return_value={
                "ok": True,
                "result": {"file_path": "photos/resolved_path.jpg"},
            }
        )

        file_resp = _make_httpx_response(200, b"image-content", "image/jpeg")

        http_mock = AsyncMock()
        http_mock.get = AsyncMock(side_effect=[getfile_resp, file_resp])
        http_ctx = MagicMock()
        http_ctx.__aenter__ = AsyncMock(return_value=http_mock)
        http_ctx.__aexit__ = AsyncMock(return_value=False)

        with (
            _auth_ok(),
            patch(_SETTINGS_PATCH, return_value=_make_mock_settings("mytoken")),
            patch(_HTTPX_PATCH, return_value=http_ctx),
        ):
            resp = client.get("/attachments/telegram/file999")

        assert resp.status_code == 200
        assert resp.content == b"image-content"
        # Verify getFile was called first
        first_call = http_mock.get.call_args_list[0]
        assert "getFile" in first_call.args[0]

    def test_returns_404_when_telegram_getfile_says_not_found(self):
        """Returns 404 when Telegram getFile API returns ok=False."""
        db = _mock_db_uncached_telegram_file("badfile")
        app = _build_app(db)
        client = TestClient(app, raise_server_exceptions=False)

        getfile_resp = MagicMock(spec=httpx.Response)
        getfile_resp.status_code = 400
        getfile_resp.json = MagicMock(
            return_value={"ok": False, "description": "Bad Request"}
        )

        http_mock = AsyncMock()
        http_mock.get = AsyncMock(return_value=getfile_resp)
        http_ctx = MagicMock()
        http_ctx.__aenter__ = AsyncMock(return_value=http_mock)
        http_ctx.__aexit__ = AsyncMock(return_value=False)

        with (
            _auth_ok(),
            patch(_SETTINGS_PATCH, return_value=_make_mock_settings()),
            patch(_HTTPX_PATCH, return_value=http_ctx),
        ):
            resp = client.get("/attachments/telegram/badfile")

        assert resp.status_code == 404

    def test_returns_502_when_telegram_api_is_unreachable(self):
        """Returns 502 when httpx.RequestError is raised during getFile call."""
        db = _mock_db_uncached_telegram_file("file999")
        app = _build_app(db)
        client = TestClient(app, raise_server_exceptions=False)

        http_mock = AsyncMock()
        http_mock.get = AsyncMock(side_effect=httpx.RequestError("connection refused"))
        http_ctx = MagicMock()
        http_ctx.__aenter__ = AsyncMock(return_value=http_mock)
        http_ctx.__aexit__ = AsyncMock(return_value=False)

        with (
            _auth_ok(),
            patch(_SETTINGS_PATCH, return_value=_make_mock_settings()),
            patch(_HTTPX_PATCH, return_value=http_ctx),
        ):
            resp = client.get("/attachments/telegram/file999")

        assert resp.status_code == 502

    # --- stale cache retry -----------------------------------------------------

    def test_retries_with_fresh_file_path_when_cached_path_returns_non200(self):
        """Re-resolves file_path via getFile when initial download returns non-200."""
        msg = _make_uc_message(
            {
                "telegram_file_id": "abc123",
                "telegram_file_path": "photos/stale_path.jpg",
            }
        )
        db = _mock_db_with_message(msg)
        app = _build_app(db)
        client = TestClient(app, raise_server_exceptions=False)

        # First download returns 404 (stale) — triggers re-resolve
        stale_resp = _make_httpx_response(404, b"", "text/plain")
        # getFile resolve call returns a fresh path
        getfile_resp = MagicMock(spec=httpx.Response)
        getfile_resp.status_code = 200
        getfile_resp.json = MagicMock(
            return_value={
                "ok": True,
                "result": {"file_path": "photos/fresh_path.jpg"},
            }
        )
        # Retry download succeeds
        fresh_resp = _make_httpx_response(200, b"fresh-content", "image/jpeg")

        http_mock = AsyncMock()
        http_mock.get = AsyncMock(side_effect=[stale_resp, getfile_resp, fresh_resp])
        http_ctx = MagicMock()
        http_ctx.__aenter__ = AsyncMock(return_value=http_mock)
        http_ctx.__aexit__ = AsyncMock(return_value=False)

        with (
            _auth_ok(),
            patch(_SETTINGS_PATCH, return_value=_make_mock_settings("tok")),
            patch(_HTTPX_PATCH, return_value=http_ctx),
        ):
            resp = client.get("/attachments/telegram/abc123")

        assert resp.status_code == 200
        assert resp.content == b"fresh-content"
        # Should have made 3 HTTP calls: 1 download, 1 getFile, 1 retry download
        assert http_mock.get.call_count == 3

    def test_inline_disposition_without_filename(self):
        """Content-Disposition is plain 'inline' when no file_name is stored."""
        msg = _make_uc_message(
            {
                "telegram_file_id": "abc123",
                "telegram_file_path": "photos/file.jpg",
            }
        )
        db = _mock_db_with_message(msg)
        app = _build_app(db)
        client = TestClient(app, raise_server_exceptions=False)

        file_resp = _make_httpx_response(200, b"data", "image/jpeg")
        http_mock = AsyncMock()
        http_mock.get = AsyncMock(return_value=file_resp)
        http_ctx = MagicMock()
        http_ctx.__aenter__ = AsyncMock(return_value=http_mock)
        http_ctx.__aexit__ = AsyncMock(return_value=False)

        with (
            _auth_ok(),
            patch(_SETTINGS_PATCH, return_value=_make_mock_settings()),
            patch(_HTTPX_PATCH, return_value=http_ctx),
        ):
            resp = client.get("/attachments/telegram/abc123")

        assert resp.status_code == 200
        assert resp.headers["content-disposition"] == "inline"

    def test_authenticates_via_bearer_header(self):
        """The endpoint authenticates the request via the Authorization header
        (no query-string token)."""
        captured = {}

        async def _capture(request):
            captured["auth"] = request.headers.get("Authorization")
            raise HTTPException(status_code=401)

        db = _mock_db_uncached_telegram_file("abc123")
        app = _build_app(db)
        client = TestClient(app, raise_server_exceptions=False)

        with patch(_REQUIRE_AUTH_PATCH, side_effect=_capture):
            client.get(
                "/attachments/telegram/abc123",
                headers={"Authorization": "Bearer mytoken123"},
            )

        assert captured["auth"] == "Bearer mytoken123"

    def test_returns_502_when_download_request_fails_with_exception(self):
        """Returns 502 when file download raises httpx.RequestError."""
        msg = _make_uc_message(
            {
                "telegram_file_id": "abc123",
                "telegram_file_path": "photos/file.jpg",
            }
        )
        db = _mock_db_with_message(msg)
        app = _build_app(db)
        client = TestClient(app, raise_server_exceptions=False)

        http_mock = AsyncMock()
        http_mock.get = AsyncMock(side_effect=httpx.RequestError("read timeout"))
        http_ctx = MagicMock()
        http_ctx.__aenter__ = AsyncMock(return_value=http_mock)
        http_ctx.__aexit__ = AsyncMock(return_value=False)

        with (
            _auth_ok(),
            patch(_SETTINGS_PATCH, return_value=_make_mock_settings()),
            patch(_HTTPX_PATCH, return_value=http_ctx),
        ):
            resp = client.get("/attachments/telegram/abc123")

        assert resp.status_code == 502

    def test_sets_cache_control_header(self):
        """Only the caller's browser may cache an attachment served to them."""
        msg = _make_uc_message(
            {
                "telegram_file_id": "abc123",
                "telegram_file_path": "photos/file.jpg",
            }
        )
        db = _mock_db_with_message(msg)
        app = _build_app(db)
        client = TestClient(app, raise_server_exceptions=False)

        file_resp = _make_httpx_response(200, b"data", "image/jpeg")
        http_mock = AsyncMock()
        http_mock.get = AsyncMock(return_value=file_resp)
        http_ctx = MagicMock()
        http_ctx.__aenter__ = AsyncMock(return_value=http_mock)
        http_ctx.__aexit__ = AsyncMock(return_value=False)

        with (
            _auth_ok(),
            patch(_SETTINGS_PATCH, return_value=_make_mock_settings()),
            patch(_HTTPX_PATCH, return_value=http_ctx),
        ):
            resp = client.get("/attachments/telegram/abc123")

        assert resp.status_code == 200
        assert resp.headers["cache-control"] == "private, max-age=86400"


# ===========================================================================
# TestProxyEmailAttachment
# ===========================================================================


class TestProxyEmailAttachment:
    # --- auth ------------------------------------------------------------------

    def test_returns_401_when_not_authenticated(self):
        """Endpoint propagates 401 from _require_auth."""
        db = _mock_db_no_message()
        app = _build_app(db)
        client = TestClient(app, raise_server_exceptions=False)

        with _auth_raises_401():
            resp = client.get("/attachments/email/att-id-001")

        assert resp.status_code == 401

    # --- message lookup --------------------------------------------------------

    def test_returns_404_when_no_message_contains_attachment_id(self):
        """Returns 404 when no UcMessage row matches the attachment_id."""
        db = _mock_db_no_message()
        app = _build_app(db)
        client = TestClient(app, raise_server_exceptions=False)

        with _auth_ok():
            resp = client.get("/attachments/email/missing-att")

        assert resp.status_code == 404

    def test_returns_404_when_message_lacks_agentmail_metadata(self):
        """Returns 404 when the message has no agentmail_inbox_id or message_id."""
        msg = _make_uc_message(
            {
                "attachments": [{"attachment_id": "att-001"}],
                # deliberately missing agentmail_inbox_id / agentmail_message_id
            }
        )
        db = _mock_db_with_message(msg)
        app = _build_app(db)
        client = TestClient(app, raise_server_exceptions=False)

        with _auth_ok():
            resp = client.get("/attachments/email/att-001")

        assert resp.status_code == 404

    # --- cached download URL ---------------------------------------------------

    def test_downloads_file_via_cached_download_url(self):
        """Uses cached_download_url when it hasn't expired yet."""
        future_expiry = (datetime.now(UTC) + timedelta(hours=1)).isoformat()
        msg = _make_uc_message(
            {
                "agentmail_inbox_id": "inbox-1",
                "agentmail_message_id": "msg-1",
                "attachments": [
                    {
                        "attachment_id": "att-001",
                        "content_type": "application/pdf",
                        "filename": "report.pdf",
                        "cached_download_url": "https://s3.example.com/file.pdf",
                        "cached_expires_at": future_expiry,
                    }
                ],
            }
        )
        db = _mock_db_with_message(msg)
        app = _build_app(db)
        client = TestClient(app, raise_server_exceptions=False)

        file_resp = _make_httpx_response(200, b"pdf-bytes", "application/pdf")
        http_mock = AsyncMock()
        http_mock.get = AsyncMock(return_value=file_resp)
        http_ctx = MagicMock()
        http_ctx.__aenter__ = AsyncMock(return_value=http_mock)
        http_ctx.__aexit__ = AsyncMock(return_value=False)

        with (
            _auth_ok(),
            patch(_HTTPX_PATCH, return_value=http_ctx),
        ):
            resp = client.get("/attachments/email/att-001")

        assert resp.status_code == 200
        assert resp.content == b"pdf-bytes"
        assert resp.headers["content-type"] == "application/pdf"
        assert "report.pdf" in resp.headers["content-disposition"]

    def test_calls_agentmail_api_on_cache_miss(self):
        """Calls AgentMail get_unifiedchat_attachment when no cached URL is present."""
        msg = _make_uc_message(
            {
                "agentmail_inbox_id": "inbox-1",
                "agentmail_message_id": "msg-1",
                "attachments": [
                    {
                        "attachment_id": "att-002",
                        "content_type": "image/png",
                        "filename": "image.png",
                        # no cached_download_url
                    }
                ],
            }
        )
        db = _mock_db_with_message(msg)
        app = _build_app(db)
        client = TestClient(app, raise_server_exceptions=False)

        att_response = MagicMock()
        att_response.download_url = "https://s3.example.com/image.png"
        att_response.expires_at = datetime.now(UTC) + timedelta(hours=1)

        agentmail_svc = MagicMock()
        agentmail_svc.get_unifiedchat_attachment = MagicMock(return_value=att_response)

        file_resp = _make_httpx_response(200, b"png-bytes", "image/png")
        http_mock = AsyncMock()
        http_mock.get = AsyncMock(return_value=file_resp)
        http_ctx = MagicMock()
        http_ctx.__aenter__ = AsyncMock(return_value=http_mock)
        http_ctx.__aexit__ = AsyncMock(return_value=False)

        with (
            _auth_ok(),
            patch(_AGENTMAIL_PATCH, return_value=agentmail_svc),
            patch(_HTTPX_PATCH, return_value=http_ctx),
        ):
            resp = client.get("/attachments/email/att-002")

        assert resp.status_code == 200
        assert resp.content == b"png-bytes"
        agentmail_svc.get_unifiedchat_attachment.assert_called_once_with(
            inbox_id="inbox-1",
            message_id="msg-1",
            attachment_id="att-002",
        )

    def test_returns_502_when_agentmail_api_fails(self):
        """Returns 502 when get_unifiedchat_attachment raises an exception."""
        msg = _make_uc_message(
            {
                "agentmail_inbox_id": "inbox-1",
                "agentmail_message_id": "msg-1",
                "attachments": [{"attachment_id": "att-003"}],
            }
        )
        db = _mock_db_with_message(msg)
        app = _build_app(db)
        client = TestClient(app, raise_server_exceptions=False)

        agentmail_svc = MagicMock()
        agentmail_svc.get_unifiedchat_attachment = MagicMock(
            side_effect=RuntimeError("API down")
        )

        with (
            _auth_ok(),
            patch(_AGENTMAIL_PATCH, return_value=agentmail_svc),
        ):
            resp = client.get("/attachments/email/att-003")

        assert resp.status_code == 502

    # --- stale cached URL retry ------------------------------------------------

    def test_retries_when_cached_download_url_is_stale(self):
        """Re-resolves download URL via AgentMail when cached URL returns non-200."""
        # Cache a URL with a valid expiry, but the server returns 403 (presigned URL revoked)
        future_expiry = (datetime.now(UTC) + timedelta(hours=1)).isoformat()
        msg = _make_uc_message(
            {
                "agentmail_inbox_id": "inbox-1",
                "agentmail_message_id": "msg-1",
                "attachments": [
                    {
                        "attachment_id": "att-004",
                        "content_type": "application/pdf",
                        "filename": "doc.pdf",
                        "cached_download_url": "https://s3.example.com/stale.pdf",
                        "cached_expires_at": future_expiry,
                    }
                ],
            }
        )
        db = _mock_db_with_message(msg)
        app = _build_app(db)
        client = TestClient(app, raise_server_exceptions=False)

        att_response = MagicMock()
        att_response.download_url = "https://s3.example.com/fresh.pdf"
        att_response.expires_at = datetime.now(UTC) + timedelta(hours=1)

        agentmail_svc = MagicMock()
        agentmail_svc.get_unifiedchat_attachment = MagicMock(return_value=att_response)

        stale_download = _make_httpx_response(403, b"", "text/plain")
        fresh_download = _make_httpx_response(200, b"doc-content", "application/pdf")

        http_mock = AsyncMock()
        http_mock.get = AsyncMock(side_effect=[stale_download, fresh_download])
        http_ctx = MagicMock()
        http_ctx.__aenter__ = AsyncMock(return_value=http_mock)
        http_ctx.__aexit__ = AsyncMock(return_value=False)

        with (
            _auth_ok(),
            patch(_AGENTMAIL_PATCH, return_value=agentmail_svc),
            patch(_HTTPX_PATCH, return_value=http_ctx),
        ):
            resp = client.get("/attachments/email/att-004")

        assert resp.status_code == 200
        assert resp.content == b"doc-content"

    def test_expired_cached_url_triggers_agentmail_call(self):
        """Expired cached URL (past expiry) triggers a fresh AgentMail API call."""
        past_expiry = (datetime.now(UTC) - timedelta(minutes=10)).isoformat()
        msg = _make_uc_message(
            {
                "agentmail_inbox_id": "inbox-1",
                "agentmail_message_id": "msg-1",
                "attachments": [
                    {
                        "attachment_id": "att-005",
                        "content_type": "text/plain",
                        "filename": "notes.txt",
                        "cached_download_url": "https://s3.example.com/expired.txt",
                        "cached_expires_at": past_expiry,
                    }
                ],
            }
        )
        db = _mock_db_with_message(msg)
        app = _build_app(db)
        client = TestClient(app, raise_server_exceptions=False)

        att_response = MagicMock()
        att_response.download_url = "https://s3.example.com/fresh.txt"
        att_response.expires_at = datetime.now(UTC) + timedelta(hours=1)

        agentmail_svc = MagicMock()
        agentmail_svc.get_unifiedchat_attachment = MagicMock(return_value=att_response)

        file_resp = _make_httpx_response(200, b"notes-content", "text/plain")
        http_mock = AsyncMock()
        http_mock.get = AsyncMock(return_value=file_resp)
        http_ctx = MagicMock()
        http_ctx.__aenter__ = AsyncMock(return_value=http_mock)
        http_ctx.__aexit__ = AsyncMock(return_value=False)

        with (
            _auth_ok(),
            patch(_AGENTMAIL_PATCH, return_value=agentmail_svc),
            patch(_HTTPX_PATCH, return_value=http_ctx),
        ):
            resp = client.get("/attachments/email/att-005")

        assert resp.status_code == 200
        agentmail_svc.get_unifiedchat_attachment.assert_called_once()

    # --- Content-Disposition ---------------------------------------------------

    def test_sets_correct_content_disposition_with_filename(self):
        """Content-Disposition header includes the attachment filename."""
        future_expiry = (datetime.now(UTC) + timedelta(hours=1)).isoformat()
        msg = _make_uc_message(
            {
                "agentmail_inbox_id": "inbox-1",
                "agentmail_message_id": "msg-1",
                "attachments": [
                    {
                        "attachment_id": "att-006",
                        "content_type": "image/png",
                        "filename": "screenshot.png",
                        "cached_download_url": "https://s3.example.com/img.png",
                        "cached_expires_at": future_expiry,
                    }
                ],
            }
        )
        db = _mock_db_with_message(msg)
        app = _build_app(db)
        client = TestClient(app, raise_server_exceptions=False)

        file_resp = _make_httpx_response(200, b"png-data", "image/png")
        http_mock = AsyncMock()
        http_mock.get = AsyncMock(return_value=file_resp)
        http_ctx = MagicMock()
        http_ctx.__aenter__ = AsyncMock(return_value=http_mock)
        http_ctx.__aexit__ = AsyncMock(return_value=False)

        with (
            _auth_ok(),
            patch(_HTTPX_PATCH, return_value=http_ctx),
        ):
            resp = client.get("/attachments/email/att-006")

        assert resp.status_code == 200
        disposition = resp.headers["content-disposition"]
        assert "screenshot.png" in disposition
        assert disposition.startswith("inline")

    def test_sets_cache_control_header(self):
        """Only the caller's browser may cache an attachment served to them."""
        future_expiry = (datetime.now(UTC) + timedelta(hours=1)).isoformat()
        msg = _make_uc_message(
            {
                "agentmail_inbox_id": "inbox-1",
                "agentmail_message_id": "msg-1",
                "attachments": [
                    {
                        "attachment_id": "att-007",
                        "content_type": "image/jpeg",
                        "filename": "photo.jpg",
                        "cached_download_url": "https://s3.example.com/photo.jpg",
                        "cached_expires_at": future_expiry,
                    }
                ],
            }
        )
        db = _mock_db_with_message(msg)
        app = _build_app(db)
        client = TestClient(app, raise_server_exceptions=False)

        file_resp = _make_httpx_response(200, b"jpeg-data", "image/jpeg")
        http_mock = AsyncMock()
        http_mock.get = AsyncMock(return_value=file_resp)
        http_ctx = MagicMock()
        http_ctx.__aenter__ = AsyncMock(return_value=http_mock)
        http_ctx.__aexit__ = AsyncMock(return_value=False)

        with (
            _auth_ok(),
            patch(_HTTPX_PATCH, return_value=http_ctx),
        ):
            resp = client.get("/attachments/email/att-007")

        assert resp.status_code == 200
        assert resp.headers["cache-control"] == "private, max-age=86400"

    def test_stored_imap_attachment_is_cached_privately(self):
        """The IMAP branch serves the stored S3 object under the same header."""
        msg = _make_uc_message(
            {
                "attachments": [
                    {
                        "attachment_id": "att-imap-1",
                        "s3_key": "clients/1/unifiedchat/imap/att-imap-1.pdf",
                        "content_type": "application/pdf",
                        "filename": "rate.pdf",
                    }
                ]
            }
        )
        db = _mock_db_with_message(msg)
        app = _build_app(db)
        client = TestClient(app, raise_server_exceptions=False)

        with (
            _auth_ok(),
            patch(_S3_PATCH, return_value=_mock_s3(b"pdf-bytes")),
        ):
            resp = client.get("/attachments/email/att-imap-1")

        assert resp.status_code == 200, resp.text
        assert resp.content == b"pdf-bytes"
        assert resp.headers["cache-control"] == "private, max-age=86400"

    def test_authenticates_via_bearer_header(self):
        """The endpoint authenticates the request via the Authorization header
        (no query-string token)."""
        captured = {}

        async def _capture(request):
            captured["auth"] = request.headers.get("Authorization")
            raise HTTPException(status_code=401)

        db = _mock_db_no_message()
        app = _build_app(db)
        client = TestClient(app, raise_server_exceptions=False)

        with patch(_REQUIRE_AUTH_PATCH, side_effect=_capture):
            client.get(
                "/attachments/email/att-999",
                headers={"Authorization": "Bearer myemailtoken"},
            )

        assert captured["auth"] == "Bearer myemailtoken"

    def test_returns_502_when_download_request_raises_exception(self):
        """Returns 502 when httpx.RequestError is raised during download."""
        future_expiry = (datetime.now(UTC) + timedelta(hours=1)).isoformat()
        msg = _make_uc_message(
            {
                "agentmail_inbox_id": "inbox-1",
                "agentmail_message_id": "msg-1",
                "attachments": [
                    {
                        "attachment_id": "att-008",
                        "content_type": "application/pdf",
                        "filename": "file.pdf",
                        "cached_download_url": "https://s3.example.com/file.pdf",
                        "cached_expires_at": future_expiry,
                    }
                ],
            }
        )
        db = _mock_db_with_message(msg)
        app = _build_app(db)
        client = TestClient(app, raise_server_exceptions=False)

        http_mock = AsyncMock()
        http_mock.get = AsyncMock(side_effect=httpx.RequestError("network error"))
        http_ctx = MagicMock()
        http_ctx.__aenter__ = AsyncMock(return_value=http_mock)
        http_ctx.__aexit__ = AsyncMock(return_value=False)

        with (
            _auth_ok(),
            patch(_HTTPX_PATCH, return_value=http_ctx),
        ):
            resp = client.get("/attachments/email/att-008")

        assert resp.status_code == 502

    def test_falls_back_to_response_content_type_when_attachment_has_no_content_type(
        self,
    ):
        """Uses httpx response content-type when attachment metadata has no content_type."""
        future_expiry = (datetime.now(UTC) + timedelta(hours=1)).isoformat()
        msg = _make_uc_message(
            {
                "agentmail_inbox_id": "inbox-1",
                "agentmail_message_id": "msg-1",
                "attachments": [
                    {
                        "attachment_id": "att-009",
                        # no content_type in metadata
                        "filename": "unknown.bin",
                        "cached_download_url": "https://s3.example.com/file.bin",
                        "cached_expires_at": future_expiry,
                    }
                ],
            }
        )
        db = _mock_db_with_message(msg)
        app = _build_app(db)
        client = TestClient(app, raise_server_exceptions=False)

        file_resp = _make_httpx_response(200, b"binary", "application/octet-stream")
        http_mock = AsyncMock()
        http_mock.get = AsyncMock(return_value=file_resp)
        http_ctx = MagicMock()
        http_ctx.__aenter__ = AsyncMock(return_value=http_mock)
        http_ctx.__aexit__ = AsyncMock(return_value=False)

        with (
            _auth_ok(),
            patch(_HTTPX_PATCH, return_value=http_ctx),
        ):
            resp = client.get("/attachments/email/att-009")

        assert resp.status_code == 200
        assert resp.headers["content-type"] == "application/octet-stream"


# ===========================================================================
# TestProxySmsAttachment
# ===========================================================================


class TestProxySmsAttachment:
    def _sms_message(self) -> MagicMock:
        # carrier_id=None so the super_admin auth path applies deterministically.
        msg = _make_uc_message(
            {
                "attachments": [
                    {
                        "attachment_id": "sms-att-1",
                        "s3_key": "clients/platform/unifiedchat/inbox/1/"
                        "received/sms-att-1/mms_0.jpg",
                        "content_type": "image/jpeg",
                        "filename": "mms_0.jpg",
                    }
                ]
            }
        )
        msg.carrier_id = None
        return msg

    def test_returns_401_when_not_authenticated(self):
        db = _mock_db_no_message()
        app = _build_app(db)
        client = TestClient(app, raise_server_exceptions=False)

        with _auth_raises_401():
            resp = client.get("/attachments/sms/sms-att-1")

        assert resp.status_code == 401

    def test_returns_404_when_no_message_contains_attachment_id(self):
        db = _mock_db_no_message()
        app = _build_app(db)
        client = TestClient(app, raise_server_exceptions=False)

        with _auth_ok():
            resp = client.get("/attachments/sms/missing")

        assert resp.status_code == 404

    def test_returns_404_when_attachment_has_no_s3_key(self):
        msg = _make_uc_message({"attachments": [{"attachment_id": "sms-att-2"}]})
        msg.carrier_id = None
        db = _mock_db_with_message(msg)
        app = _build_app(db)
        client = TestClient(app, raise_server_exceptions=False)

        with _auth_ok():
            resp = client.get("/attachments/sms/sms-att-2")

        assert resp.status_code == 404

    def test_serves_stored_object_from_s3(self):
        db = _mock_db_with_message(self._sms_message())
        app = _build_app(db)
        client = TestClient(app, raise_server_exceptions=False)

        with (
            _auth_ok(),
            patch(_S3_PATCH, return_value=_mock_s3(b"jpeg-bytes")),
        ):
            resp = client.get("/attachments/sms/sms-att-1")

        assert resp.status_code == 200
        assert resp.content == b"jpeg-bytes"
        assert resp.headers["content-type"] == "image/jpeg"
        assert resp.headers["content-disposition"].startswith("inline")
        assert "mms_0.jpg" in resp.headers["content-disposition"]
        assert resp.headers["cache-control"] == "private, max-age=86400"

    def test_returns_502_when_s3_download_fails(self):
        db = _mock_db_with_message(self._sms_message())
        app = _build_app(db)
        client = TestClient(app, raise_server_exceptions=False)

        with (
            _auth_ok(),
            patch(_S3_PATCH, return_value=_mock_s3(None)),
        ):
            resp = client.get("/attachments/sms/sms-att-1")

        assert resp.status_code == 502


class TestTelegramFileCacheIsTheAuthorisedMessages:
    """The cached path, type and name come from the message the caller was
    just authorised for — not from whichever row holds the id first, which
    can be another carrier's — and an album item caches on its own entry."""

    def _request(self, holders, viewable):
        result = MagicMock()
        result.all = MagicMock(return_value=holders)
        db = AsyncMock()
        db.exec = AsyncMock(return_value=result)
        app = _build_app(db)
        http_mock = AsyncMock()
        http_mock.get = AsyncMock(return_value=_make_httpx_response(200, b"bytes"))
        http_ctx = MagicMock()
        http_ctx.__aenter__ = AsyncMock(return_value=http_mock)
        http_ctx.__aexit__ = AsyncMock(return_value=False)
        with (
            patch(
                f"{_MODULE}.message_viewable_by",
                AsyncMock(side_effect=lambda _db, _u, m: m in viewable),
            ),
            _auth_ok(),
            patch(_SETTINGS_PATCH, return_value=_make_mock_settings()),
            patch(_HTTPX_PATCH, return_value=http_ctx),
        ):
            resp = TestClient(app, raise_server_exceptions=False).get(
                "/attachments/telegram/abc123"
            )
        return resp, http_mock

    def test_the_path_and_name_are_the_viewable_holders(self):
        theirs = _make_uc_message(
            {
                "telegram_file_id": "abc123",
                "telegram_file_path": "photos/theirs.jpg",
                "file_name": "theirs.jpg",
            },
            carrier_id=8,
        )
        ours = _make_uc_message(
            {
                "telegram_file_id": "abc123",
                "telegram_file_path": "photos/ours.jpg",
                "file_name": "ours.jpg",
            },
            carrier_id=7,
        )

        resp, http = self._request([theirs, ours], viewable=[ours])

        assert resp.status_code == 200, resp.text
        assert http.get.await_args.args[0].endswith("/photos/ours.jpg")
        assert "ours.jpg" in resp.headers["content-disposition"]

    def test_an_album_item_is_read_and_cached_on_its_own_entry(self):
        item = {"telegram_file_id": "abc123", "mime_type": "image/jpeg"}
        album = _make_uc_message(
            {
                "telegram_file_id": "cover",
                "telegram_file_path": "photos/cover.jpg",
                "attachments": [{"telegram_file_id": "cover"}, item],
            },
            carrier_id=7,
        )
        with patch(
            f"{_MODULE}._resolve_file_path", AsyncMock(return_value="photos/item.jpg")
        ):
            resp, http = self._request([album], viewable=[album])

        assert resp.status_code == 200, resp.text
        assert http.get.await_args.args[0].endswith("/photos/item.jpg")
        saved = album.content_attributes
        assert saved["telegram_file_path"] == "photos/cover.jpg"
        assert saved["attachments"][1]["telegram_file_path"] == "photos/item.jpg"
        assert "telegram_file_path" not in item  # the stored dict is not mutated
        album.save.assert_awaited_once()

    def test_a_failed_download_does_not_log_the_bot_token(self):
        msg = _make_uc_message(
            {"telegram_file_id": "abc123", "telegram_file_path": "photos/f.jpg"}
        )
        result = MagicMock()
        result.all = MagicMock(return_value=[msg])
        db = AsyncMock()
        db.exec = AsyncMock(return_value=result)
        http_mock = AsyncMock()
        http_mock.get = AsyncMock(side_effect=httpx.ConnectError("down"))
        http_ctx = MagicMock()
        http_ctx.__aenter__ = AsyncMock(return_value=http_mock)
        http_ctx.__aexit__ = AsyncMock(return_value=False)
        with (
            _auth_ok(),
            patch(_SETTINGS_PATCH, return_value=_make_mock_settings("SECRET-TOKEN")),
            patch(_HTTPX_PATCH, return_value=http_ctx),
            patch(f"{_MODULE}.logger") as log,
        ):
            resp = TestClient(_build_app(db), raise_server_exceptions=False).get(
                "/attachments/telegram/abc123"
            )

        assert resp.status_code == 502
        assert log.warning.called
        assert "SECRET-TOKEN" not in repr(log.warning.call_args_list)
