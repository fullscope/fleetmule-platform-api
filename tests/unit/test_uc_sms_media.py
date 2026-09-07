"""Unit tests for the SMS/MMS S3 media helpers."""

from __future__ import annotations

from unittest.mock import AsyncMock, MagicMock, patch

import httpx

from src.services.unifiedchat_service.sms import media as media_module
from src.services.unifiedchat_service.sms.media import (
    persist_inbound_mms_media,
    upload_outbound_mms_file,
)

_AUTH_PATCH = f"{media_module.__name__}.get_twilio_basic_auth_for_inbox"
# S3 storage lives in the neutral mms_media module that sms/media delegates to.
_S3_PATCH = "src.services.unifiedchat_service.mms_media.get_s3_service"
_HTTPX_PATCH = f"{media_module.__name__}.httpx.AsyncClient"


def _http_ctx(get_mock: AsyncMock) -> MagicMock:
    http = AsyncMock()
    http.get = get_mock
    ctx = MagicMock()
    ctx.__aenter__ = AsyncMock(return_value=http)
    ctx.__aexit__ = AsyncMock(return_value=False)
    return ctx


def _resp(status_code: int = 200, content: bytes = b"img", ctype: str = "image/jpeg"):
    resp = MagicMock(spec=httpx.Response)
    resp.status_code = status_code
    resp.content = content
    resp.headers = {"content-type": ctype}
    return resp


def _mock_inbox() -> MagicMock:
    inbox = MagicMock()
    inbox.id = 1
    return inbox


class TestPersistInboundMmsMedia:
    async def test_downloads_and_uploads_to_s3(self):
        s3 = MagicMock()
        s3.upload_file = MagicMock(return_value=True)
        get_mock = AsyncMock(return_value=_resp(200, b"jpeg-bytes", "image/jpeg"))

        with (
            patch(_AUTH_PATCH, return_value=("SID", "TOKEN")),
            patch(_S3_PATCH, return_value=s3),
            patch(_HTTPX_PATCH, return_value=_http_ctx(get_mock)),
        ):
            result = await persist_inbound_mms_media(
                transport_inbox=_mock_inbox(),
                carrier_id=5,
                inbox_id=10,
                media=[
                    {"url": "https://api.twilio.com/m/abc", "mime_type": "image/jpeg"}
                ],
            )

        assert len(result) == 1
        att = result[0]
        assert att["content_type"] == "image/jpeg"
        assert att["size"] == len(b"jpeg-bytes")
        assert att["s3_key"].startswith("clients/5/unifiedchat/inbox/10/received/")
        assert att["s3_key"].endswith(".jpg")
        assert "url" not in att
        # Basic auth was used for the Twilio host download.
        assert get_mock.call_args.kwargs["auth"] == ("SID", "TOKEN")
        s3.upload_file.assert_called_once()

    async def test_returns_empty_when_no_twilio_auth(self):
        with patch(_AUTH_PATCH, return_value=None):
            result = await persist_inbound_mms_media(
                transport_inbox=_mock_inbox(),
                carrier_id=5,
                inbox_id=10,
                media=[
                    {"url": "https://api.twilio.com/m/abc", "mime_type": "image/jpeg"}
                ],
            )
        assert result == []

    async def test_skips_item_on_download_failure(self):
        s3 = MagicMock()
        s3.upload_file = MagicMock(return_value=True)
        get_mock = AsyncMock(return_value=_resp(404, b"", "text/plain"))

        with (
            patch(_AUTH_PATCH, return_value=("SID", "TOKEN")),
            patch(_S3_PATCH, return_value=s3),
            patch(_HTTPX_PATCH, return_value=_http_ctx(get_mock)),
        ):
            result = await persist_inbound_mms_media(
                transport_inbox=_mock_inbox(),
                carrier_id=5,
                inbox_id=10,
                media=[
                    {"url": "https://api.twilio.com/m/abc", "mime_type": "image/jpeg"}
                ],
            )

        assert result == []
        s3.upload_file.assert_not_called()

    async def test_skips_item_when_too_large(self):
        s3 = MagicMock()
        s3.upload_file = MagicMock(return_value=True)
        big = b"x" * (media_module.MAX_MMS_BYTES + 1)
        get_mock = AsyncMock(return_value=_resp(200, big, "image/jpeg"))

        with (
            patch(_AUTH_PATCH, return_value=("SID", "TOKEN")),
            patch(_S3_PATCH, return_value=s3),
            patch(_HTTPX_PATCH, return_value=_http_ctx(get_mock)),
        ):
            result = await persist_inbound_mms_media(
                transport_inbox=_mock_inbox(),
                carrier_id=5,
                inbox_id=10,
                media=[
                    {"url": "https://api.twilio.com/m/x", "mime_type": "image/jpeg"}
                ],
            )

        assert result == []
        s3.upload_file.assert_not_called()


class TestUploadOutboundMmsFile:
    def test_uploads_and_returns_presigned_url(self):
        s3 = MagicMock()
        s3.upload_file = MagicMock(return_value=True)
        s3.get_presigned_download_url = MagicMock(return_value="https://s3/presigned")

        with patch(_S3_PATCH, return_value=s3):
            result = upload_outbound_mms_file(
                carrier_id=5,
                inbox_id=10,
                filename="photo.jpg",
                content=b"jpeg",
                content_type="image/jpeg",
            )

        assert result is not None
        meta, presigned = result
        assert presigned == "https://s3/presigned"
        assert meta["content_type"] == "image/jpeg"
        assert meta["size"] == 4
        assert meta["s3_key"].startswith("clients/5/unifiedchat/inbox/10/sent/")
        assert meta["filename"] == "photo.jpg"

    def test_returns_none_when_upload_fails(self):
        s3 = MagicMock()
        s3.upload_file = MagicMock(return_value=False)

        with patch(_S3_PATCH, return_value=s3):
            result = upload_outbound_mms_file(
                carrier_id=5,
                inbox_id=10,
                filename="photo.jpg",
                content=b"jpeg",
                content_type="image/jpeg",
            )

        assert result is None

    def test_returns_none_when_presign_fails(self):
        s3 = MagicMock()
        s3.upload_file = MagicMock(return_value=True)
        s3.get_presigned_download_url = MagicMock(return_value=None)

        with patch(_S3_PATCH, return_value=s3):
            result = upload_outbound_mms_file(
                carrier_id=5,
                inbox_id=10,
                filename="photo.jpg",
                content=b"jpeg",
                content_type="image/jpeg",
            )

        assert result is None


class TestMarkupIsNeverServedInline:
    """An .html attachment must not be reachable as a live page.

    Two independent guards: the stored object carries an inert type plus an
    attachment disposition, and the presigned URL — which overrides the
    object's headers — refuses ``inline`` for markup.
    """

    def test_stored_markup_carries_inert_headers(self):
        from src.services.unifiedchat_service.mms_media import store_mms_bytes

        s3 = MagicMock()
        s3.upload_file.return_value = True

        with patch(_S3_PATCH, return_value=s3):
            store_mms_bytes(
                content=b"<html><script>alert(1)</script></html>",
                mime="text/html",
                filename="payload.html",
                carrier_id=1,
                inbox_id=1,
                direction="received",
            )

        args, kwargs = s3.upload_file.call_args
        assert args[2] == "text/plain; charset=utf-8"
        assert kwargs["content_disposition"] == "attachment"

    def test_presigned_markup_url_is_not_inline(self):
        from src.services.unifiedchat_service.mms_media import presign_mms_download

        s3 = MagicMock()
        s3.get_presigned_download_url.return_value = "https://s3.test/signed"

        with patch(_S3_PATCH, return_value=s3):
            presign_mms_download("k", "payload.html", "text/html")

        assert (
            s3.get_presigned_download_url.call_args.kwargs["disposition"]
            == "attachment"
        )

    def test_presigned_image_url_stays_inline(self):
        from src.services.unifiedchat_service.mms_media import presign_mms_download

        s3 = MagicMock()
        s3.get_presigned_download_url.return_value = "https://s3.test/signed"

        with patch(_S3_PATCH, return_value=s3):
            presign_mms_download("k", "photo.jpg", "image/jpeg")

        assert s3.get_presigned_download_url.call_args.kwargs["disposition"] == "inline"
