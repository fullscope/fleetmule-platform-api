"""Unit tests for RingCentral MMS: provider, inbound persistence, outbound send."""

from __future__ import annotations

import json
from unittest.mock import AsyncMock, MagicMock, patch

import httpx
import pytest
from fastapi import HTTPException
from fleetmule_core.models.uc_contact import UcContact
from fleetmule_core.models.uc_inbox import UcInboxType
from fleetmule_core.models.uc_message import ChannelType, ContentType, MessageType

from src.services.unifiedchat_service.builders.message_builder import MessageBuilder
from src.services.unifiedchat_service.providers.ringcentral_provider import (
    RingCentralDeliveryError,
    RingCentralService,
)
from src.services.unifiedchat_service.ringcentral_sms import media as rc_media_module
from src.services.unifiedchat_service.ringcentral_sms import send as rc_send_module
from src.services.unifiedchat_service.ringcentral_sms.media import (
    persist_inbound_rc_mms_media,
)
from src.services.unifiedchat_service.ringcentral_sms.send import (
    RingCentralSendSmsService,
)

_PROVIDER = "src.services.unifiedchat_service.providers.ringcentral_provider"
_RC_MEDIA_S3 = "src.services.unifiedchat_service.mms_media.get_s3_service"


def _http_ctx(*, post=None, get=None) -> MagicMock:
    client = AsyncMock()
    if post is not None:
        client.post = post
    if get is not None:
        client.get = get
    ctx = MagicMock()
    ctx.__aenter__ = AsyncMock(return_value=client)
    ctx.__aexit__ = AsyncMock(return_value=False)
    return ctx


def _resp(
    status_code: int = 200, content: bytes = b"data", json_body=None
) -> MagicMock:
    resp = MagicMock(spec=httpx.Response)
    resp.status_code = status_code
    resp.content = content
    resp.text = ""
    resp.json = MagicMock(return_value=json_body if json_body is not None else {})
    return resp


def _rc_service() -> RingCentralService:
    inbox = MagicMock()
    inbox.type = UcInboxType.custom
    svc = RingCentralService(inbox=inbox)
    # Pre-seed creds so server_url/from_number/extension resolve without I/O.
    svc._creds_cache = {
        "ringcentral_server_url": "https://rc.test",
        "ringcentral_phone_number": "+15550000000",
        "ringcentral_extension": "~",
    }
    return svc


class TestRingCentralSendMms:
    async def test_posts_multipart_request_and_attachments(self):
        svc = _rc_service()
        post = AsyncMock(return_value=_resp(200, json_body={"id": "9001"}))

        with (
            patch.object(
                svc, "_get_access_token", new_callable=AsyncMock, return_value="tok"
            ),
            patch(f"{_PROVIDER}.httpx.AsyncClient", return_value=_http_ctx(post=post)),
        ):
            result = await svc.send_mms(
                to_phone="+15551234567",
                body="hello",
                attachments=[("photo.jpg", b"imgbytes", "image/jpeg")],
            )

        assert result == {"id": "9001"}
        # POST to the /mms endpoint with a bearer header.
        call = post.call_args
        assert call.args[0].endswith("/restapi/v1.0/account/~/extension/~/mms")
        assert call.kwargs["headers"]["Authorization"] == "Bearer tok"

        files = call.kwargs["files"]
        # First part is the JSON request; the rest are attachment parts.
        assert files[0][0] == "request"
        req_json = json.loads(files[0][1][1])
        assert req_json["to"] == [{"phoneNumber": "+15551234567"}]
        assert req_json["text"] == "hello"
        assert files[1][0] == "attachment"
        assert files[1][1] == ("photo.jpg", b"imgbytes", "image/jpeg")

    async def test_raises_when_no_attachments(self):
        svc = _rc_service()
        with patch.object(
            svc, "_get_access_token", new_callable=AsyncMock, return_value="tok"
        ):
            with pytest.raises(RingCentralDeliveryError):
                await svc.send_mms(to_phone="+15551234567", body="x", attachments=[])


class TestRingCentralFetchAttachmentMedia:
    async def test_returns_content_on_200(self):
        svc = _rc_service()
        get = AsyncMock(return_value=_resp(200, content=b"jpeg-bytes"))
        with (
            patch.object(
                svc, "_get_access_token", new_callable=AsyncMock, return_value="tok"
            ),
            patch(f"{_PROVIDER}.httpx.AsyncClient", return_value=_http_ctx(get=get)),
        ):
            content = await svc.fetch_attachment_media("https://rc.test/att/1")

        assert content == b"jpeg-bytes"
        assert get.call_args.kwargs["headers"]["Authorization"] == "Bearer tok"

    async def test_raises_on_error_status(self):
        svc = _rc_service()
        get = AsyncMock(return_value=_resp(404, content=b""))
        with (
            patch.object(
                svc, "_get_access_token", new_callable=AsyncMock, return_value="tok"
            ),
            patch(f"{_PROVIDER}.httpx.AsyncClient", return_value=_http_ctx(get=get)),
        ):
            with pytest.raises(RingCentralDeliveryError):
                await svc.fetch_attachment_media("https://rc.test/att/1")


class TestPersistInboundRcMmsMedia:
    async def test_downloads_and_stores_to_s3(self):
        service = MagicMock()
        service.fetch_attachment_media = AsyncMock(return_value=b"jpeg-bytes")
        s3 = MagicMock()
        s3.upload_file = MagicMock(return_value=True)

        with patch(_RC_MEDIA_S3, return_value=s3):
            result = await persist_inbound_rc_mms_media(
                service=service,
                carrier_id=5,
                inbox_id=10,
                media=[{"url": "https://rc.test/att/1", "mime_type": "image/jpeg"}],
            )

        assert len(result) == 1
        att = result[0]
        assert att["content_type"] == "image/jpeg"
        assert att["s3_key"].startswith("clients/5/unifiedchat/inbox/10/received/")
        assert "url" not in att
        s3.upload_file.assert_called_once()

    async def test_skips_item_on_download_error(self):
        from src.services.unifiedchat_service.providers.ringcentral_provider import (
            RingCentralServiceError,
        )

        service = MagicMock()
        service.fetch_attachment_media = AsyncMock(
            side_effect=RingCentralServiceError("boom")
        )
        s3 = MagicMock()
        s3.upload_file = MagicMock(return_value=True)

        with patch(_RC_MEDIA_S3, return_value=s3):
            result = await persist_inbound_rc_mms_media(
                service=service,
                carrier_id=5,
                inbox_id=10,
                media=[{"url": "https://rc.test/att/1", "mime_type": "image/jpeg"}],
            )

        assert result == []
        s3.upload_file.assert_not_called()

    async def test_skips_item_when_too_large(self):
        service = MagicMock()
        big = b"x" * (rc_media_module.MAX_MMS_BYTES + 1)
        service.fetch_attachment_media = AsyncMock(return_value=big)
        s3 = MagicMock()
        s3.upload_file = MagicMock(return_value=True)

        with patch(_RC_MEDIA_S3, return_value=s3):
            result = await persist_inbound_rc_mms_media(
                service=service,
                carrier_id=5,
                inbox_id=10,
                media=[{"url": "https://rc.test/att/1", "mime_type": "image/jpeg"}],
            )

        assert result == []
        s3.upload_file.assert_not_called()


def _mock_upload_file(
    filename: str = "photo.jpg",
    content_type: str = "image/jpeg",
    content: bytes = b"imgbytes",
) -> MagicMock:
    f = MagicMock()
    f.filename = filename
    f.content_type = content_type
    f.read = AsyncMock(return_value=content)
    return f


def _send_service() -> RingCentralSendSmsService:
    db = AsyncMock()
    # The contact's numbers by inbox (``reply_phone_for_contact``): none, so
    # the reply goes to ``contact.phone_number``.
    db.exec = AsyncMock(return_value=MagicMock(all=MagicMock(return_value=[])))
    inbox = MagicMock()
    inbox.id = 10
    inbox.phone_number = "+15550000000"
    conversation = MagicMock()
    conversation.id = 1
    conversation.carrier_id = 5
    conversation.contact_id = 20
    return RingCentralSendSmsService(db=db, inbox=inbox, conversation=conversation)


def _meta(mime: str = "image/jpeg", filename: str = "photo.jpg") -> dict:
    return {
        "attachment_id": "att1",
        "s3_key": f"clients/5/unifiedchat/inbox/10/sent/att1/{filename}",
        "content_type": mime,
        "mime_type": mime,
        "filename": filename,
        "file_name": filename,
        "size": 8,
        "file_size": 8,
    }


class TestRingCentralSendMedia:
    async def test_stores_media_and_persists_image_message(self):
        svc = _send_service()
        contact = MagicMock()
        contact.phone_number = "+15551234567"
        rc_svc = MagicMock()
        rc_svc.from_number = "+15550000000"
        rc_svc.send_mms = AsyncMock(return_value={"id": "7001"})
        create_mock = AsyncMock(return_value=MagicMock(id=1))

        with (
            patch.object(
                UcContact, "find", new_callable=AsyncMock, return_value=contact
            ),
            patch.object(
                rc_send_module,
                "get_ringcentral_service_for_inbox",
                return_value=rc_svc,
            ),
            patch.object(
                rc_send_module, "store_mms_bytes", MagicMock(return_value=_meta())
            ),
            patch.object(MessageBuilder, "create", create_mock),
        ):
            await svc.send_media(
                files=[_mock_upload_file()],
                caption="look",
                sender_id=7,
                sender_name="Alice",
                sender_email="alice@test.com",
            )

        # RC got the file bytes as an attachment tuple.
        send_kwargs = rc_svc.send_mms.call_args.kwargs
        assert send_kwargs["to_phone"] == "+15551234567"
        assert send_kwargs["body"] == "look"
        assert send_kwargs["attachments"] == [("photo.jpg", b"imgbytes", "image/jpeg")]

        kwargs = create_mock.call_args[1]
        assert kwargs["content"] == "look"
        assert kwargs["content_type"] == ContentType.image
        assert kwargs["message_type"] == MessageType.outgoing
        assert kwargs["source_id"] == "7001"
        assert kwargs["channel_type"] == ChannelType.sms
        assert kwargs["content_attributes"]["num_media"] == 1
        assert kwargs["content_attributes"]["attachments"] == [_meta()]

    async def test_raises_413_when_over_total_limit(self):
        svc = _send_service()
        contact = MagicMock()
        contact.phone_number = "+15551234567"
        rc_svc = MagicMock()
        rc_svc.send_mms = AsyncMock()
        store = MagicMock(return_value=_meta())
        # Each under RC's 1.5 MB total cap; together over it.
        half = b"x" * 800_000

        with (
            patch.object(
                UcContact, "find", new_callable=AsyncMock, return_value=contact
            ),
            patch.object(
                rc_send_module,
                "get_ringcentral_service_for_inbox",
                return_value=rc_svc,
            ),
            patch.object(rc_send_module, "store_mms_bytes", store),
        ):
            with pytest.raises(HTTPException) as exc:
                await svc.send_media(
                    files=[
                        _mock_upload_file(content=half),
                        _mock_upload_file(content=half),
                    ],
                    caption="x",
                    sender_id=1,
                )
        assert exc.value.status_code == 413
        rc_svc.send_mms.assert_not_awaited()
        # Refused before anything was stored.
        store.assert_not_called()

    async def test_raises_502_when_s3_store_fails(self):
        svc = _send_service()
        contact = MagicMock()
        contact.phone_number = "+15551234567"
        rc_svc = MagicMock()
        rc_svc.send_mms = AsyncMock()

        with (
            patch.object(
                UcContact, "find", new_callable=AsyncMock, return_value=contact
            ),
            patch.object(
                rc_send_module,
                "get_ringcentral_service_for_inbox",
                return_value=rc_svc,
            ),
            patch.object(
                rc_send_module, "store_mms_bytes", MagicMock(return_value=None)
            ),
        ):
            with pytest.raises(HTTPException) as exc:
                await svc.send_media(
                    files=[_mock_upload_file()], caption="x", sender_id=1
                )
        assert exc.value.status_code == 502
        rc_svc.send_mms.assert_not_awaited()
