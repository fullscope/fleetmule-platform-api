"""Unit tests for SendSmsService."""

from __future__ import annotations

from unittest.mock import AsyncMock, MagicMock, patch

import pytest
from fastapi import HTTPException
from fleetmule_core.models.uc_contact import UcContact
from fleetmule_core.models.uc_conversation import UcConversation
from fleetmule_core.models.uc_message import (
    ChannelType,
    ContentType,
    MessageStatus,
    MessageType,
    UcMessage,
)

from src.services.unifiedchat_service.builders.message_builder import MessageBuilder
from src.services.unifiedchat_service.providers.twilio_provider import (
    TwilioAuthenticationError,
    TwilioDeliveryError,
    TwilioInvalidNumberError,
    TwilioNotConfiguredError,
)
from src.services.unifiedchat_service.sms import send as send_module
from src.services.unifiedchat_service.sms.send import SendSmsService


def make_conversation(carrier_id: int = 5) -> MagicMock:
    conv = MagicMock(spec=UcConversation)
    conv.id = 1
    conv.carrier_id = carrier_id
    conv.contact_id = 20
    return conv


def make_message() -> MagicMock:
    msg = MagicMock(spec=UcMessage)
    msg.id = 1
    return msg


def mock_inbox(phone_number: str | None = "+15550000000") -> MagicMock:
    inbox = MagicMock()
    inbox.id = 10
    inbox.phone_number = phone_number
    return inbox


def _service(inbox=None, conversation=None) -> SendSmsService:
    db = AsyncMock()
    # The contact's numbers by inbox (``reply_phone_for_contact``): none, so
    # the reply goes to ``contact.phone_number``.
    db.exec = AsyncMock(return_value=MagicMock(all=MagicMock(return_value=[])))
    return SendSmsService(
        db=db,
        inbox=inbox or mock_inbox(),
        conversation=conversation or make_conversation(),
    )


def _twilio_service(*, send_sms_return=None, send_sms_side_effect=None) -> MagicMock:
    """Build a mock TwilioService whose send_sms is an AsyncMock."""
    svc = MagicMock()
    svc.send_sms = AsyncMock(
        return_value=send_sms_return,
        side_effect=send_sms_side_effect,
    )
    return svc


class TestSendSmsPreflightChecks:
    async def test_raises_503_when_twilio_not_configured(self):
        svc = _service()
        contact = MagicMock()
        contact.phone_number = "+15551234567"
        twilio_svc = _twilio_service(
            send_sms_side_effect=TwilioNotConfiguredError("not configured")
        )

        with (
            patch.object(
                UcContact, "find", new_callable=AsyncMock, return_value=contact
            ),
            patch.object(
                send_module, "get_twilio_service_for_inbox", return_value=twilio_svc
            ),
        ):
            with pytest.raises(HTTPException) as exc:
                await svc.send_text(content="hi", sender_id=1)
        assert exc.value.status_code == 503

    async def test_raises_400_when_contact_has_no_phone(self):
        svc = _service()
        contact = MagicMock()
        contact.phone_number = None

        with patch.object(
            UcContact, "find", new_callable=AsyncMock, return_value=contact
        ):
            with pytest.raises(HTTPException) as exc:
                await svc.send_text(content="hi", sender_id=1)
        assert exc.value.status_code == 400

    async def test_raises_400_when_contact_missing(self):
        svc = _service()
        with patch.object(UcContact, "find", new_callable=AsyncMock, return_value=None):
            with pytest.raises(HTTPException) as exc:
                await svc.send_text(content="hi", sender_id=1)
        assert exc.value.status_code == 400


class TestSendSmsHappyPath:
    async def test_persists_outgoing_message_with_expected_fields(self):
        svc = _service()
        contact = MagicMock()
        contact.phone_number = "+15551234567"

        twilio_msg = MagicMock(sid="SMsent123")
        twilio_svc = _twilio_service(send_sms_return=twilio_msg)

        msg = make_message()
        create_mock = AsyncMock(return_value=msg)

        with (
            patch.object(
                UcContact, "find", new_callable=AsyncMock, return_value=contact
            ),
            patch.object(
                send_module, "get_twilio_service_for_inbox", return_value=twilio_svc
            ),
            patch.object(MessageBuilder, "create", create_mock),
        ):
            await svc.send_text(
                content="hi",
                sender_id=7,
                content_attributes={"foo": "bar"},
                sender_name="Alice",
                sender_email="alice@test.com",
            )

        # Verify send_sms was called with correct args
        twilio_svc.send_sms.assert_awaited_once()
        call_kwargs = twilio_svc.send_sms.call_args.kwargs
        assert call_kwargs["to_phone"] == "+15551234567"
        assert call_kwargs["from_phone"] == "+15550000000"
        assert call_kwargs["body"] == "hi"

        # Persisted message
        kwargs = create_mock.call_args[1]
        assert kwargs["content"] == "hi"
        assert kwargs["content_type"] == ContentType.text
        assert kwargs["message_type"] == MessageType.outgoing
        assert kwargs["sender_id"] == 7
        assert kwargs["source_id"] == "SMsent123"
        assert kwargs["channel_type"] == ChannelType.sms
        assert kwargs["content_attributes"] == {"foo": "bar"}
        assert kwargs["status"] == MessageStatus.sent
        assert kwargs["sender_name"] == "Alice"
        assert kwargs["sender_email"] == "alice@test.com"

    async def test_passes_none_from_phone_when_inbox_has_none(self):
        """When the inbox has no phone_number the service forwards ``None``
        and lets the provider fall back to its configured platform number."""
        svc = _service(inbox=mock_inbox(phone_number=None))
        contact = MagicMock()
        contact.phone_number = "+15551234567"

        twilio_svc = _twilio_service(send_sms_return=MagicMock(sid="SMabc"))

        with (
            patch.object(
                UcContact, "find", new_callable=AsyncMock, return_value=contact
            ),
            patch.object(
                send_module, "get_twilio_service_for_inbox", return_value=twilio_svc
            ),
            patch.object(
                MessageBuilder,
                "create",
                new_callable=AsyncMock,
                return_value=make_message(),
            ),
        ):
            await svc.send_text(content="hi", sender_id=1)

        call_kwargs = twilio_svc.send_sms.call_args.kwargs
        assert call_kwargs["from_phone"] is None


class TestSendSmsTransportContent:
    """``transport_content`` (the signed text) is sent; plain ``content`` is
    persisted."""

    async def test_signed_text_sent_but_plain_content_persisted(self):
        svc = _service()
        contact = MagicMock()
        contact.phone_number = "+15551234567"
        twilio_svc = _twilio_service(send_sms_return=MagicMock(sid="SMx"))
        create_mock = AsyncMock(return_value=make_message())

        with (
            patch.object(
                UcContact, "find", new_callable=AsyncMock, return_value=contact
            ),
            patch.object(
                send_module, "get_twilio_service_for_inbox", return_value=twilio_svc
            ),
            patch.object(MessageBuilder, "create", create_mock),
        ):
            await svc.send_text(
                content="hi",
                sender_id=1,
                transport_content="hi\n\nAlice\nRecruiter",
            )

        # The signed body goes over the wire...
        assert twilio_svc.send_sms.call_args.kwargs["body"] == "hi\n\nAlice\nRecruiter"
        # ...the persisted message stays plain.
        assert create_mock.call_args[1]["content"] == "hi"

    async def test_falls_back_to_content_when_no_transport_content(self):
        svc = _service()
        contact = MagicMock()
        contact.phone_number = "+15551234567"
        twilio_svc = _twilio_service(send_sms_return=MagicMock(sid="SMy"))

        with (
            patch.object(
                UcContact, "find", new_callable=AsyncMock, return_value=contact
            ),
            patch.object(
                send_module, "get_twilio_service_for_inbox", return_value=twilio_svc
            ),
            patch.object(
                MessageBuilder,
                "create",
                new_callable=AsyncMock,
                return_value=make_message(),
            ),
        ):
            await svc.send_text(content="hi", sender_id=1)

        assert twilio_svc.send_sms.call_args.kwargs["body"] == "hi"


def mock_upload_file(
    filename: str = "photo.jpg",
    content_type: str = "image/jpeg",
    content: bytes = b"bytes",
) -> MagicMock:
    f = MagicMock()
    f.filename = filename
    f.content_type = content_type
    f.read = AsyncMock(return_value=content)
    return f


class TestSendMms:
    async def test_over_the_twilio_cap_is_refused_before_upload_or_send(self):
        svc = _service()
        contact = MagicMock()
        contact.phone_number = "+15551234567"
        twilio_svc = _twilio_service()
        upload_mock = MagicMock()
        # Each under Twilio's 5 MB per-message cap; together over it.
        half = b"x" * (3 * 1024 * 1024)
        unread = mock_upload_file()

        with (
            patch.object(
                UcContact, "find", new_callable=AsyncMock, return_value=contact
            ),
            patch.object(
                send_module, "get_twilio_service_for_inbox", return_value=twilio_svc
            ),
            patch.object(send_module, "upload_outbound_mms_file", upload_mock),
        ):
            with pytest.raises(HTTPException) as exc:
                await svc.send_media(
                    files=[
                        mock_upload_file(content=half),
                        mock_upload_file(content=half),
                        unread,
                    ],
                    caption="look",
                    sender_id=7,
                )

        assert exc.value.status_code == 413
        assert "5 MB" in exc.value.detail
        upload_mock.assert_not_called()
        twilio_svc.send_sms.assert_not_awaited()
        # Reading stopped at the file that crossed the cap.
        unread.read.assert_not_awaited()

    async def test_uploads_media_and_persists_image_message(self):
        svc = _service()
        contact = MagicMock()
        contact.phone_number = "+15551234567"

        twilio_msg = MagicMock(sid="MMsent1")
        twilio_svc = _twilio_service(send_sms_return=twilio_msg)

        stored_meta = {
            "attachment_id": "att1",
            "s3_key": "clients/5/unifiedchat/inbox/10/sent/att1/photo.jpg",
            "content_type": "image/jpeg",
            "mime_type": "image/jpeg",
            "filename": "photo.jpg",
            "file_name": "photo.jpg",
            "size": 5,
            "file_size": 5,
        }
        upload_mock = MagicMock(return_value=(stored_meta, "https://s3/presigned"))
        create_mock = AsyncMock(return_value=make_message())

        with (
            patch.object(
                UcContact, "find", new_callable=AsyncMock, return_value=contact
            ),
            patch.object(
                send_module, "get_twilio_service_for_inbox", return_value=twilio_svc
            ),
            patch.object(send_module, "upload_outbound_mms_file", upload_mock),
            patch.object(MessageBuilder, "create", create_mock),
        ):
            await svc.send_media(
                files=[mock_upload_file()],
                caption="look",
                sender_id=7,
                sender_name="Alice",
                sender_email="alice@test.com",
            )

        # Twilio received the presigned media URL as MMS media.
        call_kwargs = twilio_svc.send_sms.call_args.kwargs
        assert call_kwargs["to_phone"] == "+15551234567"
        assert call_kwargs["body"] == "look"
        assert call_kwargs["media_urls"] == ["https://s3/presigned"]

        # The persisted message is an image carrying S3-backed attachment meta.
        kwargs = create_mock.call_args[1]
        assert kwargs["content"] == "look"
        assert kwargs["content_type"] == ContentType.image
        assert kwargs["message_type"] == MessageType.outgoing
        assert kwargs["source_id"] == "MMsent1"
        assert kwargs["channel_type"] == ChannelType.sms
        assert kwargs["content_attributes"]["num_media"] == 1
        assert kwargs["content_attributes"]["attachments"] == [stored_meta]

    async def test_non_image_mime_persists_file_content_type(self):
        svc = _service()
        contact = MagicMock()
        contact.phone_number = "+15551234567"
        twilio_svc = _twilio_service(send_sms_return=MagicMock(sid="MMpdf"))

        pdf_meta = {
            "attachment_id": "att2",
            "s3_key": "clients/5/unifiedchat/inbox/10/sent/att2/doc.pdf",
            "content_type": "application/pdf",
            "mime_type": "application/pdf",
            "filename": "doc.pdf",
        }
        upload_mock = MagicMock(return_value=(pdf_meta, "https://s3/pdf"))
        create_mock = AsyncMock(return_value=make_message())

        with (
            patch.object(
                UcContact, "find", new_callable=AsyncMock, return_value=contact
            ),
            patch.object(
                send_module, "get_twilio_service_for_inbox", return_value=twilio_svc
            ),
            patch.object(send_module, "upload_outbound_mms_file", upload_mock),
            patch.object(MessageBuilder, "create", create_mock),
        ):
            await svc.send_media(
                files=[mock_upload_file("doc.pdf", "application/pdf")],
                caption="",
                sender_id=1,
            )

        assert create_mock.call_args[1]["content_type"] == ContentType.file
        # Empty caption persists as ``None`` (no text bubble).
        assert create_mock.call_args[1]["content"] is None

    async def test_raises_502_when_s3_upload_fails(self):
        svc = _service()
        contact = MagicMock()
        contact.phone_number = "+15551234567"
        twilio_svc = _twilio_service()
        upload_mock = MagicMock(return_value=None)

        with (
            patch.object(
                UcContact, "find", new_callable=AsyncMock, return_value=contact
            ),
            patch.object(
                send_module, "get_twilio_service_for_inbox", return_value=twilio_svc
            ),
            patch.object(send_module, "upload_outbound_mms_file", upload_mock),
        ):
            with pytest.raises(HTTPException) as exc:
                await svc.send_media(
                    files=[mock_upload_file()], caption="x", sender_id=1
                )
        assert exc.value.status_code == 502
        # Twilio is never called when media can't be stored.
        twilio_svc.send_sms.assert_not_awaited()


class TestSendSmsTwilioErrors:
    async def test_maps_auth_failure_to_502(self):
        svc = _service()
        contact = MagicMock()
        contact.phone_number = "+15551234567"

        twilio_svc = _twilio_service(
            send_sms_side_effect=TwilioAuthenticationError("auth failed")
        )

        with (
            patch.object(
                UcContact, "find", new_callable=AsyncMock, return_value=contact
            ),
            patch.object(
                send_module, "get_twilio_service_for_inbox", return_value=twilio_svc
            ),
        ):
            with pytest.raises(HTTPException) as exc:
                await svc.send_text(content="hi", sender_id=1)
        assert exc.value.status_code == 502

    async def test_maps_invalid_number_error_to_400(self):
        svc = _service()
        contact = MagicMock()
        contact.phone_number = "+15551234567"

        twilio_svc = _twilio_service(
            send_sms_side_effect=TwilioInvalidNumberError("invalid number")
        )

        with (
            patch.object(
                UcContact, "find", new_callable=AsyncMock, return_value=contact
            ),
            patch.object(
                send_module, "get_twilio_service_for_inbox", return_value=twilio_svc
            ),
        ):
            with pytest.raises(HTTPException) as exc:
                await svc.send_text(content="hi", sender_id=1)
        assert exc.value.status_code == 400

    async def test_maps_delivery_errors_to_502(self):
        svc = _service()
        contact = MagicMock()
        contact.phone_number = "+15551234567"

        twilio_svc = _twilio_service(
            send_sms_side_effect=TwilioDeliveryError("delivery failed")
        )

        with (
            patch.object(
                UcContact, "find", new_callable=AsyncMock, return_value=contact
            ),
            patch.object(
                send_module, "get_twilio_service_for_inbox", return_value=twilio_svc
            ),
        ):
            with pytest.raises(HTTPException) as exc:
                await svc.send_text(content="hi", sender_id=1)
        assert exc.value.status_code == 502


class TestSmsSendService:
    def test_each_phone_provider_gets_its_own_sender(self):
        from src.services.unifiedchat_service.ringcentral_sms.send import (
            RingCentralSendSmsService,
        )

        rc_inbox = mock_inbox()
        rc_inbox.additional_attributes = {
            "channels": {"phone": {"provider": "ringcentral"}}
        }
        twilio_inbox = mock_inbox()
        twilio_inbox.additional_attributes = {}
        conversation = make_conversation()

        rc = send_module.sms_send_service(AsyncMock(), rc_inbox, conversation, rc_inbox)
        twilio = send_module.sms_send_service(
            AsyncMock(), twilio_inbox, conversation, twilio_inbox
        )

        assert isinstance(rc, RingCentralSendSmsService)
        assert rc.transport_inbox is rc_inbox
        assert type(twilio) is SendSmsService


class TestSendMmsTypesFromBytes:
    """The stored type is what the attachment proxy serves (ENG-1041)."""

    async def test_markup_labelled_as_an_image_is_stored_as_html(self):
        svc = _service()
        contact = MagicMock()
        contact.phone_number = "+15551234567"
        twilio_svc = _twilio_service(send_sms_return=MagicMock(sid="MMhtml"))
        upload_mock = MagicMock(
            return_value=({"attachment_id": "a", "s3_key": "k"}, "https://s3/x")
        )

        with (
            patch.object(
                UcContact, "find", new_callable=AsyncMock, return_value=contact
            ),
            patch.object(
                send_module, "get_twilio_service_for_inbox", return_value=twilio_svc
            ),
            patch.object(send_module, "upload_outbound_mms_file", upload_mock),
            patch.object(
                MessageBuilder, "create", AsyncMock(return_value=make_message())
            ),
        ):
            await svc.send_media(
                files=[
                    mock_upload_file(
                        "pic.jpg", "image/jpeg", b"<!DOCTYPE html><html>x</html>"
                    )
                ],
                caption="",
                sender_id=1,
            )

        assert upload_mock.call_args.kwargs["content_type"] == "text/html"
