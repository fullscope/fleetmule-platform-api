"""Unit tests for SendTelegramService."""

from __future__ import annotations

import io
from unittest.mock import AsyncMock, MagicMock, patch

import pytest
from fastapi import HTTPException, UploadFile
from fleetmule_core.models.uc_contact import UcContact
from fleetmule_core.models.uc_conversation import UcConversation
from fleetmule_core.models.uc_message import (
    ChannelType,
    ContentType,
    MessageStatus,
    MessageType,
    UcMessage,
)
from pydantic import SecretStr

from src.services.unifiedchat_service.builders.message_builder import MessageBuilder
from src.services.unifiedchat_service.telegram import send as send_module
from src.services.unifiedchat_service.telegram.send import SendTelegramService

_BOT_TOKEN = SecretStr("test-bot-token")


def make_conversation(
    carrier_id: int = 5, additional_attributes: dict | None = None
) -> MagicMock:
    conv = MagicMock(spec=UcConversation)
    conv.id = 1
    conv.carrier_id = carrier_id
    conv.contact_id = 20
    conv.additional_attributes = additional_attributes or {}
    return conv


def make_message() -> MagicMock:
    msg = MagicMock(spec=UcMessage)
    msg.id = 1
    return msg


def mock_inbox() -> MagicMock:
    inbox = MagicMock()
    inbox.id = 10
    return inbox


def _service(conversation=None) -> SendTelegramService:
    db = AsyncMock()
    db.exec = AsyncMock()
    return SendTelegramService(
        db=db,
        inbox=mock_inbox(),
        conversation=conversation
        or make_conversation(
            additional_attributes={"telegram_chat_id": "chat-abc"},
        ),
    )


def _upload_file(
    filename: str = "a.txt", content_type: str = "text/plain", data: bytes = b"hello"
) -> UploadFile:
    return UploadFile(
        filename=filename,
        file=io.BytesIO(data),
        headers={"content-type": content_type},
    )


class TestSendTextResolvesChatIdAndRequiresToken:
    async def test_raises_503_when_bot_token_missing(self):
        svc = _service()
        with patch.object(
            send_module.settings.unifiedchat.telegram, "bot_token", SecretStr("")
        ):
            with pytest.raises(HTTPException) as exc:
                await svc.send_text(content="hi", sender_id=1)
        assert exc.value.status_code == 503

    async def test_raises_400_when_chat_id_unresolvable(self):
        conv = make_conversation(carrier_id=5, additional_attributes={})
        svc = _service(conversation=conv)

        with patch.object(
            send_module.settings.unifiedchat.telegram, "bot_token", _BOT_TOKEN
        ):
            with patch.object(
                UcContact,
                "find",
                new_callable=AsyncMock,
                return_value=None,
            ):
                with pytest.raises(HTTPException) as exc:
                    await svc.send_text(content="hi", sender_id=1)
        assert exc.value.status_code == 400

    async def test_falls_back_to_contact_telegram_id_when_additional_attrs_missing(
        self,
    ):
        conv = make_conversation(carrier_id=5, additional_attributes={})
        svc = _service(conversation=conv)

        contact = MagicMock()
        contact.telegram_id = "direct-chat-id"

        share_service = MagicMock()
        share_service.send_and_get_message_id = AsyncMock(return_value=42)
        msg = make_message()

        with (
            patch.object(
                send_module.settings.unifiedchat.telegram, "bot_token", _BOT_TOKEN
            ),
            patch.object(
                UcContact, "find", new_callable=AsyncMock, return_value=contact
            ),
            patch.object(
                send_module, "TelegramShareService", return_value=share_service
            ),
            patch.object(
                MessageBuilder,
                "create",
                new_callable=AsyncMock,
                return_value=msg,
            ),
        ):
            await svc.send_text(content="hi", sender_id=1)

        send_call = share_service.send_and_get_message_id.await_args
        assert send_call.args[1] == "direct-chat-id"


class TestSendTextHappyPath:
    async def test_persists_outgoing_message_with_expected_fields(self):
        svc = _service()

        share_service = MagicMock()
        share_service.send_and_get_message_id = AsyncMock(return_value=999)
        msg = make_message()
        create_mock = AsyncMock(return_value=msg)

        with (
            patch.object(
                send_module.settings.unifiedchat.telegram, "bot_token", _BOT_TOKEN
            ),
            patch.object(
                send_module, "TelegramShareService", return_value=share_service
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

        kwargs = create_mock.call_args[1]
        assert kwargs["content"] == "hi"
        assert kwargs["content_type"] == ContentType.text
        assert kwargs["message_type"] == MessageType.outgoing
        assert kwargs["sender_id"] == 7
        assert kwargs["source_id"] == "999"
        assert kwargs["channel_type"] == ChannelType.telegram
        assert kwargs["content_attributes"] == {"foo": "bar"}
        assert kwargs["status"] == MessageStatus.sent
        assert kwargs["sender_name"] == "Alice"
        assert kwargs["sender_email"] == "alice@test.com"

    async def test_forwards_reply_to_message_id_from_attributes(self):
        svc = _service()

        share_service = MagicMock()
        share_service.send_and_get_message_id = AsyncMock(return_value=1)
        msg = make_message()

        with (
            patch.object(
                send_module.settings.unifiedchat.telegram, "bot_token", _BOT_TOKEN
            ),
            patch.object(
                send_module, "TelegramShareService", return_value=share_service
            ),
            patch.object(
                MessageBuilder,
                "create",
                new_callable=AsyncMock,
                return_value=msg,
            ),
        ):
            await svc.send_text(
                content="re",
                sender_id=1,
                content_attributes={"reply_to_message": {"message_id": 555}},
            )

        kwargs = share_service.send_and_get_message_id.await_args.kwargs
        assert kwargs["reply_to_message_id"] == 555

    async def test_raises_502_when_telegram_send_returns_none(self):
        svc = _service()

        share_service = MagicMock()
        share_service.send_and_get_message_id = AsyncMock(return_value=None)

        with (
            patch.object(
                send_module.settings.unifiedchat.telegram, "bot_token", _BOT_TOKEN
            ),
            patch.object(
                send_module, "TelegramShareService", return_value=share_service
            ),
        ):
            with pytest.raises(HTTPException) as exc:
                await svc.send_text(content="hi", sender_id=1)

        assert exc.value.status_code == 502


class TestSendTextTransportContent:
    """``transport_content`` (the signed text) is transmitted; plain ``content``
    is persisted."""

    async def _run(self, *, content, transport_content):
        svc = _service()
        share_service = MagicMock()
        share_service.send_and_get_message_id = AsyncMock(return_value=999)
        create_mock = AsyncMock(return_value=make_message())

        with (
            patch.object(
                send_module.settings.unifiedchat.telegram, "bot_token", _BOT_TOKEN
            ),
            patch.object(
                send_module, "TelegramShareService", return_value=share_service
            ),
            patch.object(MessageBuilder, "create", create_mock),
        ):
            await svc.send_text(
                content=content,
                sender_id=1,
                transport_content=transport_content,
            )
        return share_service.send_and_get_message_id.await_args, create_mock.call_args[
            1
        ]

    async def test_signed_text_sent_but_plain_content_persisted(self):
        send_call, persisted = await self._run(
            content="hi", transport_content="Alice wrote:\n\nhi"
        )
        # Positional text arg to Telegram is the signed version...
        assert send_call.args[2] == "Alice wrote:\n\nhi"
        # ...while the DB row keeps just the body.
        assert persisted["content"] == "hi"

    async def test_falls_back_to_content_when_no_transport_content(self):
        send_call, persisted = await self._run(content="hi", transport_content=None)
        assert send_call.args[2] == "hi"
        assert persisted["content"] == "hi"


class TestSendFile:
    async def test_image_file_records_image_dimensions(self):
        svc = _service()

        share_service = MagicMock()
        share_service.send_media = AsyncMock(
            return_value={
                "message_id": 321,
                "photo": [
                    {"file_id": "small", "width": 100, "height": 50},
                    {
                        "file_id": "big",
                        "file_unique_id": "u1",
                        "width": 800,
                        "height": 600,
                    },
                ],
            }
        )
        msg = make_message()
        create_mock = AsyncMock(return_value=msg)

        with (
            patch.object(
                send_module.settings.unifiedchat.telegram, "bot_token", _BOT_TOKEN
            ),
            patch.object(
                send_module, "TelegramShareService", return_value=share_service
            ),
            patch.object(MessageBuilder, "create", create_mock),
        ):
            await svc.send_file(
                file=_upload_file("pic.jpg", "image/jpeg", b"\x89PNG..."),
                caption="nice",
                sender_id=7,
            )

        # Telegram method routing
        method_kwargs = share_service.send_media.await_args.kwargs
        assert method_kwargs["method"] == "sendPhoto"
        assert method_kwargs["field_name"] == "photo"

        # Message attributes
        kwargs = create_mock.call_args[1]
        assert kwargs["content_type"] == ContentType.image
        assert kwargs["content"] == "nice"
        assert kwargs["source_id"] == "321"
        attrs = kwargs["content_attributes"]
        assert attrs["telegram_file_id"] == "big"
        assert attrs["telegram_file_unique_id"] == "u1"
        assert attrs["image_width"] == 800
        assert attrs["image_height"] == 600

    async def test_unknown_mime_falls_back_to_document(self):
        svc = _service()

        share_service = MagicMock()
        share_service.send_media = AsyncMock(
            return_value={
                "message_id": 77,
                "document": {"file_id": "d1", "file_unique_id": "du1"},
            }
        )
        msg = make_message()
        create_mock = AsyncMock(return_value=msg)

        with (
            patch.object(
                send_module.settings.unifiedchat.telegram, "bot_token", _BOT_TOKEN
            ),
            patch.object(
                send_module, "TelegramShareService", return_value=share_service
            ),
            patch.object(MessageBuilder, "create", create_mock),
        ):
            await svc.send_file(
                file=_upload_file("report.pdf", "application/pdf", b"%PDF"),
                caption="",
                sender_id=1,
            )

        method_kwargs = share_service.send_media.await_args.kwargs
        assert method_kwargs["method"] == "sendDocument"
        assert method_kwargs["field_name"] == "document"

        kwargs = create_mock.call_args[1]
        assert kwargs["content_type"] == ContentType.file
        # Content falls back to filename when caption is empty
        assert kwargs["content"] == "report.pdf"
        assert kwargs["content_attributes"]["telegram_file_id"] == "d1"

    async def test_raises_502_when_send_media_fails(self):
        svc = _service()

        share_service = MagicMock()
        share_service.send_media = AsyncMock(return_value=None)

        with (
            patch.object(
                send_module.settings.unifiedchat.telegram, "bot_token", _BOT_TOKEN
            ),
            patch.object(
                send_module, "TelegramShareService", return_value=share_service
            ),
        ):
            with pytest.raises(HTTPException) as exc:
                await svc.send_file(file=_upload_file(), caption="x", sender_id=1)

        assert exc.value.status_code == 502

    async def test_raises_503_when_bot_token_missing(self):
        svc = _service()
        with patch.object(
            send_module.settings.unifiedchat.telegram, "bot_token", SecretStr("")
        ):
            with pytest.raises(HTTPException) as exc:
                await svc.send_file(file=_upload_file(), caption="x", sender_id=1)
        assert exc.value.status_code == 503


class TestSendMediaGroup:
    async def test_mixed_compatible_photo_and_video(self):
        svc = _service()

        share_service = MagicMock()
        share_service.send_media_group = AsyncMock(
            return_value=[
                {
                    "message_id": 1,
                    "photo": [{"file_id": "p1", "file_unique_id": "pu1"}],
                },
                {
                    "message_id": 2,
                    "video": {"file_id": "v1", "file_unique_id": "vu1"},
                },
            ]
        )
        msg = make_message()
        create_mock = AsyncMock(return_value=msg)

        with (
            patch.object(
                send_module.settings.unifiedchat.telegram, "bot_token", _BOT_TOKEN
            ),
            patch.object(
                send_module, "TelegramShareService", return_value=share_service
            ),
            patch.object(MessageBuilder, "create", create_mock),
        ):
            await svc.send_media_group(
                files=[
                    _upload_file("a.jpg", "image/jpeg", b"i"),
                    _upload_file("b.mp4", "video/mp4", b"v"),
                ],
                caption="cap",
                sender_id=1,
            )

        media_items = share_service.send_media_group.await_args.kwargs["media_items"]
        assert media_items[0]["type"] == "photo"
        assert media_items[1]["type"] == "video"
        # Caption only on the first media item
        assert media_items[0]["caption"] == "cap"
        assert "caption" not in media_items[1]

        kwargs = create_mock.call_args[1]
        assert kwargs["content_type"] == ContentType.image
        assert kwargs["source_id"] == "1"
        attachments = kwargs["content_attributes"]["attachments"]
        assert len(attachments) == 2
        assert attachments[0]["telegram_file_id"] == "p1"
        assert attachments[1]["telegram_file_id"] == "v1"

    async def test_incompatible_mix_falls_back_to_document(self):
        svc = _service()

        share_service = MagicMock()
        share_service.send_media_group = AsyncMock(
            return_value=[
                {"message_id": 1, "document": {"file_id": "d1"}},
                {"message_id": 2, "document": {"file_id": "d2"}},
            ]
        )
        msg = make_message()
        create_mock = AsyncMock(return_value=msg)

        with (
            patch.object(
                send_module.settings.unifiedchat.telegram, "bot_token", _BOT_TOKEN
            ),
            patch.object(
                send_module, "TelegramShareService", return_value=share_service
            ),
            patch.object(MessageBuilder, "create", create_mock),
        ):
            await svc.send_media_group(
                files=[
                    _upload_file("a.jpg", "image/jpeg", b"i"),
                    _upload_file("b.mp3", "audio/mpeg", b"a"),
                ],
                caption="",
                sender_id=1,
            )

        media_items = share_service.send_media_group.await_args.kwargs["media_items"]
        assert all(item["type"] == "document" for item in media_items)
        assert create_mock.call_args[1]["content_type"] == ContentType.file

    async def test_raises_502_when_group_send_fails(self):
        svc = _service()

        share_service = MagicMock()
        share_service.send_media_group = AsyncMock(return_value=None)

        with (
            patch.object(
                send_module.settings.unifiedchat.telegram, "bot_token", _BOT_TOKEN
            ),
            patch.object(
                send_module, "TelegramShareService", return_value=share_service
            ),
        ):
            with pytest.raises(HTTPException) as exc:
                await svc.send_media_group(
                    files=[_upload_file()], caption="x", sender_id=1
                )

        assert exc.value.status_code == 502


class TestSendFileTypesFromBytes:
    """The stored type is what the attachment proxy serves (ENG-1041)."""

    async def test_markup_labelled_as_an_image_is_recorded_as_html(self):
        svc = _service()
        share_service = MagicMock()
        share_service.send_media = AsyncMock(
            return_value={
                "message_id": 78,
                "document": {"file_id": "d2", "file_unique_id": "du2"},
            }
        )
        create_mock = AsyncMock(return_value=make_message())

        with (
            patch.object(
                send_module.settings.unifiedchat.telegram, "bot_token", _BOT_TOKEN
            ),
            patch.object(
                send_module, "TelegramShareService", return_value=share_service
            ),
            patch.object(MessageBuilder, "create", create_mock),
        ):
            await svc.send_file(
                file=_upload_file(
                    "pic.png", "image/png", b"<!DOCTYPE html><html>x</html>"
                ),
                caption="",
                sender_id=1,
            )

        assert share_service.send_media.await_args.kwargs["mime_type"] == "text/html"
        attrs = create_mock.call_args[1]["content_attributes"]
        assert attrs["mime_type"] == "text/html"
