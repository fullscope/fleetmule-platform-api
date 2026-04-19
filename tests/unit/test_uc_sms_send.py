"""Unit tests for SendSmsService."""

from __future__ import annotations

from unittest.mock import AsyncMock, MagicMock, patch

import pytest
from fastapi import HTTPException
from twilio.base.exceptions import TwilioRestException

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
    db.exec = AsyncMock()
    return SendSmsService(
        db=db,
        inbox=inbox or mock_inbox(),
        conversation=conversation or make_conversation(),
    )


def _twilio_provider(
    *, configured: bool = True, from_number: str = "+15559999999"
) -> MagicMock:
    provider = MagicMock()
    provider.is_configured = MagicMock(return_value=configured)
    provider._from_number = from_number
    provider._get_client = MagicMock()
    return provider


class TestSendSmsPreflightChecks:
    async def test_raises_503_when_twilio_not_configured(self):
        svc = _service()
        contact = MagicMock()
        contact.phone_number = "+15551234567"
        provider = _twilio_provider(configured=False)

        with (
            patch.object(
                UcContact, "find", new_callable=AsyncMock, return_value=contact
            ),
            patch.object(
                send_module, "get_twilio_sms_service", return_value=provider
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
        with patch.object(
            UcContact, "find", new_callable=AsyncMock, return_value=None
        ):
            with pytest.raises(HTTPException) as exc:
                await svc.send_text(content="hi", sender_id=1)
        assert exc.value.status_code == 400


class TestSendSmsHappyPath:
    async def test_persists_outgoing_message_with_expected_fields(self):
        svc = _service()
        contact = MagicMock()
        contact.phone_number = "5551234567"

        twilio_client = MagicMock()
        twilio_message = MagicMock(sid="SMsent123")
        twilio_client.messages.create = MagicMock(return_value=twilio_message)

        provider = _twilio_provider()
        provider._get_client = MagicMock(return_value=twilio_client)

        msg = make_message()
        create_mock = AsyncMock(return_value=msg)

        with (
            patch.object(
                UcContact, "find", new_callable=AsyncMock, return_value=contact
            ),
            patch.object(
                send_module, "get_twilio_sms_service", return_value=provider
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

        # Twilio call: formatted to E.164 and used inbox's from number
        call_kwargs = twilio_client.messages.create.call_args.kwargs
        assert call_kwargs["to"] == "+15551234567"
        assert call_kwargs["from_"] == "+15550000000"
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

    async def test_falls_back_to_provider_from_number_when_inbox_has_none(self):
        svc = _service(inbox=mock_inbox(phone_number=None))
        contact = MagicMock()
        contact.phone_number = "+15551234567"

        twilio_client = MagicMock()
        twilio_client.messages.create = MagicMock(
            return_value=MagicMock(sid="SMabc")
        )
        provider = _twilio_provider(from_number="+15559999999")
        provider._get_client = MagicMock(return_value=twilio_client)

        with (
            patch.object(
                UcContact, "find", new_callable=AsyncMock, return_value=contact
            ),
            patch.object(
                send_module, "get_twilio_sms_service", return_value=provider
            ),
            patch.object(
                MessageBuilder,
                "create",
                new_callable=AsyncMock,
                return_value=make_message(),
            ),
        ):
            await svc.send_text(content="hi", sender_id=1)

        assert (
            twilio_client.messages.create.call_args.kwargs["from_"] == "+15559999999"
        )


class TestSendSmsTwilioErrors:
    def _twilio_exception(self, status: int, code: int) -> TwilioRestException:
        return TwilioRestException(status=status, uri="u", msg="err", code=code)

    async def test_maps_auth_failure_to_502(self):
        svc = _service()
        contact = MagicMock()
        contact.phone_number = "+15551234567"

        twilio_client = MagicMock()
        twilio_client.messages.create = MagicMock(
            side_effect=self._twilio_exception(status=401, code=20003)
        )
        provider = _twilio_provider()
        provider._get_client = MagicMock(return_value=twilio_client)

        with (
            patch.object(
                UcContact, "find", new_callable=AsyncMock, return_value=contact
            ),
            patch.object(
                send_module, "get_twilio_sms_service", return_value=provider
            ),
        ):
            with pytest.raises(HTTPException) as exc:
                await svc.send_text(content="hi", sender_id=1)
        assert exc.value.status_code == 502

    async def test_maps_invalid_number_code_to_400(self):
        svc = _service()
        contact = MagicMock()
        contact.phone_number = "+15551234567"

        twilio_client = MagicMock()
        twilio_client.messages.create = MagicMock(
            side_effect=self._twilio_exception(status=400, code=21211)
        )
        provider = _twilio_provider()
        provider._get_client = MagicMock(return_value=twilio_client)

        with (
            patch.object(
                UcContact, "find", new_callable=AsyncMock, return_value=contact
            ),
            patch.object(
                send_module, "get_twilio_sms_service", return_value=provider
            ),
        ):
            with pytest.raises(HTTPException) as exc:
                await svc.send_text(content="hi", sender_id=1)
        assert exc.value.status_code == 400

    async def test_maps_other_twilio_errors_to_502(self):
        svc = _service()
        contact = MagicMock()
        contact.phone_number = "+15551234567"

        twilio_client = MagicMock()
        twilio_client.messages.create = MagicMock(
            side_effect=self._twilio_exception(status=500, code=30001)
        )
        provider = _twilio_provider()
        provider._get_client = MagicMock(return_value=twilio_client)

        with (
            patch.object(
                UcContact, "find", new_callable=AsyncMock, return_value=contact
            ),
            patch.object(
                send_module, "get_twilio_sms_service", return_value=provider
            ),
        ):
            with pytest.raises(HTTPException) as exc:
                await svc.send_text(content="hi", sender_id=1)
        assert exc.value.status_code == 502
