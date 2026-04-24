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
    db.exec = AsyncMock()
    return SendSmsService(
        db=db,
        inbox=inbox or mock_inbox(),
        conversation=conversation or make_conversation(),
    )


def _twilio_provider(send_sms: AsyncMock | None = None) -> MagicMock:
    """Return a provider stub whose async ``send_sms`` is a configurable mock."""
    provider = MagicMock()
    provider.send_sms = send_sms or AsyncMock()
    return provider


class TestSendSmsPreflightChecks:
    async def test_raises_503_when_twilio_not_configured(self):
        svc = _service()
        contact = MagicMock()
        contact.phone_number = "+15551234567"

        provider = _twilio_provider(
            send_sms=AsyncMock(side_effect=TwilioNotConfiguredError("no creds"))
        )

        with (
            patch.object(
                UcContact, "find", new_callable=AsyncMock, return_value=contact
            ),
            patch.object(send_module, "get_twilio_service", return_value=provider),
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

        twilio_message = MagicMock(sid="SMsent123")
        provider = _twilio_provider(send_sms=AsyncMock(return_value=twilio_message))

        msg = make_message()
        create_mock = AsyncMock(return_value=msg)

        with (
            patch.object(
                UcContact, "find", new_callable=AsyncMock, return_value=contact
            ),
            patch.object(send_module, "get_twilio_service", return_value=provider),
            patch.object(MessageBuilder, "create", create_mock),
        ):
            await svc.send_text(
                content="hi",
                sender_id=7,
                content_attributes={"foo": "bar"},
                sender_name="Alice",
                sender_email="alice@test.com",
            )

        # send_sms was called with the resolved contact phone, content, and inbox from-number
        send_sms_kwargs = provider.send_sms.call_args.kwargs
        assert send_sms_kwargs["to_phone"] == "+15551234567"
        assert send_sms_kwargs["body"] == "hi"
        assert send_sms_kwargs["from_phone"] == "+15550000000"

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

        provider = _twilio_provider(
            send_sms=AsyncMock(return_value=MagicMock(sid="SMabc"))
        )

        with (
            patch.object(
                UcContact, "find", new_callable=AsyncMock, return_value=contact
            ),
            patch.object(send_module, "get_twilio_service", return_value=provider),
            patch.object(
                MessageBuilder,
                "create",
                new_callable=AsyncMock,
                return_value=make_message(),
            ),
        ):
            await svc.send_text(content="hi", sender_id=1)

        assert provider.send_sms.call_args.kwargs["from_phone"] is None


class TestSendSmsTwilioErrors:
    async def test_maps_auth_failure_to_502(self):
        svc = _service()
        contact = MagicMock()
        contact.phone_number = "+15551234567"

        provider = _twilio_provider(
            send_sms=AsyncMock(side_effect=TwilioAuthenticationError("bad creds"))
        )

        with (
            patch.object(
                UcContact, "find", new_callable=AsyncMock, return_value=contact
            ),
            patch.object(send_module, "get_twilio_service", return_value=provider),
        ):
            with pytest.raises(HTTPException) as exc:
                await svc.send_text(content="hi", sender_id=1)
        assert exc.value.status_code == 502

    async def test_maps_invalid_number_error_to_400(self):
        svc = _service()
        contact = MagicMock()
        contact.phone_number = "+15551234567"

        provider = _twilio_provider(
            send_sms=AsyncMock(side_effect=TwilioInvalidNumberError("bad number"))
        )

        with (
            patch.object(
                UcContact, "find", new_callable=AsyncMock, return_value=contact
            ),
            patch.object(send_module, "get_twilio_service", return_value=provider),
        ):
            with pytest.raises(HTTPException) as exc:
                await svc.send_text(content="hi", sender_id=1)
        assert exc.value.status_code == 400

    async def test_maps_delivery_errors_to_502(self):
        svc = _service()
        contact = MagicMock()
        contact.phone_number = "+15551234567"

        provider = _twilio_provider(
            send_sms=AsyncMock(side_effect=TwilioDeliveryError("downstream boom"))
        )

        with (
            patch.object(
                UcContact, "find", new_callable=AsyncMock, return_value=contact
            ),
            patch.object(send_module, "get_twilio_service", return_value=provider),
        ):
            with pytest.raises(HTTPException) as exc:
                await svc.send_text(content="hi", sender_id=1)
        assert exc.value.status_code == 502
