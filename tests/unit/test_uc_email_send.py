"""Unit tests for SendEmailService outbound body composition.

Focus: the ``signature_html`` path. The signature must be *appended* to the
outbound HTML so a rich-HTML body is never clobbered, while the persisted
``body_html`` stays signature-free (the platform shows the plain body).
"""

from __future__ import annotations

from unittest.mock import AsyncMock, MagicMock, patch

from fleetmule_core.models.uc_contact import UcContact
from fleetmule_core.models.uc_conversation import UcConversation
from fleetmule_core.models.uc_message import UcMessage

from src.services.unifiedchat_service.builders.message_builder import MessageBuilder
from src.services.unifiedchat_service.email import send as send_module
from src.services.unifiedchat_service.email.send import SendEmailService


def make_conversation(additional_attributes: dict | None = None) -> MagicMock:
    conv = MagicMock(spec=UcConversation)
    conv.id = 1
    conv.carrier_id = 5
    conv.contact_id = 20
    conv.additional_attributes = additional_attributes or {}
    return conv


def mock_inbox() -> MagicMock:
    inbox = MagicMock()
    inbox.id = 10
    return inbox


def _service(conversation=None) -> SendEmailService:
    db = AsyncMock()
    db.exec = AsyncMock()
    return SendEmailService(
        db=db,
        inbox=mock_inbox(),
        conversation=conversation or make_conversation(),
    )


async def _send(svc, **kwargs):
    """Drive send_text with all I/O mocked; return (dispatch_call, persist_kwargs)."""
    contact = MagicMock()
    contact.email = "to@example.com"
    result = MagicMock(message_id="EMsent1")
    dispatch_mock = AsyncMock(return_value=(result, None, {"transport": "agentmail"}))
    create_mock = AsyncMock(return_value=MagicMock(spec=UcMessage, id=1))

    with (
        patch.object(UcContact, "find", new_callable=AsyncMock, return_value=contact),
        patch.object(SendEmailService, "_dispatch_send", dispatch_mock),
        patch.object(MessageBuilder, "create", create_mock),
        patch.object(send_module, "track_email_outgoing", new_callable=AsyncMock),
    ):
        await svc.send_text(sender_id=7, **kwargs)

    return dispatch_mock.call_args.kwargs, create_mock.call_args[1]


class TestSignatureAppending:
    async def test_signature_appended_to_rich_html_body(self):
        """Rich HTML body is preserved; the signature is appended, not replacing."""
        svc = _service()
        dispatch_kwargs, persisted = await _send(
            svc,
            content="plain fallback",
            content_attributes={"body_html": "<p>Rich <b>body</b></p>"},
            signature_html="<br><br>Alice<br>Recruiter",
        )

        # The rich HTML survives and the signature trails it.
        assert (
            dispatch_kwargs["body_html"]
            == "<p>Rich <b>body</b></p><br><br>Alice<br>Recruiter"
        )
        # Persisted body is the rich HTML WITHOUT the signature.
        assert persisted["content_attributes"]["body_html"] == "<p>Rich <b>body</b></p>"

    async def test_signature_appended_to_plain_content_body(self):
        """With no rich body_html, the plain content is used and signed."""
        svc = _service()
        dispatch_kwargs, persisted = await _send(
            svc,
            content="hello",
            signature_html="<br><br>Bob",
        )
        assert dispatch_kwargs["body_html"] == "hello<br><br>Bob"
        assert persisted["content_attributes"]["body_html"] == "hello"

    async def test_no_signature_sends_body_unchanged(self):
        svc = _service()
        dispatch_kwargs, persisted = await _send(
            svc,
            content="hello",
            content_attributes={"body_html": "<p>Rich</p>"},
            signature_html=None,
        )
        assert dispatch_kwargs["body_html"] == "<p>Rich</p>"
        assert persisted["content_attributes"]["body_html"] == "<p>Rich</p>"
