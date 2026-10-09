"""Unit tests for SendEmailService outbound body composition.

Focus: the ``signature_html`` path. The signature must be *appended* to the
outbound HTML so a rich-HTML body is never clobbered, while the persisted
``body_html`` stays signature-free (the platform shows the plain body).
"""

from __future__ import annotations

import base64
from unittest.mock import AsyncMock, MagicMock, patch

import pytest
from fastapi import HTTPException
from fleetmule_core.models.uc_contact import UcContact
from fleetmule_core.models.uc_conversation import UcConversation
from fleetmule_core.models.uc_message import UcMessage

from src.services.unifiedchat_service.builders.message_builder import MessageBuilder
from src.services.unifiedchat_service.email import send as send_module
from src.services.unifiedchat_service.email.send import SendEmailService
from src.services.unifiedchat_service.email_oauth import (
    EmailOAuthError,
    EmailOAuthReconnectRequired,
)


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
        patch.object(send_module, "remember_email_thread", new_callable=AsyncMock),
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


class TestOutboundAttachmentPersistence:
    """Sent attachments are uploaded to S3 with ``attachment_id`` + ``s3_key``
    so the ``/attachments/email/{id}`` proxy can serve them back."""

    def test_persist_uploads_and_returns_retrievable_metadata(self):
        upload = MagicMock(return_value=True)
        s3 = MagicMock(upload_file=upload)
        att = {
            "content": base64.b64encode(b"hello").decode(),
            "filename": "aaa.png",
            "content_type": "image/png",
        }
        with patch.object(send_module, "get_s3_service", return_value=s3):
            out = send_module._persist_outbound_attachments(
                [att], carrier_id=5, inbox_id=10
            )

        assert len(out) == 1
        meta = out[0]
        assert meta["filename"] == "aaa.png"
        assert meta["content_type"] == "image/png"
        assert meta["size"] == 5
        assert meta["attachment_id"]
        assert meta["s3_key"].startswith("clients/5/unifiedchat/inbox/10/sent/")
        assert meta["s3_key"].endswith("/aaa.png")
        # Uploaded the *decoded* bytes with the right content type.
        content_arg, _key, type_arg = upload.call_args[0]
        assert content_arg == b"hello"
        assert type_arg == "image/png"

    def test_markup_attachment_is_typed_from_bytes_and_stored_inert(self):
        """A lying header must not get markup stored as a renderable object.

        This is the one UC upload path whose declared type comes straight from
        the API caller, so ``image/png`` on a file of HTML is a header the
        sender chose. The bytes decide the recorded MIME, and markup is stored
        as inert text carrying an attachment disposition.
        """
        upload = MagicMock(return_value=True)
        s3 = MagicMock(upload_file=upload)
        att = {
            "content": base64.b64encode(b"<html><body>hi</body></html>").decode(),
            "filename": "receipt.png",
            "content_type": "image/png",
        }
        with patch.object(send_module, "get_s3_service", return_value=s3):
            out = send_module._persist_outbound_attachments(
                [att], carrier_id=5, inbox_id=10
            )

        # The DB row records what the file actually is, not what was claimed.
        assert out[0]["content_type"] == "text/html"
        # …and the object itself is unrenderable, whoever mints a URL for it.
        content_arg, _key, type_arg = upload.call_args[0]
        assert content_arg == b"<html><body>hi</body></html>"
        assert type_arg == "text/plain; charset=utf-8"
        assert upload.call_args.kwargs["content_disposition"] == "attachment"

    def test_html_fragment_is_typed_from_its_extension(self):
        """A saved fragment opens with ``<table>``, so the name is the only clue."""
        upload = MagicMock(return_value=True)
        s3 = MagicMock(upload_file=upload)
        att = {
            "content": base64.b64encode(b"<table><tr><td>x</td></tr></table>").decode(),
            "filename": "mvr.html",
            "content_type": "application/octet-stream",
        }
        with patch.object(send_module, "get_s3_service", return_value=s3):
            out = send_module._persist_outbound_attachments(
                [att], carrier_id=5, inbox_id=10
            )

        assert out[0]["content_type"] == "text/html"
        assert upload.call_args[0][2] == "text/plain; charset=utf-8"
        assert upload.call_args.kwargs["content_disposition"] == "attachment"

    def test_non_markup_attachment_keeps_its_own_headers(self):
        """PDFs and images are untouched — no forced disposition."""
        upload = MagicMock(return_value=True)
        s3 = MagicMock(upload_file=upload)
        att = {
            "content": base64.b64encode(b"%PDF-1.7 fake").decode(),
            "filename": "doc.pdf",
            "content_type": "application/pdf",
        }
        with patch.object(send_module, "get_s3_service", return_value=s3):
            out = send_module._persist_outbound_attachments(
                [att], carrier_id=5, inbox_id=10
            )

        assert out[0]["content_type"] == "application/pdf"
        assert upload.call_args[0][2] == "application/pdf"
        assert upload.call_args.kwargs["content_disposition"] is None

    def test_persist_s3_failure_is_non_fatal(self):
        s3 = MagicMock(upload_file=MagicMock(return_value=False))
        att = {
            "content": base64.b64encode(b"x").decode(),
            "filename": "f.pdf",
            "content_type": "application/pdf",
        }
        with patch.object(send_module, "get_s3_service", return_value=s3):
            out = send_module._persist_outbound_attachments(
                [att], carrier_id=None, inbox_id=10
            )

        assert len(out) == 1
        # Recorded but NOT retrievable — no s3_key / attachment_id.
        assert "s3_key" not in out[0]
        assert "attachment_id" not in out[0]
        assert out[0]["filename"] == "f.pdf"

    async def test_send_text_persists_attachments_with_s3_key(self):
        svc = _service()
        s3 = MagicMock(upload_file=MagicMock(return_value=True))
        with patch.object(send_module, "get_s3_service", return_value=s3):
            _dispatch_kwargs, persisted = await _send(
                svc,
                content="see attached",
                attachments=[
                    {
                        "content": base64.b64encode(b"data").decode(),
                        "filename": "doc.pdf",
                        "content_type": "application/pdf",
                    }
                ],
            )

        stored = persisted["content_attributes"]["attachments"]
        assert len(stored) == 1
        assert stored[0]["s3_key"].endswith("/doc.pdf")
        assert stored[0]["attachment_id"]


class TestDeadMailboxGrant:
    """A mailbox whose OAuth grant is gone fails every send until it is
    reconnected, so it is reported as that — not as "Failed to send email",
    which is all a carrier saw on its failed insurance notices (ENG-1013)."""

    @staticmethod
    def _failing_service(exc: Exception, email: str | None) -> SendEmailService:
        svc = _service()
        svc.transport_inbox.email = email
        svc._dispatch_send = AsyncMock(side_effect=exc)  # type: ignore[method-assign]
        return svc

    @staticmethod
    def _contact():
        contact = MagicMock()
        contact.email = "agent@insurer.com"
        return patch.object(
            UcContact, "find", new_callable=AsyncMock, return_value=contact
        )

    async def test_text_send_names_the_mailbox_to_reconnect(self):
        svc = self._failing_service(
            EmailOAuthReconnectRequired(
                "Mail provider rejected the token request (400) — invalid_grant"
            ),
            email="dispatch@carrier.com",
        )

        with self._contact(), pytest.raises(HTTPException) as caught:
            await svc.send_text(content="hello", sender_id=7)

        assert caught.value.status_code == 502
        assert caught.value.detail.startswith(
            "The dispatch@carrier.com mailbox needs to be reconnected"
        )
        assert "Settings → Inbox" in caught.value.detail

    async def test_file_send_names_the_mailbox_to_reconnect(self):
        svc = self._failing_service(
            EmailOAuthReconnectRequired("no refresh token"),
            email="dispatch@carrier.com",
        )
        upload = MagicMock(
            read=AsyncMock(return_value=b"data"),
            content_type="application/pdf",
            filename="doc.pdf",
        )

        with self._contact(), pytest.raises(HTTPException) as caught:
            await svc.send_files(files=[upload], caption="", sender_id=7)

        assert caught.value.status_code == 502
        assert "needs to be reconnected" in caught.value.detail

    async def test_mailbox_without_an_address_is_still_named(self):
        svc = self._failing_service(
            EmailOAuthReconnectRequired("invalid_grant"), email=None
        )

        with self._contact(), pytest.raises(HTTPException) as caught:
            await svc.send_text(content="hello", sender_id=7)

        assert caught.value.detail.startswith("This mailbox needs to be reconnected")

    async def test_other_oauth_failures_stay_generic(self):
        """``invalid_client`` is this environment's OAuth app, not the
        carrier's mailbox — telling them to reconnect would send them in
        circles."""
        svc = self._failing_service(
            EmailOAuthError(
                "Mail provider rejected the token request (401) — invalid_client"
            ),
            email="dispatch@carrier.com",
        )

        with self._contact(), pytest.raises(HTTPException) as caught:
            await svc.send_text(content="hello", sender_id=7)

        assert caught.value.status_code == 502
        assert caught.value.detail == "Failed to send email"
