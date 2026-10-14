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
from fleetmule_core.models.carrier import Carrier
from fleetmule_core.models.uc_contact import UcContact
from fleetmule_core.models.uc_conversation import UcConversation
from fleetmule_core.models.uc_inbox import UcInboxType
from fleetmule_core.models.uc_message import UcMessage
from fleetmule_core.services.email_templates import BRANDED_FOOTER_MARKER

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


def _service(conversation=None, thread_attrs: list | None = None) -> SendEmailService:
    db = AsyncMock()
    # ``thread_attrs`` are the ``content_attributes`` of the thread's latest
    # email messages, newest first (the subject lookup); no carrier is found.
    db.exec = AsyncMock(
        return_value=MagicMock(all=MagicMock(return_value=thread_attrs or []))
    )
    db.get = AsyncMock(return_value=None)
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


def _carrier(name: str = "Forward Trucking LLC"):
    carrier = MagicMock(spec=Carrier)
    carrier.name = name
    return patch.object(Carrier, "find", new_callable=AsyncMock, return_value=carrier)


def _upload(filename: str = "doc.pdf") -> MagicMock:
    return MagicMock(
        read=AsyncMock(return_value=b"data"),
        content_type="application/pdf",
        filename=filename,
    )


async def _send_files(svc, **kwargs):
    """Drive send_files with all I/O mocked; return the dispatch kwargs."""
    contact = MagicMock()
    contact.email = "to@example.com"
    dispatch_mock = AsyncMock(
        return_value=(MagicMock(message_id="EMsent1"), None, {"transport": "agentmail"})
    )
    with (
        patch.object(UcContact, "find", new_callable=AsyncMock, return_value=contact),
        patch.object(SendEmailService, "_dispatch_send", dispatch_mock),
        patch.object(MessageBuilder, "create", new_callable=AsyncMock),
        patch.object(send_module, "track_email_outgoing", new_callable=AsyncMock),
        patch.object(send_module, "_persist_outbound_attachments", return_value=[]),
    ):
        await svc.send_files(files=[_upload()], sender_id=7, **kwargs)
    return dispatch_mock.call_args.kwargs


class TestSubject:
    """ENG-1050: an email never goes out as "(no subject)"."""

    async def test_new_thread_without_subject_names_the_carrier(self):
        with _carrier():
            dispatch_kwargs, persisted = await _send(_service(), content="Hi Sam")

        assert dispatch_kwargs["subject"] == "Message from Forward Trucking LLC"
        assert persisted["content_attributes"]["subject"] == (
            "Message from Forward Trucking LLC"
        )

    async def test_platform_thread_without_subject_names_fleetmule(self):
        conv = make_conversation()
        conv.carrier_id = None
        dispatch_kwargs, _ = await _send(_service(conv), content="Hi Sam")

        assert dispatch_kwargs["subject"] == "Message from Fleetmule"

    async def test_senders_subject_wins_and_is_trimmed(self):
        svc = _service(
            make_conversation({"last_subject": "PEV request"}),
            thread_attrs=[{"subject": "Drug test"}],
        )
        dispatch_kwargs, _ = await _send(
            svc, content="Hi", content_attributes={"subject": "  Random test  "}
        )

        assert dispatch_kwargs["subject"] == "Random test"

    async def test_conversation_last_subject_beats_the_thread(self):
        svc = _service(
            make_conversation({"last_subject": "PEV request"}),
            thread_attrs=[{"subject": "Drug test"}],
        )
        dispatch_kwargs, _ = await _send(svc, content="Hi")

        assert dispatch_kwargs["subject"] == "PEV request"

    async def test_follow_up_replies_to_the_threads_latest_subject(self):
        svc = _service(
            thread_attrs=[
                {},
                {"subject": "  "},
                {"subject": "Drug test"},
                {"subject": "Old"},
            ]
        )
        dispatch_kwargs, _ = await _send(svc, content="Any update?")

        assert dispatch_kwargs["subject"] == "Re: Drug test"

    async def test_thread_subject_already_a_reply_is_not_prefixed_again(self):
        svc = _service(thread_attrs=[{"subject": "RE: Drug test"}])
        dispatch_kwargs, _ = await _send(svc, content="Any update?")

        assert dispatch_kwargs["subject"] == "RE: Drug test"

    async def test_legacy_no_subject_is_not_reused(self):
        """Messages sent before the fix stored "(no subject)"."""
        svc = _service(thread_attrs=[{"subject": "(no subject)"}])
        with _carrier():
            dispatch_kwargs, _ = await _send(svc, content="Hi")

        assert dispatch_kwargs["subject"] == "Message from Forward Trucking LLC"

    async def test_file_send_uses_the_senders_subject(self):
        dispatch_kwargs = await _send_files(
            _service(), caption="see attached", subject="Your W-2"
        )

        assert dispatch_kwargs["subject"] == "Your W-2"

    async def test_file_send_falls_back_to_the_captions_first_line_as_text(self):
        """The caption is composer markup; its tags never reach the subject."""
        dispatch_kwargs = await _send_files(
            _service(), caption="<div>Your <b>W-2</b></div><div>Thanks</div>"
        )

        assert dispatch_kwargs["subject"] == "Your W-2"

    async def test_file_send_prefers_the_thread_subject_to_the_caption(self):
        dispatch_kwargs = await _send_files(
            _service(thread_attrs=[{"subject": "Drug test"}]), caption="the form"
        )

        assert dispatch_kwargs["subject"] == "Re: Drug test"

    async def test_file_send_without_caption_uses_the_file_name(self):
        dispatch_kwargs = await _send_files(_service(), caption="")

        assert dispatch_kwargs["subject"] == "doc.pdf"


def _platform_service(**inbox_attrs) -> SendEmailService:
    svc = _service()
    svc.transport_inbox.type = UcInboxType.primary
    svc.transport_inbox.email = None
    svc.transport_inbox.agentmail_mailbox_id = "mbox-1"
    for key, value in inbox_attrs.items():
        setattr(svc.transport_inbox, key, value)
    return svc


def _uc_settings(provider: str) -> MagicMock:
    settings = MagicMock()
    settings.unifiedchat.email_provider = provider
    settings.unifiedchat.resend.inboxes = "molly@fleetmule.com"
    return settings


async def _dispatch(svc, body_html: str = "<p>Hi Sam, this is Lenn.</p>"):
    return await svc._dispatch_send(
        to="sam@gmail.com",
        subject="Drug test",
        body_html=body_html,
        attachments=None,
        in_reply_to=None,
    )


class TestPlatformSendIsBranded:
    """ENG-1050: mail sent from the platform address on a carrier's behalf
    names the carrier, carries the branded footer and has a text part."""

    async def test_resend_names_the_carrier_and_wraps_the_body(self):
        provider = MagicMock()
        provider.send_unifiedchat_email = AsyncMock(
            return_value=(MagicMock(message_id="re_1"), None)
        )
        with (
            _carrier(),
            patch.object(
                send_module, "get_settings", return_value=_uc_settings("resend")
            ),
            patch.object(
                send_module, "get_resend_email_service", return_value=provider
            ),
        ):
            await _dispatch(_platform_service())

        sent = provider.send_unifiedchat_email.call_args.kwargs
        assert sent["from_email"] == "molly@fleetmule.com"
        assert sent["from_name"] == "Forward Trucking LLC via Fleetmule"
        html = sent["body_html"]
        assert BRANDED_FOOTER_MARKER in html
        assert "Message from Forward Trucking LLC" in html
        # The admin's own text goes out as written, inside the layout.
        assert "<p>Hi Sam, this is Lenn.</p>" in html
        text = sent["body_text"]
        assert "Hi Sam, this is Lenn." in text
        assert "Reply to this email" in text
        assert sent["subject"] == "Drug test"

    async def test_platform_thread_is_just_fleetmule(self):
        provider = MagicMock()
        provider.send_unifiedchat_email = AsyncMock(
            return_value=(MagicMock(message_id="re_1"), None)
        )
        svc = _platform_service()
        svc.conversation.carrier_id = None
        with (
            patch.object(
                send_module, "get_settings", return_value=_uc_settings("resend")
            ),
            patch.object(
                send_module, "get_resend_email_service", return_value=provider
            ),
        ):
            await _dispatch(svc)

        sent = provider.send_unifiedchat_email.call_args.kwargs
        assert sent["from_name"] == "Fleetmule"
        assert "Message from Fleetmule" in sent["body_html"]

    async def test_agentmail_wraps_the_body_and_sends_a_text_part(self):
        provider = MagicMock()
        provider.send_unifiedchat_email = AsyncMock(
            return_value=(MagicMock(message_id="am_1", thread_id="t1"), None)
        )
        with (
            _carrier(),
            patch.object(
                send_module, "get_settings", return_value=_uc_settings("agentmail")
            ),
            patch.object(
                send_module, "get_agentmail_email_service", return_value=provider
            ),
        ):
            await _dispatch(_platform_service())

        sent = provider.send_unifiedchat_email.call_args.kwargs
        assert sent["mailbox_id"] == "mbox-1"
        assert BRANDED_FOOTER_MARKER in sent["body_html"]
        assert "Hi Sam, this is Lenn." in sent["body_text"]

    async def test_already_branded_body_is_not_wrapped_twice(self):
        provider = MagicMock()
        provider.send_unifiedchat_email = AsyncMock(
            return_value=(MagicMock(message_id="re_1"), None)
        )
        branded = f'<p>PEV request</p><td {BRANDED_FOOTER_MARKER}="1">Footer</td>'
        with (
            _carrier(),
            patch.object(
                send_module, "get_settings", return_value=_uc_settings("resend")
            ),
            patch.object(
                send_module, "get_resend_email_service", return_value=provider
            ),
        ):
            await _dispatch(_platform_service(), body_html=branded)

        sent = provider.send_unifiedchat_email.call_args.kwargs
        assert sent["body_html"] == branded
        assert sent["body_text"] == "PEV request\nFooter"
        assert sent["from_name"] == "Forward Trucking LLC via Fleetmule"

    async def test_carriers_own_mailbox_sends_as_written(self):
        provider = MagicMock()
        provider.send_unifiedchat_email = AsyncMock(
            return_value=(
                MagicMock(
                    message_id="<m@carrier.com>",
                    thread_id="g1",
                    oauth_token_refreshed=False,
                ),
                None,
            )
        )
        svc = _platform_service(type=UcInboxType.custom)
        with (
            patch.object(send_module, "sends_from_own_mailbox", return_value=True),
            patch.object(
                send_module, "get_mailbox_email_service", return_value=provider
            ),
            patch.object(
                send_module, "get_mailbox_transport", return_value="gmail_api"
            ),
        ):
            await _dispatch(svc)

        sent = provider.send_unifiedchat_email.call_args.kwargs
        assert sent["body_html"] == "<p>Hi Sam, this is Lenn.</p>"
        assert "body_text" not in sent

    async def test_stored_body_stays_the_admins_text(self):
        """Only the outbound copy is branded; the inbox shows what was typed."""
        provider = MagicMock()
        provider.send_unifiedchat_email = AsyncMock(
            return_value=(MagicMock(message_id="re_1"), None)
        )
        contact = MagicMock()
        contact.email = "sam@gmail.com"
        create_mock = AsyncMock(return_value=MagicMock(spec=UcMessage, id=1))
        with (
            _carrier(),
            patch.object(
                send_module, "get_settings", return_value=_uc_settings("resend")
            ),
            patch.object(
                send_module, "get_resend_email_service", return_value=provider
            ),
            patch.object(
                UcContact, "find", new_callable=AsyncMock, return_value=contact
            ),
            patch.object(MessageBuilder, "create", create_mock),
            patch.object(send_module, "track_email_outgoing", new_callable=AsyncMock),
        ):
            await _platform_service().send_text(content="<p>Hi Sam</p>", sender_id=7)

        assert (
            BRANDED_FOOTER_MARKER
            in provider.send_unifiedchat_email.call_args.kwargs["body_html"]
        )
        stored = create_mock.call_args[1]["content_attributes"]["body_html"]
        assert stored == "<p>Hi Sam</p>"
