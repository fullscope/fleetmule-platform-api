"""Unit tests for src/services/unifiedchat_service/providers/email_mime.py.

The RFC 822 half both mailbox transports share: header decoding, body/part
extraction, attachment upload, the canonical inbound payload, and outbound
composition.  S3 is mocked so the tests run without AWS.
"""

from __future__ import annotations

from email import message_from_bytes
from email.message import EmailMessage
from unittest.mock import MagicMock, patch

from fleetmule_core.models.uc_inbox import UcInbox, UcInboxType

from src.services.unifiedchat_service.providers import email_mime

_MODULE = "src.services.unifiedchat_service.providers.email_mime"


def _make_inbox() -> UcInbox:
    return UcInbox(
        id=42,
        name="Custom Carrier",
        type=UcInboxType.custom,
        carrier_id=7,
        additional_attributes={},
    )


def _raw_email(
    *,
    subject: str = "Hello",
    from_: str = "Driver <driver@carrier.com>",
    to: str = "inbox@fleetmule.com",
    cc: str | None = None,
    body: str | None = "plain body",
    html: str | None = None,
    message_id: str | None = "<m1@carrier.com>",
    in_reply_to: str | None = None,
    attachments: list[tuple[str, bytes, str]] | None = None,
) -> bytes:
    """Serialize an RFC822 message for feeding into the parser."""
    msg = EmailMessage()
    msg["Subject"] = subject
    msg["From"] = from_
    msg["To"] = to
    if cc:
        msg["Cc"] = cc
    if message_id:
        msg["Message-ID"] = message_id
    if in_reply_to:
        msg["In-Reply-To"] = in_reply_to
    if body is not None:
        msg.set_content(body)
    if html is not None:
        msg.add_alternative(html, subtype="html")
    for fname, data, mime in attachments or []:
        maintype, subtype = mime.split("/", 1)
        msg.add_attachment(data, maintype=maintype, subtype=subtype, filename=fname)
    return msg.as_bytes()


def _ok_s3() -> MagicMock:
    """An S3 service mock whose upload_file always succeeds."""
    svc = MagicMock()
    svc.upload_file.return_value = True
    return svc


class TestDecodeHeaderValue:
    def test_none_returns_empty(self):
        assert email_mime.decode_header_value(None) == ""

    def test_empty_returns_empty(self):
        assert email_mime.decode_header_value("") == ""

    def test_plain_ascii_passthrough(self):
        assert email_mime.decode_header_value("Simple Subject") == "Simple Subject"

    def test_rfc2047_encoded_word_decoded(self):
        # "café" UTF-8 base64 encoded word.
        encoded = "=?utf-8?b?Y2Fmw6k=?="
        assert email_mime.decode_header_value(encoded) == "café"

    def test_malformed_falls_back_to_raw(self):
        with patch(f"{_MODULE}.make_header", side_effect=Exception("boom")):
            assert email_mime.decode_header_value("weird") == "weird"


class TestPartText:
    def test_decodes_payload_with_declared_charset(self):
        msg = EmailMessage()
        msg.set_content("héllo", charset="utf-8")
        assert "héllo" in email_mime._part_text(msg)

    def test_none_payload_returns_empty(self):
        part = MagicMock()
        part.get_payload.return_value = None
        assert email_mime._part_text(part) == ""

    def test_exception_returns_empty(self):
        part = MagicMock()
        part.get_payload.side_effect = Exception("decode error")
        assert email_mime._part_text(part) == ""

    def test_missing_charset_defaults_to_utf8(self):
        part = MagicMock()
        part.get_payload.return_value = b"plain"
        part.get_content_charset.return_value = None
        assert email_mime._part_text(part) == "plain"


class TestBodyParts:
    def test_multipart_extracts_text_and_html(self):
        raw = _raw_email(body="the text", html="<p>the html</p>")
        text, html = email_mime.body_parts(message_from_bytes(raw))
        assert text == "the text\n"
        assert html == "<p>the html</p>\n"

    def test_html_only_singlepart(self):
        raw = _raw_email(body=None, html="<p>only html</p>")
        text, html = email_mime.body_parts(message_from_bytes(raw))
        assert text == ""
        assert "only html" in html

    def test_plain_only_singlepart(self):
        raw = _raw_email(body="only text")
        text, html = email_mime.body_parts(message_from_bytes(raw))
        assert "only text" in text
        assert html == ""

    def test_attachment_part_is_not_treated_as_body(self):
        raw = _raw_email(
            body="real body",
            attachments=[("note.txt", b"attachment text", "text/plain")],
        )
        text, _ = email_mime.body_parts(message_from_bytes(raw))
        # The first text/plain (the body) wins; the attachment is skipped.
        assert "real body" in text
        assert "attachment text" not in text


class TestExtractAttachments:
    def test_uploads_and_returns_metadata(self):
        raw = _raw_email(attachments=[("cdl.pdf", b"PDFDATA", "application/pdf")])
        msg = message_from_bytes(raw)
        svc = _ok_s3()
        with patch(f"{_MODULE}.get_s3_service", return_value=svc):
            out = email_mime.extract_attachments(msg, carrier_id=7, inbox_id=42)

        assert len(out) == 1
        att = out[0]
        assert att["filename"] == "cdl.pdf"
        assert att["content_type"] == "application/pdf"
        assert att["size"] == len(b"PDFDATA")
        assert att["s3_key"].startswith("clients/7/unifiedchat/inbox/42/attachments/")
        assert att["s3_key"].endswith("/cdl.pdf")
        svc.upload_file.assert_called_once()

    def test_skips_attachment_when_upload_fails(self):
        raw = _raw_email(attachments=[("cdl.pdf", b"PDFDATA", "application/pdf")])
        msg = message_from_bytes(raw)
        svc = MagicMock()
        svc.upload_file.return_value = False
        with patch(f"{_MODULE}.get_s3_service", return_value=svc):
            out = email_mime.extract_attachments(msg, carrier_id=7, inbox_id=42)
        assert out == []

    def test_no_attachments_returns_empty(self):
        raw = _raw_email(body="just text")
        msg = message_from_bytes(raw)
        svc = _ok_s3()
        with patch(f"{_MODULE}.get_s3_service", return_value=svc):
            out = email_mime.extract_attachments(msg, carrier_id=7, inbox_id=42)
        assert out == []
        svc.upload_file.assert_not_called()

    def test_filename_is_sanitized(self):
        raw = _raw_email(
            attachments=[("../../etc/passwd", b"x", "application/octet-stream")]
        )
        msg = message_from_bytes(raw)
        svc = _ok_s3()
        with patch(f"{_MODULE}.get_s3_service", return_value=svc):
            out = email_mime.extract_attachments(msg, carrier_id=7, inbox_id=42)
        assert "/" not in out[0]["filename"]


class TestParseInboundMessage:
    def test_maps_canonical_payload(self):
        raw = _raw_email(
            subject="CDL Renewal",
            from_="Jane Driver <jane@carrier.com>",
            to="ops@fleetmule.com",
            cc="Admin <admin@fleetmule.com>",
            body="please review",
            html="<p>please review</p>",
            message_id="<msg-1@carrier.com>",
            in_reply_to="<orig@carrier.com>",
        )
        inbox = _make_inbox()
        with patch(f"{_MODULE}.get_s3_service", return_value=_ok_s3()):
            payload = email_mime.parse_inbound_message(
                message_from_bytes(raw), inbox=inbox, provider="imap"
            )

        assert payload["provider"] == "imap"
        assert payload["from_address"] == "jane@carrier.com"
        assert payload["to_addresses"] == ["ops@fleetmule.com"]
        assert payload["cc_addresses"] == ["admin@fleetmule.com"]
        assert payload["subject"] == "CDL Renewal"
        assert payload["message_id"] == "<msg-1@carrier.com>"
        assert payload["in_reply_to"] == "<orig@carrier.com>"
        assert "please review" in payload["body_text"]
        assert "please review" in payload["body_html"]
        assert payload["attachments"] == []

    def test_thread_id_defaults_to_empty_for_transports_without_one(self):
        raw = _raw_email()
        inbox = _make_inbox()
        with patch(f"{_MODULE}.get_s3_service", return_value=_ok_s3()):
            payload = email_mime.parse_inbound_message(
                message_from_bytes(raw), inbox=inbox, provider="imap"
            )
        assert payload["thread_id"] == ""

    def test_thread_id_is_carried_through_when_supplied(self):
        raw = _raw_email()
        inbox = _make_inbox()
        with patch(f"{_MODULE}.get_s3_service", return_value=_ok_s3()):
            payload = email_mime.parse_inbound_message(
                message_from_bytes(raw), inbox=inbox, provider="gmail", thread_id="t-9"
            )
        assert payload["provider"] == "gmail"
        assert payload["thread_id"] == "t-9"

    def test_in_reply_to_none_when_header_absent(self):
        raw = _raw_email(in_reply_to=None)
        inbox = _make_inbox()
        with patch(f"{_MODULE}.get_s3_service", return_value=_ok_s3()):
            payload = email_mime.parse_inbound_message(
                message_from_bytes(raw), inbox=inbox, provider="imap"
            )
        assert payload["in_reply_to"] is None

    def test_missing_message_id_yields_empty_string(self):
        raw = _raw_email(message_id=None)
        inbox = _make_inbox()
        with patch(f"{_MODULE}.get_s3_service", return_value=_ok_s3()):
            payload = email_mime.parse_inbound_message(
                message_from_bytes(raw), inbox=inbox, provider="imap"
            )
        assert payload["message_id"] == ""


class TestBuildOutboundMessage:
    def test_composes_headers_and_html_alternative(self):
        msg, message_id, attachments = email_mime.build_outbound_message(
            from_address="dispatch@carrier.com",
            from_name="Dispatch",
            to="shipper@example.com",
            subject="Re: load 42",
            body_html="<p>on our way</p>",
            in_reply_to="<orig@example.com>",
        )

        assert msg["From"] == "Dispatch <dispatch@carrier.com>"
        assert msg["To"] == "shipper@example.com"
        assert msg["Subject"] == "Re: load 42"
        assert msg["In-Reply-To"] == "<orig@example.com>"
        assert msg["References"] == "<orig@example.com>"
        assert msg["Message-ID"] == message_id
        # Message-ID is minted under the sending domain so a bounce or reply
        # correlates back to this carrier.
        assert message_id.endswith("@carrier.com>")
        assert "on our way" in msg.as_string()
        # None, not [], so the AgentMail sender's contract is preserved.
        assert attachments is None

    def test_bare_from_address_when_no_display_name(self):
        msg, _, _ = email_mime.build_outbound_message(
            from_address="dispatch@carrier.com",
            from_name="",
            to="shipper@example.com",
            subject="s",
            body_html="<p>b</p>",
        )
        assert msg["From"] == "dispatch@carrier.com"

    def test_attachments_are_attached_and_reported(self):
        msg, _, attachments = email_mime.build_outbound_message(
            from_address="dispatch@carrier.com",
            from_name="",
            to="shipper@example.com",
            subject="s",
            body_html="<p>b</p>",
            attachments=[
                {
                    "content": b"PDFDATA",
                    "filename": "rate-con.pdf",
                    "content_type": "application/pdf",
                }
            ],
        )

        assert attachments == [
            {
                "filename": "rate-con.pdf",
                "content_type": "application/pdf",
                "size": len(b"PDFDATA"),
            }
        ]
        assert "rate-con.pdf" in msg.as_string()

    def test_base64_string_content_is_decoded(self):
        """Callers may pass base64 for AgentMail parity."""
        import base64

        msg, _, attachments = email_mime.build_outbound_message(
            from_address="dispatch@carrier.com",
            from_name="",
            to="shipper@example.com",
            subject="s",
            body_html="<p>b</p>",
            attachments=[
                {
                    "content": base64.b64encode(b"PDFDATA").decode(),
                    "filename": "rate-con.pdf",
                    "content_type": "application/pdf",
                }
            ],
        )

        assert attachments[0]["size"] == len(b"PDFDATA")
        payload = msg.get_payload()[-1].get_payload(decode=True)
        assert payload == b"PDFDATA"


class TestSerializeMessage:
    """CRLF is what makes a composed message survive a strict parser.

    Regression for insurance/PEV notices arriving at Outlook with stray ``=``
    sprayed through the body and a broken subject line: the bytes went out
    LF-terminated, so quoted-printable soft breaks and header folds — both
    defined in terms of CRLF — were never undone on the far side.
    """

    # Long enough to force quoted-printable (lines past 78 columns) and a
    # folded Subject, which is exactly the shape the insurance notice has.
    _SUBJECT = (
        "Carrier for test pev, insurance - New Driver Hire - Insurance Review Request"
    )
    _HTML = (
        '<h1 style="color:#ffffff;margin:0;font-size:20px;">New Driver Hire - '
        "Insurance Review Request</h1>\n"
        '<tr><td style="padding:6px 0;width:200px;"><strong>Company Name:</strong>'
        '</td><td style="padding:6px 0;">Carrier for test pev, insurance</td></tr>\n'
        '<h3 style="margin:24px 0 8px;font-size:15px;color:#2d3748;">MVR Results'
        "</h3>\n"
    )

    def _serialized(self) -> bytes:
        msg, _, _ = email_mime.build_outbound_message(
            from_address="dispatch@carrier.com",
            from_name="Dispatch",
            to="agent@insurer.com",
            subject=self._SUBJECT,
            body_html=self._HTML,
        )
        return email_mime.serialize_message(msg)

    def test_every_line_ends_crlf(self):
        raw = self._serialized()
        assert raw.count(b"\n") - raw.count(b"\r\n") == 0

    def test_html_body_survives_a_round_trip(self):
        """The QP soft breaks must decode away, not land in the rendered body."""
        parsed = message_from_bytes(self._serialized())
        html = next(
            part.get_payload(decode=True).decode()
            for part in parsed.walk()
            if part.get_content_type() == "text/html"
        )
        assert html.replace("\r\n", "\n") == self._HTML
        # The exact artifacts the LF-terminated version produced.
        for artifact in ("<=tr>", "=/h3>", "=td ", "In=surance"):
            assert artifact not in html

    def test_folded_subject_unfolds_to_what_was_sent(self):
        parsed = message_from_bytes(self._serialized())
        assert parsed["Subject"].strip() == self._SUBJECT
