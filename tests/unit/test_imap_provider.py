"""Unit tests for src/services/unifiedchat_service/providers/imap_provider.py.

Covers the pure parsing helpers (_decode_header, _part_text, _body_parts,
_extract_attachments, _parse_message), the has_imap_config predicate, and the
fetch_new_emails watermark/fetch loop.  imaplib and S3 are mocked so the tests
run without a network connection or AWS.
"""

from __future__ import annotations

from contextlib import ExitStack
from email.message import EmailMessage
from unittest.mock import MagicMock, patch

import pytest
from fleetmule_core.models.uc_inbox import UcInbox, UcInboxType

from src.services.unifiedchat_service.providers import imap_provider

_MODULE = "src.services.unifiedchat_service.providers.imap_provider"

# ---------------------------------------------------------------------------
# Helpers
# ---------------------------------------------------------------------------


def _make_inbox(email_cfg: dict | None = None, **kwargs) -> UcInbox:
    """Build a custom UcInbox whose email channel config is ``email_cfg``."""
    attrs: dict = {}
    if email_cfg is not None:
        attrs = {"channels": {"email": email_cfg}}
    defaults = {
        "id": 42,
        "name": "Custom Carrier",
        "type": UcInboxType.custom,
        "carrier_id": 7,
        "additional_attributes": attrs,
    }
    defaults.update(kwargs)
    return UcInbox(**defaults)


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


# ---------------------------------------------------------------------------
# has_imap_config
# ---------------------------------------------------------------------------


class TestHasImapConfig:
    def test_true_when_host_username_password_present(self):
        inbox = _make_inbox(
            {
                "imap_host": "imap.carrier.com",
                "username": "ops@carrier.com",
                "smtp_password_encrypted": "ciphertext",
            }
        )
        assert imap_provider.has_imap_config(inbox) is True

    def test_true_for_gmail_preset_without_explicit_host(self):
        # server_type=gmail resolves imap_host from EMAIL_SERVER_PRESETS.
        inbox = _make_inbox(
            {
                "server_type": "gmail",
                "username": "ops@gmail.com",
                "smtp_password_encrypted": "ciphertext",
            }
        )
        assert imap_provider.has_imap_config(inbox) is True

    def test_false_when_host_missing(self):
        inbox = _make_inbox(
            {"username": "ops@carrier.com", "smtp_password_encrypted": "ciphertext"}
        )
        assert imap_provider.has_imap_config(inbox) is False

    def test_false_when_username_missing(self):
        inbox = _make_inbox(
            {"imap_host": "imap.carrier.com", "smtp_password_encrypted": "ciphertext"}
        )
        assert imap_provider.has_imap_config(inbox) is False

    def test_false_when_password_missing(self):
        inbox = _make_inbox(
            {"imap_host": "imap.carrier.com", "username": "ops@carrier.com"}
        )
        assert imap_provider.has_imap_config(inbox) is False

    def test_false_when_no_email_channel(self):
        assert imap_provider.has_imap_config(_make_inbox()) is False


# ---------------------------------------------------------------------------
# _decode_header
# ---------------------------------------------------------------------------


class TestDecodeHeader:
    def test_none_returns_empty(self):
        assert imap_provider._decode_header(None) == ""

    def test_empty_returns_empty(self):
        assert imap_provider._decode_header("") == ""

    def test_plain_ascii_passthrough(self):
        assert imap_provider._decode_header("Simple Subject") == "Simple Subject"

    def test_rfc2047_encoded_word_decoded(self):
        # "café" UTF-8 base64 encoded word.
        encoded = "=?utf-8?b?Y2Fmw6k=?="
        assert imap_provider._decode_header(encoded) == "café"

    def test_malformed_falls_back_to_raw(self):
        with patch(f"{_MODULE}.make_header", side_effect=Exception("boom")):
            assert imap_provider._decode_header("weird") == "weird"


# ---------------------------------------------------------------------------
# _part_text
# ---------------------------------------------------------------------------


class TestPartText:
    def test_decodes_payload_with_declared_charset(self):
        msg = EmailMessage()
        msg.set_content("héllo", charset="utf-8")
        assert "héllo" in imap_provider._part_text(msg)

    def test_none_payload_returns_empty(self):
        part = MagicMock()
        part.get_payload.return_value = None
        assert imap_provider._part_text(part) == ""

    def test_exception_returns_empty(self):
        part = MagicMock()
        part.get_payload.side_effect = Exception("decode error")
        assert imap_provider._part_text(part) == ""

    def test_missing_charset_defaults_to_utf8(self):
        part = MagicMock()
        part.get_payload.return_value = b"plain"
        part.get_content_charset.return_value = None
        assert imap_provider._part_text(part) == "plain"


# ---------------------------------------------------------------------------
# _body_parts
# ---------------------------------------------------------------------------


class TestBodyParts:
    def test_multipart_extracts_text_and_html(self):
        raw = _raw_email(body="the text", html="<p>the html</p>")
        from email import message_from_bytes

        text, html = imap_provider._body_parts(message_from_bytes(raw))
        assert text == "the text\n"
        assert html == "<p>the html</p>\n"

    def test_html_only_singlepart(self):
        from email import message_from_bytes

        raw = _raw_email(body=None, html="<p>only html</p>")
        text, html = imap_provider._body_parts(message_from_bytes(raw))
        assert text == ""
        assert "only html" in html

    def test_plain_only_singlepart(self):
        from email import message_from_bytes

        raw = _raw_email(body="only text")
        text, html = imap_provider._body_parts(message_from_bytes(raw))
        assert "only text" in text
        assert html == ""

    def test_attachment_part_is_not_treated_as_body(self):
        from email import message_from_bytes

        raw = _raw_email(
            body="real body",
            attachments=[("note.txt", b"attachment text", "text/plain")],
        )
        text, _ = imap_provider._body_parts(message_from_bytes(raw))
        # The first text/plain (the body) wins; the attachment is skipped.
        assert "real body" in text
        assert "attachment text" not in text


# ---------------------------------------------------------------------------
# _extract_attachments
# ---------------------------------------------------------------------------


class TestExtractAttachments:
    def test_uploads_and_returns_metadata(self):
        from email import message_from_bytes

        raw = _raw_email(attachments=[("cdl.pdf", b"PDFDATA", "application/pdf")])
        msg = message_from_bytes(raw)
        svc = _ok_s3()
        with patch(f"{_MODULE}.get_s3_service", return_value=svc):
            out = imap_provider._extract_attachments(msg, carrier_id=7, inbox_id=42)

        assert len(out) == 1
        att = out[0]
        assert att["filename"] == "cdl.pdf"
        assert att["content_type"] == "application/pdf"
        assert att["size"] == len(b"PDFDATA")
        assert att["s3_key"].startswith("clients/7/unifiedchat/inbox/42/attachments/")
        assert att["s3_key"].endswith("/cdl.pdf")
        svc.upload_file.assert_called_once()

    def test_skips_attachment_when_upload_fails(self):
        from email import message_from_bytes

        raw = _raw_email(attachments=[("cdl.pdf", b"PDFDATA", "application/pdf")])
        msg = message_from_bytes(raw)
        svc = MagicMock()
        svc.upload_file.return_value = False
        with patch(f"{_MODULE}.get_s3_service", return_value=svc):
            out = imap_provider._extract_attachments(msg, carrier_id=7, inbox_id=42)
        assert out == []

    def test_no_attachments_returns_empty(self):
        from email import message_from_bytes

        raw = _raw_email(body="just text")
        msg = message_from_bytes(raw)
        svc = _ok_s3()
        with patch(f"{_MODULE}.get_s3_service", return_value=svc):
            out = imap_provider._extract_attachments(msg, carrier_id=7, inbox_id=42)
        assert out == []
        svc.upload_file.assert_not_called()

    def test_filename_is_sanitized(self):
        from email import message_from_bytes

        raw = _raw_email(
            attachments=[("../../etc/passwd", b"x", "application/octet-stream")]
        )
        msg = message_from_bytes(raw)
        svc = _ok_s3()
        with patch(f"{_MODULE}.get_s3_service", return_value=svc):
            out = imap_provider._extract_attachments(msg, carrier_id=7, inbox_id=42)
        assert "/" not in out[0]["filename"]


# ---------------------------------------------------------------------------
# _parse_message
# ---------------------------------------------------------------------------


class TestParseMessage:
    def test_maps_canonical_payload(self):
        from email import message_from_bytes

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
            payload = imap_provider._parse_message(message_from_bytes(raw), inbox=inbox)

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

    def test_in_reply_to_none_when_header_absent(self):
        from email import message_from_bytes

        raw = _raw_email(in_reply_to=None)
        inbox = _make_inbox()
        with patch(f"{_MODULE}.get_s3_service", return_value=_ok_s3()):
            payload = imap_provider._parse_message(message_from_bytes(raw), inbox=inbox)
        assert payload["in_reply_to"] is None

    def test_missing_message_id_yields_empty_string(self):
        from email import message_from_bytes

        raw = _raw_email(message_id=None)
        inbox = _make_inbox()
        with patch(f"{_MODULE}.get_s3_service", return_value=_ok_s3()):
            payload = imap_provider._parse_message(message_from_bytes(raw), inbox=inbox)
        assert payload["message_id"] == ""


# ---------------------------------------------------------------------------
# fetch_new_emails
# ---------------------------------------------------------------------------


class TestFetchNewEmails:
    def _conn_mock(self) -> MagicMock:
        conn = MagicMock()
        conn.login.return_value = ("OK", [b"ok"])
        conn.select.return_value = ("OK", [b"1"])
        return conn

    def _cfg(self) -> dict:
        return {
            "imap_host": "imap.carrier.com",
            "imap_port": 993,
            "username": "ops@carrier.com",
            "smtp_password_encrypted": "ciphertext",
        }

    def test_returns_empty_when_credentials_incomplete(self):
        # No password -> get_email_password returns "" -> short-circuit.
        inbox = _make_inbox(
            {"imap_host": "imap.carrier.com", "username": "ops@carrier.com"}
        )
        with patch(f"{_MODULE}.get_email_password", return_value=""):
            assert imap_provider.fetch_new_emails(inbox) == []

    def test_first_poll_sets_watermark_and_returns_empty(self):
        inbox = _make_inbox(self._cfg())
        conn = self._conn_mock()
        conn.uid.return_value = ("OK", [b"1 2 7"])
        with (
            patch(f"{_MODULE}.get_email_password", return_value="pw"),
            patch(f"{_MODULE}.imaplib.IMAP4_SSL", return_value=conn),
        ):
            result = imap_provider.fetch_new_emails(inbox)

        assert result == []
        # Watermark advances to the newest UID (7), not the carrier's history.
        from src.services.unifiedchat_service.inbox_channels import get_email_imap_uid

        assert get_email_imap_uid(inbox) == 7
        conn.logout.assert_called_once()

    def test_first_poll_empty_mailbox_baseline_zero(self):
        inbox = _make_inbox(self._cfg())
        conn = self._conn_mock()
        conn.uid.return_value = ("OK", [b""])
        with (
            patch(f"{_MODULE}.get_email_password", return_value="pw"),
            patch(f"{_MODULE}.imaplib.IMAP4_SSL", return_value=conn),
        ):
            result = imap_provider.fetch_new_emails(inbox)
        assert result == []
        from src.services.unifiedchat_service.inbox_channels import get_email_imap_uid

        assert get_email_imap_uid(inbox) == 0

    def test_subsequent_poll_fetches_new_messages(self):
        cfg = self._cfg()
        cfg["imap_last_uid"] = 5
        inbox = _make_inbox(cfg)
        conn = self._conn_mock()
        raw6 = _raw_email(subject="six", message_id="<6@c>")
        raw7 = _raw_email(subject="seven", message_id="<7@c>")

        def _uid(command, *args):
            if command == "search":
                # "n:*" search returns the stale last message (5) plus new ones.
                return ("OK", [b"5 6 7"])
            if command == "fetch":
                uid = args[0]
                return ("OK", [(b"header", raw6 if uid == "6" else raw7)])
            return ("OK", [b""])

        conn.uid.side_effect = _uid
        with (
            patch(f"{_MODULE}.get_email_password", return_value="pw"),
            patch(f"{_MODULE}.imaplib.IMAP4_SSL", return_value=conn),
            patch(f"{_MODULE}.get_s3_service", return_value=_ok_s3()),
        ):
            result = imap_provider.fetch_new_emails(inbox)

        # UID 5 (== last_uid) is filtered out; 6 and 7 are ingested in order.
        assert [p["imap_uid"] for p in result] == [6, 7]
        assert result[0]["subject"] == "six"
        assert result[1]["subject"] == "seven"

    def test_subsequent_poll_search_not_ok_returns_empty(self):
        cfg = self._cfg()
        cfg["imap_last_uid"] = 5
        inbox = _make_inbox(cfg)
        conn = self._conn_mock()
        conn.uid.return_value = ("NO", [b""])
        with (
            patch(f"{_MODULE}.get_email_password", return_value="pw"),
            patch(f"{_MODULE}.imaplib.IMAP4_SSL", return_value=conn),
        ):
            assert imap_provider.fetch_new_emails(inbox) == []

    def test_poll_caps_batch_at_max_per_poll(self):
        cfg = self._cfg()
        cfg["imap_last_uid"] = 100
        inbox = _make_inbox(cfg)
        conn = self._conn_mock()
        new_uids = list(range(101, 101 + imap_provider._MAX_MESSAGES_PER_POLL + 10))
        search_blob = " ".join(str(u) for u in new_uids).encode()

        def _uid(command, *args):
            if command == "search":
                return ("OK", [search_blob])
            if command == "fetch":
                return ("OK", [(b"h", _raw_email(message_id=f"<{args[0]}@c>"))])
            return ("OK", [b""])

        conn.uid.side_effect = _uid
        with (
            patch(f"{_MODULE}.get_email_password", return_value="pw"),
            patch(f"{_MODULE}.imaplib.IMAP4_SSL", return_value=conn),
            patch(f"{_MODULE}.get_s3_service", return_value=_ok_s3()),
        ):
            result = imap_provider.fetch_new_emails(inbox)

        assert len(result) == imap_provider._MAX_MESSAGES_PER_POLL

    def test_fetch_skips_message_when_fetch_not_ok(self):
        cfg = self._cfg()
        cfg["imap_last_uid"] = 5
        inbox = _make_inbox(cfg)
        conn = self._conn_mock()

        def _uid(command, *args):
            if command == "search":
                return ("OK", [b"6 7"])
            if command == "fetch":
                if args[0] == "6":
                    return ("NO", None)  # skipped
                return ("OK", [(b"h", _raw_email(message_id="<7@c>"))])
            return ("OK", [b""])

        conn.uid.side_effect = _uid
        with (
            patch(f"{_MODULE}.get_email_password", return_value="pw"),
            patch(f"{_MODULE}.imaplib.IMAP4_SSL", return_value=conn),
            patch(f"{_MODULE}.get_s3_service", return_value=_ok_s3()),
        ):
            result = imap_provider.fetch_new_emails(inbox)

        assert [p["imap_uid"] for p in result] == [7]

    def test_logout_exception_is_swallowed(self):
        cfg = self._cfg()
        cfg["imap_last_uid"] = 5
        inbox = _make_inbox(cfg)
        conn = self._conn_mock()
        conn.uid.return_value = ("OK", [b""])  # no new -> returns []
        conn.logout.side_effect = Exception("connection reset")
        with (
            patch(f"{_MODULE}.get_email_password", return_value="pw"),
            patch(f"{_MODULE}.imaplib.IMAP4_SSL", return_value=conn),
        ):
            # Must not raise despite logout() failing in the finally block.
            assert imap_provider.fetch_new_emails(inbox) == []


class TestFetchNewEmailsOAuth:
    """A mailbox connected through the one-click flow logs in with XOAUTH2
    instead of a password; everything after the handshake is unchanged."""

    def _cfg(self) -> dict:
        return {
            # Endpoints come from the Gmail preset, as with the manual path.
            "server_type": "gmail",
            "username": "ops@carrier.com",
            "auth_method": "oauth",
            "oauth_provider": "google",
            "oauth_refresh_token_encrypted": "ciphertext",
            "imap_last_uid": 5,
        }

    def _conn_mock(self) -> MagicMock:
        conn = MagicMock()
        conn.select.return_value = ("OK", [b"1"])
        conn.uid.return_value = ("OK", [b""])  # no new mail
        return conn

    def test_authenticates_with_xoauth2_and_never_calls_login(self):
        inbox = _make_inbox(self._cfg())
        conn = self._conn_mock()

        with (
            patch(f"{_MODULE}.ensure_access_token", return_value=("tok-1", False)),
            patch(f"{_MODULE}.imaplib.IMAP4_SSL", return_value=conn) as ssl_cls,
        ):
            assert imap_provider.fetch_new_emails(inbox) == []

        conn.login.assert_not_called()
        mechanism, authobject = conn.authenticate.call_args.args
        assert mechanism == "XOAUTH2"
        # imaplib base64-encodes the authobject's bytes itself.
        assert authobject(b"") == b"user=ops@carrier.com\x01auth=Bearer tok-1\x01\x01"
        assert ssl_cls.call_args.args[0] == "imap.gmail.com"

    def test_token_failure_surfaces_before_the_socket_opens(self):
        """A refresh failure must not leave a half-open IMAP connection."""
        from src.services.unifiedchat_service.email_oauth import EmailOAuthError

        inbox = _make_inbox(self._cfg())

        with (
            patch(
                f"{_MODULE}.ensure_access_token",
                side_effect=EmailOAuthError("revoked"),
            ),
            patch(f"{_MODULE}.imaplib.IMAP4_SSL") as ssl_cls,
        ):
            with pytest.raises(EmailOAuthError):
                imap_provider.fetch_new_emails(inbox)

        ssl_cls.assert_not_called()


class TestAuthFailureLogging:
    """A rejected login names the mailbox provider it was rejected by.

    ``[AUTHENTICATIONFAILED] Invalid credentials`` on its own gives no way to
    tell a revoked Gmail grant from a stale Outlook app password or a
    misconfigured private server, so the log carries the transport.
    """

    def _rejecting_conn(self) -> MagicMock:
        conn = MagicMock()
        conn.login.side_effect = imap_provider.imaplib.IMAP4.error(
            "[AUTHENTICATIONFAILED] Invalid credentials (Failure)"
        )
        conn.authenticate.side_effect = conn.login.side_effect
        return conn

    def _fields(self, cfg: dict, *extra) -> dict:
        """Return the kwargs the rejected login logged for ``cfg``."""
        inbox = _make_inbox(cfg)
        conn = self._rejecting_conn()
        with ExitStack() as stack:
            stack.enter_context(
                patch(f"{_MODULE}.imaplib.IMAP4_SSL", return_value=conn)
            )
            stack.enter_context(
                patch(f"{_MODULE}.get_email_password", return_value="pw")
            )
            logger = stack.enter_context(patch(f"{_MODULE}.logger"))
            for cm in extra:
                stack.enter_context(cm)
            with pytest.raises(imap_provider.imaplib.IMAP4.error):
                imap_provider.fetch_new_emails(inbox)
        call = logger.warning.call_args
        assert call.args[0] == "imap_auth_failed"
        return call.kwargs

    def test_oauth_gmail_rejection_is_logged_as_gmail(self):
        fields = self._fields(
            {
                "server_type": "gmail",
                "username": "ops@carrier.com",
                "auth_method": "oauth",
                "oauth_provider": "google",
                "oauth_refresh_token_encrypted": "ciphertext",
                "imap_last_uid": 5,
            },
            patch(f"{_MODULE}.ensure_access_token", return_value=("tok", False)),
        )
        assert fields["inbox_id"] == 42
        assert fields["email_server_type"] == "gmail"
        assert fields["email_auth_method"] == "oauth"
        assert fields["email_oauth_provider"] == "google"
        assert fields["email_imap_host"] == "imap.gmail.com"
        assert "Invalid credentials" in fields["error"]

    def test_password_outlook_rejection_is_logged_as_outlook(self):
        fields = self._fields(
            {
                "server_type": "outlook",
                "username": "ops@carrier.com",
                "smtp_password_encrypted": "ciphertext",
                "imap_last_uid": 5,
            }
        )
        assert fields["email_server_type"] == "outlook"
        assert fields["email_auth_method"] == "password"
        # No grant to name when the inbox authenticates with a password.
        assert fields["email_oauth_provider"] == ""
        assert fields["email_imap_host"] == "outlook.office365.com"

    def test_private_server_rejection_is_logged_as_custom_with_its_host(self):
        fields = self._fields(
            {
                "imap_host": "mail.carrier-private.com",
                "imap_port": 993,
                "username": "ops@carrier.com",
                "smtp_password_encrypted": "ciphertext",
                "imap_last_uid": 5,
            }
        )
        assert fields["email_server_type"] == "custom"
        assert fields["email_auth_method"] == "password"
        assert fields["email_imap_host"] == "mail.carrier-private.com"
