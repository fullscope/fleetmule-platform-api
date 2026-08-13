"""Unit tests for the Gmail REST transport.

Google-connected mailboxes are read and sent through the Gmail API rather than
IMAP/SMTP, because the scopes that drive IMAP/SMTP are broader than what
UnifiedChat does with an inbox.  These tests pin the behaviour that split
depends on: which inboxes route to which transport, that the sync watermark
advances the way the poll worker assumes, and that a message sent through
Gmail records the ``Message-ID`` as delivered rather than the one we composed.

No network: ``gmail_provider._request`` is mocked throughout.
"""

from __future__ import annotations

import base64
from email.message import EmailMessage
from unittest.mock import patch

import httpx
import pytest
from fleetmule_core.models.uc_inbox import UcInbox, UcInboxType

from src.services.unifiedchat_service import email_oauth
from src.services.unifiedchat_service.inbox_channels import (
    advance_email_watermark,
    get_email_history_id,
    get_email_imap_uid,
    set_email_history_id,
    uses_gmail_api,
)
from src.services.unifiedchat_service.providers import (
    gmail_provider,
    has_smtp_config,
    sends_from_own_mailbox,
)
from src.services.unifiedchat_service.providers import (
    has_incoming_email_config as incoming_dispatch,
)

_MODULE = "src.services.unifiedchat_service.providers.gmail_provider"

pytestmark = pytest.mark.usefixtures("mock_get_settings")


def _connected_inbox(provider_key: str = "google") -> UcInbox:
    """An inbox holding a usable grant for ``provider_key``."""
    inbox = UcInbox(
        id=42,
        name="Dispatch",
        type=UcInboxType.custom,
        carrier_id=7,
        additional_attributes={},
    )
    email_oauth.store_tokens(
        inbox,
        provider_key=provider_key,
        tokens={
            "access_token": "access-1",
            "refresh_token": "refresh-1",
            "expires_in": 3600,
        },
        account_email="dispatch@carrier.com",
    )
    return inbox


def _raw_message(subject: str, body: str = "hello") -> str:
    msg = EmailMessage()
    msg["From"] = "shipper@example.com"
    msg["To"] = "dispatch@carrier.com"
    msg["Subject"] = subject
    msg["Message-ID"] = f"<{subject}@example.com>"
    msg.set_content(body)
    return base64.urlsafe_b64encode(msg.as_bytes()).decode("ascii")


def _history_record(record_id: int, message_id: str, labels: list[str]) -> dict:
    return {
        "id": str(record_id),
        "messagesAdded": [
            {
                "message": {
                    "id": message_id,
                    "threadId": f"t-{message_id}",
                    "labelIds": labels,
                }
            }
        ],
    }


class TestTransportSelection:
    def test_google_grant_routes_to_the_gmail_api(self):
        assert uses_gmail_api(_connected_inbox("google")) is True

    def test_microsoft_grant_routes_to_graph_not_gmail(self):
        assert uses_gmail_api(_connected_inbox("microsoft")) is False

    def test_password_inbox_stays_on_imap_smtp(self):
        inbox = UcInbox(id=1, name="X", type=UcInboxType.custom, carrier_id=7)
        assert uses_gmail_api(inbox) is False

    def test_gmail_inbox_without_a_username_is_not_pollable(self):
        inbox = _connected_inbox()
        cfg = inbox.additional_attributes["channels"]["email"]
        cfg.pop("username")
        assert gmail_provider.has_gmail_api_config(inbox) is False

    def test_gmail_inbox_still_counts_as_sending_from_its_own_mailbox(self):
        """Usage tracking and ``inbox_resolver`` need "does the carrier's own
        account carry this mail" — the answer that decides whether the platform
        pays to deliver it. A Gmail inbox holds no SMTP credentials, so asking
        ``has_smtp_config`` returns False and flips both decisions."""
        inbox = _connected_inbox()

        assert uses_gmail_api(inbox) is True
        assert has_smtp_config(inbox) is False
        assert sends_from_own_mailbox(inbox) is True
        assert incoming_dispatch(inbox) is True


class TestIncoming:
    def test_first_poll_anchors_the_watermark_without_ingesting(self):
        """A carrier connecting an existing mailbox must not have years of mail
        replayed into their conversations."""
        inbox = _connected_inbox()

        with (
            patch(f"{_MODULE}.ensure_access_token", return_value=("tok", False)),
            patch(f"{_MODULE}._request", return_value={"historyId": "5000"}) as request,
        ):
            payloads = gmail_provider.fetch_new_messages(inbox)

        assert payloads == []
        assert get_email_history_id(inbox) == 5000
        request.assert_called_once_with("GET", "/profile", "tok")

    def test_incremental_poll_returns_new_inbox_mail_only(self):
        inbox = _connected_inbox()
        set_email_history_id(inbox, 5000)

        def fake_request(method, path, token, *, params=None, json=None):
            if path == "/history":
                return {
                    "history": [
                        # At the watermark — already ingested on a prior poll.
                        _history_record(5000, "m0", ["INBOX"]),
                        _history_record(5001, "m1", ["INBOX"]),
                        # Same message reported again under a later record.
                        _history_record(5002, "m1", ["INBOX"]),
                        _history_record(5003, "m2", ["DRAFT"]),
                        _history_record(5004, "m3", ["INBOX", "UNREAD"]),
                    ]
                }
            if path == "/messages/m1":
                return {"raw": _raw_message("first"), "threadId": "t-m1"}
            if path == "/messages/m3":
                return {"raw": _raw_message("second"), "threadId": "t-m3"}
            raise AssertionError(f"unexpected fetch of {path}")

        with (
            patch(f"{_MODULE}.ensure_access_token", return_value=("tok", False)),
            patch(f"{_MODULE}._request", side_effect=fake_request),
        ):
            payloads = gmail_provider.fetch_new_messages(inbox)

        assert [p["subject"] for p in payloads] == ["first", "second"]
        assert [p["gmail_history_id"] for p in payloads] == [5001, 5004]
        assert all(p["provider"] == "gmail" for p in payloads)
        # Gmail supplies a real conversation id; the IMAP path has none.
        assert [p["thread_id"] for p in payloads] == ["t-m1", "t-m3"]

    def test_expired_history_rebaselines_instead_of_replaying(self):
        """Gmail prunes history after about a week. Re-anchoring costs the
        intervening mail; a full sync would flood the carrier's conversations
        with their entire mailbox."""
        inbox = _connected_inbox()
        set_email_history_id(inbox, 5000)

        def fake_request(method, path, token, *, params=None, json=None):
            if path == "/history":
                raise gmail_provider._HistoryExpired
            if path == "/profile":
                return {"historyId": "9000"}
            raise AssertionError(f"unexpected call to {path}")

        with (
            patch(f"{_MODULE}.ensure_access_token", return_value=("tok", False)),
            patch(f"{_MODULE}._request", side_effect=fake_request),
        ):
            payloads = gmail_provider.fetch_new_messages(inbox)

        assert payloads == []
        assert get_email_history_id(inbox) == 9000


class TestWatermarkDispatch:
    def test_gmail_payload_advances_the_history_id(self):
        inbox = _connected_inbox()
        advance_email_watermark(inbox, {"gmail_history_id": 5150})
        assert get_email_history_id(inbox) == 5150

    def test_imap_payload_advances_the_uid(self):
        # A password inbox — the only kind still on IMAP.
        inbox = UcInbox(id=1, name="X", type=UcInboxType.custom, carrier_id=7)
        advance_email_watermark(inbox, {"imap_uid": 88})
        assert get_email_imap_uid(inbox) == 88


class TestOutgoing:
    async def test_send_records_the_message_id_gmail_delivered(self):
        """Gmail discards the ``Message-ID`` we compose and stamps its own, so
        the composed value names nothing a recipient could reply against — their
        ``In-Reply-To`` will carry Gmail's."""
        inbox = _connected_inbox()
        sent: dict = {}

        def fake_request(method, path, token, *, params=None, json=None):
            if path == "/messages/send":
                sent["raw"] = json["raw"]
                return {"id": "gm-1", "threadId": "gt-1"}
            if path == "/messages/gm-1":
                return {
                    "payload": {
                        "headers": [
                            {"name": "Subject", "value": "Re: load"},
                            {
                                "name": "Message-Id",
                                "value": "<gmail-issued@mail.gmail.com>",
                            },
                        ]
                    }
                }
            raise AssertionError(f"unexpected call to {path}")

        with (
            patch(f"{_MODULE}.ensure_access_token", return_value=("tok", True)),
            patch(f"{_MODULE}._request", side_effect=fake_request),
        ):
            (
                result,
                attachments,
            ) = await gmail_provider.GmailEmailService().send_unifiedchat_email(
                inbox=inbox,
                to="shipper@example.com",
                subject="Re: load",
                body_html="<p>on our way</p>",
            )

        assert result.message_id == "<gmail-issued@mail.gmail.com>"
        assert result.gmail_message_id == "gm-1"
        assert result.thread_id == "gt-1"
        # A renewed token rode out on the result so the caller persists the row.
        assert result.oauth_token_refreshed is True
        assert attachments is None

        raw = base64.urlsafe_b64decode(sent["raw"]).decode()
        assert "To: shipper@example.com" in raw
        assert "on our way" in raw

    @pytest.mark.parametrize(
        "failure",
        [
            gmail_provider.GmailApiError("metadata lookup exploded"),
            httpx.ReadTimeout("read-back timed out"),
        ],
        ids=["api-error", "network"],
    )
    async def test_send_falls_back_to_the_composed_message_id(self, failure):
        """A failed read-back costs correlation on one thread; it must not
        fail the send.

        Including when the read never reached Gmail: the message is already
        delivered, and ``SendEmailService`` reports anything raised here as a
        502 the operator reads as "not sent" and answers by sending again.
        """
        inbox = _connected_inbox()

        def fake_request(method, path, token, *, params=None, json=None):
            if path == "/messages/send":
                return {"id": "gm-2", "threadId": "gt-2"}
            raise failure

        with (
            patch(f"{_MODULE}.ensure_access_token", return_value=("tok", False)),
            patch(f"{_MODULE}._request", side_effect=fake_request),
        ):
            result, _ = await gmail_provider.GmailEmailService().send_unifiedchat_email(
                inbox=inbox,
                to="shipper@example.com",
                subject="Re: load",
                body_html="<p>on our way</p>",
            )

        assert result.message_id.endswith("@carrier.com>")
        assert result.gmail_message_id == "gm-2"
