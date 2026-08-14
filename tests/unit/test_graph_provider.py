"""Unit tests for the Microsoft Graph transport.

Microsoft-connected mailboxes are read and sent through Graph rather than
IMAP/SMTP, so that a tenant's SMTP AUTH policy can no longer break sending
while consent and inbound mail keep working.  These tests pin the behaviour
that split depends on: which inboxes route where, that the timestamp watermark
advances the way the poll worker assumes and never re-delivers, and that a
message sent through Graph records the ``Message-ID`` Exchange actually assigned.

No network: ``graph_provider._send_request`` is mocked throughout.
"""

from __future__ import annotations

import base64
from email.message import EmailMessage
from unittest.mock import MagicMock, patch
from urllib.parse import parse_qs, urlsplit

import httpx
import jwt
import pytest
from fleetmule_core.models.uc_inbox import UcInbox, UcInboxType

from src.services.unifiedchat_service import email_oauth
from src.services.unifiedchat_service.inbox_channels import (
    MAILBOX_TRANSPORT_GRAPH_API,
    advance_email_watermark,
    get_email_graph_received,
    get_email_graph_seen_ids,
    get_mailbox_transport,
    set_email_graph_received,
    uses_graph_api,
)
from src.services.unifiedchat_service.providers import (
    graph_provider,
    has_smtp_config,
    resolve_oauth_account_email,
    sends_from_own_mailbox,
)
from src.services.unifiedchat_service.providers import (
    has_incoming_email_config as incoming_dispatch,
)

_MODULE = "src.services.unifiedchat_service.providers.graph_provider"
_PROVIDERS = "src.services.unifiedchat_service.providers"
_ROOT = graph_provider._API_ROOT

pytestmark = pytest.mark.usefixtures("mock_get_settings")


def _connected_inbox(provider_key: str = "microsoft") -> UcInbox:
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


def _raw_message(subject: str, body: str = "hello") -> bytes:
    msg = EmailMessage()
    msg["From"] = "shipper@example.com"
    msg["To"] = "dispatch@carrier.com"
    msg["Subject"] = subject
    msg["Message-ID"] = f"<{subject}@example.com>"
    msg.set_content(body)
    return msg.as_bytes()


def _json_response(body: dict) -> MagicMock:
    response = MagicMock()
    response.content = b"{}"
    response.json.return_value = body
    return response


def _raw_response(content: bytes) -> MagicMock:
    response = MagicMock()
    response.content = content
    return response


class TestTransportSelection:
    def test_microsoft_grant_routes_to_graph(self):
        inbox = _connected_inbox()
        assert uses_graph_api(inbox) is True
        assert get_mailbox_transport(inbox) == MAILBOX_TRANSPORT_GRAPH_API

    def test_google_grant_stays_on_the_gmail_api(self):
        assert uses_graph_api(_connected_inbox("google")) is False

    def test_password_inbox_stays_on_imap_smtp(self):
        inbox = UcInbox(id=1, name="X", type=UcInboxType.custom, carrier_id=7)
        assert uses_graph_api(inbox) is False

    def test_outlook_inbox_still_counts_as_sending_from_its_own_mailbox(self):
        """A Graph inbox holds no SMTP credentials, so the SMTP predicate says
        False — but the carrier's own account is what carries the mail, which
        is what billing and inbox resolution actually ask."""
        inbox = _connected_inbox()

        assert has_smtp_config(inbox) is False
        assert sends_from_own_mailbox(inbox) is True
        assert incoming_dispatch(inbox) is True


class TestAccountEmail:
    """What a connected Outlook mailbox ends up being called."""

    def _lookup(self, profile: dict) -> tuple[str, list[str]]:
        """Return the resolved address and the properties Graph was asked for."""
        selected: list[str] = []

        def fake(method, url, token, **kw):
            query = parse_qs(urlsplit(url).query)
            selected.extend(query.get("$select", [""])[0].split(","))
            return _json_response(profile)

        with patch(f"{_MODULE}._send_request", side_effect=fake):
            return graph_provider.fetch_account_email("tok"), selected

    def test_primary_smtp_address_is_preferred(self):
        address, selected = self._lookup(
            {"mail": "dispatch@carrier.com", "userPrincipalName": "d@carrier.local"}
        )

        assert address == "dispatch@carrier.com"
        assert "mail" in selected

    def test_upn_covers_a_mailbox_with_no_mail_attribute(self):
        """``userPrincipalName`` has to be named in ``$select`` for this to be
        reachable at all — Graph returns nothing a ``$select`` didn't ask for."""
        address, selected = self._lookup(
            {"mail": None, "userPrincipalName": "dispatch@contoso.com"}
        )

        assert address == "dispatch@contoso.com"
        assert "userPrincipalName" in selected

    def test_refusal_resolves_to_empty_rather_than_raising(self):
        """A tenant that withholds ``User.Read`` leaves the connect flow to fall
        back to the grant's claims; it must not fail the connection."""
        with patch(
            f"{_MODULE}._send_request",
            side_effect=graph_provider.GraphApiError("403 — ErrorAccessDenied"),
        ):
            assert graph_provider.fetch_account_email("tok") == ""

    def test_graph_outranks_the_sign_in_claims(self):
        """Mail leaves from the mailbox's primary SMTP address, which a tenant
        is free to make something other than the account's sign-in name."""
        tokens = {
            "access_token": "tok",
            "id_token": jwt.encode({"preferred_username": "d@carrier.local"}, "x"),
        }

        with patch(
            f"{_PROVIDERS}.fetch_graph_account_email",
            return_value="dispatch@carrier.com",
        ):
            assert (
                resolve_oauth_account_email("microsoft", tokens)
                == "dispatch@carrier.com"
            )

    def test_claims_cover_a_grant_graph_cannot_answer_for(self):
        tokens = {
            "access_token": "tok",
            "id_token": jwt.encode({"preferred_username": "dispatch@contoso.com"}, "x"),
        }

        with patch(f"{_PROVIDERS}.fetch_graph_account_email", return_value=""):
            assert (
                resolve_oauth_account_email("microsoft", tokens)
                == "dispatch@contoso.com"
            )


class TestIncoming:
    def test_first_poll_anchors_at_the_newest_message_without_ingesting(self):
        inbox = _connected_inbox()

        def fake(method, url, token, **kw):
            assert "$orderby=receivedDateTime%20desc" in url
            return _json_response(
                {"value": [{"id": "m9", "receivedDateTime": "2026-08-01T10:00:00Z"}]}
            )

        with (
            patch(f"{_MODULE}.ensure_access_token", return_value=("tok", False)),
            patch(f"{_MODULE}._send_request", side_effect=fake),
        ):
            payloads = graph_provider.fetch_new_messages(inbox)

        assert payloads == []
        assert get_email_graph_received(inbox) == "2026-08-01T10:00:00Z"
        # The incremental query is inclusive of this second, so the message the
        # baseline skipped has to be named or it arrives as new next poll.
        assert get_email_graph_seen_ids(inbox) == ["m9"]

    def test_first_poll_on_an_empty_mailbox_anchors_at_the_epoch(self):
        """Anchoring at "now" instead would let clock skew between us and
        Exchange swallow the very first message the carrier receives."""
        inbox = _connected_inbox()

        with (
            patch(f"{_MODULE}.ensure_access_token", return_value=("tok", False)),
            patch(
                f"{_MODULE}._send_request", return_value=_json_response({"value": []})
            ),
        ):
            assert graph_provider.fetch_new_messages(inbox) == []

        assert get_email_graph_received(inbox) == graph_provider._EPOCH

    def test_incremental_poll_filters_on_the_watermark_and_orders_oldest_first(self):
        inbox = _connected_inbox()
        set_email_graph_received(inbox, "2026-08-01T10:00:00Z")
        seen_query: dict = {}

        def fake(method, url, token, **kw):
            if "/mailFolders/inbox/messages" in url:
                seen_query.update(parse_qs(urlsplit(url).query))
                return _json_response(
                    {
                        "value": [
                            {
                                "id": "m1",
                                "receivedDateTime": "2026-08-01T11:00:00Z",
                                "conversationId": "c-1",
                            },
                            {
                                "id": "m2",
                                "receivedDateTime": "2026-08-01T12:00:00Z",
                                "conversationId": "c-2",
                            },
                        ]
                    }
                )
            if url == f"{_ROOT}/messages/m1/$value":
                return _raw_response(_raw_message("first"))
            if url == f"{_ROOT}/messages/m2/$value":
                return _raw_response(_raw_message("second"))
            raise AssertionError(f"unexpected call to {url}")

        with (
            patch(f"{_MODULE}.ensure_access_token", return_value=("tok", False)),
            patch(f"{_MODULE}._send_request", side_effect=fake),
        ):
            payloads = graph_provider.fetch_new_messages(inbox)

        assert seen_query["$filter"] == ["receivedDateTime ge 2026-08-01T10:00:00Z"]
        assert seen_query["$orderby"] == ["receivedDateTime"]
        assert [p["subject"] for p in payloads] == ["first", "second"]
        assert [p["graph_received_at"] for p in payloads] == [
            "2026-08-01T11:00:00Z",
            "2026-08-01T12:00:00Z",
        ]
        assert [p["graph_message_id"] for p in payloads] == ["m1", "m2"]
        assert all(p["provider"] == "graph" for p in payloads)
        # Graph supplies a real conversation id; the IMAP path has none.
        assert [p["thread_id"] for p in payloads] == ["c-1", "c-2"]

    def test_the_message_the_watermark_names_is_never_delivered_twice(self):
        """The bug this guard exists for.

        Graph reports ``receivedDateTime`` truncated to whole seconds but
        filters on the full-precision value, so a message stored at ``…:02.4``
        and reported as ``…:02Z`` satisfies ``gt …:02Z`` — its own watermark.
        Every poll re-delivered it; the carrier's conversation grew a duplicate
        every two minutes.
        """
        inbox = _connected_inbox()
        set_email_graph_received(inbox, "2026-08-01T10:00:00Z", "m1")

        def fake(method, url, token, **kw):
            if "/mailFolders/inbox/messages" in url:
                return _json_response(
                    {
                        "value": [
                            {
                                "id": "m1",
                                "receivedDateTime": "2026-08-01T10:00:00Z",
                                "conversationId": "c-1",
                            }
                        ]
                    }
                )
            raise AssertionError(f"should not have fetched {url}")

        with (
            patch(f"{_MODULE}.ensure_access_token", return_value=("tok", False)),
            patch(f"{_MODULE}._send_request", side_effect=fake),
        ):
            assert graph_provider.fetch_new_messages(inbox) == []

    def test_a_later_arrival_in_the_watermark_second_is_still_ingested(self):
        """The other half of the same truncation: two messages one second apart
        share a watermark, and skipping the whole second would lose the second
        one outright."""
        inbox = _connected_inbox()
        set_email_graph_received(inbox, "2026-08-01T10:00:00Z", "m1")

        def fake(method, url, token, **kw):
            if "/mailFolders/inbox/messages" in url:
                return _json_response(
                    {
                        "value": [
                            {
                                "id": "m1",
                                "receivedDateTime": "2026-08-01T10:00:00Z",
                                "conversationId": "c-1",
                            },
                            {
                                "id": "m2",
                                "receivedDateTime": "2026-08-01T10:00:00Z",
                                "conversationId": "c-1",
                            },
                        ]
                    }
                )
            if url == f"{_ROOT}/messages/m2/$value":
                return _raw_response(_raw_message("second"))
            raise AssertionError(f"unexpected call to {url}")

        with (
            patch(f"{_MODULE}.ensure_access_token", return_value=("tok", False)),
            patch(f"{_MODULE}._send_request", side_effect=fake),
        ):
            payloads = graph_provider.fetch_new_messages(inbox)

        assert [p["graph_message_id"] for p in payloads] == ["m2"]

        # Processing it joins m1 under the same watermark rather than replacing
        # it, so neither is re-delivered on the next poll.
        advance_email_watermark(inbox, payloads[0])
        assert get_email_graph_received(inbox) == "2026-08-01T10:00:00Z"
        assert get_email_graph_seen_ids(inbox) == ["m1", "m2"]

    def test_message_without_a_timestamp_is_skipped(self):
        """The watermark could never advance past it, so every later poll would
        deliver it again."""
        inbox = _connected_inbox()
        set_email_graph_received(inbox, "2026-08-01T10:00:00Z")

        def fake(method, url, token, **kw):
            if "/mailFolders/inbox/messages" in url:
                return _json_response(
                    {"value": [{"id": "m1", "conversationId": "c-1"}]}
                )
            raise AssertionError(f"should not have fetched {url}")

        with (
            patch(f"{_MODULE}.ensure_access_token", return_value=("tok", False)),
            patch(f"{_MODULE}._send_request", side_effect=fake),
        ):
            assert graph_provider.fetch_new_messages(inbox) == []

    def test_api_errors_carry_the_bounded_code_only(self):
        inbox = _connected_inbox()
        set_email_graph_received(inbox, "2026-08-01T10:00:00Z")
        response = MagicMock()
        response.status_code = 403
        response.json.return_value = {
            "error": {
                "code": "ErrorAccessDenied",
                "message": "Access to dispatch@carrier.com is denied",
            }
        }

        with (
            patch(f"{_MODULE}.ensure_access_token", return_value=("tok", False)),
            patch(f"{_MODULE}.httpx.Client") as client_cls,
        ):
            client_cls.return_value.__enter__.return_value.request.return_value = (
                response
            )
            with pytest.raises(graph_provider.GraphApiError) as exc:
                graph_provider.fetch_new_messages(inbox)

        assert "ErrorAccessDenied" in str(exc.value)
        # The mailbox address rode in on the message field; it must not surface.
        assert "dispatch@carrier.com" not in str(exc.value)


class TestWatermarkDispatch:
    def test_graph_payload_advances_the_received_timestamp(self):
        inbox = _connected_inbox()
        advance_email_watermark(
            inbox,
            {"graph_received_at": "2026-08-02T09:00:00Z", "graph_message_id": "m7"},
        )
        assert get_email_graph_received(inbox) == "2026-08-02T09:00:00Z"
        assert get_email_graph_seen_ids(inbox) == ["m7"]

    def test_a_new_second_starts_a_fresh_id_guard(self):
        """Ids only ever guard the second they were taken at, so the list stays
        one entry long in the ordinary case instead of growing per message."""
        inbox = _connected_inbox()
        set_email_graph_received(inbox, "2026-08-01T10:00:00Z", "m1")

        advance_email_watermark(
            inbox,
            {"graph_received_at": "2026-08-01T10:00:05Z", "graph_message_id": "m2"},
        )

        assert get_email_graph_seen_ids(inbox) == ["m2"]

    def test_a_missing_timestamp_leaves_the_watermark_alone(self):
        """Better to re-deliver on the next poll than to blank the watermark
        and re-ingest the whole window."""
        inbox = _connected_inbox()
        set_email_graph_received(inbox, "2026-08-01T10:00:00Z", "m1")

        advance_email_watermark(inbox, {})

        assert get_email_graph_received(inbox) == "2026-08-01T10:00:00Z"
        assert get_email_graph_seen_ids(inbox) == ["m1"]


def _sent_item(
    *,
    internet_message_id: str,
    conversation_id: str = "conv-1",
    subject: str = "Re: load",
    to: str = "shipper@example.com",
) -> dict:
    return {
        "internetMessageId": internet_message_id,
        "conversationId": conversation_id,
        "subject": subject,
        "toRecipients": [{"emailAddress": {"address": to}}],
    }


class TestOutgoing:
    @staticmethod
    def _sender(sent_items: list[dict], calls: list[tuple]):
        """Answer ``/sendMail`` and the Sent Items read-back that follows it."""

        def fake(method, url, token, **kw):
            calls.append((method, url))
            if method == "POST" and url == f"{_ROOT}/sendMail":
                assert kw["content_type"] == "text/plain"
                calls.append(("mime", base64.b64decode(kw["content"])))
                return _json_response({})
            if method == "GET" and "/mailFolders/sentitems/messages" in url:
                return _json_response({"value": sent_items})
            raise AssertionError(f"unexpected call to {method} {url}")

        return fake

    async def test_send_posts_the_mime_to_sendmail(self):
        inbox = _connected_inbox()
        calls: list[tuple] = []
        sent = [_sent_item(internet_message_id="<exchange-assigned@carrier.com>")]

        with (
            patch(f"{_MODULE}.ensure_access_token", return_value=("tok", True)),
            patch(f"{_MODULE}._send_request", side_effect=self._sender(sent, calls)),
        ):
            (
                result,
                attachments,
            ) = await graph_provider.GraphEmailService().send_unifiedchat_email(
                inbox=inbox,
                to="shipper@example.com",
                subject="Re: load",
                body_html="<p>on our way</p>",
            )

        assert result.oauth_token_refreshed is True
        assert attachments is None

        assert [c[1] for c in calls if c[0] == "POST"] == [f"{_ROOT}/sendMail"]

        mime = next(c[1] for c in calls if c[0] == "mime").decode()
        assert "To: shipper@example.com" in mime
        assert "on our way" in mime

    async def test_send_records_the_ids_exchange_assigned(self):
        """``/sendMail`` reports neither, and a reply is correlated by both.

        The composed ``Message-ID`` may not survive the trip out, and the
        conversation a reply arrives on is Exchange's to name — so both are
        read from the copy filed in Sent Items.
        """
        inbox = _connected_inbox()
        calls: list[tuple] = []
        sent = [
            _sent_item(
                internet_message_id="<exchange-assigned@carrier.com>",
                conversation_id="AAQkAGconv=",
            )
        ]

        with (
            patch(f"{_MODULE}.ensure_access_token", return_value=("tok", False)),
            patch(f"{_MODULE}._send_request", side_effect=self._sender(sent, calls)),
        ):
            result, _ = await graph_provider.GraphEmailService().send_unifiedchat_email(
                inbox=inbox,
                to="shipper@example.com",
                subject="Re: load",
                body_html="<p>on our way</p>",
            )

        assert result.message_id == "<exchange-assigned@carrier.com>"
        assert result.thread_id == "AAQkAGconv="

    async def test_send_ignores_another_conversation_in_sent_items(self):
        """The window holds every recent send, not just this one."""
        inbox = _connected_inbox()
        calls: list[tuple] = []
        sent = [
            _sent_item(
                internet_message_id="<other@carrier.com>",
                conversation_id="other-conv",
                subject="Rate confirmation",
                to="broker@example.com",
            ),
            _sent_item(
                internet_message_id="<ours@carrier.com>",
                conversation_id="our-conv",
            ),
        ]

        with (
            patch(f"{_MODULE}.ensure_access_token", return_value=("tok", False)),
            patch(f"{_MODULE}._send_request", side_effect=self._sender(sent, calls)),
        ):
            result, _ = await graph_provider.GraphEmailService().send_unifiedchat_email(
                inbox=inbox,
                to="shipper@example.com",
                subject="Re: load",
                body_html="<p>on our way</p>",
            )

        assert result.thread_id == "our-conv"

    async def test_send_keeps_the_composed_id_when_the_copy_never_appears(self):
        """A send that worked must not fail because the read-back didn't."""
        inbox = _connected_inbox()
        calls: list[tuple] = []

        with (
            patch(f"{_MODULE}.ensure_access_token", return_value=("tok", False)),
            patch(f"{_MODULE}.time.sleep"),
            patch(f"{_MODULE}._send_request", side_effect=self._sender([], calls)),
        ):
            result, _ = await graph_provider.GraphEmailService().send_unifiedchat_email(
                inbox=inbox,
                to="shipper@example.com",
                subject="Re: load",
                body_html="<p>on our way</p>",
            )

        assert result.message_id.endswith("@carrier.com>")
        assert result.thread_id == ""
        reads = [c for c in calls if c[0] == "GET"]
        assert len(reads) == graph_provider._SENT_LOOKUP_ATTEMPTS

    @pytest.mark.parametrize(
        "failure",
        [
            graph_provider.GraphApiError("ErrorAccessDenied"),
            httpx.ReadTimeout("read-back timed out"),
        ],
        ids=["refused", "network"],
    )
    async def test_send_survives_a_failed_sent_items_read(self, failure):
        """The message is already delivered; the read-back must not undo that.

        ``SendEmailService`` turns anything raised here into a 502 the operator
        reads as "not sent", so a timeout on the follow-up read would have them
        send it a second time.
        """
        inbox = _connected_inbox()

        def fake(method, url, token, **kw):
            if method == "POST":
                return _json_response({})
            raise failure

        with (
            patch(f"{_MODULE}.ensure_access_token", return_value=("tok", False)),
            patch(f"{_MODULE}._send_request", side_effect=fake),
        ):
            result, _ = await graph_provider.GraphEmailService().send_unifiedchat_email(
                inbox=inbox,
                to="shipper@example.com",
                subject="Re: load",
                body_html="<p>on our way</p>",
            )

        assert result.message_id.endswith("@carrier.com>")
        assert result.thread_id == ""

    async def test_send_never_writes_a_draft(self):
        """Creating a message is a ``Mail.ReadWrite`` operation, and this grant
        holds ``Mail.Read``/``Mail.Send`` — Graph answered every such attempt
        with ``403 ErrorAccessDenied``."""
        inbox = _connected_inbox()
        urls: list[str] = []

        def fake(method, url, token, **kw):
            urls.append(url)
            return _json_response({})

        with (
            patch(f"{_MODULE}.ensure_access_token", return_value=("tok", False)),
            patch(f"{_MODULE}.time.sleep"),
            patch(f"{_MODULE}._send_request", side_effect=fake),
        ):
            await graph_provider.GraphEmailService().send_unifiedchat_email(
                inbox=inbox,
                to="shipper@example.com",
                subject="Re: load",
                body_html="<p>on our way</p>",
            )

        assert f"{_ROOT}/messages" not in urls

    async def test_send_reports_a_graph_rejection_rather_than_swallowing_it(self):
        inbox = _connected_inbox()

        with (
            patch(f"{_MODULE}.ensure_access_token", return_value=("tok", False)),
            patch(
                f"{_MODULE}._send_request",
                side_effect=graph_provider.GraphApiError("nope"),
            ),
        ):
            with pytest.raises(graph_provider.GraphApiError):
                await graph_provider.GraphEmailService().send_unifiedchat_email(
                    inbox=inbox,
                    to="shipper@example.com",
                    subject="Re: load",
                    body_html="<p>on our way</p>",
                )
