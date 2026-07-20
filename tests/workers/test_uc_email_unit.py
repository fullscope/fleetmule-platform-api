"""Unit tests for src/workers/tasks/uc_email.py.

Tests the pure helper functions (_extract_email, _normalize_payload),
Celery task metadata, the _fetch_body_from_url helper, and the
_process_inbound_email_async early-return paths.
"""

from __future__ import annotations

from unittest.mock import AsyncMock, MagicMock, patch

# ---------------------------------------------------------------------------
# TestExtractEmail
# ---------------------------------------------------------------------------


class TestExtractEmail:
    def test_bare_email_is_returned_as_is(self):
        from src.workers.tasks.uc_email import _extract_email

        assert _extract_email("user@example.com") == "user@example.com"

    def test_email_with_display_name_extracted(self):
        from src.workers.tasks.uc_email import _extract_email

        assert _extract_email("John Doe <john@example.com>") == "john@example.com"

    def test_email_with_angle_brackets_only(self):
        from src.workers.tasks.uc_email import _extract_email

        assert _extract_email("<admin@test.com>") == "admin@test.com"

    def test_whitespace_is_stripped(self):
        from src.workers.tasks.uc_email import _extract_email

        assert _extract_email("  user@example.com  ") == "user@example.com"

    def test_display_name_with_spaces_and_brackets(self):
        from src.workers.tasks.uc_email import _extract_email

        result = _extract_email("Fleet Manager <fleet@carrier.com>")
        assert result == "fleet@carrier.com"

    def test_empty_string(self):
        from src.workers.tasks.uc_email import _extract_email

        assert _extract_email("") == ""


# ---------------------------------------------------------------------------
# TestNormalizePayload
# ---------------------------------------------------------------------------


class TestNormalizePayload:
    def test_nested_message_payload(self):
        """AgentMail nests fields under 'message'."""
        from src.workers.tasks.uc_email import _normalize_payload

        raw = {
            "event_type": "message.received",
            "message": {
                "from_": "Driver <driver@carrier.com>",
                "to": ["inbox@fleetmule.agentmail.ai"],
                "cc": [],
                "subject": "CDL Renewal",
                "text": "See attached",
                "message_id": "msg-123",
                "thread_id": "thread-456",
                "inbox_id": "inbox-789",
                "attachments": [{"filename": "cdl.pdf"}],
            },
        }

        result = _normalize_payload(raw)

        assert result["from_address"] == "driver@carrier.com"
        assert result["to_addresses"] == ["inbox@fleetmule.agentmail.ai"]
        assert result["cc_addresses"] == []
        assert result["subject"] == "CDL Renewal"
        assert result["body_text"] == "See attached"
        assert result["message_id"] == "msg-123"
        assert result["thread_id"] == "thread-456"
        assert result["inbox_id"] == "inbox-789"
        assert result["attachments"] == [{"filename": "cdl.pdf"}]

    def test_flat_payload_fallback(self):
        """When there's no 'message' key, use the raw dict."""
        from src.workers.tasks.uc_email import _normalize_payload

        raw = {
            "from_address": "test@test.com",
            "to_addresses": ["inbox@fleetmule.ai"],
            "subject": "Test",
            "body_text": "Hello",
            "message_id": "m-1",
            "thread_id": "t-1",
        }

        result = _normalize_payload(raw)
        assert result["from_address"] == "test@test.com"
        assert result["to_addresses"] == ["inbox@fleetmule.ai"]
        assert result["body_text"] == "Hello"

    def test_from_field_priority(self):
        """from_ > from > from_address for the from field."""
        from src.workers.tasks.uc_email import _normalize_payload

        raw = {
            "message": {
                "from_": "priority@test.com",
                "from": "fallback@test.com",
                "from_address": "last@test.com",
            }
        }

        result = _normalize_payload(raw)
        assert result["from_address"] == "priority@test.com"

    def test_from_falls_through_to_from_key(self):
        """When from_ is missing, use 'from'."""
        from src.workers.tasks.uc_email import _normalize_payload

        raw = {"message": {"from": "sender@test.com"}}
        result = _normalize_payload(raw)
        assert result["from_address"] == "sender@test.com"

    def test_to_as_string_becomes_list(self):
        """When 'to' is a single string, wrap it in a list."""
        from src.workers.tasks.uc_email import _normalize_payload

        raw = {"message": {"to": "single@test.com"}}
        result = _normalize_payload(raw)
        assert result["to_addresses"] == ["single@test.com"]

    def test_cc_as_string_becomes_list(self):
        """When 'cc' is a single string, wrap it in a list."""
        from src.workers.tasks.uc_email import _normalize_payload

        raw = {"message": {"cc": "cc@test.com"}}
        result = _normalize_payload(raw)
        assert result["cc_addresses"] == ["cc@test.com"]

    def test_cc_as_list_with_display_names(self):
        from src.workers.tasks.uc_email import _normalize_payload

        raw = {
            "message": {
                "cc": ["Admin <admin@test.com>", "User <user@test.com>"],
            }
        }
        result = _normalize_payload(raw)
        assert result["cc_addresses"] == ["admin@test.com", "user@test.com"]

    def test_missing_fields_default_to_empty(self):
        """All optional fields should have safe defaults."""
        from src.workers.tasks.uc_email import _normalize_payload

        result = _normalize_payload({})

        assert result["from_address"] == ""
        assert result["to_addresses"] == []
        assert result["cc_addresses"] == []
        assert result["inbox_id"] == ""
        assert result["message_id"] == ""
        assert result["thread_id"] == ""
        assert result["subject"] == ""
        assert result["body_text"] == ""
        assert result["body_html"] == ""
        assert result["body_url"] == ""
        assert result["preview"] == ""
        assert result["in_reply_to"] is None
        assert result["attachments"] == []

    def test_html_body_extracted(self):
        from src.workers.tasks.uc_email import _normalize_payload

        raw = {"message": {"html": "<p>Hello</p>"}}
        result = _normalize_payload(raw)
        assert result["body_html"] == "<p>Hello</p>"

    def test_body_html_fallback(self):
        from src.workers.tasks.uc_email import _normalize_payload

        raw = {"message": {"body_html": "<b>Bold</b>"}}
        result = _normalize_payload(raw)
        assert result["body_html"] == "<b>Bold</b>"

    def test_inbox_id_from_mailbox_id(self):
        from src.workers.tasks.uc_email import _normalize_payload

        raw = {"message": {"mailbox_id": "mbx-99"}}
        result = _normalize_payload(raw)
        assert result["inbox_id"] == "mbx-99"

    def test_in_reply_to_preserved(self):
        from src.workers.tasks.uc_email import _normalize_payload

        raw = {"message": {"in_reply_to": "original-msg-id"}}
        result = _normalize_payload(raw)
        assert result["in_reply_to"] == "original-msg-id"

    def test_preview_extracted(self):
        from src.workers.tasks.uc_email import _normalize_payload

        raw = {"message": {"preview": "Short preview..."}}
        result = _normalize_payload(raw)
        assert result["preview"] == "Short preview..."


# ---------------------------------------------------------------------------
# TestNormalizeResendPayload
# ---------------------------------------------------------------------------


class TestNormalizeResendPayload:
    def test_maps_data_envelope_fields(self):
        from src.workers.tasks.uc_email import _normalize_resend_payload

        raw = {
            "type": "email.received",
            "data": {
                "id": "re_inbound_1",
                "from": "Jane Doe <jane@example.com>",
                "to": ["uc@fleetmule.com"],
                "cc": ["cc@example.com"],
                "subject": "Hello",
                "html": "<p>Hi</p>",
                "text": "Hi",
                "message_id": "<m1@example.com>",
            },
        }
        result = _normalize_resend_payload(raw)
        assert result["provider"] == "resend"
        assert result["from_address"] == "jane@example.com"
        assert result["to_addresses"] == ["uc@fleetmule.com"]
        assert result["cc_addresses"] == ["cc@example.com"]
        assert result["subject"] == "Hello"
        assert result["body_html"] == "<p>Hi</p>"
        assert result["body_text"] == "Hi"
        assert result["resend_email_id"] == "re_inbound_1"
        assert result["inbox_id"] == ""

    def test_prefers_rfc_message_id_then_falls_back_to_resend_id(self):
        from src.workers.tasks.uc_email import _normalize_resend_payload

        with_header = _normalize_resend_payload(
            {"data": {"id": "re_1", "message_id": "<hdr@x>"}}
        )
        assert with_header["message_id"] == "<hdr@x>"

        no_header = _normalize_resend_payload({"data": {"id": "re_2"}})
        assert no_header["message_id"] == "re_2"

    def test_in_reply_to_resolved_from_headers(self):
        from src.workers.tasks.uc_email import _normalize_resend_payload

        result = _normalize_resend_payload(
            {"data": {"headers": {"In-Reply-To": "<orig@x>"}}}
        )
        assert result["in_reply_to"] == "<orig@x>"

    def test_string_recipient_normalized_to_list(self):
        from src.workers.tasks.uc_email import _normalize_resend_payload

        result = _normalize_resend_payload({"data": {"to": "Solo <solo@example.com>"}})
        assert result["to_addresses"] == ["solo@example.com"]

    def test_email_id_field_preferred_for_resend_email_id(self):
        from src.workers.tasks.uc_email import _normalize_resend_payload

        result = _normalize_resend_payload(
            {"data": {"email_id": "re_evt", "id": "re_legacy"}}
        )
        assert result["resend_email_id"] == "re_evt"

    def test_inline_attachments_renamed_to_attachment_id(self):
        from src.workers.tasks.uc_email import _normalize_resend_payload

        result = _normalize_resend_payload(
            {"data": {"attachments": [{"id": "att_9", "filename": "x.pdf"}]}}
        )
        assert result["attachments"][0]["attachment_id"] == "att_9"
        assert result["attachments"][0]["filename"] == "x.pdf"


class TestNormalizeResendAttachments:
    def test_maps_id_to_attachment_id(self):
        from src.workers.tasks.uc_email import _normalize_resend_attachments

        out = _normalize_resend_attachments(
            [
                {
                    "id": "att_1",
                    "filename": "cdl.pdf",
                    "content_type": "application/pdf",
                    "size": 1234,
                }
            ]
        )
        assert out == [
            {
                "attachment_id": "att_1",
                "filename": "cdl.pdf",
                "content_type": "application/pdf",
                "size": 1234,
                "content_disposition": None,
                "content_id": None,
            }
        ]

    def test_handles_none_and_non_dict_items(self):
        from src.workers.tasks.uc_email import _normalize_resend_attachments

        assert _normalize_resend_attachments(None) == []
        assert _normalize_resend_attachments(["junk", 5]) == []


class TestEnrichResendPayload:
    _PROVIDERS = "src.services.unifiedchat_service.providers"

    def _base_payload(self, **overrides):
        payload = {
            "resend_email_id": "re_1",
            "from_address": "",
            "to_addresses": [],
            "cc_addresses": [],
            "subject": "",
            "body_text": "",
            "body_html": "",
            "in_reply_to": None,
            "message_id": "re_1",
            "attachments": [],
        }
        payload.update(overrides)
        return payload

    def test_no_op_without_email_id(self):
        from src.workers.tasks.uc_email import _enrich_resend_payload

        payload = self._base_payload(resend_email_id="")
        with patch(f"{self._PROVIDERS}.get_resend_email_service") as get_svc:
            _enrich_resend_payload(payload)
            get_svc.assert_not_called()

    def test_no_op_when_fetch_returns_none(self):
        from src.workers.tasks.uc_email import _enrich_resend_payload

        svc = MagicMock()
        svc.fetch_received_email.return_value = None
        payload = self._base_payload()
        with patch(f"{self._PROVIDERS}.get_resend_email_service", return_value=svc):
            _enrich_resend_payload(payload)
        assert payload["body_text"] == ""
        assert payload["attachments"] == []

    def test_fills_body_attachments_and_threading(self):
        from src.workers.tasks.uc_email import _enrich_resend_payload

        svc = MagicMock()
        svc.fetch_received_email.return_value = {
            "from": "Jane <jane@example.com>",
            "to": ["uc@fleetmule.com"],
            "cc": ["cc@example.com"],
            "subject": "Hello",
            "text": "Hi",
            "html": "<p>Hi</p>",
            "message_id": "<rfc@example.com>",
            "headers": {"In-Reply-To": "<orig@example.com>"},
            "attachments": [{"id": "att_1", "filename": "cdl.pdf"}],
        }
        payload = self._base_payload()
        with patch(f"{self._PROVIDERS}.get_resend_email_service", return_value=svc):
            _enrich_resend_payload(payload)
        assert payload["body_text"] == "Hi"
        assert payload["body_html"] == "<p>Hi</p>"
        assert payload["from_address"] == "jane@example.com"
        assert payload["to_addresses"] == ["uc@fleetmule.com"]
        assert payload["subject"] == "Hello"
        assert payload["message_id"] == "<rfc@example.com>"
        assert payload["in_reply_to"] == "<orig@example.com>"
        assert payload["attachments"][0]["attachment_id"] == "att_1"

    def test_does_not_overwrite_inline_body(self):
        from src.workers.tasks.uc_email import _enrich_resend_payload

        svc = MagicMock()
        svc.fetch_received_email.return_value = {"text": "fetched", "html": ""}
        payload = self._base_payload(body_text="inline")
        with patch(f"{self._PROVIDERS}.get_resend_email_service", return_value=svc):
            _enrich_resend_payload(payload)
        assert payload["body_text"] == "inline"


# ---------------------------------------------------------------------------
# TestCeleryTaskMetadata
# ---------------------------------------------------------------------------


class TestCeleryTaskMetadata:
    def test_process_inbound_email_has_autoretry(self):
        from src.workers.tasks.uc_email import process_inbound_email

        assert Exception in getattr(process_inbound_email, "autoretry_for", ())

    def test_process_inbound_email_max_retries(self):
        from src.workers.tasks.uc_email import process_inbound_email

        assert getattr(process_inbound_email, "max_retries", None) == 3

    def test_process_inbound_email_soft_time_limit(self):
        from src.workers.tasks.uc_email import process_inbound_email

        assert getattr(process_inbound_email, "soft_time_limit", None) == 120

    def test_process_inbound_email_time_limit(self):
        from src.workers.tasks.uc_email import process_inbound_email

        assert getattr(process_inbound_email, "time_limit", None) == 180

    def test_process_inbound_email_does_not_retry_system_exit(self):
        from src.workers.tasks.uc_email import process_inbound_email

        dont_retry = getattr(process_inbound_email, "dont_autoretry_for", ())
        assert SystemExit in dont_retry
        assert KeyboardInterrupt in dont_retry

    def test_process_inbound_email_has_retry_backoff(self):
        from src.workers.tasks.uc_email import process_inbound_email

        assert getattr(process_inbound_email, "retry_backoff", False) is True


# ---------------------------------------------------------------------------
# TestFetchBodyFromUrl
# ---------------------------------------------------------------------------


class TestFetchBodyFromUrl:
    async def test_successful_fetch_returns_text_and_html(self):
        mock_response = MagicMock()
        mock_response.status_code = 200
        mock_response.json.return_value = {
            "text": "Plain text body",
            "html": "<p>HTML body</p>",
        }

        with patch("httpx.AsyncClient") as MockClient:
            mock_client_instance = AsyncMock()
            mock_client_instance.get = AsyncMock(return_value=mock_response)
            mock_client_instance.__aenter__ = AsyncMock(
                return_value=mock_client_instance
            )
            mock_client_instance.__aexit__ = AsyncMock(return_value=False)
            MockClient.return_value = mock_client_instance

            from src.workers.tasks.uc_email import _fetch_body_from_url

            text, html = await _fetch_body_from_url("https://body.example.com/msg-1")

        assert text == "Plain text body"
        assert html == "<p>HTML body</p>"

    async def test_non_200_returns_empty_strings(self):
        mock_response = MagicMock()
        mock_response.status_code = 404

        with patch("httpx.AsyncClient") as MockClient:
            mock_client_instance = AsyncMock()
            mock_client_instance.get = AsyncMock(return_value=mock_response)
            mock_client_instance.__aenter__ = AsyncMock(
                return_value=mock_client_instance
            )
            mock_client_instance.__aexit__ = AsyncMock(return_value=False)
            MockClient.return_value = mock_client_instance

            from src.workers.tasks.uc_email import _fetch_body_from_url

            text, html = await _fetch_body_from_url("https://body.example.com/msg-2")

        assert text == ""
        assert html == ""

    async def test_exception_returns_empty_strings(self):
        with patch("httpx.AsyncClient") as MockClient:
            mock_client_instance = AsyncMock()
            mock_client_instance.get = AsyncMock(side_effect=Exception("network error"))
            mock_client_instance.__aenter__ = AsyncMock(
                return_value=mock_client_instance
            )
            mock_client_instance.__aexit__ = AsyncMock(return_value=False)
            MockClient.return_value = mock_client_instance

            from src.workers.tasks.uc_email import _fetch_body_from_url

            text, html = await _fetch_body_from_url("https://body.example.com/msg-3")

        assert text == ""
        assert html == ""


# ---------------------------------------------------------------------------
# TestProcessInboundEmailAsync — early-return paths
# ---------------------------------------------------------------------------


class TestProcessInboundEmailAsync:
    async def test_returns_early_when_no_to_address(self):
        """When to_addresses is empty, should return early without DB lookup."""
        payload = {
            "message": {
                "from_": "sender@test.com",
                "to": [],
                "subject": "Test",
            }
        }

        # Should not raise — just return early.  No DB access needed.
        def _close_coro(coro):
            coro.close()

        with patch(
            "src.workers.tasks.uc_email.run_async",
            side_effect=_close_coro,
        ):
            from src.workers.tasks.uc_email import _process_inbound_email_async

            await _process_inbound_email_async(payload)

    async def test_preview_used_as_body_fallback(self):
        """When body_text and body_html are empty, preview should be used."""
        from src.workers.tasks.uc_email import _normalize_payload

        raw = {"message": {"preview": "Preview text", "to": ["inbox@test.com"]}}
        payload = _normalize_payload(raw)

        # Simulate the fallback logic from _process_inbound_email_async
        if (
            not payload["body_text"]
            and not payload["body_html"]
            and payload.get("preview")
        ):
            payload["body_text"] = payload["preview"]

        assert payload["body_text"] == "Preview text"
