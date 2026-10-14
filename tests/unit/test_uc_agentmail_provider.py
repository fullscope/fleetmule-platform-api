"""Unit tests for the AgentMail email provider."""

from __future__ import annotations

from unittest.mock import MagicMock, patch

import pytest
from pydantic import SecretStr

from src.services.unifiedchat_service.providers.agentmail_provider import (
    AgentMailEmailService,
)

_MODULE = "src.services.unifiedchat_service.providers.agentmail_provider"


# ---------------------------------------------------------------------------
# Helpers
# ---------------------------------------------------------------------------


def _mock_settings(mock_email: bool = False, api_key: str = "test-key"):
    s = MagicMock()
    s.DEBUG_MOCK_EMAIL_SERVICE = mock_email
    s.unifiedchat.agentmail.api_key = SecretStr(api_key)
    return s


def _build_service(mock_email: bool = False) -> AgentMailEmailService:
    with (
        patch(f"{_MODULE}.get_settings", return_value=_mock_settings(mock_email)),
        patch(f"{_MODULE}.AgentMail") as mock_am,
    ):
        svc = AgentMailEmailService()
        if not mock_email:
            svc._client = mock_am.return_value
    return svc


# ---------------------------------------------------------------------------
# Constructor
# ---------------------------------------------------------------------------


class TestAgentMailEmailServiceInit:
    """Tests for AgentMailEmailService.__init__."""

    def test_mock_mode_sets_client_none(self):
        with patch(
            f"{_MODULE}.get_settings",
            return_value=_mock_settings(mock_email=True),
        ):
            svc = AgentMailEmailService()
        assert svc._client is None

    def test_normal_mode_creates_client(self):
        with (
            patch(
                f"{_MODULE}.get_settings",
                return_value=_mock_settings(api_key="real-key"),
            ),
            patch(f"{_MODULE}.AgentMail") as mock_am,
        ):
            svc = AgentMailEmailService()
        mock_am.assert_called_once_with(api_key="real-key")
        assert svc._client is not None


# ---------------------------------------------------------------------------
# send_unifiedchat_email
# ---------------------------------------------------------------------------


class TestSendUnifiedchatEmail:
    """Tests for AgentMailEmailService.send_unifiedchat_email."""

    @pytest.mark.asyncio
    async def test_mock_mode_raises_assertion(self):
        svc = _build_service(mock_email=True)
        with pytest.raises(AssertionError, match="mock mode"):
            await svc.send_unifiedchat_email(
                "mbox1", "to@test.com", "Subject", "<p>Hi</p>"
            )

    @pytest.mark.asyncio
    async def test_send_plain_email(self):
        svc = _build_service()
        mock_result = MagicMock()
        mock_result.message_id = "msg-001"
        svc._client.inboxes.messages.send.return_value = mock_result

        result, sent_attachments = await svc.send_unifiedchat_email(
            "mbox1", "to@test.com", "Hello", "<p>World</p>"
        )

        svc._client.inboxes.messages.send.assert_called_once_with(
            "mbox1",
            to="to@test.com",
            subject="Hello",
            html="<p>World</p>",
            text=None,
            attachments=None,
            headers=None,
        )
        assert result.message_id == "msg-001"
        assert sent_attachments is None

    @pytest.mark.asyncio
    async def test_send_with_text_part(self):
        svc = _build_service()
        svc._client.inboxes.messages.send.return_value = MagicMock(message_id="m")

        await svc.send_unifiedchat_email(
            "mbox1", "to@test.com", "Hello", "<p>World</p>", body_text="World"
        )

        assert svc._client.inboxes.messages.send.call_args.kwargs["text"] == "World"

    @pytest.mark.asyncio
    async def test_send_with_in_reply_to(self):
        svc = _build_service()
        mock_result = MagicMock()
        mock_result.message_id = "msg-002"
        svc._client.inboxes.messages.send.return_value = mock_result

        await svc.send_unifiedchat_email(
            "mbox1",
            "to@test.com",
            "Re: Hello",
            "<p>Reply</p>",
            in_reply_to="<orig@mail.com>",
        )

        call_kwargs = svc._client.inboxes.messages.send.call_args
        headers = call_kwargs.kwargs.get("headers") or call_kwargs[1].get("headers")
        assert headers["In-Reply-To"] == "<orig@mail.com>"
        assert headers["References"] == "<orig@mail.com>"

    @pytest.mark.asyncio
    async def test_send_with_bytes_attachment(self):
        svc = _build_service()
        mock_result = MagicMock()
        mock_result.message_id = "msg-003"
        svc._client.inboxes.messages.send.return_value = mock_result

        # Mock the re-fetch of sent message for attachment IDs
        mock_full_msg = MagicMock()
        mock_att = MagicMock()
        mock_att.attachment_id = "att-001"
        mock_att.filename = "test.pdf"
        mock_att.content_type = "application/pdf"
        mock_att.size = 1024
        mock_full_msg.attachments = [mock_att]
        svc._client.inboxes.messages.get.return_value = mock_full_msg

        result, sent_attachments = await svc.send_unifiedchat_email(
            "mbox1",
            "to@test.com",
            "With attachment",
            "<p>See attached</p>",
            attachments=[
                {
                    "content": b"PDF content",
                    "filename": "test.pdf",
                    "content_type": "application/pdf",
                }
            ],
        )

        assert sent_attachments is not None
        assert len(sent_attachments) == 1
        assert sent_attachments[0]["attachment_id"] == "att-001"
        assert sent_attachments[0]["filename"] == "test.pdf"

    @pytest.mark.asyncio
    async def test_send_with_string_attachment(self):
        svc = _build_service()
        mock_result = MagicMock()
        mock_result.message_id = "msg-004"
        svc._client.inboxes.messages.send.return_value = mock_result

        mock_full_msg = MagicMock()
        mock_full_msg.attachments = None
        svc._client.inboxes.messages.get.return_value = mock_full_msg

        result, sent_attachments = await svc.send_unifiedchat_email(
            "mbox1",
            "to@test.com",
            "With attachment",
            "<p>See attached</p>",
            attachments=[
                {
                    "content": "base64encodedstring",
                    "filename": "doc.txt",
                }
            ],
        )

        # No attachments returned from re-fetch
        assert sent_attachments is None

    @pytest.mark.asyncio
    async def test_attachment_refetch_failure_graceful(self):
        """When re-fetching sent message fails, sent_attachments is None."""
        svc = _build_service()
        mock_result = MagicMock()
        mock_result.message_id = "msg-005"
        svc._client.inboxes.messages.send.return_value = mock_result
        svc._client.inboxes.messages.get.side_effect = RuntimeError("network")

        result, sent_attachments = await svc.send_unifiedchat_email(
            "mbox1",
            "to@test.com",
            "With attachment",
            "<p>See attached</p>",
            attachments=[{"content": b"data", "filename": "f.bin"}],
        )

        assert result.message_id == "msg-005"
        assert sent_attachments is None


# ---------------------------------------------------------------------------
# get_unifiedchat_attachment
# ---------------------------------------------------------------------------


class TestGetUnifiedchatAttachment:
    """Tests for AgentMailEmailService.get_unifiedchat_attachment."""

    def test_mock_mode_raises_assertion(self):
        svc = _build_service(mock_email=True)
        with pytest.raises(AssertionError, match="mock mode"):
            svc.get_unifiedchat_attachment("inbox1", "msg1", "att1")

    def test_returns_attachment(self):
        svc = _build_service()
        mock_att = MagicMock()
        mock_att.url = "https://example.com/att1"
        svc._client.inboxes.messages.get_attachment.return_value = mock_att

        result = svc.get_unifiedchat_attachment("inbox1", "msg1", "att1")

        svc._client.inboxes.messages.get_attachment.assert_called_once_with(
            inbox_id="inbox1",
            message_id="msg1",
            attachment_id="att1",
        )
        assert result.url == "https://example.com/att1"
