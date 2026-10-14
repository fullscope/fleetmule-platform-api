"""Unit tests for the Resend UnifiedChat email provider."""

from __future__ import annotations

import base64
from unittest.mock import MagicMock, patch

import pytest
from pydantic import SecretStr

from src.services.unifiedchat_service.providers.resend_provider import (
    ResendEmailService,
)

_MODULE = "src.services.unifiedchat_service.providers.resend_provider"


def _mock_settings(mock_email: bool = False, api_key: str = "test-key"):
    s = MagicMock()
    s.DEBUG_MOCK_EMAIL_SERVICE = mock_email
    s.unifiedchat.resend.api_key = SecretStr(api_key)
    return s


def _build_service(mock_email: bool = False) -> ResendEmailService:
    with (
        patch(f"{_MODULE}.get_settings", return_value=_mock_settings(mock_email)),
        patch(f"{_MODULE}.resend"),
    ):
        return ResendEmailService()


class TestResendEmailServiceInit:
    def test_mock_mode_disables_client(self):
        with patch(
            f"{_MODULE}.get_settings",
            return_value=_mock_settings(mock_email=True),
        ):
            svc = ResendEmailService()
        assert svc._enabled is False

    def test_normal_mode_sets_api_key(self):
        with (
            patch(
                f"{_MODULE}.get_settings",
                return_value=_mock_settings(api_key="real-key"),
            ),
            patch(f"{_MODULE}.resend") as mock_resend,
        ):
            svc = ResendEmailService()
        assert svc._enabled is True
        assert mock_resend.api_key == "real-key"


class TestSendUnifiedchatEmail:
    @pytest.mark.asyncio
    async def test_mock_mode_raises_assertion(self):
        svc = _build_service(mock_email=True)
        with pytest.raises(AssertionError, match="mock mode"):
            await svc.send_unifiedchat_email(
                "from@test.com", "to@test.com", "Subject", "<p>Hi</p>"
            )

    @pytest.mark.asyncio
    async def test_send_plain_email(self):
        svc = _build_service()
        with patch(f"{_MODULE}.resend") as mock_resend:
            mock_resend.Emails.send.return_value = {"id": "re_001"}
            result, sent = await svc.send_unifiedchat_email(
                "from@test.com", "to@test.com", "Hello", "<p>World</p>"
            )

        params = mock_resend.Emails.send.call_args.args[0]
        assert params["from"] == "from@test.com"
        assert params["to"] == "to@test.com"
        assert params["subject"] == "Hello"
        assert params["html"] == "<p>World</p>"
        assert "headers" not in params
        assert result.message_id == "re_001"
        assert result.id == "re_001"
        assert sent is None

    @pytest.mark.asyncio
    async def test_send_with_in_reply_to_sets_threading_headers(self):
        svc = _build_service()
        with patch(f"{_MODULE}.resend") as mock_resend:
            mock_resend.Emails.send.return_value = {"id": "re_002"}
            await svc.send_unifiedchat_email(
                "from@test.com",
                "to@test.com",
                "Re: Hello",
                "<p>Reply</p>",
                in_reply_to="<orig@mail.com>",
            )

        params = mock_resend.Emails.send.call_args.args[0]
        assert params["headers"]["In-Reply-To"] == "<orig@mail.com>"
        assert params["headers"]["References"] == "<orig@mail.com>"

    @pytest.mark.asyncio
    async def test_send_with_display_name_and_text_part(self):
        """ENG-1050: the platform address carries the carrier's name and a
        plain-text part, not a bare address over HTML only."""
        svc = _build_service()
        with patch(f"{_MODULE}.resend") as mock_resend:
            mock_resend.Emails.send.return_value = {"id": "re_004"}
            await svc.send_unifiedchat_email(
                "molly@fleetmule.com",
                "to@test.com",
                "Hello",
                "<p>World</p>",
                from_name='Forward "FT" Trucking via Fleetmule',
                body_text="World",
            )

        params = mock_resend.Emails.send.call_args.args[0]
        # formataddr quotes the name, escaping its own quotes.
        assert params["from"] == (
            '"Forward \\"FT\\" Trucking via Fleetmule" <molly@fleetmule.com>'
        )
        assert params["text"] == "World"

    @pytest.mark.asyncio
    async def test_send_without_text_part_omits_it(self):
        svc = _build_service()
        with patch(f"{_MODULE}.resend") as mock_resend:
            mock_resend.Emails.send.return_value = {"id": "re_005"}
            await svc.send_unifiedchat_email(
                "from@test.com", "to@test.com", "Hello", "<p>World</p>"
            )

        assert "text" not in mock_resend.Emails.send.call_args.args[0]

    @pytest.mark.asyncio
    async def test_send_decodes_base64_attachment_to_bytes_list(self):
        svc = _build_service()
        raw = b"PDF content"
        with patch(f"{_MODULE}.resend") as mock_resend:
            mock_resend.Emails.send.return_value = {"id": "re_003"}
            result, sent = await svc.send_unifiedchat_email(
                "from@test.com",
                "to@test.com",
                "With attachment",
                "<p>See attached</p>",
                attachments=[
                    {
                        "content": base64.b64encode(raw).decode(),
                        "filename": "test.pdf",
                        "content_type": "application/pdf",
                    }
                ],
            )

        params = mock_resend.Emails.send.call_args.args[0]
        att = params["attachments"][0]
        assert att["filename"] == "test.pdf"
        assert att["content"] == list(raw)
        assert att["content_type"] == "application/pdf"
        # Resend does not return per-attachment ids on send.
        assert sent is None

    @pytest.mark.asyncio
    async def test_send_handles_non_dict_response(self):
        svc = _build_service()
        with patch(f"{_MODULE}.resend") as mock_resend:
            mock_resend.Emails.send.return_value = object()
            result, _ = await svc.send_unifiedchat_email(
                "from@test.com", "to@test.com", "Hello", "<p>World</p>"
            )
        assert result.message_id == ""


class TestResendReceiving:
    def test_fetch_received_email_returns_none_in_mock_mode(self):
        svc = _build_service(mock_email=True)
        with patch(f"{_MODULE}.resend") as mock_resend:
            assert svc.fetch_received_email("re_1") is None
            mock_resend.Emails.Receiving.get.assert_not_called()

    def test_fetch_received_email_returns_full_content(self):
        svc = _build_service()
        with patch(f"{_MODULE}.resend") as mock_resend:
            mock_resend.Emails.Receiving.get.return_value = {
                "id": "re_1",
                "text": "Hi",
                "html": "<p>Hi</p>",
                "attachments": [{"id": "att_1", "filename": "cdl.pdf"}],
            }
            email = svc.fetch_received_email("re_1")
        mock_resend.Emails.Receiving.get.assert_called_once_with(email_id="re_1")
        assert email["text"] == "Hi"
        assert email["attachments"][0]["filename"] == "cdl.pdf"

    def test_get_received_attachment_parses_url_and_expiry(self):
        svc = _build_service()
        with patch(f"{_MODULE}.resend") as mock_resend:
            mock_resend.Emails.Receiving.Attachments.get.return_value = {
                "download_url": "https://files.resend/att_1",
                "expires_at": "2026-06-06T12:00:00Z",
            }
            result = svc.get_received_attachment("re_1", "att_1")
        mock_resend.Emails.Receiving.Attachments.get.assert_called_once_with(
            email_id="re_1", attachment_id="att_1"
        )
        assert result.download_url == "https://files.resend/att_1"
        assert result.expires_at.year == 2026
        assert result.expires_at.tzinfo is not None

    def test_get_received_attachment_falls_back_when_expiry_unparseable(self):
        svc = _build_service()
        with patch(f"{_MODULE}.resend") as mock_resend:
            mock_resend.Emails.Receiving.Attachments.get.return_value = {
                "download_url": "https://files.resend/att_1",
                "expires_at": "not-a-date",
            }
            result = svc.get_received_attachment("re_1", "att_1")
        # Fallback expiry is in the future (presigned URLs last ~1h).
        assert result.expires_at.tzinfo is not None

    def test_get_received_attachment_raises_in_mock_mode(self):
        svc = _build_service(mock_email=True)
        with pytest.raises(AssertionError, match="mock mode"):
            svc.get_received_attachment("re_1", "att_1")
