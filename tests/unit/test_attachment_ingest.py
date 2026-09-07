"""Unit tests for the reusable message-attachment byte fetchers.

Focus is the transport split in ``fetch_email_attachment_bytes``: a carrier
mailbox (IMAP, Gmail, Graph) leaves its attachments in S3 and records no
provider handle, so the stored object has to be served without ever reaching
the AgentMail/Resend branch — the claim intake and document-filing executors
both go through here, and a claim that arrives without its PDF is the failure
this guards.
"""

from __future__ import annotations

from unittest.mock import AsyncMock, MagicMock, patch

import pytest

from src.services.unifiedchat_service.conversation.attachment_ingest import (
    AttachmentFetchError,
    fetch_email_attachment_bytes,
)

_MODULE = "src.services.unifiedchat_service.conversation.attachment_ingest"
_S3_PATCH = f"{_MODULE}.get_s3_service"


def _message(content_attributes: dict) -> MagicMock:
    msg = MagicMock()
    msg.content_attributes = content_attributes
    return msg


def _s3_attachment(**overrides) -> dict:
    """The shape ``email_mime.extract_attachments`` writes for IMAP/Gmail/Graph."""
    return {
        "attachment_id": "abc123",
        "s3_key": "clients/7/unifiedchat/inbox/3/attachments/abc123/notice.pdf",
        "filename": "notice.pdf",
        "content_type": "application/pdf",
        "size": 12,
        **overrides,
    }


def _mock_s3(download_return: bytes | None = b"%PDF-1.4 fake") -> MagicMock:
    s3 = MagicMock()
    s3.download_object = AsyncMock(return_value=download_return)
    return s3


class TestFetchEmailAttachmentBytes:
    async def test_s3_backed_attachment_is_served_from_the_stored_object(self):
        message = _message({"attachments": [_s3_attachment()]})
        s3 = _mock_s3()

        with patch(_S3_PATCH, return_value=s3):
            content, mime, filename = await fetch_email_attachment_bytes(
                AsyncMock(), message, "abc123"
            )

        assert content == b"%PDF-1.4 fake"
        assert mime == "application/pdf"
        assert filename == "notice.pdf"
        s3.download_object.assert_awaited_once_with(
            "clients/7/unifiedchat/inbox/3/attachments/abc123/notice.pdf"
        )

    async def test_s3_is_preferred_over_provider_metadata(self):
        # A message can carry both (a carrier mailbox that later gained provider
        # ids, or a hand-fixed row). The stored object is the copy we know is
        # reachable, so it must win rather than falling through to a fetch.
        message = _message(
            {
                "attachments": [_s3_attachment()],
                "agentmail_inbox_id": "inbox_1",
                "agentmail_message_id": "msg_1",
            }
        )
        s3 = _mock_s3()

        with (
            patch(_S3_PATCH, return_value=s3),
            patch(
                "src.services.unifiedchat_service.providers.get_agentmail_email_service"
            ) as agentmail,
        ):
            content, _mime, _filename = await fetch_email_attachment_bytes(
                AsyncMock(), message, "abc123"
            )

        assert content == b"%PDF-1.4 fake"
        agentmail.assert_not_called()

    async def test_missing_s3_object_raises(self):
        message = _message({"attachments": [_s3_attachment()]})

        with patch(_S3_PATCH, return_value=_mock_s3(download_return=None)):
            with pytest.raises(AttachmentFetchError):
                await fetch_email_attachment_bytes(AsyncMock(), message, "abc123")

    async def test_s3_attachment_falls_back_to_defaults_when_metadata_is_thin(self):
        message = _message(
            {
                "attachments": [
                    {"attachment_id": "abc123", "s3_key": "clients/7/x/abc123/file"}
                ]
            }
        )

        with patch(_S3_PATCH, return_value=_mock_s3(download_return=b"bytes")):
            content, mime, filename = await fetch_email_attachment_bytes(
                AsyncMock(), message, "abc123"
            )

        assert content == b"bytes"
        assert mime == "application/octet-stream"
        assert filename == "attachment"

    async def test_no_s3_key_and_no_provider_metadata_still_raises(self):
        # The original guard has to survive: an attachment with neither a stored
        # object nor a provider handle is unfetchable, and saying so beats an
        # empty download.
        message = _message(
            {"attachments": [{"attachment_id": "abc123", "filename": "notice.pdf"}]}
        )

        with pytest.raises(AttachmentFetchError, match="Missing provider metadata"):
            await fetch_email_attachment_bytes(AsyncMock(), message, "abc123")

    async def test_unknown_attachment_id_on_an_s3_message_raises(self):
        message = _message({"attachments": [_s3_attachment()]})

        with pytest.raises(AttachmentFetchError, match="Missing provider metadata"):
            await fetch_email_attachment_bytes(AsyncMock(), message, "not-this-one")
