"""
Unit tests for TelegramShareService.
"""

from unittest.mock import AsyncMock, MagicMock, patch

import pytest
from fleetmule_core.models.document import EntityDocumentFile

from fleetmule_core.services.telegram_share_service import (
    TelegramShareResult,
    TelegramShareService,
)


def _make_doc_file(
    *,
    id: int = 1,
    document_id: int = 1,
    s3_key: str = "clients/1/driver/1/CDL/cdl.pdf",
    filename: str = "cdl.pdf",
) -> EntityDocumentFile:
    f = EntityDocumentFile(
        id=id,
        document_id=document_id,
        s3_key=s3_key,
        filename=filename,
        mime_type="application/pdf",
        size_bytes=1024,
    )
    return f


class TestTelegramShareServiceSendDocument:
    """Unit tests for TelegramShareService.send_document()"""

    @pytest.mark.asyncio
    async def test_send_document_success(self):
        """Returns True when Telegram API responds with ok=true."""
        service = TelegramShareService(bot_token="test-token")

        mock_response = MagicMock()
        mock_response.status_code = 200
        mock_response.json.return_value = {"ok": True, "result": {"message_id": 42}}

        with patch("httpx.AsyncClient") as mock_client_cls:
            mock_http = AsyncMock()
            mock_http.__aenter__ = AsyncMock(return_value=mock_http)
            mock_http.__aexit__ = AsyncMock(return_value=False)
            mock_http.post = AsyncMock(return_value=mock_response)
            mock_client_cls.return_value = mock_http

            result = await service.send_document(
                chat_id="123456",
                file_bytes=b"fake-pdf",
                filename="test.pdf",
            )

        assert result is True

    @pytest.mark.asyncio
    async def test_send_document_telegram_error_response(self):
        """Returns False when Telegram API responds with ok=false."""
        service = TelegramShareService(bot_token="test-token")

        mock_response = MagicMock()
        mock_response.status_code = 200
        mock_response.json.return_value = {"ok": False, "description": "Bad Request"}
        mock_response.text = '{"ok": false}'

        with patch("httpx.AsyncClient") as mock_client_cls:
            mock_http = AsyncMock()
            mock_http.__aenter__ = AsyncMock(return_value=mock_http)
            mock_http.__aexit__ = AsyncMock(return_value=False)
            mock_http.post = AsyncMock(return_value=mock_response)
            mock_client_cls.return_value = mock_http

            result = await service.send_document(
                chat_id="123456",
                file_bytes=b"fake-pdf",
                filename="test.pdf",
            )

        assert result is False

    @pytest.mark.asyncio
    async def test_send_document_http_exception_returns_false(self):
        """Returns False when HTTP call raises an exception."""
        service = TelegramShareService(bot_token="test-token")

        with patch("httpx.AsyncClient") as mock_client_cls:
            mock_http = AsyncMock()
            mock_http.__aenter__ = AsyncMock(return_value=mock_http)
            mock_http.__aexit__ = AsyncMock(return_value=False)
            mock_http.post = AsyncMock(side_effect=Exception("network error"))
            mock_client_cls.return_value = mock_http

            result = await service.send_document(
                chat_id="123456",
                file_bytes=b"fake-pdf",
                filename="test.pdf",
            )

        assert result is False

    @pytest.mark.asyncio
    async def test_send_document_non_200_status_returns_false(self):
        """Returns False on non-200 HTTP status even if body parses."""
        service = TelegramShareService(bot_token="test-token")

        mock_response = MagicMock()
        mock_response.status_code = 400
        mock_response.json.return_value = {"ok": True}  # shouldn't matter
        mock_response.text = "Bad Request"

        with patch("httpx.AsyncClient") as mock_client_cls:
            mock_http = AsyncMock()
            mock_http.__aenter__ = AsyncMock(return_value=mock_http)
            mock_http.__aexit__ = AsyncMock(return_value=False)
            mock_http.post = AsyncMock(return_value=mock_response)
            mock_client_cls.return_value = mock_http

            result = await service.send_document(
                chat_id="123456",
                file_bytes=b"fake-pdf",
                filename="test.pdf",
            )

        assert result is False


class TestTelegramShareServiceSendAll:
    """Unit tests for TelegramShareService.send_all_client_documents()"""

    @pytest.mark.asyncio
    async def test_send_all_empty_list_returns_zero_counts(self):
        """Empty documents list yields zero sent and failed."""
        service = TelegramShareService(bot_token="test-token")
        mock_s3 = MagicMock()

        result = await service.send_all_client_documents(
            chat_id="123456",
            documents=[],
            s3_service=mock_s3,
        )

        assert isinstance(result, TelegramShareResult)
        assert result.sent_count == 0
        assert result.failed_count == 0
        assert result.errors == []

    @pytest.mark.asyncio
    async def test_send_all_all_succeed(self):
        """All documents sent successfully increments sent_count."""
        service = TelegramShareService(bot_token="test-token")

        mock_s3 = MagicMock()
        mock_s3.download_object = AsyncMock(return_value=b"pdf-bytes")

        doc_files = [
            _make_doc_file(id=1, filename="file1.pdf"),
            _make_doc_file(id=2, filename="file2.pdf"),
        ]

        with patch.object(
            service, "send_document", new_callable=AsyncMock, return_value=True
        ):
            result = await service.send_all_client_documents(
                chat_id="123456",
                documents=doc_files,
                s3_service=mock_s3,
            )

        assert result.sent_count == 2
        assert result.failed_count == 0
        assert result.errors == []

    @pytest.mark.asyncio
    async def test_send_all_s3_returns_none_counts_failed(self):
        """S3 download returning None increments failed_count and adds error."""
        service = TelegramShareService(bot_token="test-token")

        mock_s3 = MagicMock()
        mock_s3.download_object = AsyncMock(return_value=None)

        doc_files = [_make_doc_file(id=1, filename="missing.pdf")]

        result = await service.send_all_client_documents(
            chat_id="123456",
            documents=doc_files,
            s3_service=mock_s3,
        )

        assert result.sent_count == 0
        assert result.failed_count == 1
        assert len(result.errors) == 1
        assert "missing.pdf" in result.errors[0]

    @pytest.mark.asyncio
    async def test_send_all_telegram_returns_false_counts_failed(self):
        """Telegram send returning False increments failed_count."""
        service = TelegramShareService(bot_token="test-token")

        mock_s3 = MagicMock()
        mock_s3.download_object = AsyncMock(return_value=b"bytes")

        doc_files = [_make_doc_file(id=1, filename="rejected.pdf")]

        with patch.object(
            service, "send_document", new_callable=AsyncMock, return_value=False
        ):
            result = await service.send_all_client_documents(
                chat_id="123456",
                documents=doc_files,
                s3_service=mock_s3,
            )

        assert result.sent_count == 0
        assert result.failed_count == 1
        assert len(result.errors) == 1
        assert "rejected.pdf" in result.errors[0]

    @pytest.mark.asyncio
    async def test_send_all_partial_failure_continues(self):
        """One failure does not abort processing of remaining documents."""
        service = TelegramShareService(bot_token="test-token")

        mock_s3 = MagicMock()
        # First call returns None (failure), second returns bytes (success)
        mock_s3.download_object = AsyncMock(side_effect=[None, b"bytes"])

        doc_files = [
            _make_doc_file(id=1, filename="bad.pdf"),
            _make_doc_file(id=2, filename="good.pdf"),
        ]

        with patch.object(
            service, "send_document", new_callable=AsyncMock, return_value=True
        ):
            result = await service.send_all_client_documents(
                chat_id="123456",
                documents=doc_files,
                s3_service=mock_s3,
            )

        assert result.sent_count == 1
        assert result.failed_count == 1
        assert len(result.errors) == 1

    @pytest.mark.asyncio
    async def test_send_all_exception_in_send_counts_failed(self):
        """Unexpected exception in send_document is caught and counted as failed."""
        service = TelegramShareService(bot_token="test-token")

        mock_s3 = MagicMock()
        mock_s3.download_object = AsyncMock(return_value=b"bytes")

        doc_files = [_make_doc_file(id=1, filename="crash.pdf")]

        with patch.object(
            service,
            "send_document",
            new_callable=AsyncMock,
            side_effect=RuntimeError("unexpected crash"),
        ):
            result = await service.send_all_client_documents(
                chat_id="123456",
                documents=doc_files,
                s3_service=mock_s3,
            )

        assert result.sent_count == 0
        assert result.failed_count == 1
        assert len(result.errors) == 1
        assert "crash.pdf" in result.errors[0]
