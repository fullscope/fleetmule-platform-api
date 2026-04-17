"""Unit tests for TazWorksMVRService.get_order_report_pdf.

Two-step flow:
  Step 1 — authenticated GET …/resultsAsPdf  → JSON {"resultsUrl": "…"}
  Step 2 — anonymous GET <resultsUrl>        → raw PDF bytes

All HTTP calls are mocked via unittest.mock so there are no real network
requests and no dependency on pytest-httpx.
"""

from __future__ import annotations

from unittest.mock import AsyncMock, MagicMock, patch

import httpx
import pytest

# ---------------------------------------------------------------------------
# Helpers
# ---------------------------------------------------------------------------

_ORDER_ID = "order-guid-123"
_RESULTS_URL = "https://storage.example.com/reports/order-guid-123.pdf?a=signed-token"
_PDF_BYTES = b"%PDF-1.4\nfake pdf content"


def _make_service():
    """Instantiate TazWorksMVRService with dummy settings (no real env required)."""
    with patch(
        "src.services.mvr_service.tazworks_provider.get_settings"
    ) as mock_settings:
        mock_settings.return_value.tazworks.api_token = "test-jwt-token"
        mock_settings.return_value.tazworks.api_base_url = (
            "https://api-sandbox.instascreen.net"
        )
        mock_settings.return_value.tazworks.client_guid = "client-guid-abc"
        mock_settings.return_value.tazworks.client_product_guid = "product-guid-xyz"
        mock_settings.return_value.tazworks.optional_searches = ["INSTANT_DRIVING"]

        from src.services.mvr_service.tazworks_provider import TazWorksMVRService

        return TazWorksMVRService()


def _mock_step1_response(
    status_code: int = 200,
    json_body: dict | None = None,
    raise_exc: Exception | None = None,
) -> MagicMock:
    resp = MagicMock()
    resp.status_code = status_code
    if json_body is not None:
        resp.json = MagicMock(return_value=json_body)
    elif raise_exc is None:
        resp.json = MagicMock(return_value={"resultsUrl": _RESULTS_URL})
    return resp


def _mock_step2_response(
    status_code: int = 200,
    content: bytes = _PDF_BYTES,
    content_type: str = "application/pdf",
) -> MagicMock:
    resp = MagicMock()
    resp.status_code = status_code
    resp.content = content
    resp.headers = {"content-type": content_type}
    return resp


def _build_httpx_mock(step1_resp, step2_resp=None, *, step1_exc=None):
    """Build a patched ``httpx.AsyncClient`` context manager.

    The mock intercepts ``client.get()`` calls:
    - First call  → step1_resp  (or raises step1_exc)
    - Second call → step2_resp
    """
    mock_client = AsyncMock()

    call_count = 0

    async def fake_get(url, *, headers=None, **kwargs):
        nonlocal call_count
        call_count += 1
        if call_count == 1:
            if step1_exc is not None:
                raise step1_exc
            return step1_resp
        return step2_resp

    mock_client.get = fake_get

    # Support ``async with httpx.AsyncClient(...) as client:``
    mock_ctor = MagicMock()
    mock_ctor.return_value.__aenter__ = AsyncMock(return_value=mock_client)
    mock_ctor.return_value.__aexit__ = AsyncMock(return_value=False)

    return patch(
        "src.services.mvr_service.tazworks_provider.httpx.AsyncClient", mock_ctor
    )


# ---------------------------------------------------------------------------
# Tests
# ---------------------------------------------------------------------------


class TestGetOrderReportPdfHappyPath:
    @pytest.mark.asyncio
    async def test_happy_path_returns_pdf_bytes(self):
        """Both steps succeed → PDF bytes starting with %PDF are returned."""
        svc = _make_service()
        step1 = _mock_step1_response()
        step2 = _mock_step2_response()

        with _build_httpx_mock(step1, step2):
            result = await svc.get_order_report_pdf(_ORDER_ID)

        assert result == _PDF_BYTES
        assert result.startswith(b"%PDF")

    @pytest.mark.asyncio
    async def test_happy_path_accepts_pdf_magic_bytes_without_content_type(self):
        """Accepts body starting with %PDF even if Content-Type is absent."""
        svc = _make_service()
        step1 = _mock_step1_response()
        step2 = _mock_step2_response(content_type="application/octet-stream")

        with _build_httpx_mock(step1, step2):
            result = await svc.get_order_report_pdf(_ORDER_ID)

        assert result == _PDF_BYTES

    @pytest.mark.asyncio
    async def test_step2_no_auth_header(self):
        """The Authorization header must NOT be sent on the step-2 request."""
        svc = _make_service()
        step1 = _mock_step1_response()
        step2 = _mock_step2_response()

        captured_headers: list[dict] = []

        mock_client = AsyncMock()
        call_count = 0

        async def recording_get(url, *, headers=None, **kwargs):
            nonlocal call_count
            call_count += 1
            captured_headers.append(dict(headers or {}))
            if call_count == 1:
                return step1
            return step2

        mock_client.get = recording_get
        mock_ctor = MagicMock()
        mock_ctor.return_value.__aenter__ = AsyncMock(return_value=mock_client)
        mock_ctor.return_value.__aexit__ = AsyncMock(return_value=False)

        with patch(
            "src.services.mvr_service.tazworks_provider.httpx.AsyncClient",
            mock_ctor,
        ):
            result = await svc.get_order_report_pdf(_ORDER_ID)

        assert result == _PDF_BYTES
        # Step 1 must carry Authorization
        assert "Authorization" in captured_headers[0]
        # Step 2 must NOT carry Authorization
        assert "Authorization" not in captured_headers[1]


class TestGetOrderReportPdfStep1Failures:
    @pytest.mark.asyncio
    async def test_step1_http_404_returns_none(self):
        """Step-1 HTTP 404 → returns None, no exception raised."""
        svc = _make_service()
        step1 = _mock_step1_response(status_code=404)

        with _build_httpx_mock(step1):
            result = await svc.get_order_report_pdf(_ORDER_ID)

        assert result is None

    @pytest.mark.asyncio
    async def test_step1_http_500_returns_none(self):
        """Step-1 HTTP 500 → returns None."""
        svc = _make_service()
        step1 = _mock_step1_response(status_code=500)

        with _build_httpx_mock(step1):
            result = await svc.get_order_report_pdf(_ORDER_ID)

        assert result is None

    @pytest.mark.asyncio
    async def test_step1_missing_results_url_returns_none(self):
        """Step-1 JSON response without resultsUrl → returns None."""
        svc = _make_service()
        step1 = _mock_step1_response(json_body={"externalIdentifier": "ext-123"})

        with _build_httpx_mock(step1):
            result = await svc.get_order_report_pdf(_ORDER_ID)

        assert result is None

    @pytest.mark.asyncio
    async def test_step1_empty_results_url_returns_none(self):
        """Step-1 JSON with resultsUrl = '' → returns None."""
        svc = _make_service()
        step1 = _mock_step1_response(json_body={"resultsUrl": ""})

        with _build_httpx_mock(step1):
            result = await svc.get_order_report_pdf(_ORDER_ID)

        assert result is None

    @pytest.mark.asyncio
    async def test_step1_null_results_url_returns_none(self):
        """Step-1 JSON with resultsUrl = null → returns None."""
        svc = _make_service()
        step1 = _mock_step1_response(json_body={"resultsUrl": None})

        with _build_httpx_mock(step1):
            result = await svc.get_order_report_pdf(_ORDER_ID)

        assert result is None

    @pytest.mark.asyncio
    async def test_step1_network_exception_returns_none(self):
        """httpx.HTTPError during step 1 → returns None, no exception propagated."""
        svc = _make_service()
        exc = httpx.ConnectError("connection refused")

        with _build_httpx_mock(None, step1_exc=exc):
            result = await svc.get_order_report_pdf(_ORDER_ID)

        assert result is None


class TestGetOrderReportPdfStep2Failures:
    @pytest.mark.asyncio
    async def test_step2_http_500_returns_none(self):
        """Step-2 HTTP 500 → returns None."""
        svc = _make_service()
        step1 = _mock_step1_response()
        step2 = _mock_step2_response(status_code=500)

        with _build_httpx_mock(step1, step2):
            result = await svc.get_order_report_pdf(_ORDER_ID)

        assert result is None

    @pytest.mark.asyncio
    async def test_step2_html_body_returns_none(self):
        """Step-2 returns HTML instead of PDF → returns None."""
        svc = _make_service()
        step1 = _mock_step1_response()
        html_body = b"<html><body>Error: link expired</body></html>"
        step2 = _mock_step2_response(
            content=html_body,
            content_type="text/html; charset=utf-8",
        )

        with _build_httpx_mock(step1, step2):
            result = await svc.get_order_report_pdf(_ORDER_ID)

        assert result is None

    @pytest.mark.asyncio
    async def test_step2_plain_text_body_returns_none(self):
        """Step-2 returns plain text body without %PDF magic → returns None."""
        svc = _make_service()
        step1 = _mock_step1_response()
        step2 = _mock_step2_response(
            content=b"not a pdf at all",
            content_type="text/plain",
        )

        with _build_httpx_mock(step1, step2):
            result = await svc.get_order_report_pdf(_ORDER_ID)

        assert result is None

    @pytest.mark.asyncio
    async def test_step2_http_403_returns_none(self):
        """Step-2 HTTP 403 (expired signed URL) → returns None."""
        svc = _make_service()
        step1 = _mock_step1_response()
        step2 = _mock_step2_response(status_code=403)

        with _build_httpx_mock(step1, step2):
            result = await svc.get_order_report_pdf(_ORDER_ID)

        assert result is None


class TestGetOrderReportPdfNeverRaises:
    @pytest.mark.asyncio
    async def test_does_not_raise_on_http_error(self):
        """Any httpx.HTTPError must be caught; no exception should propagate."""
        svc = _make_service()
        exc = httpx.ReadTimeout("timeout")

        with _build_httpx_mock(None, step1_exc=exc):
            # Must not raise
            result = await svc.get_order_report_pdf(_ORDER_ID)

        assert result is None
