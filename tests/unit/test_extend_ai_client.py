"""Unit tests for src/services/extend_ai_client.py.

Every test drives ``httpx.MockTransport`` — no network, and no Extend.ai API
key is needed (there is none in CI).
"""

import httpx
import pytest

import src.services.extend_ai_client as client_module
from src.services.extend_ai_client import (
    ExtendAiAuthError,
    ExtendAiClient,
    ExtendAiError,
    ExtendAiRateLimited,
    ExtendAiRunFailed,
    ExtendFieldType,
    FormDetectionRun,
    is_configured,
)

UPLOAD_RESPONSE = {
    "object": "file",
    "id": "file_abc123",
    "name": "Scan.pdf",
    "type": "PDF",
    "metadata": {"pageCount": 2},
    "dataRetention": {"mode": "workspace_default"},
}

DETECT_RESPONSE = {
    "object": "form_detection_run",
    "id": "sgr_xyz789",
    "status": "PROCESSED",
    "failureReason": None,
    "failureMessage": None,
    "file": UPLOAD_RESPONSE,
    "config": {"engineVersion": "1.0.0"},
    "metrics": {"processingTimeMs": 39622, "pageCount": 2, "fieldCount": 2},
    "output": {
        "schema": {
            "type": "object",
            "required": ["driver_full_name_1"],
            "properties": {
                "driver_full_name_1": {
                    "type": ["string", "null"],
                    "description": "Enter the driver's full name.",
                    "extend_edit:field_type": "text",
                    "extend_edit:page_index": 0,
                    "extend_edit:bbox": {
                        "top": 913.38,
                        "left": 732.25,
                        "right": 1423.85,
                        "bottom": 993.21,
                    },
                },
                "examiner_signature_1": {
                    "type": ["string", "null"],
                    "extend_edit:field_type": "signature",
                    "extend_edit:page_index": 1,
                    "extend_edit:bbox": {
                        "top": 1211.41,
                        "left": 352.54,
                        "right": 697.76,
                        "bottom": 1277.23,
                    },
                },
            },
        },
        "annotatedSchema": {"type": "object", "properties": {}},
        "mappingResult": None,
    },
}


def _build_client(handler, **kwargs) -> ExtendAiClient:
    """Client wired to a MockTransport, with settings bypassed entirely."""
    transport = httpx.MockTransport(handler)
    defaults = {
        "api_key": "test-key",
        "base_url": "https://api.extend.ai",
        "api_version": "2026-02-09",
        "engine_version": "1.0.0",
        "timeout_seconds": 30.0,
    }
    defaults.update(kwargs)
    return ExtendAiClient(http=httpx.AsyncClient(transport=transport), **defaults)


@pytest.fixture(autouse=True)
def _no_backoff_sleep(monkeypatch):
    """Neutralise retry backoff so retry tests stay in the millisecond range."""
    slept: list[float] = []

    async def fake_sleep(seconds: float) -> None:
        slept.append(seconds)

    monkeypatch.setattr(client_module, "_sleep", fake_sleep)
    return slept


class TestDetectFormFromBytes:
    async def test_happy_path_uploads_detects_then_deletes(self):
        calls: list[tuple[str, str]] = []

        def handler(request: httpx.Request) -> httpx.Response:
            calls.append((request.method, request.url.path))
            if request.url.path == "/files/upload":
                assert request.headers["authorization"] == "Bearer test-key"
                assert request.headers["x-extend-api-version"] == "2026-02-09"
                assert b"Scan.pdf" in request.content
                return httpx.Response(200, json=UPLOAD_RESPONSE)
            if request.url.path == "/detect_form":
                return httpx.Response(200, json=DETECT_RESPONSE)
            if request.url.path == "/files/file_abc123":
                return httpx.Response(204)
            raise AssertionError(f"unexpected path {request.url.path}")

        client = _build_client(handler)
        run = await client.detect_form_from_bytes(b"%PDF-1.7 fake", "Scan.pdf")
        await client.aclose()

        assert calls == [
            ("POST", "/files/upload"),
            ("POST", "/detect_form"),
            ("DELETE", "/files/file_abc123"),
        ]
        assert run.id == "sgr_xyz789"
        assert run.status == "PROCESSED"
        assert run.page_count == 2

        fields = run.detected_fields()
        assert [f.name for f in fields] == [
            "driver_full_name_1",
            "examiner_signature_1",
        ]
        assert fields[0].field_type is ExtendFieldType.TEXT
        assert fields[0].page_index == 0
        assert fields[0].bbox.left == pytest.approx(732.25)
        assert fields[0].bbox.width == pytest.approx(691.6)
        assert fields[1].field_type is ExtendFieldType.SIGNATURE
        assert fields[1].page_index == 1

    async def test_deletes_uploaded_file_even_when_detection_raises(self):
        calls: list[str] = []

        def handler(request: httpx.Request) -> httpx.Response:
            calls.append(request.url.path)
            if request.url.path == "/files/upload":
                return httpx.Response(200, json=UPLOAD_RESPONSE)
            if request.url.path == "/detect_form":
                return httpx.Response(400, json={"error": "bad file"})
            return httpx.Response(204)

        client = _build_client(handler)
        with pytest.raises(ExtendAiError):
            await client.detect_form_from_bytes(b"%PDF", "Scan.pdf")
        await client.aclose()

        assert "/files/file_abc123" in calls


class TestDetectForm:
    async def test_sends_pinned_engine_version_and_advanced_options(self):
        seen: dict = {}

        def handler(request: httpx.Request) -> httpx.Response:
            import json as json_lib

            seen.update(json_lib.loads(request.content))
            return httpx.Response(200, json=DETECT_RESPONSE)

        client = _build_client(handler)
        await client.detect_form("file_abc123", native_fields_only=True)
        await client.aclose()

        assert seen["file"] == {"id": "file_abc123"}
        assert seen["config"]["engineVersion"] == "1.0.0"
        assert seen["config"]["advancedOptions"] == {
            "tableParsingEnabled": True,
            "radioEnumsEnabled": True,
            "nativeFieldsOnly": True,
            "conditionalGenerationEnabled": False,
        }

    async def test_failed_status_raises_run_failed_with_reason(self):
        payload = {
            **DETECT_RESPONSE,
            "status": "FAILED",
            "failureReason": "UNSUPPORTED_FILE",
            "failureMessage": "Encrypted PDF",
        }

        client = _build_client(lambda r: httpx.Response(200, json=payload))
        with pytest.raises(ExtendAiRunFailed) as excinfo:
            await client.detect_form("file_abc123")
        await client.aclose()

        assert excinfo.value.failure_reason == "UNSUPPORTED_FILE"
        assert excinfo.value.failure_message == "Encrypted PDF"
        assert excinfo.value.run_id == "sgr_xyz789"

    async def test_prefers_schema_but_falls_back_to_annotated(self):
        payload = {
            **DETECT_RESPONSE,
            "output": {
                "schema": {"type": "object", "properties": {}},
                "annotatedSchema": DETECT_RESPONSE["output"]["schema"],
            },
        }
        run = FormDetectionRun.model_validate(payload)
        assert len(run.detected_fields()) == 2
        assert run.detected_fields(source="schema") == []


class TestErrorHandling:
    async def test_401_raises_auth_error_without_retrying(self, _no_backoff_sleep):
        attempts = []

        def handler(request: httpx.Request) -> httpx.Response:
            attempts.append(request.url.path)
            return httpx.Response(401, json={"error": "unauthorized"})

        client = _build_client(handler)
        with pytest.raises(ExtendAiAuthError):
            await client.detect_form("file_abc123")
        await client.aclose()

        assert len(attempts) == 1
        assert _no_backoff_sleep == []

    async def test_403_raises_auth_error(self):
        client = _build_client(lambda r: httpx.Response(403, json={}))
        with pytest.raises(ExtendAiAuthError):
            await client.detect_form("file_abc123")
        await client.aclose()

    async def test_429_then_200_succeeds_after_backoff(self, _no_backoff_sleep):
        responses = [
            httpx.Response(429, headers={"retry-after": "2"}, json={}),
            httpx.Response(200, json=DETECT_RESPONSE),
        ]

        def handler(request: httpx.Request) -> httpx.Response:
            return responses.pop(0)

        client = _build_client(handler)
        run = await client.detect_form("file_abc123")
        await client.aclose()

        assert run.id == "sgr_xyz789"
        # Retry-After wins over the exponential ceiling.
        assert _no_backoff_sleep == [2.0]

    async def test_persistent_429_raises_rate_limited_with_retry_after(self):
        client = _build_client(
            lambda r: httpx.Response(429, headers={"retry-after": "5"}, json={})
        )
        with pytest.raises(ExtendAiRateLimited) as excinfo:
            await client.detect_form("file_abc123")
        await client.aclose()

        assert excinfo.value.retry_after == 5.0
        assert excinfo.value.status_code == 429

    async def test_four_consecutive_500s_raise(self, _no_backoff_sleep):
        attempts = []

        def handler(request: httpx.Request) -> httpx.Response:
            attempts.append(1)
            return httpx.Response(500, text="boom")

        client = _build_client(handler)
        with pytest.raises(ExtendAiError) as excinfo:
            await client.detect_form("file_abc123")
        await client.aclose()

        # 1 initial attempt + MAX_RETRIES retries, then give up.
        assert len(attempts) == client_module.MAX_RETRIES + 1
        assert len(_no_backoff_sleep) == client_module.MAX_RETRIES
        assert excinfo.value.status_code == 500

    async def test_non_retryable_4xx_raises_immediately(self, _no_backoff_sleep):
        attempts = []

        def handler(request: httpx.Request) -> httpx.Response:
            attempts.append(1)
            return httpx.Response(422, text="bad request")

        client = _build_client(handler)
        with pytest.raises(ExtendAiError) as excinfo:
            await client.detect_form("file_abc123")
        await client.aclose()

        assert len(attempts) == 1
        assert not isinstance(excinfo.value, ExtendAiRateLimited)
        assert _no_backoff_sleep == []

    async def test_missing_api_key_raises_before_any_request(self):
        def handler(request: httpx.Request) -> httpx.Response:
            raise AssertionError("should not reach the network")

        client = _build_client(handler, api_key="")
        assert client.is_configured() is False
        with pytest.raises(ExtendAiAuthError):
            await client.detect_form("file_abc123")
        await client.aclose()


class TestDeleteFile:
    async def test_swallows_404(self):
        client = _build_client(lambda r: httpx.Response(404, json={}))
        await client.delete_file("file_gone")  # must not raise
        await client.aclose()

    async def test_swallows_server_error(self, _no_backoff_sleep):
        client = _build_client(lambda r: httpx.Response(500, text="boom"))
        await client.delete_file("file_abc123")  # best-effort, never raises
        await client.aclose()


class TestIsConfigured:
    def test_module_helper_reads_settings(self, monkeypatch):
        from types import SimpleNamespace

        monkeypatch.setattr(
            "src.settings.get_settings",
            lambda: SimpleNamespace(EXTENDAI_API_KEY=None),
        )
        assert is_configured() is False

        monkeypatch.setattr(
            "src.settings.get_settings",
            lambda: SimpleNamespace(EXTENDAI_API_KEY="sk-live-xxx"),
        )
        assert is_configured() is True

    def test_settings_expose_extendai_defaults(self):
        """The five EXTENDAI_* settings exist with the pinned defaults."""
        from src.settings.settings import Settings

        defaults = Settings.model_fields
        assert defaults["EXTENDAI_API_KEY"].default is None
        assert defaults["EXTENDAI_BASE_URL"].default == "https://api.extend.ai"
        assert defaults["EXTENDAI_API_VERSION"].default == "2026-02-09"
        # Never "latest": a silent engine swap would move every bbox.
        assert defaults["EXTENDAI_ENGINE_VERSION"].default == "1.0.0"
        assert defaults["EXTENDAI_TIMEOUT_SECONDS"].default == 300.0

    def test_client_method_tracks_its_own_key(self):
        assert _build_client(lambda r: httpx.Response(200)).is_configured() is True
        assert (
            _build_client(lambda r: httpx.Response(200), api_key="").is_configured()
            is False
        )
