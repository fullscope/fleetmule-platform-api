"""
Unit tests for src/services/overlay_ai_service.py.

Covers:
- MAX_AI_DETECT_PDF_BYTES constant presence and value
- _get_agent caching behaviour (same key → same instance, different key → new instance)
- detect_overlay_fields raises RuntimeError when no API key is configured
- detect_overlay_fields does NOT mutate os.environ
- GoogleProvider receives the API key directly (no env var side-effect)
"""

import os
from unittest.mock import AsyncMock, MagicMock, patch

import pytest

import src.services.overlay_ai_service as svc_module
from src.services.overlay_ai_service import (
    MAX_AI_DETECT_PDF_BYTES,
    _get_agent,
    detect_overlay_fields,
)


class TestMaxPdfBytesConstant:
    """MAX_AI_DETECT_PDF_BYTES is exported and equals 20 MB."""

    def test_constant_is_twenty_megabytes(self) -> None:
        assert MAX_AI_DETECT_PDF_BYTES == 20 * 1024 * 1024

    def test_constant_is_importable_from_module(self) -> None:
        assert hasattr(svc_module, "MAX_AI_DETECT_PDF_BYTES")


class TestGetAgentCaching:
    """_get_agent caches by API key."""

    def setup_method(self) -> None:
        # Reset module-level cache before each test
        svc_module._cached_agent = None
        svc_module._cached_agent_api_key = None

    def test_same_key_returns_cached_instance(self) -> None:
        agent1 = _get_agent("test-api-key-abc")
        agent2 = _get_agent("test-api-key-abc")
        assert agent1 is agent2

    def test_different_key_returns_new_instance(self) -> None:
        agent1 = _get_agent("key-one")
        agent2 = _get_agent("key-two")
        assert agent1 is not agent2

    def test_agent_key_tracks_last_used_key(self) -> None:
        _get_agent("first-key")
        assert svc_module._cached_agent_api_key == "first-key"
        _get_agent("second-key")
        assert svc_module._cached_agent_api_key == "second-key"

    def teardown_method(self) -> None:
        # Leave cache clean for other tests
        svc_module._cached_agent = None
        svc_module._cached_agent_api_key = None


class TestDetectOverlayFieldsNoApiKey:
    """detect_overlay_fields raises RuntimeError when no API key available."""

    @pytest.mark.asyncio
    async def test_raises_when_no_api_key_configured(self) -> None:
        mock_settings = MagicMock()
        mock_settings.GOOGLE_API_KEY = None
        mock_settings.AGENTS_CONFIG = None

        with patch("src.settings.get_settings", return_value=mock_settings):
            with pytest.raises(RuntimeError, match="Google API key is not configured"):
                await detect_overlay_fields(pdf_bytes=b"%PDF-1.4 fake")

    @pytest.mark.asyncio
    async def test_raises_when_agents_config_missing_key(self) -> None:
        mock_settings = MagicMock()
        mock_settings.GOOGLE_API_KEY = None
        mock_settings.AGENTS_CONFIG = {"some_other_key": "value"}

        with patch("src.settings.get_settings", return_value=mock_settings):
            with pytest.raises(RuntimeError, match="Google API key is not configured"):
                await detect_overlay_fields(pdf_bytes=b"%PDF-1.4 fake")


class TestDetectOverlayFieldsNoEnvMutation:
    """detect_overlay_fields must not mutate os.environ with the API key."""

    @pytest.mark.asyncio
    async def test_does_not_set_google_api_key_env_var(self) -> None:
        """Verify GOOGLE_API_KEY is not written into the process environment."""
        # Ensure the env var is absent before the call
        original_value = os.environ.pop("GOOGLE_API_KEY", None)

        mock_settings = MagicMock()
        secret_mock = MagicMock()
        secret_mock.get_secret_value.return_value = "secret-key-12345"
        mock_settings.GOOGLE_API_KEY = secret_mock
        mock_settings.AGENTS_CONFIG = None

        _SAMPLE_RESULT = {
            "page_count": 1,
            "fields": {},
            "checkboxes": {},
            "signatures": {},
        }

        mock_agent_result = MagicMock()
        mock_agent_result.output = MagicMock(
            page_count=1,
            fields={},
            checkboxes={},
            signatures={},
        )
        mock_agent = AsyncMock()
        mock_agent.run = AsyncMock(return_value=mock_agent_result)

        try:
            with (
                patch("src.settings.get_settings", return_value=mock_settings),
                patch(
                    "src.services.overlay_ai_service._get_agent",
                    return_value=mock_agent,
                ),
            ):
                await detect_overlay_fields(pdf_bytes=b"%PDF-1.4 fake")

            # The key must NOT have been set in os.environ
            assert "GOOGLE_API_KEY" not in os.environ, (
                "detect_overlay_fields must not write GOOGLE_API_KEY to os.environ"
            )
        finally:
            # Restore original env state
            if original_value is not None:
                os.environ["GOOGLE_API_KEY"] = original_value
            else:
                os.environ.pop("GOOGLE_API_KEY", None)

    @pytest.mark.asyncio
    async def test_api_key_passed_to_get_agent_not_env(self) -> None:
        """_get_agent is called with the secret key value directly."""
        mock_settings = MagicMock()
        secret_mock = MagicMock()
        secret_mock.get_secret_value.return_value = "direct-key-xyz"
        mock_settings.GOOGLE_API_KEY = secret_mock
        mock_settings.AGENTS_CONFIG = None

        mock_agent_result = MagicMock()
        mock_agent_result.output = MagicMock(
            page_count=1,
            fields={},
            checkboxes={},
            signatures={},
        )
        mock_agent = AsyncMock()
        mock_agent.run = AsyncMock(return_value=mock_agent_result)

        with (
            patch("src.settings.get_settings", return_value=mock_settings),
            patch(
                "src.services.overlay_ai_service._get_agent", return_value=mock_agent
            ) as mock_get_agent,
        ):
            await detect_overlay_fields(pdf_bytes=b"%PDF-1.4 fake")

        mock_get_agent.assert_called_once_with("direct-key-xyz")
