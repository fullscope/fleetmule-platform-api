"""Unit tests for SecuritySettings BOT_API_KEY model validator."""

from __future__ import annotations

import pytest
from pydantic import ValidationError

from src.settings.security import SecuritySettings

# A key that satisfies the minimum length requirement.
_VALID_KEY = "a" * 32
# A key that is too short.
_SHORT_KEY = "short"


@pytest.fixture(autouse=True)
def strict_env(monkeypatch):
    """Set APP_ENV=prod so the BOT_API_KEY validator fires.

    SecuritySettings._validate_bot_api_key only enforces key length in
    ``prod``/``staging`` environments.  These tests exercise the validator,
    so we simulate a production environment.
    """
    monkeypatch.setenv("APP_ENV", "prod")
    yield


class TestBotApiKeyValidatorChatEnabled:
    """Validator fires when CHAT_ENABLED=True (via the full Settings class)."""

    def test_empty_bot_api_key_chat_enabled_true_raises(self):
        """Empty BOT_API_KEY + CHAT_ENABLED=True → ValidationError.

        CHAT_ENABLED is not a field on SecuritySettings; the validator
        accesses it via ``getattr(self, 'CHAT_ENABLED', False)``.
        We test through SecuritySettings directly — without CHAT_ENABLED
        the MCP_BASE_URL path is used instead.
        """
        with pytest.raises(ValidationError, match="BOT_API_KEY must be at least"):
            SecuritySettings(BOT_API_KEY="", MCP_BASE_URL="https://mcp.example.com")

    def test_short_bot_api_key_chat_enabled_true_raises(self):
        """Short BOT_API_KEY + MCP_BASE_URL set → ValidationError."""
        with pytest.raises(ValidationError, match="BOT_API_KEY must be at least"):
            SecuritySettings(
                BOT_API_KEY=_SHORT_KEY, MCP_BASE_URL="https://mcp.example.com"
            )

    def test_valid_bot_api_key_chat_enabled_true_no_raise(self):
        """32-char BOT_API_KEY + MCP_BASE_URL set → no error."""
        s = SecuritySettings(
            BOT_API_KEY=_VALID_KEY, MCP_BASE_URL="https://mcp.example.com"
        )
        assert s.BOT_API_KEY == _VALID_KEY

    def test_empty_bot_api_key_chat_disabled_no_raise(self):
        """Empty BOT_API_KEY + MCP_BASE_URL="" → no error."""
        s = SecuritySettings(BOT_API_KEY="", MCP_BASE_URL="")
        assert s.BOT_API_KEY == ""


class TestBotApiKeyValidatorMcpBaseUrl:
    """Validator fires when MCP_BASE_URL is non-empty."""

    def test_mcp_base_url_set_short_key_raises(self):
        """MCP_BASE_URL set + short BOT_API_KEY → ValidationError."""
        with pytest.raises(ValidationError, match="BOT_API_KEY must be at least"):
            SecuritySettings(
                BOT_API_KEY=_SHORT_KEY, MCP_BASE_URL="https://api.example.com"
            )

    def test_mcp_base_url_set_empty_key_raises(self):
        """MCP_BASE_URL set + empty BOT_API_KEY → ValidationError."""
        with pytest.raises(ValidationError, match="BOT_API_KEY must be at least"):
            SecuritySettings(BOT_API_KEY="", MCP_BASE_URL="https://api.example.com")

    def test_mcp_base_url_set_valid_key_no_raise(self):
        """MCP_BASE_URL set + 32-char BOT_API_KEY → no error."""
        s = SecuritySettings(
            BOT_API_KEY=_VALID_KEY, MCP_BASE_URL="https://api.example.com"
        )
        assert s.BOT_API_KEY == _VALID_KEY

    def test_mcp_base_url_empty_short_key_no_raise(self):
        """MCP_BASE_URL not set + short key → no error from this validator."""
        s = SecuritySettings(BOT_API_KEY=_SHORT_KEY, MCP_BASE_URL="")
        assert s.BOT_API_KEY == _SHORT_KEY


class TestBotApiKeyValidatorErrorMessage:
    """Validate the error message content."""

    def test_error_message_includes_current_length(self):
        key = "abc"
        with pytest.raises(ValidationError) as exc_info:
            SecuritySettings(BOT_API_KEY=key, MCP_BASE_URL="https://api.example.com")
        assert f"Current length: {len(key)}" in str(exc_info.value)

    def test_error_message_includes_generate_hint(self):
        with pytest.raises(ValidationError) as exc_info:
            SecuritySettings(BOT_API_KEY="", MCP_BASE_URL="https://api.example.com")
        assert "secrets.token_urlsafe" in str(exc_info.value)


class TestBotApiKeyValidatorDevBypass:
    """Validator is skipped in non-strict (dev/test) environments."""

    def test_empty_key_mcp_base_url_set_dev_env_no_raise(self, monkeypatch):
        """In APP_ENV=dev, even a missing key with MCP_BASE_URL set is allowed."""
        monkeypatch.setenv("APP_ENV", "dev")
        s = SecuritySettings(BOT_API_KEY="", MCP_BASE_URL="https://api.example.com")
        assert s.BOT_API_KEY == ""

    def test_empty_key_mcp_base_url_set_test_env_no_raise(self, monkeypatch):
        """In APP_ENV=test, even a missing key with MCP_BASE_URL set is allowed."""
        monkeypatch.setenv("APP_ENV", "test")
        s = SecuritySettings(BOT_API_KEY="", MCP_BASE_URL="https://api.example.com")
        assert s.BOT_API_KEY == ""

    def test_empty_key_mcp_base_url_set_staging_env_raises(self, monkeypatch):
        """In APP_ENV=staging, the validator fires (staging is a strict env)."""
        monkeypatch.setenv("APP_ENV", "staging")
        with pytest.raises(ValidationError, match="BOT_API_KEY must be at least"):
            SecuritySettings(BOT_API_KEY="", MCP_BASE_URL="https://api.example.com")
