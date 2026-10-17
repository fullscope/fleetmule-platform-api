"""Unit tests for SecuritySettings secrets model validator."""

from __future__ import annotations

import pytest
from pydantic import SecretStr, ValidationError

from src.settings.security import SecuritySettings

# A key that satisfies the minimum length requirement.
_VALID_KEY = "a" * 32
_VALID_SECRET = "s" * 32
# A real Fernet key: the validator builds the service from it.
_VALID_ENCRYPTION_KEY = "VuJ6W_LBvpPNDEKMirRiq2hjvj4bHsYEbToS-wIOOO4="
_OTHER_ENCRYPTION_KEY = "u7wGBbMSKpQEmh3QWkFw2ScxfeIRxmJlEvqsJKD2XIg="
# A key that is too short.
_SHORT_KEY = "short"


@pytest.fixture(autouse=True)
def strict_env(monkeypatch):
    """Set APP_ENV=prod and supply valid secrets by default.

    SecuritySettings._validate_secrets only enforces key lengths in
    ``prod``/``staging`` environments.  Individual tests override specific
    env vars when they need to trigger a particular validation error.
    """
    monkeypatch.setenv("APP_ENV", "prod")
    # Provide valid defaults so tests that focus on a single validator don't
    # trip on the others.  ENCRYPTION_KEY uses validation_alias so it must
    # be set via env var, not init kwarg.
    monkeypatch.setenv("SECRET_KEY", _VALID_SECRET)
    monkeypatch.setenv("APP_ENCRYPTION_KEY", _VALID_ENCRYPTION_KEY)
    yield


# ── SECRET_KEY validation ────────────────────────────────────────────────────


class TestSecretKeyValidator:
    """SECRET_KEY must be ≥ 32 chars in prod/staging."""

    def test_empty_secret_key_in_prod_raises(self, monkeypatch):
        monkeypatch.setenv("SECRET_KEY", "")
        with pytest.raises(ValidationError, match="SECRET_KEY must be at least"):
            SecuritySettings(BOT_API_KEY="", MCP_BASE_URL="")

    def test_short_secret_key_in_prod_raises(self, monkeypatch):
        monkeypatch.setenv("SECRET_KEY", "tooshort")
        with pytest.raises(ValidationError, match="SECRET_KEY must be at least"):
            SecuritySettings(BOT_API_KEY="", MCP_BASE_URL="")

    def test_valid_secret_key_no_raise(self):
        s = SecuritySettings(BOT_API_KEY="", MCP_BASE_URL="")
        assert s.SECRET_KEY.get_secret_value() == _VALID_SECRET

    def test_empty_secret_key_dev_env_no_raise(self, monkeypatch):
        monkeypatch.setenv("APP_ENV", "dev")
        monkeypatch.setenv("SECRET_KEY", "")
        monkeypatch.setenv("APP_ENCRYPTION_KEY", "")
        s = SecuritySettings(BOT_API_KEY="")
        assert s.SECRET_KEY.get_secret_value() == ""


# ── ENCRYPTION_KEY validation ────────────────────────────────────────────────


class TestEncryptionKeyValidator:
    """ENCRYPTION_KEY must be non-empty in prod/staging."""

    def test_empty_encryption_key_in_prod_raises(self, monkeypatch):
        monkeypatch.setenv("APP_ENCRYPTION_KEY", "")
        with pytest.raises(ValidationError, match="ENCRYPTION_KEY must be non-empty"):
            SecuritySettings(BOT_API_KEY="", MCP_BASE_URL="")

    def test_valid_encryption_key_no_raise(self):
        s = SecuritySettings(BOT_API_KEY="", MCP_BASE_URL="")
        assert s.ENCRYPTION_KEY.get_secret_value() == _VALID_ENCRYPTION_KEY

    def test_a_key_list_alone_is_enough(self, monkeypatch):
        monkeypatch.setenv("APP_ENCRYPTION_KEY", "")
        monkeypatch.setenv(
            "APP_ENCRYPTION_KEYS", f"{_OTHER_ENCRYPTION_KEY},{_VALID_ENCRYPTION_KEY}"
        )
        SecuritySettings(BOT_API_KEY="", MCP_BASE_URL="")

    @pytest.mark.parametrize(
        ("keys", "key"),
        [
            (f"{_VALID_ENCRYPTION_KEY},not-a-key", _VALID_ENCRYPTION_KEY),
            ("", "not-a-key"),
        ],
        ids=["mistyped-in-the-list", "mistyped-single"],
    )
    def test_a_key_that_is_not_a_fernet_key_refuses_to_boot(
        self, monkeypatch, keys, key
    ):
        """A rotation's typo fails the deploy rather than every decrypt."""
        monkeypatch.setenv("APP_ENCRYPTION_KEYS", keys)
        monkeypatch.setenv("APP_ENCRYPTION_KEY", key)
        with pytest.raises(ValidationError, match="not valid Fernet keys") as exc:
            SecuritySettings(BOT_API_KEY="", MCP_BASE_URL="")
        assert _VALID_ENCRYPTION_KEY not in str(exc.value)

    def test_empty_encryption_key_dev_env_no_raise(self, monkeypatch):
        monkeypatch.setenv("APP_ENV", "dev")
        monkeypatch.setenv("SECRET_KEY", "")
        monkeypatch.setenv("APP_ENCRYPTION_KEY", "")
        s = SecuritySettings(BOT_API_KEY="")
        assert s.ENCRYPTION_KEY.get_secret_value() == ""


# ── BOT_API_KEY validation (via MCP_BASE_URL) ───────────────────────────────


class TestBotApiKeyValidatorChatEnabled:
    """Validator fires when CHAT_ENABLED=True (via the full Settings class)."""

    def test_empty_bot_api_key_chat_enabled_true_raises(self):
        """Empty BOT_API_KEY + MCP_BASE_URL set → ValidationError."""
        with pytest.raises(ValidationError, match="BOT_API_KEY must be at least"):
            SecuritySettings(
                BOT_API_KEY="",
                MCP_BASE_URL="https://mcp.example.com",
            )

    def test_short_bot_api_key_chat_enabled_true_raises(self):
        """Short BOT_API_KEY + MCP_BASE_URL set → ValidationError."""
        with pytest.raises(ValidationError, match="BOT_API_KEY must be at least"):
            SecuritySettings(
                BOT_API_KEY=_SHORT_KEY,
                MCP_BASE_URL="https://mcp.example.com",
            )

    def test_valid_bot_api_key_chat_enabled_true_no_raise(self):
        """32-char BOT_API_KEY + MCP_BASE_URL set → no error."""
        s = SecuritySettings(
            BOT_API_KEY=_VALID_KEY,
            MCP_BASE_URL="https://mcp.example.com",
        )
        assert s.BOT_API_KEY.get_secret_value() == _VALID_KEY

    def test_empty_bot_api_key_chat_disabled_no_raise(self):
        """Empty BOT_API_KEY + MCP_BASE_URL="" → no error."""
        s = SecuritySettings(BOT_API_KEY="", MCP_BASE_URL="")
        assert s.BOT_API_KEY.get_secret_value() == ""


class TestBotApiKeyValidatorMcpBaseUrl:
    """Validator fires when MCP_BASE_URL is non-empty."""

    def test_mcp_base_url_set_short_key_raises(self):
        with pytest.raises(ValidationError, match="BOT_API_KEY must be at least"):
            SecuritySettings(
                BOT_API_KEY=_SHORT_KEY,
                MCP_BASE_URL="https://api.example.com",
            )

    def test_mcp_base_url_set_empty_key_raises(self):
        with pytest.raises(ValidationError, match="BOT_API_KEY must be at least"):
            SecuritySettings(
                BOT_API_KEY="",
                MCP_BASE_URL="https://api.example.com",
            )

    def test_mcp_base_url_set_valid_key_no_raise(self):
        s = SecuritySettings(
            BOT_API_KEY=_VALID_KEY,
            MCP_BASE_URL="https://api.example.com",
        )
        assert s.BOT_API_KEY.get_secret_value() == _VALID_KEY

    def test_mcp_base_url_empty_short_key_no_raise(self):
        s = SecuritySettings(BOT_API_KEY=_SHORT_KEY, MCP_BASE_URL="")
        assert s.BOT_API_KEY.get_secret_value() == _SHORT_KEY


class TestBotApiKeyValidatorErrorMessage:
    """Validate the error message content."""

    def test_error_message_includes_current_length(self):
        key = "abc"
        with pytest.raises(ValidationError) as exc_info:
            SecuritySettings(
                BOT_API_KEY=key,
                MCP_BASE_URL="https://api.example.com",
            )
        assert f"Current length: {len(key)}" in str(exc_info.value)

    def test_error_message_includes_generate_hint(self):
        with pytest.raises(ValidationError) as exc_info:
            SecuritySettings(
                BOT_API_KEY="",
                MCP_BASE_URL="https://api.example.com",
            )
        assert "secrets.token_urlsafe" in str(exc_info.value)


class TestBotApiKeyValidatorDevBypass:
    """Validator is skipped in non-strict (dev/test) environments."""

    def test_empty_key_mcp_base_url_set_dev_env_no_raise(self, monkeypatch):
        monkeypatch.setenv("APP_ENV", "dev")
        monkeypatch.setenv("SECRET_KEY", "")
        monkeypatch.setenv("APP_ENCRYPTION_KEY", "")
        s = SecuritySettings(BOT_API_KEY="", MCP_BASE_URL="https://api.example.com")
        assert s.BOT_API_KEY.get_secret_value() == ""

    def test_empty_key_mcp_base_url_set_test_env_no_raise(self, monkeypatch):
        monkeypatch.setenv("APP_ENV", "test")
        monkeypatch.setenv("SECRET_KEY", "")
        monkeypatch.setenv("APP_ENCRYPTION_KEY", "")
        s = SecuritySettings(BOT_API_KEY="", MCP_BASE_URL="https://api.example.com")
        assert s.BOT_API_KEY.get_secret_value() == ""

    def test_empty_key_mcp_base_url_set_staging_env_raises(self, monkeypatch):
        monkeypatch.setenv("APP_ENV", "staging")
        with pytest.raises(ValidationError, match="BOT_API_KEY must be at least"):
            SecuritySettings(
                BOT_API_KEY="",
                MCP_BASE_URL="https://api.example.com",
            )

    def test_staging_all_valid_no_raise(self, monkeypatch):
        monkeypatch.setenv("APP_ENV", "staging")
        s = SecuritySettings(
            BOT_API_KEY=_VALID_KEY,
            MCP_BASE_URL="https://api.example.com",
        )
        assert s.BOT_API_KEY.get_secret_value() == _VALID_KEY
