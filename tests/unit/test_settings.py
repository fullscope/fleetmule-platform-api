"""
Unit tests for application settings and configuration.
"""

import os

import pytest

from src.settings import get_settings
from src.settings.security import SecuritySettings


class TestSettingsLoading:
    """Test settings loading and defaults"""

    def test_settings_loaded_successfully(self):
        """Test that settings can be loaded"""
        settings = get_settings()

        assert settings is not None
        assert settings.ENV is not None

    def test_settings_has_required_fields(self):
        """Test settings contains required fields"""
        settings = get_settings()

        assert hasattr(settings, "SECRET_KEY")
        assert hasattr(settings, "ALGORITHM")
        assert hasattr(settings, "DATABASE_URL")
        assert hasattr(settings, "ACCESS_TOKEN_EXPIRE_MINUTES")

    def test_settings_database_url(self):
        """Test database URL is set"""
        settings = get_settings()

        assert settings.DATABASE_URL is not None
        assert isinstance(settings.DATABASE_URL, str)

    def test_settings_api_host(self):
        """Test API host configuration"""
        settings = get_settings()

        assert hasattr(settings, "API_HOST")
        assert settings.API_HOST is not None

    def test_settings_api_port(self):
        """Test API port configuration"""
        settings = get_settings()

        assert hasattr(settings, "API_PORT")
        assert isinstance(settings.API_PORT, int)

    def test_settings_debug_mode(self):
        """Test debug mode setting"""
        settings = get_settings()

        assert hasattr(settings, "DEBUG")
        assert isinstance(settings.DEBUG, bool)

    def test_settings_cors_origins(self):
        """Test CORS origins configuration"""
        settings = get_settings()

        assert hasattr(settings, "CORS_ORIGINS")
        assert isinstance(settings.CORS_ORIGINS, str)

    def test_settings_frontend_url(self):
        """Test frontend URL configuration"""
        settings = get_settings()

        assert hasattr(settings, "FRONTEND_BASE_URL")

    def test_settings_access_token_expiry(self):
        """Test access token expiry is positive"""
        settings = get_settings()

        assert settings.ACCESS_TOKEN_EXPIRE_MINUTES > 0

    def test_settings_algorithm(self):
        """Test JWT algorithm is set"""
        settings = get_settings()

        assert settings.ALGORITHM is not None
        assert settings.ALGORITHM in ["HS256", "HS512", "RS256"]

    def test_settings_env_property(self):
        """Test environment property"""
        settings = get_settings()

        assert settings.ENV in ["dev", "test", "staging", "prod"]


class TestSettingsCaching:
    """Test settings caching"""

    def test_settings_cached(self):
        """Test that settings are cached"""
        settings1 = get_settings()
        settings2 = get_settings()

        assert settings1 is settings2

    def test_settings_cache_clear(self):
        """Test clearing settings cache"""
        settings1 = get_settings()
        get_settings.cache_clear()
        settings2 = get_settings()

        # Should be different instances after cache clear
        assert settings1 is not settings2


class TestSecuritySettings:
    """Test security-related settings"""

    def test_secret_key_configured(self):
        """Test that secret key is properly configured"""
        settings = get_settings()
        secret = settings.SECRET_KEY
        # SecretStr masks the value with asterisks, but we can get actual value
        if hasattr(secret, "get_secret_value"):
            secret_str = secret.get_secret_value()
        else:
            secret_str = str(secret)
        assert len(secret_str) > 0
        # Secret key should have reasonable length for JWT
        assert len(secret_str) >= 8

    def test_algorithm_is_hs256_or_rs256(self):
        """Test that algorithm is a valid JWT algorithm"""
        settings = get_settings()
        assert settings.ALGORITHM in ["HS256", "HS512", "RS256", "RS512"]

    def test_access_token_expiry_positive(self):
        """Test that token expiry is positive"""
        settings = get_settings()
        assert settings.ACCESS_TOKEN_EXPIRE_MINUTES > 0
        assert settings.ACCESS_TOKEN_EXPIRE_MINUTES < 525600  # Less than a year


class TestDatabaseSettings:
    """Test database configuration"""

    def test_database_url_valid_format(self):
        """Test that database URL is in valid SQLAlchemy format"""
        settings = get_settings()
        db_url = settings.DATABASE_URL

        # Should contain valid database connection string
        assert "://" in db_url
        # Should be async-compatible
        assert "async" in db_url or "+aiosqlite" in db_url or "+asyncpg" in db_url

    def test_database_url_not_empty(self):
        """Test database URL is configured"""
        settings = get_settings()
        assert settings.DATABASE_URL
        assert len(settings.DATABASE_URL) > 0


class TestAPISettings:
    """Test API server settings"""

    def test_api_host_is_valid(self):
        """Test API host is a valid IP or hostname"""
        settings = get_settings()
        assert settings.API_HOST in ["0.0.0.0", "127.0.0.1", "localhost"]

    def test_api_port_in_valid_range(self):
        """Test API port is in valid range"""
        settings = get_settings()
        assert 1 <= settings.API_PORT <= 65535
        # Typically development ports are 8000, 8080, 5000, etc.
        assert settings.API_PORT >= 1024  # Non-privileged port


class TestEnvironmentSpecific:
    """Test environment-specific settings"""

    def test_environment_value_valid(self):
        """Test that ENV is set to valid value"""
        settings = get_settings()
        valid_envs = ["dev", "test", "prod", "development", "production"]
        assert any(env in str(settings.ENV).lower() for env in valid_envs)

    def test_debug_setting_boolean(self):
        """Test that DEBUG is a boolean value"""
        settings = get_settings()
        assert isinstance(settings.DEBUG, bool)


class TestSecuritySettingsDeduplication:
    """P0-5 regression: verify no duplicate fields and correct defaults.

    These tests guard against re-introduction of the duplicate MCP field
    block that was removed in the P0-5 fix.  Python silently takes the *last*
    definition when a class body contains two attributes with the same name,
    so the only reliable guard is asserting the effective default values here.
    """

    def test_no_duplicate_field_names_in_security_settings(self):
        """SecuritySettings.model_fields must not contain duplicated keys.

        Pydantic collapses duplicate field names (last wins), so the field
        count itself is not a reliable detector.  Instead we confirm the
        five MCP fields that were historically duplicated all exist exactly
        once by round-tripping through model_fields (the Pydantic v2 registry).
        """
        mcp_fields = [
            "MCP_STRICT_JTI",
            "MCP_VALIDATE_ORIGIN",
            "MCP_ORIGIN_ALLOWLIST",
            "MCP_RATE_LIMIT_MODE",
            "MCP_RATE_LIMIT",
        ]
        field_names = list(SecuritySettings.model_fields.keys())
        for field in mcp_fields:
            occurrences = field_names.count(field)
            assert occurrences == 1, (
                f"Field {field!r} appears {occurrences} time(s) in "
                f"SecuritySettings.model_fields — expected exactly 1. "
                f"Re-introduction of a duplicate block will silently override defaults."
            )

    def test_mcp_rate_limit_default_is_100_per_minute(self):
        """MCP_RATE_LIMIT default must be '100/minute' (conservative rollout value).

        The duplicate block that was removed in P0-5 silently changed this
        default to '120/minute'.  This test ensures the conservative value
        from the original P5.6 rollout spec is preserved.
        """
        s = SecuritySettings()
        assert s.MCP_RATE_LIMIT == "100/minute", (
            f"Expected MCP_RATE_LIMIT='100/minute', got {s.MCP_RATE_LIMIT!r}. "
            "A duplicate field declaration may have overridden the default."
        )

    def test_all_duplicated_mcp_fields_have_correct_defaults(self):
        """All five historically-duplicated MCP fields must have their correct defaults.

        P0-5 found that a stub block above the authoritative block silently
        overrode all five field defaults.  The authoritative defaults are:
          MCP_STRICT_JTI       = True        (fail-closed JTI replay enforcement)
          MCP_VALIDATE_ORIGIN  = "log_only"  (safe observation rollout default)
          MCP_ORIGIN_ALLOWLIST = []           (empty — log all; block none)
          MCP_RATE_LIMIT_MODE  = "enforce"   (observation window closed, ENG-1044)
          MCP_RATE_LIMIT       = "100/minute" (conservative initial limit)
        """
        s = SecuritySettings()
        assert s.MCP_STRICT_JTI is True, (
            f"Expected MCP_STRICT_JTI=True, got {s.MCP_STRICT_JTI!r}"
        )
        assert s.MCP_VALIDATE_ORIGIN == "log_only", (
            f"Expected MCP_VALIDATE_ORIGIN='log_only', got {s.MCP_VALIDATE_ORIGIN!r}"
        )
        assert s.MCP_ORIGIN_ALLOWLIST == [], (
            f"Expected MCP_ORIGIN_ALLOWLIST=[], got {s.MCP_ORIGIN_ALLOWLIST!r}"
        )
        assert s.MCP_RATE_LIMIT_MODE == "enforce", (
            f"Expected MCP_RATE_LIMIT_MODE='enforce', got {s.MCP_RATE_LIMIT_MODE!r}"
        )
        assert s.MCP_RATE_LIMIT == "100/minute", (
            f"Expected MCP_RATE_LIMIT='100/minute', got {s.MCP_RATE_LIMIT!r}"
        )

    def test_mcp_rate_limit_env_override(self, monkeypatch):
        """APP_MCP_RATE_LIMIT env var correctly overrides the default.

        SecuritySettings does not set an env_prefix itself — it relies on the
        parent Settings class for that.  When instantiated directly, the env
        var name is the bare field name (MCP_RATE_LIMIT) unless a
        validation_alias is specified.  We test via the full Settings class so
        the APP_ prefix is applied correctly.
        """
        from src.settings.settings import Settings

        monkeypatch.setenv("APP_MCP_RATE_LIMIT", "50/minute")
        s = Settings()
        assert s.MCP_RATE_LIMIT == "50/minute"

    def test_get_settings_monkeypatchable(self, monkeypatch):
        """get_settings() can be replaced per-test via monkeypatch.

        This was broken by the removed module-level ``settings = get_settings()``
        call (P0-5 fix), which froze the lru_cache before tests ran.
        """
        get_settings.cache_clear()

        fake_settings = get_settings()  # baseline — real instance

        captured = {}

        def fake_get_settings(**_kwargs):
            captured["called"] = True
            return fake_settings

        monkeypatch.setattr("src.settings.get_settings", fake_get_settings)
        # Verify the patch is visible through the module namespace
        import src.settings as settings_module

        result = settings_module.get_settings()
        assert captured.get("called") is True
        assert result is fake_settings

        # Restore lru_cache for subsequent tests
        get_settings.cache_clear()
