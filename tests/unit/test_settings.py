"""
Unit tests for application settings and configuration.
"""

import os

import pytest

from src.settings import get_settings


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

        assert settings.ENV in ["dev", "test", "prod"]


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
