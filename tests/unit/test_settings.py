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
