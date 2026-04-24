"""Test settings loading and validation."""

from src.settings import Settings


class TestSettingsLoading:
    """Verify settings load correctly under the test profile."""

    def test_env_is_test(self, test_settings: Settings):
        assert test_settings.ENV == "test"

    def test_database_url_is_sqlite(self, test_settings: Settings):
        assert "sqlite" in test_settings.DATABASE_URL

    def test_debug_is_false(self, test_settings: Settings):
        assert test_settings.DEBUG is False

    def test_secret_key_is_set(self, test_settings: Settings):
        assert test_settings.SECRET_KEY is not None
        assert len(test_settings.SECRET_KEY) > 0

    def test_mock_services_enabled(self, test_settings: Settings):
        """In test mode, email and SMS services should be mocked."""
        assert test_settings.DEBUG_MOCK_EMAIL_SERVICE is True
        assert test_settings.DEBUG_MOCK_SMS_SERVICE is True
