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


class TestStalePendingRunHoursValidation:
    """The setting shares its floor with scripts/close_stale_pending_runs.py."""

    def test_floor_is_shared_with_the_script(self):
        import importlib.util  # noqa: PLC0415
        from pathlib import Path  # noqa: PLC0415

        from src.settings.infra import MIN_STALE_PENDING_RUN_HOURS  # noqa: PLC0415

        path = (
            Path(__file__).resolve().parents[1] / "scripts/close_stale_pending_runs.py"
        )
        spec = importlib.util.spec_from_file_location("close_stale_script", path)
        module = importlib.util.module_from_spec(spec)
        spec.loader.exec_module(module)
        assert module.MIN_OLDER_THAN_HOURS == MIN_STALE_PENDING_RUN_HOURS == 1.5

    def test_value_at_floor_is_accepted(self, monkeypatch):
        monkeypatch.setenv("APP_STALE_PENDING_RUN_HOURS", "1.5")
        assert Settings().STALE_PENDING_RUN_HOURS == 1.5

    def test_value_below_floor_is_rejected(self, monkeypatch):
        import pytest  # noqa: PLC0415
        from pydantic import ValidationError  # noqa: PLC0415

        monkeypatch.setenv("APP_STALE_PENDING_RUN_HOURS", "1.4")
        with pytest.raises(ValidationError):
            Settings()
