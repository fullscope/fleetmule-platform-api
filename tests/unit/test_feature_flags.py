"""Unit tests for src/deps/feature_flags.py."""

from __future__ import annotations

from unittest.mock import MagicMock, patch

import pytest
from fastapi import HTTPException

_MODULE = "src.deps.feature_flags._settings_module.get_settings"


def _make_settings(unifiedchat_enabled: bool) -> MagicMock:
    settings = MagicMock()
    settings.UNIFIEDCHAT_ENABLED = unifiedchat_enabled
    return settings


class TestRequireUnifiedchatEnabled:
    """Tests for the require_unifiedchat_enabled dependency."""

    def test_raises_404_when_disabled(self):
        """HTTPException 404 raised when UNIFIEDCHAT_ENABLED is False."""
        from src.deps.feature_flags import require_unifiedchat_enabled

        with patch(_MODULE, return_value=_make_settings(unifiedchat_enabled=False)):
            with pytest.raises(HTTPException) as exc_info:
                require_unifiedchat_enabled()

            assert exc_info.value.status_code == 404

    def test_returns_none_when_enabled(self):
        """No exception raised and None returned when UNIFIEDCHAT_ENABLED is True."""
        from src.deps.feature_flags import require_unifiedchat_enabled

        with patch(_MODULE, return_value=_make_settings(unifiedchat_enabled=True)):
            result = require_unifiedchat_enabled()

        assert result is None

    def test_error_detail_message(self):
        """Error detail reads 'UnifiedChat feature is not enabled' when disabled."""
        from src.deps.feature_flags import require_unifiedchat_enabled

        with patch(_MODULE, return_value=_make_settings(unifiedchat_enabled=False)):
            with pytest.raises(HTTPException) as exc_info:
                require_unifiedchat_enabled()

            assert exc_info.value.detail == "UnifiedChat feature is not enabled"


def _make_subscription_settings(enabled: bool) -> MagicMock:
    settings = MagicMock()
    settings.SUBSCRIPTION_ENABLED = enabled
    return settings


class TestRequireSubscriptionEnabled:
    """Tests for the require_subscription_enabled dependency."""

    def test_raises_404_when_disabled(self):
        """HTTPException 404 raised when SUBSCRIPTION_ENABLED is False."""
        from src.deps.feature_flags import require_subscription_enabled

        with patch(_MODULE, return_value=_make_subscription_settings(enabled=False)):
            with pytest.raises(HTTPException) as exc_info:
                require_subscription_enabled()

            assert exc_info.value.status_code == 404
            assert exc_info.value.detail == "Subscription feature is not enabled"

    def test_returns_none_when_enabled(self):
        """No exception raised and None returned when SUBSCRIPTION_ENABLED is True."""
        from src.deps.feature_flags import require_subscription_enabled

        with patch(_MODULE, return_value=_make_subscription_settings(enabled=True)):
            result = require_subscription_enabled()

        assert result is None
