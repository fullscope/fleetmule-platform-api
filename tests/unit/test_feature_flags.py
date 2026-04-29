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
