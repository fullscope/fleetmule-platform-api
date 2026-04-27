"""Unit tests for src/utils/email_compat.py."""

from __future__ import annotations

from unittest.mock import MagicMock, patch

from src.utils.email_compat import idem_kwargs

_MODULE = "src.utils.email_compat"


class TestIdemKwargs:
    """Tests for idem_kwargs() shim function."""

    def test_returns_dict_with_key_when_supported(self):
        """When _SUPPORTS_IDEM is True, returns {idempotency_key: key}."""
        with patch(f"{_MODULE}._SUPPORTS_IDEM", True):
            result = idem_kwargs("admin:invite:42")
        assert result == {"idempotency_key": "admin:invite:42"}

    def test_returns_empty_dict_when_not_supported(self):
        """When _SUPPORTS_IDEM is False, returns empty dict."""
        with patch(f"{_MODULE}._SUPPORTS_IDEM", False):
            result = idem_kwargs("admin:invite:42")
        assert result == {}

    def test_result_is_dict(self):
        """Return type is always a dict (safe for **kwargs unpacking)."""
        with patch(f"{_MODULE}._SUPPORTS_IDEM", False):
            result = idem_kwargs("test")
        assert isinstance(result, dict)

    def test_preserves_key_string_exactly(self):
        """The key string is passed through without modification."""
        with patch(f"{_MODULE}._SUPPORTS_IDEM", True):
            result = idem_kwargs("complex:key:with:colons:123")
        assert result["idempotency_key"] == "complex:key:with:colons:123"


class TestCheckSupport:
    """Tests for _check_support() detection logic."""

    def test_returns_false_when_param_absent(self):
        """When send_user_invite lacks idempotency_key param, returns False."""
        from src.utils.email_compat import _check_support

        mock_svc = MagicMock()

        def fake_send_user_invite(*, to_email):
            pass

        mock_svc.send_user_invite = fake_send_user_invite

        with patch(
            "fleetmule_core.integrations.email.get_email_service",
            return_value=mock_svc,
        ):
            assert _check_support() is False

    def test_returns_false_on_exception(self):
        """When get_email_service raises, returns False gracefully."""
        from src.utils.email_compat import _check_support

        with patch(
            "fleetmule_core.integrations.email.get_email_service",
            side_effect=RuntimeError("not configured"),
        ):
            assert _check_support() is False
