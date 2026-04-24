"""Unit tests for the shared Twilio signature validation utility."""

from __future__ import annotations

from unittest.mock import MagicMock, patch

from twilio.request_validator import RequestValidator

from src.utils.twilio_sig import validate_twilio_signature

_PATCH_TARGET = "src.utils.twilio_sig.get_settings"


def _mock_settings(token: str = "") -> MagicMock:
    mock = MagicMock()
    mock.unifiedchat.twilio.auth_token = token
    return mock


class TestValidateTwilioSignature:
    """Tests for validate_twilio_signature()."""

    def test_returns_true_when_no_token_configured(self):
        """Dev-mode: empty auth token skips validation entirely."""
        with patch(_PATCH_TARGET, return_value=_mock_settings("")):
            assert (
                validate_twilio_signature(
                    "http://example.com/hook",
                    {"Body": "hi"},
                    None,
                )
                is True
            )

    def test_returns_true_when_token_is_none(self):
        """Falsy token (None-like) also skips."""
        settings = _mock_settings("")
        settings.unifiedchat.twilio.auth_token = None
        with patch(_PATCH_TARGET, return_value=settings):
            assert (
                validate_twilio_signature(
                    "http://example.com/hook",
                    {"Body": "hi"},
                    None,
                )
                is True
            )

    def test_returns_false_when_signature_missing(self):
        """Token set but no signature header → reject."""
        with patch(_PATCH_TARGET, return_value=_mock_settings("secret")):
            assert (
                validate_twilio_signature(
                    "http://example.com/hook",
                    {"Body": "hi"},
                    None,
                )
                is False
            )

    def test_returns_false_when_signature_empty_string(self):
        """Empty-string signature also rejected."""
        with patch(_PATCH_TARGET, return_value=_mock_settings("secret")):
            assert (
                validate_twilio_signature(
                    "http://example.com/hook",
                    {"Body": "hi"},
                    "",
                )
                is False
            )

    def test_returns_false_for_invalid_signature(self):
        """Garbage signature → reject."""
        with patch(_PATCH_TARGET, return_value=_mock_settings("secret")):
            assert (
                validate_twilio_signature(
                    "http://example.com/hook",
                    {"Body": "hi"},
                    "invalid-sig",
                )
                is False
            )

    def test_returns_true_for_valid_signature(self):
        """Correctly computed HMAC → accept."""
        token = "my-auth-token"
        url = "http://example.com/webhook"
        form = {"From": "+15551234567", "Body": "hello"}
        sig = RequestValidator(token).compute_signature(url, form)

        with patch(_PATCH_TARGET, return_value=_mock_settings(token)):
            assert validate_twilio_signature(url, form, sig) is True

    def test_rejects_signature_for_wrong_url(self):
        """Signature computed for a different URL must be rejected."""
        token = "my-auth-token"
        form = {"Body": "hello"}
        sig = RequestValidator(token).compute_signature(
            "http://example.com/other", form
        )

        with patch(_PATCH_TARGET, return_value=_mock_settings(token)):
            assert (
                validate_twilio_signature(
                    "http://example.com/webhook",
                    form,
                    sig,
                )
                is False
            )

    def test_rejects_signature_for_tampered_payload(self):
        """Signature computed for different form data must be rejected."""
        token = "my-auth-token"
        url = "http://example.com/webhook"
        original_form = {"Body": "hello"}
        sig = RequestValidator(token).compute_signature(url, original_form)

        with patch(_PATCH_TARGET, return_value=_mock_settings(token)):
            assert (
                validate_twilio_signature(
                    url,
                    {"Body": "tampered"},
                    sig,
                )
                is False
            )
