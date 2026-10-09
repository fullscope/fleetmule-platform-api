"""Unit tests for the Twilio provider (voice calls and SMS)."""

from __future__ import annotations

from unittest.mock import MagicMock, patch

import pytest
from fleetmule_core.models.uc_inbox import UcInboxType
from pydantic import SecretStr
from twilio.base.exceptions import TwilioRestException

from src.services.unifiedchat_service.providers.twilio_provider import (
    TwilioAuthenticationError,
    TwilioDeliveryError,
    TwilioInvalidNumberError,
    TwilioNotConfiguredError,
    TwilioService,
    build_twilio_client,
    get_twilio_basic_auth_for_inbox,
)

_MODULE = "src.services.unifiedchat_service.providers.twilio_provider"


# ---------------------------------------------------------------------------
# Helpers
# ---------------------------------------------------------------------------


def _mock_settings(
    account_sid: str = "ACtest123",
    auth_token: str = "auth_token_val",
    api_key_sid: str = "",
    api_key_secret: str = "",
    phone_number: str = "+15551234567",
) -> MagicMock:
    s = MagicMock()
    s.unifiedchat.twilio.account_sid = account_sid
    s.unifiedchat.twilio.auth_token = SecretStr(auth_token)
    s.unifiedchat.twilio.api_key_sid = api_key_sid
    s.unifiedchat.twilio.api_key_secret = SecretStr(api_key_secret)
    s.unifiedchat.twilio.phone_number = phone_number
    return s


def _twilio_error(status: int = 500, code: int = 99999) -> TwilioRestException:
    return TwilioRestException(status=status, uri="/test", code=code)


# ---------------------------------------------------------------------------
# build_twilio_client
# ---------------------------------------------------------------------------


class TestBuildTwilioClient:
    """Tests for the build_twilio_client factory function."""

    def test_returns_none_when_account_sid_empty(self):
        settings = _mock_settings(account_sid="")
        assert build_twilio_client(settings) is None

    def test_returns_none_when_account_sid_placeholder(self):
        settings = _mock_settings(account_sid="PLACEHOLDER")
        assert build_twilio_client(settings) is None

    def test_returns_none_when_no_auth(self):
        """No API key and no auth token → None."""
        settings = _mock_settings(auth_token="", api_key_sid="", api_key_secret="")
        assert build_twilio_client(settings) is None

    def test_returns_none_when_auth_token_placeholder(self):
        settings = _mock_settings(auth_token="your_value_here")
        assert build_twilio_client(settings) is None

    @patch(f"{_MODULE}.TwilioClient")
    def test_prefers_api_key_auth(self, mock_client_cls):
        settings = _mock_settings(api_key_sid="SKtest", api_key_secret="secret_val")
        result = build_twilio_client(settings)
        mock_client_cls.assert_called_once_with("SKtest", "secret_val", "ACtest123")
        assert result is not None

    @patch(f"{_MODULE}.TwilioClient")
    def test_falls_back_to_auth_token(self, mock_client_cls):
        settings = _mock_settings(api_key_sid="", api_key_secret="")
        result = build_twilio_client(settings)
        mock_client_cls.assert_called_once_with("ACtest123", "auth_token_val")
        assert result is not None

    def test_api_key_sid_without_secret_uses_auth_token(self):
        """API key SID present but secret empty → falls back to auth token."""
        settings = _mock_settings(api_key_sid="SKtest", api_key_secret="")
        with patch(f"{_MODULE}.TwilioClient") as mock_cls:
            build_twilio_client(settings)
            mock_cls.assert_called_once_with("ACtest123", "auth_token_val")


# ---------------------------------------------------------------------------
# TwilioService.is_configured
# ---------------------------------------------------------------------------


class TestTwilioServiceIsConfigured:
    """Tests for TwilioService.is_configured()."""

    @patch(f"{_MODULE}.get_settings")
    def test_not_configured_when_phone_empty(self, mock_settings):
        mock_settings.return_value = _mock_settings(phone_number="")
        svc = TwilioService()
        assert svc.is_configured() is False

    @patch(f"{_MODULE}.get_settings")
    def test_not_configured_when_phone_placeholder(self, mock_settings):
        mock_settings.return_value = _mock_settings(phone_number="PLACEHOLDER")
        svc = TwilioService()
        assert svc.is_configured() is False

    @patch(f"{_MODULE}.get_settings")
    def test_not_configured_when_no_credentials(self, mock_settings):
        mock_settings.return_value = _mock_settings(account_sid="", auth_token="")
        svc = TwilioService()
        assert svc.is_configured() is False

    @patch(f"{_MODULE}.get_settings")
    def test_configured_with_valid_settings(self, mock_settings):
        mock_settings.return_value = _mock_settings()
        svc = TwilioService()
        with patch(f"{_MODULE}.build_twilio_client", return_value=MagicMock()):
            assert svc.is_configured() is True


# ---------------------------------------------------------------------------
# TwilioService._get_client
# ---------------------------------------------------------------------------


class TestTwilioServiceGetClient:
    """Tests for TwilioService._get_client()."""

    @patch(f"{_MODULE}.get_settings")
    def test_raises_when_not_configured(self, mock_settings):
        mock_settings.return_value = _mock_settings(account_sid="", auth_token="")
        svc = TwilioService()
        with pytest.raises(TwilioNotConfiguredError):
            svc._get_client()

    @patch(f"{_MODULE}.get_settings")
    def test_caches_client(self, mock_settings):
        mock_settings.return_value = _mock_settings()
        svc = TwilioService()
        with patch(
            f"{_MODULE}.build_twilio_client", return_value=MagicMock()
        ) as mock_build:
            client1 = svc._get_client()
            client2 = svc._get_client()
            # build_twilio_client called only once (cached)
            mock_build.assert_called_once()
            assert client1 is client2


# ---------------------------------------------------------------------------
# TwilioService.send_sms
# ---------------------------------------------------------------------------


class TestTwilioServiceSendSms:
    """Tests for TwilioService.send_sms()."""

    @patch(f"{_MODULE}.get_settings")
    @pytest.mark.asyncio
    async def test_empty_to_phone_raises(self, mock_settings):
        mock_settings.return_value = _mock_settings()
        svc = TwilioService()
        with pytest.raises(TwilioInvalidNumberError, match="No destination"):
            await svc.send_sms("", "hello")

    @patch(f"{_MODULE}.get_settings")
    @pytest.mark.asyncio
    async def test_placeholder_from_number_raises(self, mock_settings):
        mock_settings.return_value = _mock_settings(phone_number="PLACEHOLDER")
        svc = TwilioService()
        with pytest.raises(TwilioNotConfiguredError, match="from-number"):
            await svc.send_sms("+15559876", "hello")

    @patch(f"{_MODULE}.get_settings")
    @pytest.mark.asyncio
    async def test_successful_send(self, mock_settings):
        mock_settings.return_value = _mock_settings()
        svc = TwilioService()
        mock_msg = MagicMock()
        mock_msg.sid = "SM123"
        mock_client = MagicMock()
        mock_client.messages.create.return_value = mock_msg
        svc._client = mock_client

        with patch(
            f"{_MODULE}.asyncio.to_thread",
            side_effect=lambda fn, *a, **kw: fn(*a, **kw),
        ):
            result = await svc.send_sms("+15559876", "hello")

        assert result.sid == "SM123"

    @pytest.mark.parametrize(
        ("base_url", "expected"),
        [
            (
                "https://api.example.com/",
                "https://api.example.com/api/v1/unifiedchat/webhooks/sms/status",
            ),
            ("", None),
        ],
    )
    @patch(f"{_MODULE}.get_settings")
    @pytest.mark.asyncio
    async def test_status_callback_reports_to_the_sms_status_webhook(
        self, mock_settings, base_url, expected
    ):
        """Delivery is reported to the API's own status route, on the base URL
        the inbound webhook is registered with; with none, nothing is asked."""
        settings = _mock_settings()
        settings.API_BASE_URL = base_url
        mock_settings.return_value = settings
        svc = TwilioService()
        mock_client = MagicMock()
        mock_client.messages.create.return_value = MagicMock(sid="SM123")
        svc._client = mock_client

        with patch(
            f"{_MODULE}.asyncio.to_thread",
            side_effect=lambda fn, *a, **kw: fn(*a, **kw),
        ):
            await svc.send_sms("+15559876", "hello", media_urls=["https://s3/x"])

        kwargs = mock_client.messages.create.call_args.kwargs
        assert kwargs.get("status_callback") == expected
        assert kwargs["media_url"] == ["https://s3/x"]

    @patch(f"{_MODULE}.get_settings")
    @pytest.mark.asyncio
    async def test_auth_error_raises_authentication_error(self, mock_settings):
        mock_settings.return_value = _mock_settings()
        svc = TwilioService()
        mock_client = MagicMock()
        mock_client.messages.create.side_effect = _twilio_error(status=401)
        svc._client = mock_client

        with (
            patch(
                f"{_MODULE}.asyncio.to_thread",
                side_effect=lambda fn, *a, **kw: fn(*a, **kw),
            ),
            pytest.raises(TwilioAuthenticationError),
        ):
            await svc.send_sms("+15559876", "hello")

    @patch(f"{_MODULE}.get_settings")
    @pytest.mark.asyncio
    async def test_invalid_number_raises_invalid_number_error(self, mock_settings):
        mock_settings.return_value = _mock_settings()
        svc = TwilioService()
        mock_client = MagicMock()
        mock_client.messages.create.side_effect = _twilio_error(code=21211)
        svc._client = mock_client

        with (
            patch(
                f"{_MODULE}.asyncio.to_thread",
                side_effect=lambda fn, *a, **kw: fn(*a, **kw),
            ),
            pytest.raises(TwilioInvalidNumberError),
        ):
            await svc.send_sms("+15559876", "hello")

    @patch(f"{_MODULE}.get_settings")
    @pytest.mark.asyncio
    async def test_other_twilio_error_raises_delivery_error(self, mock_settings):
        mock_settings.return_value = _mock_settings()
        svc = TwilioService()
        mock_client = MagicMock()
        mock_client.messages.create.side_effect = _twilio_error(status=500, code=30001)
        svc._client = mock_client

        with (
            patch(
                f"{_MODULE}.asyncio.to_thread",
                side_effect=lambda fn, *a, **kw: fn(*a, **kw),
            ),
            pytest.raises(TwilioDeliveryError),
        ):
            await svc.send_sms("+15559876", "hello")

    @patch(f"{_MODULE}.get_settings")
    @pytest.mark.asyncio
    async def test_custom_from_phone(self, mock_settings):
        mock_settings.return_value = _mock_settings()
        svc = TwilioService()
        mock_msg = MagicMock()
        mock_msg.sid = "SM456"
        mock_client = MagicMock()
        mock_client.messages.create.return_value = mock_msg
        svc._client = mock_client

        with patch(
            f"{_MODULE}.asyncio.to_thread",
            side_effect=lambda fn, *a, **kw: fn(*a, **kw),
        ):
            result = await svc.send_sms("+15559876", "hello", from_phone="+15550001")

        assert result.sid == "SM456"


# ---------------------------------------------------------------------------
# TwilioService.initiate_call
# ---------------------------------------------------------------------------


class TestTwilioServiceInitiateCall:
    """Tests for TwilioService.initiate_call()."""

    @patch(f"{_MODULE}.get_settings")
    @pytest.mark.asyncio
    async def test_empty_to_phone_raises(self, mock_settings):
        mock_settings.return_value = _mock_settings()
        svc = TwilioService()
        with pytest.raises(TwilioInvalidNumberError, match="No destination"):
            await svc.initiate_call("", "+15551234", "APtest")

    @patch(f"{_MODULE}.get_settings")
    @pytest.mark.asyncio
    async def test_missing_application_sid_raises(self, mock_settings):
        mock_settings.return_value = _mock_settings()
        svc = TwilioService()
        with pytest.raises(TwilioNotConfiguredError, match="TwiML App SID"):
            await svc.initiate_call("+15559876", "+15551234", "")

    @patch(f"{_MODULE}.get_settings")
    @pytest.mark.asyncio
    async def test_successful_call(self, mock_settings):
        mock_settings.return_value = _mock_settings()
        svc = TwilioService()
        mock_call = MagicMock()
        mock_call.sid = "CA789"
        mock_client = MagicMock()
        mock_client.calls.create.return_value = mock_call
        svc._client = mock_client

        with patch(
            f"{_MODULE}.asyncio.to_thread",
            side_effect=lambda fn, *a, **kw: fn(*a, **kw),
        ):
            result = await svc.initiate_call("+15559876", "+15551234", "APtest")

        assert result == "CA789"

    @patch(f"{_MODULE}.get_settings")
    @pytest.mark.asyncio
    async def test_auth_error_on_call(self, mock_settings):
        mock_settings.return_value = _mock_settings()
        svc = TwilioService()
        mock_client = MagicMock()
        mock_client.calls.create.side_effect = _twilio_error(status=403)
        svc._client = mock_client

        with (
            patch(
                f"{_MODULE}.asyncio.to_thread",
                side_effect=lambda fn, *a, **kw: fn(*a, **kw),
            ),
            pytest.raises(TwilioAuthenticationError),
        ):
            await svc.initiate_call("+15559876", "+15551234", "APtest")

    @patch(f"{_MODULE}.get_settings")
    @pytest.mark.asyncio
    async def test_invalid_number_on_call(self, mock_settings):
        mock_settings.return_value = _mock_settings()
        svc = TwilioService()
        mock_client = MagicMock()
        mock_client.calls.create.side_effect = _twilio_error(code=21614)
        svc._client = mock_client

        with (
            patch(
                f"{_MODULE}.asyncio.to_thread",
                side_effect=lambda fn, *a, **kw: fn(*a, **kw),
            ),
            pytest.raises(TwilioInvalidNumberError),
        ):
            await svc.initiate_call("+15559876", "+15551234", "APtest")

    @patch(f"{_MODULE}.get_settings")
    @pytest.mark.asyncio
    async def test_unexpected_error_on_call(self, mock_settings):
        mock_settings.return_value = _mock_settings()
        svc = TwilioService()
        mock_client = MagicMock()
        mock_client.calls.create.side_effect = RuntimeError("network down")
        svc._client = mock_client

        with (
            patch(
                f"{_MODULE}.asyncio.to_thread",
                side_effect=lambda fn, *a, **kw: fn(*a, **kw),
            ),
            pytest.raises(TwilioDeliveryError, match="Unexpected"),
        ):
            await svc.initiate_call("+15559876", "+15551234", "APtest")


# ---------------------------------------------------------------------------
# get_twilio_basic_auth_for_inbox
# ---------------------------------------------------------------------------

_CREDS_PATCH = "src.services.unifiedchat_service.inbox_channels.get_phone_credentials"


def _primary_inbox() -> MagicMock:
    inbox = MagicMock()
    inbox.type = UcInboxType.primary
    return inbox


def _custom_inbox() -> MagicMock:
    inbox = MagicMock()
    inbox.type = UcInboxType.custom
    return inbox


class TestGetTwilioBasicAuthForInbox:
    @patch(f"{_MODULE}.get_settings")
    def test_primary_prefers_api_key_over_auth_token(self, mock_settings):
        mock_settings.return_value = _mock_settings(
            auth_token="auth_token_val",
            api_key_sid="SKkey",
            api_key_secret="keysecret",
        )
        assert get_twilio_basic_auth_for_inbox(_primary_inbox()) == (
            "SKkey",
            "keysecret",
        )

    @patch(f"{_MODULE}.get_settings")
    def test_primary_falls_back_to_auth_token(self, mock_settings):
        mock_settings.return_value = _mock_settings(
            auth_token="auth_token_val", api_key_sid="", api_key_secret=""
        )
        assert get_twilio_basic_auth_for_inbox(_primary_inbox()) == (
            "ACtest123",
            "auth_token_val",
        )

    @patch(f"{_MODULE}.get_settings")
    def test_primary_returns_none_when_no_usable_creds(self, mock_settings):
        mock_settings.return_value = _mock_settings(
            auth_token="", api_key_sid="", api_key_secret=""
        )
        assert get_twilio_basic_auth_for_inbox(_primary_inbox()) is None

    @patch(f"{_MODULE}.get_settings")
    def test_primary_api_key_sid_without_secret_uses_auth_token(self, mock_settings):
        # A dangling API Key SID without its secret must not be returned.
        mock_settings.return_value = _mock_settings(
            auth_token="auth_token_val", api_key_sid="SKkey", api_key_secret=""
        )
        assert get_twilio_basic_auth_for_inbox(_primary_inbox()) == (
            "ACtest123",
            "auth_token_val",
        )

    def test_custom_inbox_uses_stored_api_key(self):
        creds = {
            "twilio_account_sid": "ACcustom",
            "twilio_auth_token": "",
            "twilio_api_key_sid": "SKcustom",
            "twilio_api_key_secret": "customsecret",
        }
        with patch(_CREDS_PATCH, return_value=creds):
            assert get_twilio_basic_auth_for_inbox(_custom_inbox()) == (
                "SKcustom",
                "customsecret",
            )

    def test_custom_inbox_falls_back_to_auth_token(self):
        creds = {
            "twilio_account_sid": "ACcustom",
            "twilio_auth_token": "customtoken",
            "twilio_api_key_sid": "",
            "twilio_api_key_secret": "",
        }
        with patch(_CREDS_PATCH, return_value=creds):
            assert get_twilio_basic_auth_for_inbox(_custom_inbox()) == (
                "ACcustom",
                "customtoken",
            )
