"""
Unit tests for the multi-provider SMS service package.

Covers:
  - Phone number formatting (BaseSmsService.format_phone_number)
  - All 18 hiring SMS templates + unknown type fallback
  - TwilioSmsService.is_configured() logic
  - AgentPhoneSmsService.is_configured() logic
  - TwilioSmsService._send() error mapping (mocked Twilio SDK)
  - AgentPhoneSmsService._send() error mapping (mocked httpx)
  - get_sms_service() factory returns correct provider based on setting
"""

from __future__ import annotations

from unittest.mock import AsyncMock, MagicMock, patch

import pytest

from src.services.sms_service import (
    AgentPhoneSmsService,
    SmsAuthenticationError,
    SmsDeliveryError,
    SmsInvalidNumberError,
    SmsNotConfiguredError,
    SmsService,
    TwilioSmsService,
    get_sms_service,
)
from src.services.sms_service.base import BaseSmsService


# ---------------------------------------------------------------------------
# TestPhoneFormatting
# ---------------------------------------------------------------------------


class TestPhoneFormatting:
    """Tests for BaseSmsService.format_phone_number static method."""

    def test_us_10_digit(self):
        assert BaseSmsService.format_phone_number("4155551234") == "+14155551234"

    def test_us_10_digit_with_dashes(self):
        assert BaseSmsService.format_phone_number("415-555-1234") == "+14155551234"

    def test_us_10_digit_with_parens(self):
        assert BaseSmsService.format_phone_number("(415) 555-1234") == "+14155551234"

    def test_us_11_digit_starting_with_1(self):
        assert BaseSmsService.format_phone_number("14155551234") == "+14155551234"

    def test_already_e164(self):
        assert BaseSmsService.format_phone_number("+14155551234") == "+14155551234"

    def test_international_with_plus(self):
        assert BaseSmsService.format_phone_number("+447911123456") == "+447911123456"

    def test_international_without_plus(self):
        # 12-digit number — treated as international
        assert BaseSmsService.format_phone_number("447911123456") == "+447911123456"

    def test_strips_whitespace(self):
        assert BaseSmsService.format_phone_number("  +1 415 555 1234  ") == "+14155551234"

    def test_short_number_gets_plus_prefix(self):
        # < 10 digits — just prepend +
        result = BaseSmsService.format_phone_number("12345")
        assert result.startswith("+")


# ---------------------------------------------------------------------------
# TestHiringSmsTemplates
# ---------------------------------------------------------------------------


class TestHiringSmsTemplates:
    """Tests for BaseSmsService.get_hiring_sms_template — all 18 types + fallback."""

    _BASE_PARAMS = {
        "candidateName": "John Doe",
        "clientName": "ACME Trucking",
    }

    def _tmpl(self, sms_type: str, extra: dict | None = None) -> str:
        params = {**self._BASE_PARAMS, **(extra or {})}
        return BaseSmsService.get_hiring_sms_template(sms_type, params)

    def test_application_received(self):
        msg = self._tmpl("application_received")
        assert "John" in msg
        assert "ACME Trucking" in msg
        assert "received" in msg.lower()

    def test_application_link(self):
        msg = self._tmpl("application_link", {"applicationLink": "https://apply.example.com"})
        assert "https://apply.example.com" in msg

    def test_screening_started(self):
        msg = self._tmpl("screening_started", {"screeningType": "MVR"})
        assert "MVR" in msg
        assert "started" in msg.lower()

    def test_screening_completed(self):
        msg = self._tmpl("screening_completed", {"screeningType": "PSP"})
        assert "PSP" in msg
        assert "complete" in msg.lower()

    def test_mvr_passed(self):
        msg = self._tmpl("mvr_passed")
        assert "MVR" in msg
        assert "passed" in msg.lower() or "moving forward" in msg.lower()

    def test_mvr_failed(self):
        msg = self._tmpl("mvr_failed")
        assert "MVR" in msg

    def test_psp_passed(self):
        msg = self._tmpl("psp_passed")
        assert "PSP" in msg
        assert "cleared" in msg.lower()

    def test_psp_failed(self):
        msg = self._tmpl("psp_failed")
        assert "PSP" in msg

    def test_background_passed(self):
        msg = self._tmpl("background_passed")
        assert "background" in msg.lower()
        assert "clear" in msg.lower() or "final" in msg.lower()

    def test_background_failed(self):
        msg = self._tmpl("background_failed")
        assert "background" in msg.lower()

    def test_clearinghouse_passed(self):
        msg = self._tmpl("clearinghouse_passed")
        assert "Clearinghouse" in msg or "clearinghouse" in msg.lower()
        assert "cleared" in msg.lower() or "no" in msg.lower()

    def test_clearinghouse_failed(self):
        msg = self._tmpl("clearinghouse_failed")
        assert "Clearinghouse" in msg or "clearinghouse" in msg.lower()

    def test_clearinghouse_consent_needed(self):
        msg = self._tmpl("clearinghouse_consent_needed")
        assert "clearinghouse.fmcsa.dot.gov" in msg
        assert "ACME Trucking" in msg

    def test_interview_scheduled_with_location(self):
        msg = self._tmpl(
            "interview_scheduled",
            {
                "interviewDate": "March 31",
                "interviewTime": "10:00 AM",
                "interviewLocation": "123 Main St",
            },
        )
        assert "March 31" in msg
        assert "10:00 AM" in msg
        assert "123 Main St" in msg

    def test_interview_scheduled_without_location(self):
        msg = self._tmpl(
            "interview_scheduled",
            {"interviewDate": "April 1", "interviewTime": "2:00 PM"},
        )
        assert "April 1" in msg
        assert "Reply YES" in msg

    def test_offer_extended(self):
        msg = self._tmpl("offer_extended")
        assert "ACME Trucking" in msg
        assert "offer" in msg.lower() or "position" in msg.lower()

    def test_documents_needed(self):
        msg = self._tmpl("documents_needed")
        assert "documents" in msg.lower()
        assert "email" in msg.lower()

    def test_stage_update(self):
        msg = self._tmpl("stage_update", {"newStage": "Background Check"})
        assert "Background Check" in msg

    def test_welcome(self):
        msg = self._tmpl("welcome")
        assert "John" in msg
        assert "ACME Trucking" in msg
        assert "team" in msg.lower()

    def test_unknown_type_returns_generic_fallback(self):
        msg = self._tmpl("totally_unknown_type_xyz")
        assert "John" in msg
        assert "ACME Trucking" in msg

    def test_unknown_type_uses_custom_message_if_provided(self):
        msg = BaseSmsService.get_hiring_sms_template(
            "unknown_xyz",
            {"candidateName": "Jane", "customMessage": "Custom message here"},
        )
        assert msg == "Custom message here"

    def test_empty_candidate_name_graceful(self):
        msg = BaseSmsService.get_hiring_sms_template(
            "application_received",
            {"clientName": "ACME"},
        )
        # Should not crash — first_name will be empty string
        assert "ACME" in msg

    def test_missing_client_name_uses_fallback(self):
        msg = BaseSmsService.get_hiring_sms_template(
            "application_received",
            {"candidateName": "Bob"},
        )
        assert "our company" in msg


# ---------------------------------------------------------------------------
# TestTwilioSmsService
# ---------------------------------------------------------------------------


class TestTwilioSmsService:
    """Tests for TwilioSmsService.is_configured() and error mapping."""

    def _make_service(
        self,
        sid: str = "ACtest",
        token: str = "authtoken",
        phone: str = "+15550001111",
    ) -> TwilioSmsService:
        with patch("src.services.sms_service.twilio_provider.get_settings") as mock_settings:
            mock_settings.return_value.TWILIO_ACCOUNT_SID = sid
            mock_settings.return_value.TWILIO_AUTH_TOKEN = token
            mock_settings.return_value.TWILIO_PHONE_NUMBER = phone
            return TwilioSmsService()

    def test_is_configured_true_with_valid_creds(self):
        svc = self._make_service()
        assert svc.is_configured() is True

    def test_is_configured_false_empty_sid(self):
        svc = self._make_service(sid="")
        assert svc.is_configured() is False

    def test_is_configured_false_placeholder_token(self):
        svc = self._make_service(token="PLACEHOLDER")
        assert svc.is_configured() is False

    def test_is_configured_false_placeholder_phone(self):
        svc = self._make_service(phone="placeholder")
        assert svc.is_configured() is False

    def test_assert_configured_raises_when_not_configured(self):
        svc = self._make_service(sid="")
        with pytest.raises(SmsNotConfiguredError):
            svc._assert_configured()

    @pytest.mark.asyncio
    async def test_send_raises_invalid_number_on_none(self):
        svc = self._make_service()
        with pytest.raises(SmsInvalidNumberError):
            await svc._send(None, "test body")

    @pytest.mark.asyncio
    async def test_send_maps_401_to_auth_error(self):
        from twilio.base.exceptions import TwilioRestException

        svc = self._make_service()
        exc = TwilioRestException(status=401, uri="/test", msg="Unauthorized")
        exc.code = 20003

        with patch.object(svc, "_get_client") as mock_client:
            mock_client.return_value.messages.create.side_effect = exc
            with pytest.raises(SmsAuthenticationError):
                await svc._send("+15550001111", "test body")

    @pytest.mark.asyncio
    async def test_send_maps_21211_to_invalid_number_error(self):
        from twilio.base.exceptions import TwilioRestException

        svc = self._make_service()
        exc = TwilioRestException(status=400, uri="/test", msg="Invalid number")
        exc.code = 21211

        with patch.object(svc, "_get_client") as mock_client:
            mock_client.return_value.messages.create.side_effect = exc
            with pytest.raises(SmsInvalidNumberError):
                await svc._send("+15550001111", "test body")

    @pytest.mark.asyncio
    async def test_send_maps_other_twilio_error_to_delivery_error(self):
        from twilio.base.exceptions import TwilioRestException

        svc = self._make_service()
        exc = TwilioRestException(status=500, uri="/test", msg="Server error")
        exc.code = 99999

        with patch.object(svc, "_get_client") as mock_client:
            mock_client.return_value.messages.create.side_effect = exc
            with pytest.raises(SmsDeliveryError):
                await svc._send("+15550001111", "test body")

    @pytest.mark.asyncio
    async def test_send_maps_unexpected_exception_to_delivery_error(self):
        svc = self._make_service()

        with patch.object(svc, "_get_client") as mock_client:
            mock_client.return_value.messages.create.side_effect = RuntimeError("boom")
            with pytest.raises(SmsDeliveryError):
                await svc._send("+15550001111", "test body")

    @pytest.mark.asyncio
    async def test_send_success(self):
        svc = self._make_service()
        fake_message = MagicMock()
        fake_message.sid = "SM123abc"

        with patch.object(svc, "_get_client") as mock_client:
            mock_client.return_value.messages.create.return_value = fake_message
            # Should not raise
            await svc._send("+15550001111", "test body")


# ---------------------------------------------------------------------------
# TestAgentPhoneSmsService
# ---------------------------------------------------------------------------


class TestAgentPhoneSmsService:
    """Tests for AgentPhoneSmsService.is_configured() and HTTP error mapping."""

    def _make_service(
        self,
        api_key: str = "ap_testapikey",
        agent_id: str = "agent-uuid-123",
        phone: str = "+15550002222",
    ) -> AgentPhoneSmsService:
        with patch("src.services.sms_service.agentphone_provider.get_settings") as mock_settings:
            mock_settings.return_value.agentphone_sms.api_key = api_key
            mock_settings.return_value.agentphone_sms.agent_id = agent_id
            mock_settings.return_value.agentphone_sms.phone_number = phone
            return AgentPhoneSmsService()

    def test_is_configured_true_with_valid_creds(self):
        svc = self._make_service()
        assert svc.is_configured() is True

    def test_is_configured_false_empty_api_key(self):
        svc = self._make_service(api_key="")
        assert svc.is_configured() is False

    def test_is_configured_false_placeholder_agent_id(self):
        svc = self._make_service(agent_id="PLACEHOLDER")
        assert svc.is_configured() is False

    def test_is_configured_false_empty_phone(self):
        svc = self._make_service(phone="")
        assert svc.is_configured() is False

    def test_assert_configured_raises_when_not_configured(self):
        svc = self._make_service(api_key="")
        with pytest.raises(SmsNotConfiguredError):
            svc._assert_configured()

    @pytest.mark.asyncio
    async def test_send_raises_invalid_number_on_none(self):
        svc = self._make_service()
        with pytest.raises(SmsInvalidNumberError):
            await svc._send(None, "test body")

    def _mock_httpx(self, response: MagicMock | None = None, post_side_effect=None):
        """Return a patch context that replaces ``httpx.AsyncClient`` with a mock.

        The mock supports ``async with httpx.AsyncClient(...) as client:``
        and stubs ``client.post()``.
        """
        mock_client = AsyncMock()
        if post_side_effect is not None:
            mock_client.post = AsyncMock(side_effect=post_side_effect)
        elif response is not None:
            mock_client.post = AsyncMock(return_value=response)

        # httpx.AsyncClient is used as an async context manager
        mock_ctor = MagicMock()
        mock_ctor.return_value.__aenter__ = AsyncMock(return_value=mock_client)
        mock_ctor.return_value.__aexit__ = AsyncMock(return_value=False)

        return patch("src.services.sms_service.agentphone_provider.httpx.AsyncClient", mock_ctor)

    @pytest.mark.asyncio
    async def test_send_maps_401_to_auth_error(self):
        svc = self._make_service()
        mock_response = MagicMock()
        mock_response.status_code = 401
        mock_response.is_success = False

        with self._mock_httpx(response=mock_response):
            with pytest.raises(SmsAuthenticationError):
                await svc._send("+15550002222", "test body")

    @pytest.mark.asyncio
    async def test_send_maps_403_to_auth_error(self):
        svc = self._make_service()
        mock_response = MagicMock()
        mock_response.status_code = 403
        mock_response.is_success = False

        with self._mock_httpx(response=mock_response):
            with pytest.raises(SmsAuthenticationError):
                await svc._send("+15550002222", "test body")

    @pytest.mark.asyncio
    async def test_send_maps_422_to_invalid_number_error(self):
        svc = self._make_service()
        mock_response = MagicMock()
        mock_response.status_code = 422
        mock_response.is_success = False
        mock_response.text = "Invalid phone number"

        with self._mock_httpx(response=mock_response):
            with pytest.raises(SmsInvalidNumberError):
                await svc._send("+15550002222", "test body")

    @pytest.mark.asyncio
    async def test_send_maps_500_to_delivery_error(self):
        svc = self._make_service()
        mock_response = MagicMock()
        mock_response.status_code = 500
        mock_response.is_success = False
        mock_response.text = "Internal server error"

        with self._mock_httpx(response=mock_response):
            with pytest.raises(SmsDeliveryError):
                await svc._send("+15550002222", "test body")

    @pytest.mark.asyncio
    async def test_send_maps_network_exception_to_delivery_error(self):
        import httpx

        svc = self._make_service()

        with self._mock_httpx(post_side_effect=httpx.ConnectError("network unreachable")):
            with pytest.raises(SmsDeliveryError):
                await svc._send("+15550002222", "test body")

    @pytest.mark.asyncio
    async def test_send_success(self):
        svc = self._make_service()
        mock_response = MagicMock()
        mock_response.status_code = 200
        mock_response.is_success = True
        mock_response.json.return_value = {"id": "msg_abc123"}

        with self._mock_httpx(response=mock_response):
            # Should not raise
            await svc._send("+15550002222", "test body")


# ---------------------------------------------------------------------------
# TestSmsServiceFactory
# ---------------------------------------------------------------------------


class TestSmsServiceFactory:
    """Tests for get_sms_service() factory function."""

    def test_default_provider_is_agentphone(self):
        with patch("src.services.sms_service.settings") as mock_settings:
            mock_settings.sms_default_provider = "agentphone"
            import src.services.sms_service as sms_pkg

            original = sms_pkg._agentphone_instance
            sms_pkg._agentphone_instance = None
            try:
                with patch("src.services.sms_service.agentphone_provider.get_settings") as ms:
                    ms.return_value.agentphone_sms.api_key = "ap_key"
                    ms.return_value.agentphone_sms.agent_id = "agent-id"
                    ms.return_value.agentphone_sms.phone_number = "+15550001234"
                    svc = get_sms_service()
                assert isinstance(svc, AgentPhoneSmsService)
            finally:
                sms_pkg._agentphone_instance = original

    def test_twilio_provider_returned_when_configured(self):
        with patch("src.services.sms_service.settings") as mock_settings:
            mock_settings.sms_default_provider = "twilio"
            svc = get_sms_service()
        assert isinstance(svc, TwilioSmsService)

    def test_agentphone_provider_returned_when_configured(self):
        with patch("src.services.sms_service.settings") as mock_settings:
            mock_settings.sms_default_provider = "agentphone"
            # Reset singleton so a fresh one is created
            import src.services.sms_service as sms_pkg
            original = sms_pkg._agentphone_instance
            sms_pkg._agentphone_instance = None
            try:
                with patch("src.services.sms_service.agentphone_provider.get_settings") as ms:
                    ms.return_value.agentphone_sms.api_key = "ap_key"
                    ms.return_value.agentphone_sms.agent_id = "agent-id"
                    ms.return_value.agentphone_sms.phone_number = "+15550001234"
                    svc = get_sms_service()
                assert isinstance(svc, AgentPhoneSmsService)
            finally:
                sms_pkg._agentphone_instance = original

    def test_unknown_provider_falls_back_to_twilio(self):
        """Any unrecognised provider string falls back to Twilio (safe default)."""
        with patch("src.services.sms_service.settings") as mock_settings:
            mock_settings.sms_default_provider = "fax_machine"
            svc = get_sms_service()
        assert isinstance(svc, TwilioSmsService)

    def test_sms_service_alias_is_twilio(self):
        """SmsService backward-compat alias must point to TwilioSmsService."""
        assert SmsService is AgentPhoneSmsService

    def test_backward_compat_imports(self):
        """All historically importable names must still be importable from the package."""
        from src.services.sms_service import (  # noqa: F401
            SmsAuthenticationError,
            SmsDeliveryError,
            SmsInvalidNumberError,
            SmsNotConfiguredError,
            SmsService,
            get_sms_service,
        )
