"""Provider credentials are only ever sent to the provider's own hosts.

A call's recording URL is read off the message's ``content_attributes``. The
send route refuses those keys now, but a message sent before it did may carry
whatever its sender wrote, so the URL is not the provider's word, and the
places that attach Twilio Basic auth or a RingCentral bearer token to it check
the host first. These tests pin both sides: the provider's own URLs still work,
and anything else is refused before a credential is resolved or a request made.
"""

from __future__ import annotations

from unittest.mock import AsyncMock, MagicMock, patch

import pytest
from fastapi.testclient import TestClient

from src.services.unifiedchat_service.calls.recording_auth import is_twilio_media_url
from src.services.unifiedchat_service.providers.ringcentral_provider import (
    RingCentralDeliveryError,
    RingCentralService,
)
from tests.unit.test_uc_twilio_voice import (
    _MODULE,
    _build_summarize_app,
    _mock_admin_user,
    _mock_transcribe_message,
)


class TestTwilioMediaHosts:
    @pytest.mark.parametrize(
        "url",
        [
            "https://api.twilio.com/2010-04-01/Accounts/AC1/Recordings/RE1",
            "https://api.dublin.ie1.twilio.com/2010-04-01/Accounts/AC1/Recordings/RE1",
        ],
    )
    def test_twilios_own_hosts_are_accepted(self, url):
        assert is_twilio_media_url(url)

    @pytest.mark.parametrize(
        "url",
        [
            "https://attacker.example/rec",
            "http://api.twilio.com/2010-04-01/Recordings/RE1",
            "https://api.twilio.com.attacker.example/rec",
            "https://eviltwilio.com/rec",
            "https://attacker.example/?u=https://api.twilio.com/",
            "",
        ],
    )
    def test_anything_else_is_refused(self, url):
        assert not is_twilio_media_url(url)


class TestRecordingProxyRefusesForeignUrls:
    def test_a_foreign_url_gets_no_credentials(self):
        message = _mock_transcribe_message(
            call_recording_url="https://attacker.example/rec"
        )
        app = _build_summarize_app(_mock_admin_user(), message=message)
        auth = AsyncMock(return_value=("SKsid", "secret"))
        client_cls = MagicMock()
        with (
            patch(
                f"{_MODULE}.authenticate_request",
                new=AsyncMock(return_value=_mock_admin_user()),
            ),
            # Access is granted: what is pinned here is the host check after it.
            patch(f"{_MODULE}.message_viewable_by", new=AsyncMock(return_value=True)),
            patch(f"{_MODULE}.resolve_recording_auth", new=auth),
            patch(f"{_MODULE}.httpx.AsyncClient", client_cls),
        ):
            resp = TestClient(app).get("/voice/recording/CA_xyz")

        assert resp.status_code == 404
        auth.assert_not_awaited()
        client_cls.assert_not_called()


class TestRingCentralMediaHosts:
    def _service(self, server_url: str = "https://platform.ringcentral.com"):
        service = RingCentralService.__new__(RingCentralService)
        service._resolve_credentials = lambda: {  # type: ignore[method-assign]
            "ringcentral_server_url": server_url
        }
        service._get_access_token = AsyncMock(return_value="rc-token")  # type: ignore[method-assign]
        return service

    @pytest.mark.parametrize(
        "url",
        [
            "https://media.ringcentral.com/restapi/v1.0/account/~/recording/1/content",
            "https://platform.ringcentral.com/restapi/v1.0/account/~/recording/1/content",
            "https://platform.devtest.ringcentral.com/restapi/v1.0/recording/1/content",
        ],
    )
    def test_ringcentrals_own_hosts_are_accepted(self, url):
        assert self._service()._is_own_media_url(url)

    def test_the_configured_server_is_accepted(self):
        service = self._service("https://rc.carrier-proxy.example")
        assert service._is_own_media_url("https://rc.carrier-proxy.example/rec/1")

    @pytest.mark.parametrize(
        "url",
        [
            "https://attacker.example/rec",
            "http://media.ringcentral.com/rec",
            "https://media.ringcentral.com.attacker.example/rec",
        ],
    )
    async def test_a_foreign_url_is_refused_before_a_token_is_minted(self, url):
        service = self._service()
        with pytest.raises(RingCentralDeliveryError):
            await service.fetch_recording_media(url)
        service._get_access_token.assert_not_awaited()
