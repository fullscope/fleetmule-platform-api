"""The RingCentral connection check reports what RingCentral says, not what is saved.

A saved RingCentral form used to be the only signal an operator had, and it is
true of an inbox whose JWT was revoked or whose webhook was never registered.
These tests answer as RingCentral would at the HTTP layer, so the provider's
own reading of each response is part of what is pinned.
"""

from __future__ import annotations

from collections.abc import Callable
from unittest.mock import patch

import httpx
from fleetmule_core.models.uc_inbox import UcInbox, UcInboxType

from src.services.unifiedchat_service.inbox_channels import (
    CHANNEL_PHONE,
    set_channel_config,
    update_ringcentral_subscription_id,
)
from src.services.unifiedchat_service.ringcentral_calls.connection_status import (
    check_ringcentral_connection,
)

_PROVIDER = "src.services.unifiedchat_service.providers.ringcentral_provider"
_REAL_ASYNC_CLIENT = httpx.AsyncClient

_TOKEN_PATH = "/restapi/oauth/token"
_SUBSCRIPTION_PATH = "/restapi/v1.0/subscription/sub-1"
_TOKEN_OK = (200, {"access_token": "tok", "expires_in": 3600})
_ACTIVE = {
    "id": "sub-1",
    "status": "Active",
    "expirationTime": "2026-10-20T12:00:00.000Z",
}


def _inbox(
    *,
    provider: str = "ringcentral",
    jwt: str = "stored-jwt",
    subscription_id: str = "sub-1",
    inbox_type: UcInboxType = UcInboxType.custom,
) -> UcInbox:
    inbox = UcInbox(id=7, name="Dispatch", type=inbox_type, carrier_id=1)
    set_channel_config(
        inbox,
        CHANNEL_PHONE,
        {
            "provider": provider,
            "ringcentral_server_url": "https://rc.test",
            "ringcentral_client_id": "client-id",
            "ringcentral_client_secret": "client-secret",
            "ringcentral_jwt": jwt,
            "ringcentral_phone_number": "+15550000000",
        },
    )
    if subscription_id:
        update_ringcentral_subscription_id(
            inbox, subscription_id, expires_at="2026-10-14T12:00:00.000Z"
        )
    return inbox


def _ringcentral(
    *,
    token: tuple[int, dict] | Exception = _TOKEN_OK,
    subscription: tuple[int, dict] | Exception = (200, _ACTIVE),
) -> tuple[Callable[[httpx.Request], httpx.Response], list[tuple[str, str]]]:
    """A stand-in RingCentral API and the requests it received."""
    seen: list[tuple[str, str]] = []

    def handler(request: httpx.Request) -> httpx.Response:
        seen.append((request.method, request.url.path))
        answer = token if request.url.path == _TOKEN_PATH else subscription
        if isinstance(answer, Exception):
            raise answer
        return httpx.Response(answer[0], json=answer[1])

    return handler, seen


async def _check(inbox: UcInbox, handler: Callable[[httpx.Request], httpx.Response]):
    with patch(
        f"{_PROVIDER}.httpx.AsyncClient",
        lambda **_: _REAL_ASYNC_CLIENT(transport=httpx.MockTransport(handler)),
    ):
        return await check_ringcentral_connection(inbox)


class TestConnected:
    async def test_accepted_credentials_and_an_active_webhook_are_connected(self):
        handler, seen = _ringcentral()

        result = await _check(_inbox(), handler)

        assert result.status == "connected"
        assert result.subscription_id == "sub-1"
        # RingCentral's expiry, not the older one stored on the inbox.
        assert result.subscription_expires_at.isoformat() == (
            "2026-10-20T12:00:00+00:00"
        )
        # One sign-in serves both steps: the token endpoint is rate limited.
        assert seen == [("POST", _TOKEN_PATH), ("GET", _SUBSCRIPTION_PATH)]


class TestCredentialsRefused:
    async def test_a_revoked_jwt_is_an_auth_failure(self):
        """RC answers a JWT it no longer honours with 400 ``invalid_grant``."""
        handler, seen = _ringcentral(token=(400, {"error": "invalid_grant"}))

        result = await _check(_inbox(), handler)

        assert result.status == "auth_failed"
        assert seen == [("POST", _TOKEN_PATH)]

    async def test_a_wrong_client_secret_is_an_auth_failure(self):
        handler, _ = _ringcentral(token=(401, {"error": "invalid_client"}))

        result = await _check(_inbox(), handler)

        assert result.status == "auth_failed"
        assert result.subscription_id is None


class TestWebhook:
    async def test_no_subscription_on_file_is_a_missing_webhook(self):
        """Saved and signed in, but registering the webhook failed at save time."""
        handler, seen = _ringcentral()

        result = await _check(_inbox(subscription_id=""), handler)

        assert result.status == "webhook_missing"
        # Still signs in: rejected credentials are a different fix.
        assert seen == [("POST", _TOKEN_PATH)]

    async def test_a_subscription_ringcentral_no_longer_has_is_missing(self):
        handler, _ = _ringcentral(subscription=(404, {"errorCode": "CMN-102"}))

        result = await _check(_inbox(), handler)

        assert result.status == "webhook_missing"
        assert result.subscription_id is None
        assert result.subscription_expires_at is None

    async def test_a_blacklisted_subscription_is_inactive(self):
        handler, _ = _ringcentral(
            subscription=(200, {**_ACTIVE, "status": "Blacklisted"})
        )

        result = await _check(_inbox(), handler)

        assert result.status == "webhook_inactive"
        assert result.subscription_id == "sub-1"


class TestCouldNotAsk:
    async def test_a_ringcentral_outage_is_unreachable_not_a_refusal(self):
        handler, _ = _ringcentral(token=(503, {"message": "Service unavailable"}))

        result = await _check(_inbox(), handler)

        assert result.status == "unreachable"

    async def test_a_server_url_that_does_not_resolve_is_unreachable(self):
        handler, _ = _ringcentral(token=httpx.ConnectError("no such host"))

        result = await _check(_inbox(), handler)

        assert result.status == "unreachable"

    async def test_a_failed_subscription_read_is_unreachable(self):
        handler, _ = _ringcentral(subscription=(429, {"errorCode": "CMN-301"}))

        result = await _check(_inbox(), handler)

        assert result.status == "unreachable"


class TestNotConfigured:
    async def _assert_not_asked(self, inbox: UcInbox) -> None:
        handler, seen = _ringcentral()

        result = await _check(inbox, handler)

        assert result.status == "not_configured"
        assert seen == []

    async def test_a_twilio_inbox_never_calls_ringcentral(self):
        """Old RingCentral credentials survive a switch to Twilio; they are unused."""
        await self._assert_not_asked(_inbox(provider="twilio"))

    async def test_missing_credentials_never_call_ringcentral(self):
        await self._assert_not_asked(_inbox(jwt=""))

    async def test_the_primary_inbox_never_calls_ringcentral(self):
        await self._assert_not_asked(_inbox(inbox_type=UcInboxType.primary))
